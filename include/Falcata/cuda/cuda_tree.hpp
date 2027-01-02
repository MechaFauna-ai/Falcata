/*!
 * Copyright (c) 2021-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2021-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifndef FALCATA_INCLUDE_FALCATA_CUDA_CUDA_TREE_HPP_
#define FALCATA_INCLUDE_FALCATA_CUDA_CUDA_TREE_HPP_

#ifdef USE_CUDA

#include <Falcata/bin.h>
#include <Falcata/tree.h>

#include <algorithm>
#include <functional>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

#include <Falcata/cuda/cuda_column_data.hpp>
#include <Falcata/cuda/cuda_split_info.hpp>

namespace Falcata {

/*! \brief Per-split descriptor for the batched tree-structure update of the hybrid
 *  level-batched growth phase: one SplitBatchKernel launch applies all numerical
 *  splits of a level (splits indexed by blockIdx.x). All fields are host-known
 *  before the level is applied; split VALUES (sums, gains, leaf outputs) come from
 *  the per-leaf device CUDASplitInfo pointer. */
struct CUDATreeBatchSplit {
  /*! \brief the leaf being split (left child keeps this index) */
  int leaf_index;
  /*! \brief tree num_leaves at the time of this split (== the right child's leaf
   *  index; the new internal node index is num_leaves_at_split - 1) */
  int num_leaves_at_split;
  int real_feature_index;
  double real_threshold;
  /*! \brief MissingType of the split feature, stored as int for POD-ness */
  int missing_type;
  const CUDASplitInfo* split_info;
};

/*! \brief One definition of the pooled slab's offsets and ToHost's active prefixes.
 *  Constructed on the host and passed as trivially copyable kernel arguments; no actual
 *  leaf count is baked into it. Descriptor bytes and full-L strides are unchanged. */
struct CUDATreePooledLayout {
  enum Field {
    kThreshold, kInternalWeight, kInternalValue, kLeafValue, kLeafWeight,
    kLeftChild, kRightChild, kSplitFeatureInner, kSplitFeature, kLeafDepth,
    kLeafParent, kThresholdInBin, kLeafCount, kInternalCount, kSplitGain,
    kDecisionType, kNumFields
  };
  struct Prefix {
    size_t offset;
    size_t element_bytes;
    bool leaf_entries;  // N entries; false means N-1, exactly as current ToHost reads
  };
  Prefix fields[kNumFields];
  size_t batch_splits_offset;
  size_t batch_splits_count;
  size_t slab_bytes;

  explicit CUDATreePooledLayout(const int max_leaves) {
    static_assert(sizeof(double) == 8 && sizeof(int) == 4 && sizeof(uint32_t) == 4 &&
                  sizeof(data_size_t) == 4 && sizeof(float) == 4 && sizeof(int8_t) == 1,
                  "Preserve the existing pooled CUDA slab ABI");
    const size_t L = static_cast<size_t>(max_leaves);
    size_t cursor = 0;
    const auto take = [&](Field field, size_t element_bytes, bool leaf_entries) {
      fields[field] = {cursor, element_bytes, leaf_entries};
      cursor += element_bytes * L;
    };
    take(kThreshold, sizeof(double), false);
    take(kInternalWeight, sizeof(double), false);
    take(kInternalValue, sizeof(double), false);
    take(kLeafValue, sizeof(double), true);
    take(kLeafWeight, sizeof(double), true);
    batch_splits_offset = cursor;
    batch_splits_count = L / 2 + 2;
    cursor += sizeof(CUDATreeBatchSplit) * batch_splits_count;
    take(kLeftChild, sizeof(int), false);
    take(kRightChild, sizeof(int), false);
    take(kSplitFeatureInner, sizeof(int), false);
    take(kSplitFeature, sizeof(int), false);
    take(kLeafDepth, sizeof(int), true);
    take(kLeafParent, sizeof(int), true);
    take(kThresholdInBin, sizeof(uint32_t), false);
    take(kLeafCount, sizeof(data_size_t), true);
    take(kInternalCount, sizeof(data_size_t), false);
    take(kSplitGain, sizeof(float), false);
    take(kDecisionType, sizeof(int8_t), false);
    slab_bytes = (cursor + 7) / 8 * 8;
  }
};
static_assert(std::is_trivially_copyable<CUDATreePooledLayout>::value,
              "The readback layout must be safe to pass as kernel arguments");

/*! \brief One split of a host-side tree rebuild (RebuildFromHostSplits): all the
 *  values SplitKernel would read from the device CUDASplitInfo, captured on the
 *  host. Used by the selective (grow-then-prune) hybrid growth, which replays the
 *  final greedy split sequence host-side after pruning displaced splits. */
struct CUDATreeHostSplit {
  /*! \brief the leaf being split, in FINAL (classic leaf-wise) numbering */
  int leaf_index;
  int real_feature_index;
  double real_threshold;
  /*! \brief MissingType of the split feature, stored as int for POD-ness */
  int missing_type;
  int inner_feature_index;
  uint32_t threshold_in_bin;
  double gain;
  uint8_t default_left;
  double left_sum_hessians;
  double right_sum_hessians;
  data_size_t left_count;
  data_size_t right_count;
  double left_value;
  double right_value;
  /*! \brief vector-leaf mode: both children's per-target outputs, leaf_value_dim
   *  entries each (empty in scalar mode). Entry 0 is the target-0 mirror
   *  left_value / right_value already carry. */
  std::vector<double> vec_left_values;
  std::vector<double> vec_right_values;
  /*! \brief categorical split payload: >0 selects the categorical replay.
   *  The bitsets are prebuilt on host in the model-format layout (uint32 words,
   *  bit v set for member value v): cat_bitset over REAL category values,
   *  cat_bitset_inner over inner bin values. */
  int num_cat_threshold = 0;
  std::vector<uint32_t> cat_bitset;
  std::vector<uint32_t> cat_bitset_inner;
  /*! \brief sparse oblique split payload: non-empty selects oblique split replay. */
  std::vector<int> oblique_features;
  std::vector<double> oblique_weights;
  std::vector<double> oblique_imputes;
};

/*! \brief Refcounted device memory slab for sub-allocating retained per-tree arrays
 *  (e.g. cuda_leaf_value_, retained categorical inner bitsets/boundaries). Each CUDATree
 *  holds a shared_ptr to the slab backing its view so trees safely outlive the learner
 *  (ResetTrainingData, forest slot teardown, etc.) with zero dangling device pointers. */
template <typename T>
struct CUDATreeDeviceSlab {
  T* data = nullptr;
  size_t capacity = 0;
  size_t used = 0;

  explicit CUDATreeDeviceSlab(const size_t cap) : capacity(cap), used(0) {
    AllocateCUDAMemory<T>(&data, capacity, __FILE__, __LINE__);
  }

  CUDATreeDeviceSlab(T* adopted_data, const size_t cap)
      : data(adopted_data), capacity(cap), used(0) {}

  ~CUDATreeDeviceSlab() noexcept {
    DeallocateCUDAMemoryNoThrow<T>(&data, __FILE__, __LINE__);
  }

  CUDATreeDeviceSlab(const CUDATreeDeviceSlab&) = delete;
  CUDATreeDeviceSlab& operator=(const CUDATreeDeviceSlab&) = delete;
};

/*! \brief Chunked bump-allocating device arena owned by a tree learner. Replaces one
 *  cudaMalloc + cudaFree per tree with ~1 slab allocation per 64 KiB .. 1 MiB of retained
 *  per-tree data (geometric growth up to 1 MiB). Append-only per slab so prior trees'
 *  slices are never overwritten, and refcounted via shared_ptr<CUDATreeDeviceSlab<T>>. */
template <typename T>
struct CUDATreeDeviceArena {
  static constexpr size_t kMinSlabElems = (64ULL << 10) / sizeof(T);
  static constexpr size_t kMaxSlabElems = (1ULL << 20) / sizeof(T);
  static constexpr size_t kAlignElems = sizeof(T) >= 32 ? 1 : (32 / sizeof(T));

  std::shared_ptr<CUDATreeDeviceSlab<T>> current_slab;
  size_t next_slab_elems = kMinSlabElems;

  void EnsureCapacity(const size_t count) {
    if (count == 0) {
      return;
    }
    const size_t aligned = (count + kAlignElems - 1) & ~(kAlignElems - 1);
    if (!current_slab || current_slab->used + aligned > current_slab->capacity) {
      const size_t cap = std::max(next_slab_elems, aligned);
      if (cap > aligned) {
        void* raw = nullptr;
        const cudaError_t status = cudaMalloc(&raw, cap * sizeof(T));
        if (status == cudaSuccess) {
          current_slab = std::make_shared<CUDATreeDeviceSlab<T>>(reinterpret_cast<T*>(raw), cap);
          next_slab_elems = std::min(kMaxSlabElems, next_slab_elems * 2);
        } else if (status == cudaErrorMemoryAllocation) {
          // Under VRAM pressure, fall back to an exact-size aligned slab instead of OOMing on geometric headroom.
          cudaGetLastError();
          current_slab = std::make_shared<CUDATreeDeviceSlab<T>>(aligned);
        } else {
          CUDASUCCESS_OR_FATAL(status);
        }
      } else {
        current_slab = std::make_shared<CUDATreeDeviceSlab<T>>(aligned);
        next_slab_elems = std::min(kMaxSlabElems, next_slab_elems * 2);
      }
    }
  }

  std::pair<T*, std::shared_ptr<CUDATreeDeviceSlab<T>>> Allocate(const size_t count) {
    if (count == 0) {
      return {nullptr, nullptr};
    }
    const size_t aligned = (count + kAlignElems - 1) & ~(kAlignElems - 1);
    EnsureCapacity(count);
    T* ptr = current_slab->data + current_slab->used;
    current_slab->used += aligned;
    return {ptr, current_slab};
  }
};

using CUDATreeLeafSlab = CUDATreeDeviceSlab<double>;
using CUDATreeLeafArena = CUDATreeDeviceArena<double>;

/*! \brief Device growth buffers for the categorical split record of the tree being grown (the bitsets over real
 *  and inner values and their boundaries), owned by the tree learner and reused by every tree it grows. A tree
 *  takes them over in its constructor and hands them back in ToHost()/RebuildFromHostSplits(), so their capacity
 *  carries over: appends are plain stream-ordered copies, and the storage reallocates (by doubling) only when a
 *  tree records more categorical words than any tree before it. Without it every categorical split reallocated
 *  both bitsets (cudaMalloc, two copies and a cudaFree, which synchronizes the device). */
struct CUDATreeCatArena {
  CUDAVector<uint32_t> bitset;
  CUDAVector<uint32_t> bitset_inner;
  CUDAVector<int> boundaries;
  CUDAVector<int> boundaries_inner;
  /*! \brief categorical level record: device staging of ToHost's one-copy readback of the record (both boundary
   *  arrays, then both bitsets); grows like the bitsets and stays with the learner */
  CUDAVector<uint32_t> readback;
  /*! \brief its host counterpart (the one copy's destination) */
  std::vector<uint32_t> readback_host;
  /*! \brief chunked device arenas for the per-tree retained inner bitsets and boundaries kept after ToHost */
  CUDATreeDeviceArena<uint32_t> kept_bitset_inner_arena;
  CUDATreeDeviceArena<int> kept_boundaries_inner_arena;
};

/*! \brief categorical level record: the device inputs of one level's categorical splits for CUDATree::SplitLevel,
 *  as the learner's BatchConstructCatBitsetsKernel wrote them. The level's c-th categorical split (in level order) has
 *  its real-value bitset at bitset_slab + c * bitset_stride and its inner-bin bitset at bitset_inner_slab +
 *  c * bitset_inner_stride; lens[2c] and lens[2c + 1] hold their lengths in words (at most the strides). */
struct CUDATreeCatLevel {
  const uint32_t* bitset_slab;
  size_t bitset_stride;
  const uint32_t* bitset_inner_slab;
  size_t bitset_inner_stride;
  const uint64_t* lens;
};

class CUDATree : public Tree {
 public:
  /*!
  * \brief Constructor
  * \param max_leaves The number of max leaves
  * \param track_branch_features Whether to keep track of ancestors of leaf nodes
  * \param is_linear Whether the tree has linear models at each leaf
  * \param pooled_device_buffer Optional externally owned device slab of at least
  *        PooledDeviceBufferSize(max_leaves) bytes. When given, all per-tree
  *        device arrays are carved from it as non-owning views instead of ~17
  *        individual cudaMallocs, and ToHost() reads them back with ONE fused
  *        D2H copy. The caller must guarantee exclusive use of the slab until
  *        ToHost() has been called (the tree learner trains one tree at a time
  *        and calls ToHost() before returning it). Only cuda_leaf_value_ is
  *        needed after ToHost(); it is materialized into owned memory there.
  * \param cat_arena Optional learner-owned categorical record buffers (see CUDATreeCatArena), used when
  *        has_categorical_feature. The tree holds the arena's buffers from here until ToHost() or
  *        RebuildFromHostSplits() hands them back. A second tree constructed on the same arena in between would
  *        start from empty buffers and allocate its own (correct, only not reused); the tree learner does not do
  *        that: it grows one tree at a time, and forest slots each have their own learner and arena.
  */
  explicit CUDATree(int max_leaves, bool track_branch_features, bool is_linear,
    const int gpu_device_id, const bool has_categorical_feature,
    uint8_t* pooled_device_buffer = nullptr, int leaf_value_dim = 1,
    CUDATreeCatArena* cat_arena = nullptr, cudaStream_t tree_stream = nullptr,
    CUDATreeLeafArena* leaf_arena = nullptr, int host_reserve_leaves = 0,
    bool defer_root_init = false, cudaStream_t init_stream = nullptr);

  /*! \brief bytes needed by the pooled per-tree device arrays (16 arrays of
   *  max_leaves entries + the batched split descriptors), 8-byte aligned */
  static size_t PooledDeviceBufferSize(const int max_leaves) {
    return CUDATreePooledLayout(max_leaves).slab_bytes;
  }

  explicit CUDATree(const Tree* host_tree);

  /*!
   * \brief Wrap an already-built host Tree as a finalized GPU-scorable CUDATree using a pre-uploaded
   *        leaf-value view from a shared leaf slab (zero per-tree cudaMalloc; AddPredictionToScore uses
   *        oob_node_table or restores structure on demand).
   */
  CUDATree(Tree&& host_tree, double* dev_leaf_values, std::shared_ptr<CUDATreeLeafSlab> leaf_slab);

  ~CUDATree() noexcept;

  int Split(const int leaf_index,
            const int real_feature_index,
            const double real_threshold,
            const MissingType missing_type,
            const CUDASplitInfo* cuda_split_info);

  /*! \brief Apply all numerical splits of one level in a single kernel launch
   *  (device tree-structure updates) plus the usual host-side mirror updates
   *  (num_leaves_, leaf_depth_, branch features). Equivalent to calling Split()
   *  once per entry in order: splits[k].num_leaves_at_split must equal the tree's
   *  num_leaves before split k is applied (right children take consecutive
   *  indices). The level's splits touch disjoint leaves, so the device updates
   *  are safe to run concurrently. */
  void SplitBatch(const std::vector<CUDATreeBatchSplit>& splits);

  /*! \brief vector-leaf counterpart of SetVectorLeafValuesFromSplit for a
   *  batch: writes both children's T leaf values of every split of the batch
   *  most recently passed to SplitBatch (the descriptors still live in the
   *  device batch buffer), one launch instead of one per split. */
  void SetVectorLeafValuesFromSplitBatch(const int num_splits);

  /*! \brief cuda_plan key device_levels: the batch-split kernel of a device-driven level, at its worst-case grid
   *  (max_splits blocks) on the tree stream; blocks past *live_split_count exit */
  void LaunchSplitBatchKernelDevice(const int max_splits, const int* live_split_count);

  /*! \brief cuda_plan key device_levels, categorical datasets on the complete device tree: one level's record, as
   *  SplitLevel records it, at the level's worst-case grid (max_splits blocks) on the tree stream. device_counts
   *  points at three device ints {numerical splits, categorical splits of the earlier levels, categorical splits of
   *  the level} (the device select's state); the select wrote the batch descriptors in SplitLevel's launch order.
   *  cat == nullptr: numerical datasets (the batch-split kernel alone, device_counts[0] splits). The record buffers
   *  must hold the tree's worst case (ReserveCategoricalRecord) and the host replays the bookkeeping afterwards
   *  (ReplayDeviceCategoricalRecord). */
  void LaunchSplitLevelKernelsDevice(const int max_splits, const int* device_counts, const CUDATreeCatLevel* cat);

  /*! \brief complete device tree, categorical datasets: before the tree's first level, make the record buffers hold
   *  words / words_inner bitset words (the tree's worst case: every split categorical at its stride), so no record
   *  grows inside the levels; the first tree of a learner allocates, later trees keep the learner arena's capacity */
  void ReserveCategoricalRecord(const size_t words, const size_t words_inner);

  /*! \brief complete device tree, categorical datasets: the host half of the device levels' categorical record
   *  (after the growth readback): num_cat_ and the word bounds ToHost reads the record back with, as SplitLevel would
   *  have left them for num_cat_splits categorical splits over levels_with_cat levels at these strides */
  void ReplayDeviceCategoricalRecord(const int levels_with_cat, const int num_cat_splits, const size_t bitset_stride,
                                     const size_t bitset_inner_stride);

  /*! \brief words the categorical record's real-value (inner: inner-bin) bitset holds without growing */
  size_t CategoricalRecordCapacity(const bool inner) const {
    return inner ? cuda_bitset_inner_.Capacity() : cuda_bitset_.Capacity();
  }

  /*! \brief the categorical record buffers a captured device tree's record kernel bakes in (graph key) */
  void CategoricalRecordKey(std::vector<const void*>* key) const {
    key->push_back(cuda_bitset_.RawDataReadOnly());
    key->push_back(cuda_bitset_inner_.RawDataReadOnly());
    key->push_back(cuda_cat_boundaries_.RawDataReadOnly());
    key->push_back(cuda_cat_boundaries_inner_.RawDataReadOnly());
  }

  /*! \brief pooled device buffer of the batched split descriptors (written by
   *  the device levels' select kernel; stable across pooled trees) */
  CUDATreeBatchSplit* hybrid_graph_batch_splits() { return cuda_batch_splits_.RawData(); }

  /*! \brief Replace the recorded node counts with the data partition's exact
   *  per-leaf row counts and rebuild the internal counts from them. The split
   *  finder can only estimate counts (count = round(hessian * num_data /
   *  sum_hessians), since a CUDA histogram bin carries gradient and hessian but
   *  no count), which is exact only for a constant-hessian objective. */
  void SyncNodeCountsFromPartition(const std::vector<data_size_t>& leaf_num_data);
  void SyncNodeCountsFromPartition(const data_size_t* leaf_num_data, int num_leaves);

  /*! \brief adds offset to every split's host gain (the CUDA finders report the gain above the parent's gain plus
   *  min_gain_to_split; the CPU learner stores it with min_gain_to_split added back) */
  void AddSplitGainOffset(const double offset) {
    for (int i = 0; i < num_leaves_ - 1 && i < static_cast<int>(split_gain_.size()); ++i) {
      split_gain_[i] = static_cast<float>(split_gain_[i] + offset);
    }
  }

  /*! \brief pre-reserve host leaf_depth_ when final leaf count is known (e.g. device-level replay) */
  void ReserveLeafDepth(const int num_leaves) {
    if (num_leaves > static_cast<int>(leaf_depth_.capacity())) {
      leaf_depth_.reserve(static_cast<size_t>(num_leaves));
    }
  }

  /*! \brief device level replay: the host-mirror half of SplitBatch
   *  (branch features, leaf depth, num_leaves_) for ONE split whose device
   *  updates already ran on the device */
  void ReplaySplitHostMirrors(const int leaf_index, const int real_feature_index) {
    RecordBranchFeatures(leaf_index, num_leaves_, real_feature_index);
    UpdateLeafDepthOnSplit(leaf_index);
    ++num_leaves_;
  }

  /*! \brief Build the final tree structure host-side from a replayed split
   *  sequence (selective grow-then-prune hybrid growth). The device tree arrays
   *  were never written during growth; this replays SplitKernel's per-field
   *  arithmetic on the host mirrors (bit-identical: same IEEE double operations
   *  on the same captured CUDASplitInfo values), uploads the final leaf values
   *  to the device (AddPredictionToScore / Shrinkage / renewal kernels read
   *  them), and then performs ToHost()'s cleanup (host vector shrink, leaf
   *  value materialization, device array release, stream destroy). The caller
   *  must NOT call ToHost() afterwards. leaf_value_[0] must hold the root
   *  output before the call (it seeds the internal_value_ chain), and in
   *  vector-leaf mode leaf_values_vec_[0, T) must hold the root's per-target
   *  outputs. */
  void RebuildFromHostSplits(const std::vector<CUDATreeHostSplit>& splits, cudaStream_t stream = nullptr);

  /*! \brief categorical level record: apply one whole level, numerical and categorical splits, in level order
   *  (splits[k].num_leaves_at_split must equal the tree's num_leaves before split k, as in SplitBatch; the entries
   *  with is_categorical[k] != 0 are categorical, their real_threshold is ignored). One SplitBatch launch applies
   *  the numerical splits and ONE kernel the categorical ones: it records each categorical split's node exactly as
   *  SplitCategoricalKernel does and appends its two bitsets at offsets prefix-summed on the device from cat.lens,
   *  so no length is read back and nothing is copied per split. The record's word counts stay on the device (in the
   *  boundary arrays) until ToHost reads the whole record back with one copy. The bitset buffers must hold the
   *  level's worst case (every split at its stride) before the launch: the host keeps an upper bound of the words
   *  appended so far, and when the bound plus the level's worst case passes the capacity it reads the exact counts
   *  back (one 2-int readback) and grows by doubling from there. The splits act on disjoint leaves (see
   *  SplitBatchKernel), so the order of the two launches does not matter: the same records as the per-split loop. */
  void SplitLevel(const std::vector<CUDATreeBatchSplit>& splits, const std::vector<uint8_t>& is_categorical,
                  const CUDATreeCatLevel& cat);

  /*! \brief categorical level record: counters of this tree (FALCATA_DEBUG=diag): SplitLevel categorical
   *  launches, the categorical splits they recorded, exact-count readbacks on a capacity overflow, and whether ToHost
   *  read the record back with one copy */
  int cat_level_launches() const { return cat_level_launches_; }
  int cat_level_splits() const { return cat_level_splits_; }
  int cat_overflow_readbacks() const { return cat_overflow_readbacks_; }
  bool cat_record_one_copy() const { return cat_record_one_copy_; }

  int SplitCategorical(
    const int leaf_index,
    const int real_feature_index,
    const MissingType missing_type,
    const CUDASplitInfo* cuda_split_info,
    uint32_t* cuda_bitset,
    size_t cuda_bitset_len,
    uint32_t* cuda_bitset_inner,
    size_t cuda_bitset_inner_len);

  /*!
  * \brief Adding prediction value of this tree model to scores
  * \param data The dataset
  * \param num_data Number of total data
  * \param score Will add prediction to score
  */
  void AddPredictionToScore(const Dataset* data,
                            data_size_t num_data,
                            double* score) const override;

  /*!
  * \brief Adding prediction value of this tree model to scores
  * \param data The dataset
  * \param used_data_indices Indices of used data
  * \param num_data Number of total data
  * \param score Will add prediction to score
  */
  void AddPredictionToScore(const Dataset* data,
                            const data_size_t* used_data_indices,
                            data_size_t num_data, double* score) const override;

  /*!
  * \brief Asynchronous stream-aware variant of AddPredictionToScore for concurrent multi-stream callers.
  * \param data The dataset (its cuda_column_data() must remain immutable while the stream executes)
  * \param used_data_indices Device indices of rows to score, or nullptr for [0, num_data)
  * \param num_data Number of rows to score
  * \param score Device score array to update
  * \param stream CUDA stream to enqueue the H2D node-table copy and scoring kernel on
  * \param score_staging Optional caller-owned per-stream ScoreNodeStaging (avoids cross-stream contention)
  */
  void AddPredictionToScoreOnStream(const Dataset* data,
                                    const data_size_t* used_data_indices,
                                    data_size_t num_data,
                                    double* score,
                                    cudaStream_t stream,
                                    CUDAColumnData::ScoreNodeStaging* score_staging = nullptr) const;

  /*!
  * \brief Write the leaf each row of data falls into, on the device: the same traversal as AddPredictionToScore
  *        (the linear-tree scorer evaluates the leaf regressions from it)
  * \param data The dataset
  * \param used_data_indices Device indices of the rows to route, or nullptr for rows [0, num_data)
  * \param num_data Number of rows to route
  * \param leaf_index Device array indexed by row (data->num_data() entries); only the routed rows are written
  */
  void LeafIndexOnDevice(const Dataset* data, const data_size_t* used_data_indices,
                         data_size_t num_data, int* leaf_index) const;

  inline void AsConstantTree(double val, int count) override;

  const int* cuda_leaf_parent() const { return cuda_leaf_parent_.RawData(); }

  const int* cuda_left_child() const { return cuda_left_child_.RawData(); }

  const int* cuda_right_child() const { return cuda_right_child_.RawData(); }

  const int* cuda_split_feature_inner() const { return cuda_split_feature_inner_.RawData(); }

  const uint32_t* cuda_threshold_in_bin() const { return cuda_threshold_in_bin_.RawData(); }

  const double* cuda_threshold() const { return cuda_threshold_.RawData(); }

  const int8_t* cuda_decision_type() const { return cuda_decision_type_.RawData(); }

  const double* cuda_leaf_value() const { return cuda_leaf_value_.RawData(); }

  double* cuda_leaf_value_ref() { return cuda_leaf_value_.RawData(); }

  double* cuda_leaf_weight_ref() { return cuda_leaf_weight_.RawData(); }

  /*! \brief for each leaf, the inner feature its parent node splits on (-1 for the root): from the device while the
   *  tree is built there, else from the host */
  std::vector<int> LeafParentFeatures(cudaStream_t stream) const;

  int* cuda_leaf_parent_ref() { return cuda_leaf_parent_.RawData(); }

  int* cuda_leaf_depth_ref() { return cuda_leaf_depth_.RawData(); }

  data_size_t* cuda_leaf_count_ref() { return cuda_leaf_count_.RawData(); }

  /*! \brief DeviceLevelResetKernel fused root initialization (leaf_value[0], leaf_weight[0], leaf_parent[0],
   *  leaf_depth[0], leaf_count[0]); marks root initialized so no standalone InitTreeRootKernel launch is
   *  needed on the device-tree path. */
  void MarkRootInitializedOnDevice() { root_initialized_ = true; }

  bool root_initialized() const { return root_initialized_; }

  /*! \brief Lazily launch InitTreeRootKernel if construction deferred it for DeviceLevelResetKernel. */
  void EnsureRootInitializedOnDevice(cudaStream_t stream = nullptr) {
    if (!root_initialized_) {
      LaunchInitTreeRootKernel(stream);
      root_initialized_ = true;
    }
  }

  /*! \brief vector-leaf mode: flat [leaf * leaf_value_dim + target] device
   *  leaf outputs (empty when leaf_value_dim == 1). Retained after ToHost()
   *  like cuda_leaf_value_ so score updates and shrinkage can read it. */
  const double* cuda_leaf_values_vec() const { return cuda_leaf_values_vec_.RawData(); }
  double* cuda_leaf_values_vec_ref() { return cuda_leaf_values_vec_.RawData(); }
  /*! \brief vector-leaf mode: while true, a refit is still to write the per-target leaf outputs, so ToHost() and
   *  SyncPostPrunedToCUDA() leave them out of their copies */
  void SetLeafVectorsPending(bool pending) { leaf_vectors_pending_ = pending; }
  /*! \brief vector-leaf mode, before the first split: also keep every internal node's per-target outputs, for
   *  Tree::PostPrune (post_prune_gamma) */
  void RecordInternalValuesVec();

  /*! \brief vector-leaf mode: write both children's per-target leaf outputs
   *  from the winning split's vector payload (called right after Split()) */
  void SetVectorLeafValuesFromSplit(const int left_leaf_index, const int right_leaf_index,
                                    const CUDASplitInfo* cuda_split_info);

  inline void Shrinkage(double rate) override;
  void ShrinkageOnStream(double rate, cudaStream_t stream);

  inline void AddBias(double val) override;
  void AddBiasOnStream(double val, cudaStream_t stream);

  inline void AddBiasVec(const std::vector<double>& biases) override {
    Tree::AddBiasVec(biases);
    if (is_cuda_tree_) {
      SyncLeafOutputFromHostToCUDA();
    }
  }

  inline void RestoreScaleSnapshot(const LeafScaleSnapshot& snap) override {
    Tree::RestoreScaleSnapshot(snap);
    if (is_cuda_tree_) {
      SyncLeafOutputFromHostToCUDA();
    }
  }

  inline void AsConstantTreeVec(const std::vector<double>& vals, int count = 0) override {
    if (leaf_value_.empty()) {
      leaf_value_.resize(1);
    }
    if (leaf_count_.empty()) {
      leaf_count_.resize(1);
    }
    if (leaf_value_dim_ > 1 && leaf_values_vec_.size() < static_cast<size_t>(leaf_value_dim_)) {
      leaf_values_vec_.resize(static_cast<size_t>(leaf_value_dim_));
    }
    Tree::AsConstantTreeVec(vals, count);
    if (is_cuda_tree_) {
      if (cuda_leaf_value_.Size() == 0) {
        cuda_leaf_value_.Resize(1);
      }
      CopyFromHostToCUDADevice<double>(cuda_leaf_value_.RawData(), leaf_value_.data(), 1, __FILE__, __LINE__);
      if (leaf_value_dim_ > 1) {
        if (cuda_leaf_values_vec_.Size() < static_cast<size_t>(leaf_value_dim_)) {
          cuda_leaf_values_vec_.Resize(static_cast<size_t>(leaf_value_dim_));
        }
        CopyFromHostToCUDADevice<double>(cuda_leaf_values_vec_.RawData(), leaf_values_vec_.data(),
                                         static_cast<size_t>(leaf_value_dim_), __FILE__, __LINE__);
      }
      if (cuda_leaf_count_.Size() > 0) {
        CopyFromHostToCUDADevice<int>(cuda_leaf_count_.RawData(), &count, 1, __FILE__, __LINE__);
      }
    }
  }

  /*! \brief Async copy device cuda_leaf_value_ back into host leaf_value_ on stream (after in-place GPU leaf renewal). */
  void SyncLeafValuesToHostOnStream(cudaStream_t stream);

  /*! \brief Zero device leaf outputs in place without a host-to-device copy (used before CUDA refit renewal). */
  void ZeroLeafOutputsOnDevice();

  /*! \brief Blend renewed device leaf outputs with old_tree on device:
   *         leaf[i] = decay * old_leaf[i] + (1 - decay) * (leaf[i] * shrink), then sync host copy once. */
  void BlendRenewedLeafOutputsOnDevice(const Tree* old_tree, double decay, double shrink);

  void ToHost(void* readback_staging_host = nullptr, void* readback_staging_device = nullptr,
              size_t readback_staging_bytes = 0,
              const std::function<void()>& after_device_copy = std::function<void()>(),
              bool slab_in_staging = false, cudaStream_t stream = nullptr);

  /*! \brief cuda_plan key final_readback_first: launch, without a synchronize, the copy kernel ToHost would launch
   *  for a pooled tree's slab into readback_staging_device (the device alias of a mapped pinned buffer of
   *  readback_staging_bytes bytes) on the default stream; false, with nothing launched, if the tree is not pooled
   *  or the buffer is too small */
  bool LaunchSlabReadback(void* readback_staging_device, size_t readback_staging_bytes,
                          cudaStream_t stream = nullptr) const;

  /*! \brief Whole-tree end only: one ordinary kernel on stream, outside growth capture,
   *  copies ToHost's active field prefixes at the original full-L staging offsets,
   *  plus exact counts after the aligned full slab. Actual N comes from the device
   *  journal (total splits + 1); invalid bounds/flags and stumps copy nothing.
   *  Caller retains the existing growth fence/validation and never publishes stump
   *  readiness. False means nothing launched; caller must use its original DMA. */
  bool LaunchActiveSlabReadback(void* readback_staging_device, size_t readback_staging_bytes,
                               const data_size_t* exact_counts, const int* device_journal,
                               int max_total_splits, cudaStream_t stream) const;

  void SyncLeafOutputFromHostToCUDA(cudaStream_t stream = nullptr);

  void SyncLeafOutputFromCUDAToHost();

  /*! \brief Re-upload compacted host leaf_value_ after Tree::PostPrune() and drop any stale retained
   *  device categorical bitsets (oob_node_table reads compacted host arrays directly; fallback re-uploads on demand). */
  void SyncPostPrunedToCUDA(int orig_num_cat, cudaStream_t stream = nullptr, double* pinned_staging = nullptr);

  /*! \brief cuda_plan key tree_end_prealloc: allocate the owned device buffer ToHost keeps the leaf values in, for
   *  a tree expected to end with num_leaves leaves; ToHost uses it only if the tree ends with exactly that many
   *  leaves on the pooled slab (or any <= num_leaves when stream != nullptr), and frees it otherwise */
  void PrepareRetainedLeafValues(int num_leaves);
  /*! \brief adopt an externally allocated device buffer (size >= max_leaves) as prepared_leaf_value_ so ToHost /
   *  RebuildFromHostSplits materialize cuda_leaf_value_ with zero cudaMalloc while concurrent streams are active */
  void AdoptPreparedRetainedLeafValues(double* ptr, size_t size) {
    if (prepared_leaf_value_ != nullptr) {
      DeallocateCUDAMemory<double>(&prepared_leaf_value_, __FILE__, __LINE__);
    }
    prepared_leaf_value_ = ptr;
    prepared_leaf_value_size_ = size;
  }

 private:
  double* prepared_leaf_value_ = nullptr;
  size_t prepared_leaf_value_size_ = 0;

  /*! \brief shared tail of ToHost() and RebuildFromHostSplits(): shrink the host
   *  vectors to num_leaves_, materialize the retained device leaf values and
   *  release every other per-tree device array + the per-tree stream */
  void ShrinkHostVectorsAndReleaseDevice(cudaStream_t stream = nullptr);

  /*! \brief part of ShrinkHostVectorsAndReleaseDevice(): keep exact-size owned copies of the inner bitsets and
   *  boundaries (AddPredictionToScore reads them for the tree's lifetime) and give the growth buffers back to the
   *  learner's arena; no device memory is freed. With a non-null \p stream (multiclass_concurrent) the copies are
   *  ordered on \p stream and the tree stream waits for them, since the slot's non-blocking streams do not order
   *  against the legacy default stream and the next tree on the slot reuses the arena */
  void ReturnCategoricalArena(cudaStream_t stream = nullptr);

  /*! \brief categorical level record: make Size() of both bitsets exact again after SplitLevel appended on the
   *  device (reads the two word counts back from the boundary arrays); no-op when nothing is pending */
  void SettleCategoricalRecordSizes();

  /*! \brief categorical level record: ToHost's readback of the categorical record of a tree SplitLevel
   *  recorded: one pack kernel and one copy into the host record; false (nothing done) for a tree without SplitLevel
   *  records or when the record's word bound is too large for the one-copy path */
  bool ReadCategoricalRecordOneCopy(cudaStream_t stream = nullptr);

  void LaunchSplitCategoricalLevelKernel(const int first_split, const int num_cat_splits, const CUDATreeCatLevel& cat,
                                         const int* device_counts = nullptr);

  void LaunchPackCategoricalRecordKernel(uint32_t* out, size_t words_bound, size_t words_inner_bound);

  void InitCUDAMemory(uint8_t* pooled_device_buffer, cudaStream_t tree_stream, bool defer_root_init,
                      cudaStream_t init_stream = nullptr);

  void LaunchInitTreeRootKernel(cudaStream_t init_stream = nullptr);

  void InitCUDA();

  inline void UpdateLeafDepthOnSplit(const int leaf_index) {
    const int next_depth = leaf_depth_[leaf_index] + 1;
    leaf_depth_[leaf_index] = next_depth;
    if (static_cast<size_t>(num_leaves_) == leaf_depth_.size()) {
      leaf_depth_.push_back(next_depth);
    } else {
      leaf_depth_[num_leaves_] = next_depth;
    }
  }

  void LaunchSplitKernel(const int leaf_index,
                         const int real_feature_index,
                         const double real_threshold,
                         const MissingType missing_type,
                         const CUDASplitInfo* cuda_split_info);

  void LaunchSplitBatchKernel(const int num_splits);

  void LaunchSplitCategoricalKernel(
    const int leaf_index,
    const int real_feature_index,
    const MissingType missing_type,
    const CUDASplitInfo* cuda_split_info,
    size_t cuda_bitset_len,
    size_t cuda_bitset_inner_len);

  // leaf_index_out non-null: write each scored row's leaf index there instead of adding to score
  void LaunchAddPredictionToScoreKernel(const Dataset* data,
                                        const data_size_t* used_data_indices,
                                        data_size_t num_data, double* score,
                                        int* leaf_index_out = nullptr,
                                        cudaStream_t stream = nullptr,
                                        CUDAColumnData::ScoreNodeStaging* score_staging = nullptr) const;

  void LaunchShrinkageKernel(const double rate, cudaStream_t stream = nullptr);

  void LaunchAddBiasKernel(const double val, cudaStream_t stream = nullptr);

  void LaunchSetVectorLeafValuesFromSplitKernel(const int left_leaf_index,
    const int right_leaf_index, const CUDASplitInfo* cuda_split_info);

  void LaunchRecordVectorInternalValuesKernel(const CUDATreeBatchSplit* splits, const int num_splits,
                                              const int leaf_index);
  void LaunchSetVectorLeafValuesFromSplitBatchKernel(const int num_splits);

  /*! \brief internal_count_ of the subtree at node, bottom-up from leaf_count_ */
  data_size_t RebuildInternalCounts(const int node);

  void RecordBranchFeatures(const int left_leaf_index,
                            const int right_leaf_index,
                            const int real_feature_index);

  // Declared before CUDAVector views so views are destroyed before slab refcounts drop.
  std::shared_ptr<CUDATreeLeafSlab> retained_leaf_slab_;
  std::shared_ptr<CUDATreeDeviceSlab<uint32_t>> retained_bitset_inner_slab_;
  std::shared_ptr<CUDATreeDeviceSlab<int>> retained_boundaries_inner_slab_;

  CUDAVector<int> cuda_left_child_;
  CUDAVector<int> cuda_right_child_;
  CUDAVector<int> cuda_split_feature_inner_;
  CUDAVector<int> cuda_split_feature_;
  CUDAVector<int> cuda_leaf_depth_;
  CUDAVector<int> cuda_leaf_parent_;
  CUDAVector<uint32_t> cuda_threshold_in_bin_;
  CUDAVector<double> cuda_threshold_;
  CUDAVector<double> cuda_internal_weight_;
  CUDAVector<double> cuda_internal_value_;
  CUDAVector<int8_t> cuda_decision_type_;
  CUDAVector<double> cuda_leaf_value_;
  /*! \brief vector-leaf outputs [leaf * leaf_value_dim + target]; own device
   *  memory (never pooled), empty in scalar mode */
  CUDAVector<double> cuda_leaf_values_vec_;
  bool leaf_vectors_pending_ = false;
  /*! \brief flat [node * leaf_value_dim + target] outputs of the split nodes; empty unless RecordInternalValuesVec */
  CUDAVector<double> cuda_internal_values_vec_;
  CUDAVector<data_size_t> cuda_leaf_count_;
  CUDAVector<double> cuda_leaf_weight_;
  CUDAVector<data_size_t> cuda_internal_count_;
  CUDAVector<float> cuda_split_gain_;
  CUDAVector<uint32_t> cuda_bitset_;
  CUDAVector<uint32_t> cuda_bitset_inner_;
  CUDAVector<int> cuda_cat_boundaries_;
  CUDAVector<int> cuda_cat_boundaries_inner_;
  /*! \brief the learner's arena the four buffers above came from, until ReturnCategoricalArena() */
  CUDATreeCatArena* cat_arena_ = nullptr;
  /*! \brief categorical level record: SplitLevel appended bitset words on the device since the bitsets' Size()
   *  was last exact; cat_words_bound_ / cat_words_inner_bound_ bound the words actually recorded (Size() plus every
   *  pending split at its stride) */
  bool cat_record_on_device_ = false;
  size_t cat_words_bound_ = 0;
  size_t cat_words_inner_bound_ = 0;
  int cat_level_launches_ = 0;
  int cat_level_splits_ = 0;
  int cat_overflow_readbacks_ = 0;
  bool cat_record_one_copy_ = false;
  /*! \brief SplitLevel's descriptors in launch order (numerical, then categorical); kept until the next level as
   *  SplitBatch's caller keeps its vector */
  std::vector<CUDATreeBatchSplit> host_level_splits_;
  /*! \brief device copy of one level's batched split descriptors (SplitBatch) */
  CUDAVector<CUDATreeBatchSplit> cuda_batch_splits_;
  /*! \brief non-owning pointer to learner's leaf-value arena, nulled on ShrinkHostVectorsAndReleaseDevice */
  CUDATreeLeafArena* leaf_arena_ = nullptr;
  /*! \brief whether the per-tree arrays are views into a pooled slab */
  bool pooled_ = false;
  /*! \brief whether root device entries (leaf_value[0], leaf_weight[0], leaf_parent[0]) are initialized */
  bool root_initialized_ = false;

  cudaStream_t cuda_stream_ = nullptr;
  /*! \brief true only when this tree called cudaStreamCreate itself (false for learner-borrowed streams) */
  bool owns_cuda_stream_ = false;

 public:
  /*! \brief stream the tree-structure kernels (SplitBatch/SplitCategorical)
   *  run on; the hybrid apply's categorical-slab consumers are ordered
   *  against the next level's best-split sync through it */
  cudaStream_t tree_stream() const { return cuda_stream_; }

  /*! \brief cuda_plan key device_level_graph: temporarily redirect tree_stream during CUDA graph
   *  recording to a non-blocking stream so forked capture never enters a blocking stream; returns
   *  the replaced stream */
  cudaStream_t ExchangeTreeStream(cudaStream_t stream) {
    cudaStream_t old = cuda_stream_;
    cuda_stream_ = stream;
    return old;
  }

 private:
  const int num_threads_per_block_add_prediction_to_score_;
};

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_INCLUDE_FALCATA_CUDA_CUDA_TREE_HPP_
