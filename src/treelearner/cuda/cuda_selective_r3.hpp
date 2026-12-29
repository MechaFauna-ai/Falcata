/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 *
 * \brief R3: one binding level of a selective (leaf-wise, num_leaves-bound) tree's greedy simulation on the device.
 *
 *  The kernel reproduces CUDASingleGPUTreeLearner::RunSelectiveLevel's three steps from the same state:
 *   1. the greedy simulation over the live applied records and the level's frontier: pops in (gain desc, then the
 *      FindBestFromAllSplitsKernel tie-break of SelectiveTieBreak) order while fewer than the budget are popped; the
 *      t-th pop keeps its classic leaf for the left child and hands t + 1 to the right child;
 *   2. the collapse of the displaced applied records in ascending record id, each subtree depth-first (the host's
 *      stack order), every right-child leaf pushed onto the LIFO free list;
 *   3. the records of the selected frontier candidates in pop order, right-child leaves popped from the free list
 *      (else fresh).
 *  SelectiveTieBreak is a fixed total order on classic leaves (SelectiveR3TieKey: the shuffle-down reduction keeps the
 *  receiving lane on a tie, so the occupied lane, and then warp, with the smallest bit-reversed index wins, and the
 *  smallest leaf within a lane), so the simulation is a heap on (gain desc, key asc) for any number of tied leaves.
 *  P8a runs it in shadow mode only (FALCATA_DEBUG=r3shadow): the host simulation decides, the learner compares.
 *
 *  The parallel R3 (P8c, LaunchSelectiveR3Parallel) produces the same results without a simulation. It keeps the last
 *  level's pop order on the device (frontier picks renamed to the records they became: the best-first run over the
 *  live records) and inserts the level's frontier candidates into it: under a fixed total order a candidate pops
 *  right before the first entry after its parent whose gain is lower than its own (or at the end), candidates in one
 *  slot in gain order, and the level's selection is the first num_leaves - 1 entries (runs/device_default/
 *  P8C_PARALLEL_R3.md has the proof). Equal gains: the merge uses a fixed tie order, which is the host's run up to the
 *  first step where an available entry of the popped entry's gain has the smaller tie key; from there (found in
 *  parallel) the kernel runs best-first exactly, as the sequential kernel does.
 */
#ifndef FALCATA_TREELEARNER_CUDA_CUDA_SELECTIVE_R3_HPP_
#define FALCATA_TREELEARNER_CUDA_CUDA_SELECTIVE_R3_HPP_

#ifdef USE_CUDA

#include <cuda_runtime.h>
#include <Falcata/cuda/cuda_utils.hu>

#include <cstddef>
#include <cstdint>

#include <Falcata/cuda/cuda_split_info.hpp>

namespace Falcata {

struct CUDADeviceLevelConfig;

/*! \brief one applied split record (CUDASingleGPUTreeLearner::SelectiveApplied's simulation fields) */
struct CUDASelectiveR3Record {
  int parent;
  int left_leaf;
  int right_leaf;
  int kid_left;
  int kid_right;
  int dead;
  double gain;
};

/*! \brief counts in and out of one level */
struct CUDASelectiveR3State {
  // in (the level's start); num_records / num_free / num_allocated are updated in place
  int num_records;
  int num_free;
  int num_allocated;
  int num_children;
  // out
  int num_frontier;
  int num_order;
  int num_collapsed;  // top-level collapsed records
  int num_freed;      // leaves pushed onto the free list, in push order
  int num_apply;      // records created for selected frontier candidates
  int error;          // 1: a right child past num_leaves - 1, 2: record capacity, 3: more live records than the
                      // budget (rebuild), 4: a NaN gain (parallel kernel: its integer keys would not order it as the
                      // host), 5: R1 handoff sanity check failed (journal error flag or split count past budget),
                      // 6: categorical split threshold/feature type disagreement
  // parallel R3 only
  int resumes;          // merges that ran best-first from a tie the merge's fixed order resolved differently
  int resume_at;        // the level's first such pop (-1: the merge was exact)
  int rounds;           // merges that rebuilt the order from the records (0: the order was kept from the last level)
  int total_resumes;    // cumulative resumes across live R3 levels of a tree
  int total_displaced;  // cumulative displaced (freed) splits across live R3 levels of a tree
};

/*! \brief the parallel R3's order, kept on the device across the levels of a tree */
struct CUDASelectiveR3Persist {
  int n;         // entries in the order
  int parity;    // the half of order_buf that holds it
  int valid;     // 0: rebuild it from the records
  int has_tie;   // 1: an entry in the kept order may share a gain with an earlier entry after its parent
};

/*! \brief compacted tree-end outputs of the live device-driven R3 loop (one D2H copy for SelectiveFinalize) */
struct CUDASelectiveR3FinalPack {
  int* order_classic;             // [budget]
  int* left_leaf;                 // [budget]
  int* right_leaf;                // [budget]
  CUDASplitInfo* info;            // [budget]
  int* leaf_live;                 // [leaf_capacity]
  data_size_t* leaf_num_data;     // [leaf_capacity]
  data_size_t* leaf_data_start;   // [leaf_capacity]
  uint32_t* cat_inner;            // [budget * cat_inner_stride] (nullptr when no categorical feature)
};

struct CUDASelectiveR3Config {
  CUDASelectiveR3State* state;
  CUDASelectiveR3Record* records;  // [record_capacity], updated in place
  int* leaf_parent;                // [leaf_capacity], updated in place
  int* free_leaves;                // [leaf_capacity] LIFO stack, updated in place
  const int* child_leaves;         // [num_children]: the children of the last level's applied splits (root: {0})
  const CUDASplitInfo* leaf_best;  // the device per-leaf best-split cache (is_valid, gain)
  // scratch
  int* leaf_frontier;     // [leaf_capacity]
  int* frontier_leaf;     // [leaf_capacity]
  double* frontier_gain;  // [leaf_capacity]
  int* selected;          // [record_capacity]
  int* stack;             // [record_capacity]
  void* child_table;      // [record_capacity] x 32 bytes
  void* heap_global;      // [num_leaves] x 16 bytes, when the heap does not fit shared memory
  // out
  int* order_id;          // [budget]: >= 0 record id, < 0 ~frontier index
  int* order_classic;     // [budget]
  int* collapsed;         // [record_capacity]: top-level collapsed record ids, ascending
  int* freed;             // [record_capacity]
  int* apply_right;       // [budget]
  // parallel R3 only
  CUDASelectiveR3Persist* persist;
  int* order_buf;         // 2 x 3 x leaf_capacity: record id, classic leaf, parent (2 * position + right, -1 none)
  int* rec_pos;           // [record_capacity]: a record's position in the order
  int* rec_round;         // [record_capacity]: a record's depth while the order is rebuilt
  int* cand;              // 14 x leaf_capacity: per candidate and per merged entry (R3Arrays)
  double* cand_gain;      // 3 x leaf_capacity: the candidates' gains, then the merged entries' gains
  void* par_global;       // [R3ParallelAreaBytes] when the merge area does not fit shared memory
  int rebuild;            // 1: rebuild the order from the records (the first level of a tree)
  int budget;             // num_leaves - 1
  int num_leaves;
  int leaf_capacity;
  int record_capacity;
  // live device-driven selective loop (cuda_plan key selective_r3_device; nullptr in shadow/test mode)
  const CUDADeviceLevelConfig* dl_cfg = nullptr;
  int* live_child_leaves = nullptr;       // mutable alias of child_leaves for emitting next level's children
  data_size_t* leaf_data_start = nullptr;
  data_size_t* leaf_data_end = nullptr;
  data_size_t* leaf_num_data = nullptr;
  data_size_t* rec_data_start = nullptr;  // [record_capacity]
  data_size_t* rec_num_data = nullptr;    // [record_capacity]
  CUDASplitInfo* rec_info = nullptr;      // [record_capacity]
  const uint32_t* rec_cat_inner = nullptr;  // [record_capacity * cat_inner_stride]
  int cat_inner_stride = 0;
  int* leaf_live = nullptr;               // [leaf_capacity]: 0=dead, 1=live unsynced, 2=live gap-synced across ping-pong
  int gap_copy_once = 0;                  // 1: skip re-copying leaves already synced across both ping-pong buffers
};

/*! \brief the tie-break order of FindBestFromAllSplitsKernel (256 threads, strided scan, 8-warp shuffle-down with
 *  keep-on-tie, see SelectiveTieBreak) as a key: among equal gains the smallest key wins */
__host__ __device__ inline uint32_t SelectiveR3TieKey(const int classic_leaf) {
  const uint32_t leaf = static_cast<uint32_t>(classic_leaf);
  const uint32_t w = (leaf >> 5) & 7u;
  const uint32_t l = leaf & 31u;
  const uint32_t w_rev = ((w & 1u) << 2) | (w & 2u) | ((w >> 2) & 1u);
  const uint32_t l_rev = ((l & 1u) << 4) | ((l & 2u) << 2) | (l & 4u) | ((l >> 2) & 2u) | ((l >> 4) & 1u);
  return (w_rev << 28) | (l_rev << 23) | (leaf >> 8);
}

__host__ __device__ inline int SelectiveR3KeyLeaf(const uint32_t key) {
  const uint32_t w_rev = key >> 28;
  const uint32_t l_rev = (key >> 23) & 31u;
  const uint32_t w = ((w_rev & 1u) << 2) | (w_rev & 2u) | ((w_rev >> 2) & 1u);
  const uint32_t l = ((l_rev & 1u) << 4) | ((l_rev & 2u) << 2) | (l_rev & 4u) | ((l_rev >> 2) & 2u) |
                     ((l_rev >> 4) & 1u);
  return static_cast<int>(((key & ((1u << 23) - 1u)) << 8) | (w << 5) | l);
}

/*! \brief bytes of the scratch the config's void pointers need */
constexpr size_t kSelectiveR3ChildEntryBytes = 32;
constexpr size_t kSelectiveR3HeapEntryBytes = 16;

/*! \brief one level on `stream` (one block). The heap goes to shared memory when it fits the device's opt-in limit
 *  (and shared_heap, false only in tests), else to heap_global (which must then be non-null). */
void LaunchSelectiveR3(const CUDASelectiveR3Config& config, cudaStream_t stream, const bool shared_heap = true);

/*! \brief bytes of par_global: the parallel kernel's merge area (2 x pow2(num_leaves) doubles; the heap in a fallback) */
__host__ __device__ inline size_t R3ParallelAreaBytes(const int num_leaves) {
  size_t p = 1;
  while (p < static_cast<size_t>(num_leaves)) {
    p <<= 1;
  }
  return 2 * p * sizeof(double);
}

/*! \brief the parallel R3 on `stream` (one block). The merge area goes to shared memory when it fits (and shared_area,
 *  false only in tests), else to par_global. Returns false when even the per-leaf index does not fit shared memory:
 *  the sequential kernel then ran, and the order is marked for a rebuild. */
bool LaunchSelectiveR3Parallel(const CUDASelectiveR3Config& config, cudaStream_t stream, const bool shared_area = true);

/*! \brief live device-driven selective R3: seed R3 state on device directly from the dynamic R1 journal */
void LaunchSelectiveR3SeedFromR1(const CUDASelectiveR3Config& config, const CUDADeviceLevelConfig* dl_cfg,
                                 const int* split_info_buffer, cudaStream_t stream);

/*! \brief live device-driven selective R3: one binding level (parallel R3 + collapse window restore + apply/gap
 *  descriptors + device level state update), capturable in a CUDA graph */
bool LaunchSelectiveR3Live(const CUDASelectiveR3Config& config, cudaStream_t stream);

/*! \brief live device-driven selective R3: write mapped pinned body-end flag [0..7] = {continue, levels_applied,
 *  num_records, num_order, num_allocated, error, total_resumes, total_displaced} */
void LaunchSelectiveR3BodyEnd(const CUDASelectiveR3Config& config, const CUDADeviceLevelConfig* dl_cfg, int* flag,
                              cudaStream_t stream);

/*! \brief live device-driven selective R3: pack the final live splits and leaf windows into one contiguous buffer */
void LaunchSelectiveR3PackFinal(const CUDASelectiveR3Config& config, const CUDASelectiveR3FinalPack& pack,
                                cudaStream_t stream);

}  // namespace Falcata

#endif  // USE_CUDA
#endif  // FALCATA_TREELEARNER_CUDA_CUDA_SELECTIVE_R3_HPP_
