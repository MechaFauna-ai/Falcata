/*!
 * Copyright (c) 2021-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2021-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_SRC_TREELEARNER_CUDA_CUDA_HISTOGRAM_CONSTRUCTOR_HPP_
#define FALCATA_SRC_TREELEARNER_CUDA_CUDA_HISTOGRAM_CONSTRUCTOR_HPP_

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/falcata_plan.h>
#include <Falcata/feature_group.h>
#include <Falcata/tree.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>

#include <Falcata/cuda/cuda_device_sm.hpp>
#include <Falcata/cuda/cuda_device_tree_reason.hpp>
#include <Falcata/cuda/cuda_row_data.hpp>
#include <Falcata/cuda/pack_codecs.hpp>

#include "cuda_device_levels.hpp"
#include "cuda_leaf_splits.hpp"

#define NUM_DATA_PER_THREAD (400)

namespace Falcata {
/*! \brief Rows of one partition of a packed bin matrix (the 4-bit / codec views; offsets = packed partition byte
 *  offsets). Partition-major, the default: partition p is num_data rows of offsets[p + 1] - offsets[p] bytes
 *  starting at byte offsets[p] * num_data. Row-interleaved (the nibble compact view under cuda_plan key
 *  compact_row_interleave): a row holds every partition's bytes back to back, partition p at byte offsets[p] of
 *  the row; the device copy of the offsets then carries the row width as offsets[0] = -width (offsets[0] is 0 in
 *  the partition-major layout). Byte b of partition p's row r is at the returned base + r * row_stride + b. */
__device__ __forceinline__ size_t PackedPartitionRows(const int* offsets, const int p, const data_size_t num_data,
                                                      int* row_stride) {
  const int lead = offsets[0];
  if (lead < 0) {
    *row_stride = -lead;
    return p == 0 ? 0 : static_cast<size_t>(offsets[p]);
  }
  *row_stride = offsets[p + 1] - offsets[p];
  return static_cast<size_t>(offsets[p]) * static_cast<size_t>(num_data);
}
}  // namespace Falcata
#define NUM_THREADS_PER_BLOCK (504)

namespace Falcata {
/*! \brief cuda_plan key nonquant_deterministic: the accumulator of the batched non-quantized construct. Each row's
 *  gradient and hessian, pre-scaled by a power of two (exact), are rounded once to 64-bit integers; integer sums do
 *  not depend on the order the atomics land in, so the histogram is the same on every run. Two's complement in an
 *  unsigned word (the atomics' type); read back as int64. */
typedef atomic_add_long_t nq_fixed_t;
}  // namespace Falcata
#define NUM_FEATURE_PER_THREAD_GROUP (28)
#define SUBTRACT_BLOCK_SIZE (1024)
#define FIX_HISTOGRAM_SHARED_MEM_SIZE (1024)
#define FIX_HISTOGRAM_BLOCK_SIZE (512)
#define USED_HISTOGRAM_BUFFER_NUM (8)
namespace Falcata {
/*! \brief elements of the per-leaf histogram slab cuda_hist_: a (grad, hess) pair per bin, per leaf, per plane. In
 *  64 bits: num_total_bin * 2 * num_leaves overflows int for wide data (2.2M total bins at 1023 leaves wrapped to an
 *  allocation 22x too small instead of an out-of-memory error). */
inline constexpr size_t CUDAHistSlabElements(const int num_total_bin, const int num_leaves, const int num_planes) {
  return static_cast<size_t>(num_total_bin) * 2 * static_cast<size_t>(num_leaves) * static_cast<size_t>(num_planes);
}
/*! \brief per-pair int32 stride inside hist_buffer_for_num_bit_change_, padded to a multiple of 4 int32 elements
 *  (16 bytes) so every pair's region is 16-byte aligned for int4 (128-bit) vectorized loads and stores */
__host__ __device__ inline size_t BitChangePairStride(const int num_total_bin) {
  return (static_cast<size_t>(num_total_bin) + 3u) & ~static_cast<size_t>(3u);
}
}  // namespace Falcata
// Deterministic float-mode sparse construct (see
// CUDAConstructHistogramSparseDeterministicKernel): dynamic-shared budget for
// the per-row-group slot rows, the row-tile partial cap beyond which rows per
// thread grow instead of the tile count, and the det path's finer rows-per-
// thread (its one-writer-per-slot-row mapping leaves the x lanes idle, so it
// buys parallelism with more tiles than the atomic kernel's 400).
inline constexpr size_t kDetFloatSharedBudget = 46 * 1024;
inline constexpr int kDetTileCap = 128;
inline constexpr int kDetRowsPerThread = 32;
// Deterministic dense construct (wide partitions, global scratch): total
// slot budget and the per-block row-group cap it buys (dy adapts down when
// the widest partition's item count is large).
inline constexpr size_t kDetDenseSlotBudget = 96 * 1024 * 1024;
// Deterministic float-mode SPARSE construct: byte budget of the row-tile
// partials of ONE histogram pipeline (each tile row is 2 * num_total_bin_
// doubles, 16 bytes per bin). Below it the tile count is the classic
// min(kDetTileCap, ceil(num_data / kDetRowsPerThread)); above it the tile
// count yields (fewer tiles, more rows per thread), like the dense slab's.
// FALCATA_TEST_DET_TILE_BUDGET_MB overrides it (developer/testing knob).
inline constexpr size_t kDetSparseTileBudget = 96 * 1024 * 1024;
inline constexpr int kDetDenseDyCap = 32;
// Deterministic dense BATCHED construct (hybrid level batch): maximum pairs a
// level may hold and still take the det path (each pair needs at least one
// slot row of the slab; the slab-fit check in DetDenseBatchedEligible is the
// real bound). Determinism is level-global -- a single atomic level breaks
// run-to-run identity of the whole model -- so this covers every level of a
// num_leaves <= 2048 prefix rather than being a small tuning constant.
inline constexpr int kDetDenseBatchedPairCap = 1024;
// Fused small-leaf fix + subtract (FixHistogramGroupInner): need-fix features
// per fix block, and the bins each staging round holds per feature
// (2 * kFixGroupChunk * kFixGroupFeatures == FIX_HISTOGRAM_BLOCK_SIZE).
inline constexpr int kFixGroupFeatures = 8;
inline constexpr uint32_t kFixGroupChunk = 32;

namespace Falcata {

// Byte slots (pairs of compact columns) the tiled 4-bit compact fill handles in one shared-memory tile.
constexpr int kFill4BitTiledMaxSlots = 256;
// Narrow specialization threshold for the fused 4-bit tiled fill (keeps word prefetch + slot-major unroll <= 64 regs,
// eliminating local-memory stack spills while preserving 2 blocks/SM occupancy on sm_75).
constexpr int kFill4BitTiledNarrowMaxSlots = 64;

/*! \brief the current device's launch limits that the pair-code view's shape rules read (cuda_plan key pair_code5:
 *  the code-view gate, the fused fill's code-pack slack, the code-word construct's block rows and grid), from the
 *  device's attributes instead of literals: the dynamic shared memory a block gets without the opt-in attribute, the
 *  largest block, the grid's y extent and the warp width. Memoised per device (CurrentDeviceLaunchLimits). */
struct DeviceLaunchLimits {
  size_t shared_bytes_per_block = 0;
  int max_threads_per_block = 0;
  int max_grid_dim_y = 0;
  int warp_size = 0;
};
DeviceLaunchLimits CurrentDeviceLaunchLimits();

/*! \brief Non-fatally raise a kernel's cudaFuncAttributeMaxDynamicSharedMemorySize on the current device when
 *  smem_bytes > 48 KB (thread-safe, memoised per (device, kernel) high-water mark). Clears any CUDA error and returns
 *  false on failure. */
bool TryEnsureKernelMaxDynamicSharedMemory(const void* kernel, size_t smem_bytes);

/*! \brief Raise a kernel's cudaFuncAttributeMaxDynamicSharedMemorySize on the current device when smem_bytes > 48 KB
 *  (fatal on failure). */
void EnsureKernelMaxDynamicSharedMemory(const void* kernel, size_t smem_bytes);

/*! \brief cuda_plan key pair_code5_flat_table: precomputed per-marginal flush descriptor for whole-row pair-joint
 *  code-word histograms. meta packs joint_cell_offset (bits 0..15) | count (bits 16..23) | stride (bits 24..31);
 *  global_hist_pos is the destination bin index in hist_in_leaf. 8-byte aligned for a single 64-bit coalesced load. */
struct alignas(8) PairJointMarginalDesc {
  uint32_t meta;
  uint32_t global_hist_pos;
};
static_assert(sizeof(PairJointMarginalDesc) == 8, "PairJointMarginalDesc must be 8 bytes");

inline PairJointMarginalDesc MakePairJointMarginalDesc(const uint16_t joint_cell_offset, const uint8_t count,
                                                       const uint8_t stride, const uint32_t global_hist_pos) {
  return PairJointMarginalDesc{
      static_cast<uint32_t>(joint_cell_offset) | (static_cast<uint32_t>(count) << 16) |
          (static_cast<uint32_t>(stride) << 24),
      global_hist_pos};
}

/*! \brief fp32-pair global histogram storage for the non-quantized CUDA path
 *  (config cuda_precision=fp32 requests; default fp64 = hist_t/double pairs,
 *  the historical behavior). The actual engagement additionally requires the
 *  dense shared-memory layout (see CUDAHistogramConstructor::Init) and is
 *  exposed via hist_fp32(). Halves global histogram bandwidth (construct
 *  merge, fix, subtract, find reads); results are quality-gated, not
 *  bit-identical. Process-global, set from Config by the tree learner's Init
 *  before any consumer reads it (concurrent in-process boosters with
 *  different precisions are unsupported, same as the env var this replaced). */
inline bool& FalcataFP32HistRequestedFlag() {
  static bool requested = false;
  return requested;
}
inline bool FalcataFP32HistRequested() { return FalcataFP32HistRequestedFlag(); }

/*! \brief y-grid sizing formula of the batched per-level construct kernel,
 *  shared verbatim by the host launch sizing (CalcConstructHistogramBatchedKernelDim)
 *  and the device row-grouping replica used by the speculative single-sync flow
 *  (which launches an upper-bound grid but must group rows exactly as the classic
 *  host sizing would, so histograms stay bit-identical). See the .cpp comment for
 *  the rationale of the cap/floor structure. */
__host__ __device__ inline int HybridBatchedConstructGridDimY(
    const data_size_t max_num_data_in_smaller_leaf,
    const int num_pairs,
    const int block_dim_y,
    const int min_grid_dim_y,
    const int min_rows_per_thread,
    const int saturation_floor_total) {
  // rows-per-thread target of the per-leaf sizing
  const int y_full_rate = ((max_num_data_in_smaller_leaf + NUM_DATA_PER_THREAD - 1) / NUM_DATA_PER_THREAD +
    block_dim_y - 1) / block_dim_y;
  if (min_rows_per_thread <= 0) {
    // disabled: fall back to the per-leaf sizing
    return min_grid_dim_y > y_full_rate ? min_grid_dim_y : y_full_rate;
  }
  const int y_min_rate = ((max_num_data_in_smaller_leaf + min_rows_per_thread - 1) / min_rows_per_thread +
    block_dim_y - 1) / block_dim_y;
  const int saturation_floor = num_pairs > 0 ?
    (saturation_floor_total + num_pairs - 1) / num_pairs : saturation_floor_total;
  int inner = y_min_rate > 1 ? y_min_rate : 1;
  inner = inner > saturation_floor ? inner : saturation_floor;
  inner = inner < min_grid_dim_y ? inner : min_grid_dim_y;
  return y_full_rate > inner ? y_full_rate : inner;
}

/*! \brief maximum safe rows-per-thread of the quantized construct kernels'
 *  packed 16+16-bit shared-memory accumulation (see the .cpp comment above
 *  CUDAHistogramConstructor::QuantConstructMaxRowsPerThread, the single host
 *  caller). Shared verbatim by the host grid sizing and the device levels'
 *  construct geometry (DeviceLevelPairsKernel). */
__host__ __device__ inline int HybridQuantConstructMaxRowsPerThread(
    const int num_grad_quant_bins, const int block_dim_y) {
  const int max_rows_per_block = 65534 / (num_grad_quant_bins > 1 ? num_grad_quant_bins : 1);
  const int cap = max_rows_per_block / (block_dim_y > 1 ? block_dim_y : 1);
  return cap > 1 ? cap : 1;
}

/*! \brief block-y cap for the quantized construct kernels. The packed 16+16-bit
 *  shared histogram is per BLOCK, so the whole block's row budget --
 *  block_dim_y * rows_per_thread, and rows_per_thread cannot go below 1 -- must
 *  fit 65534/bins. When block_dim_y alone already exceeds that budget, capping
 *  rows-per-thread cannot enforce the bound (HybridQuantConstructMaxRowsPerThread
 *  clamps to 1 and the block silently overruns), so the BLOCK has to be narrowed
 *  instead. Overrunning wraps the packed int16 partials: silent, data-dependent
 *  model corruption whenever enough of a block's rows share one bin (low-
 *  cardinality features at high quant_bins are the typical trigger). */
__host__ __device__ inline int HybridQuantConstructBlockDimY(
    const int block_dim_y, const int num_grad_quant_bins) {
  if (num_grad_quant_bins <= 0) {
    return block_dim_y;
  }
  const int max_rows_per_block = 65534 / (num_grad_quant_bins > 1 ? num_grad_quant_bins : 1);
  const int capped = max_rows_per_block > 1 ? max_rows_per_block : 1;
  return block_dim_y < capped ? block_dim_y : capped;
}

/*! \brief cuda_plan key pair_code5 / pair_code_wide: 32-bit words of a code-view row of row_bytes byte slots
 *  (32 / code_bits codes per word: six 5-bit codes, or five 6-bit codes where a tree's largest joint cell count
 *  needs the wider code), padded to whole kCode5RowWordAlign-word units: 32 bytes, the sector of the gathers' L2
 *  and DRAM accesses, and an even count for the fill's 8-byte stores (pair_code5_pack2; pair_code_wide_regs).
 *  The fused fill writes rows of this many words (LaunchCompactFill) and the construct reads them. */
inline constexpr int kCode5RowWordAlign = 8;
static_assert(kCode5RowWordAlign % 2 == 0, "pair_code5_pack2 stores word pairs as one aligned 8-byte store");
/*! \brief cuda_plan key pair_code_radix: the code kind kCodeRadix (in place of a bit width) packs six joint cells per
 *  word in mixed radix, three digits in each 16-bit half: c0 + n0 (c1 + n1 c2) with n_j slot j's joint cell count,
 *  for trees whose every half's three cell counts multiply to at most 2^16 (the 6-bit code's five cells per word
 *  otherwise). The value is a sentinel, not a bit width. */
inline constexpr int kCodeRadix = 40;
/*! \brief pair_code_radix: the most a half's three cell counts may multiply to */
inline constexpr uint32_t kCodeRadixHalfCells = 1u << 16;
/*! \brief pair_code_radix: floor(h / n) for h < 2^16 and 1 <= n <= 64 as __umulhi(h << 10, Code5RadixMagic(n)):
 *  with M = ceil(2^22 / n), M n - 2^22 < n, so h (M n - 2^22) < 2^16 * 64 = 2^22 and the quotient is exact */
__host__ __device__ inline uint32_t Code5RadixMagic(const uint32_t n) { return ((1u << 22) + n - 1u) / n; }
__host__ __device__ constexpr int Code5CodesPerWord(const int code_bits) {
  return code_bits == kCodeRadix ? 6 : 32 / code_bits;
}
__host__ __device__ inline int Code5RowWords(const int row_bytes, const int code_bits = 5) {
  const int codes_per_word = Code5CodesPerWord(code_bits);
  return ((row_bytes + codes_per_word - 1) / codes_per_word + kCode5RowWordAlign - 1) / kCode5RowWordAlign *
         kCode5RowWordAlign;
}

/*! \brief quantized-training y-grid sizing of the batched construct kernel:
 *  the shared formula plus the packed int32 shared-histogram overflow guard,
 *  mirroring CalcConstructHistogramBatchedKernelDim's host math verbatim.
 *  num_grad_quant_bins == 0 (non-quantized) reduces to the plain formula. */
__host__ __device__ inline int HybridBatchedConstructGridDimYQuant(
    const data_size_t max_num_data_in_smaller_leaf,
    const int num_pairs,
    const int block_dim_y,
    const int min_grid_dim_y,
    const int min_rows_per_thread,
    const int saturation_floor_total,
    const int num_grad_quant_bins) {
  int grid_dim_y = HybridBatchedConstructGridDimY(
    max_num_data_in_smaller_leaf, num_pairs, block_dim_y, min_grid_dim_y,
    min_rows_per_thread, saturation_floor_total);
  if (num_grad_quant_bins > 0) {
    const int max_rows_per_thread =
      HybridQuantConstructMaxRowsPerThread(num_grad_quant_bins, block_dim_y);
    const int y_overflow_guard =
      ((max_num_data_in_smaller_leaf + max_rows_per_thread - 1) / max_rows_per_thread +
       block_dim_y - 1) / block_dim_y;
    if (y_overflow_guard > grid_dim_y) {
      grid_dim_y = y_overflow_guard;
    }
  }
  return grid_dim_y;
}

// cuda_plan key dense_level_row_blocks: the rows-per-thread floor of a level's leaves in the quantized dense batched
// construct. A thin leaf gets the largest leaf's rows per thread (so it fills a few whole blocks instead of a few rows
// in every block row, each block zeroing and flushing a whole table) but no more than the grid formula's own
// rows-per-thread target (min_rows_per_thread > 0; batch_construct_min_rows_per_thread), so the large leaves of a
// shallow level keep their spread. Never above the largest leaf's rows per thread, which the overflow guard bounds.
__host__ __device__ inline data_size_t DenseLevelRowsPerThreadFloor(const data_size_t max_num_data, const int64_t dim_y,
                                                                    const int min_rows_per_thread) {
  const data_size_t largest = static_cast<data_size_t>((static_cast<int64_t>(max_num_data) + dim_y - 1) / dim_y);
  return min_rows_per_thread > 0 && largest > min_rows_per_thread ? min_rows_per_thread : largest;
}

struct CUDADeviceLevelState;
struct CUDADeviceLevelConstructShape;
struct CUDADeviceTreeGraphParams;
/*!
 * \brief cuda_plan key forest_count_hist: the per-row integer codes of one constant gradient array of a random forest
 *        (docs/design/forest-count-histograms.md). Every hessian equals hessian, and row i's gradient is exactly
 *        grad_base + grad_unit * values[codes[i]] (double arithmetic, no rounding); the count construct accumulates,
 *        per bin, the row count n and the code sum S, and writes the fp64 pair (grad_base * n + grad_unit * S,
 *        hessian * n), which equals the deterministic construct's exact double sums bit for bit (the bound checked
 *        when the codes are built).
 */
struct CUDACountHistCodes {
  /*! \brief per row: the index of its gradient value in values */
  CUDAVector<uint8_t> codes;
  /*! \brief per gradient value: its integer addend t_j = (v_j - v_0) / b */
  CUDAVector<uint64_t> values;
  double grad_base = 0.0;
  double grad_unit = 0.0;
  double hessian = 0.0;
  int num_values = 0;
  /*! \brief the codes are their own addends (values[j] == j): no table read */
  bool identity = false;
  /*! \brief 64-bit code sums and 32-bit counts per bin in the scratch; else one 64-bit word S << 32 | n */
  bool wide = false;
  /*! \brief wide with at most 6 values: the shared table counts the rows per value in fields of this many bits of
   *  one 64-bit word (0: not used) */
  int field_bits = 0;
};

/*!
 * \brief cuda_plan key forest_count_hist: the codes of each constant gradient array a forest's learners train on,
 *        keyed by the array's device pointer, built on first use (Get) and shared by a booster learner and its forest
 *        slots (Get is mutex-synchronized for concurrent slot lookups). Cleared between trees (after forest slot
 *        threads have joined) whenever training data, config, or in-place training fields/gradients (labels, weights,
 *        row_mult, RF::Boosting) change, since the arrays may then hold other values at the same address.
 */
class CUDACountHistCache {
 public:
  /*! \brief the codes of (gradients, hessians) of num_data rows, built on the first call for that pointer; nullptr
   *  when the array does not qualify (why in *why, also cached) */
  const CUDACountHistCodes* Get(const score_t* gradients, const score_t* hessians, data_size_t num_data,
                                std::string* why);
  void Clear();

 private:
  struct Entry {
    std::unique_ptr<CUDACountHistCodes> codes;
    std::string why;
  };
  std::mutex mutex_;
  /*! \brief by (gradients, hessians, num_data): an entry is never replaced while the cache lives (another slot may
   *  be reading its codes) */
  std::map<std::tuple<const score_t*, const score_t*, data_size_t>, Entry> entries_;
};

class CUDAHistogramConstructor {
#ifdef FALCATA_WHOLE_MAP_ONLY_FAULT_TEST
  friend struct WholeMapOnlyFaultPeer;
#endif

 public:
  CUDAHistogramConstructor(
    const Dataset* train_data,
    const int num_leaves,
    const int num_threads,
    const std::vector<uint32_t>& feature_hist_offsets,
    const int min_data_in_leaf,
    const double min_sum_hessian_in_leaf,
    const int gpu_device_id,
    const bool gpu_use_dp,
    const bool use_discretized_grad,
    const int grad_discretized_bins,
    const double feature_fraction);

  ~CUDAHistogramConstructor();

  void Init(const Dataset* train_data, TrainingShareStates* share_state);

  /*! \brief Test-only fault injection: fail the Nth (0-indexed) stream/event creation inside Init()
   *  with cudaErrorMemoryAllocation, or disable when < 0. */
  static void SetInitResourceFailPointForTest(int fail_index);

  /*! \brief cuda_plan key multiclass_concurrent: route all histogram launches, memsets, and copies through a
   *  caller-owned non-blocking stream (nullptr restores the owned streams created in Init). */
  void SetExecStream(cudaStream_t stream) {
    if (stream != nullptr) {
      if (!exec_stream_active_) {
        for (int p = 0; p < kNumHistPipelines; ++p) {
          owned_pipeline_streams_[p] = pipeline_streams_[p];
        }
        exec_stream_active_ = true;
      }
      cuda_stream_ = stream;
      for (int p = 0; p < kNumHistPipelines; ++p) {
        pipeline_streams_[p] = stream;
      }
      l2_window_base_ = nullptr;  // re-apply L2 persistence window on the new stream
    } else if (exec_stream_active_) {
      for (int p = 0; p < kNumHistPipelines; ++p) {
        pipeline_streams_[p] = owned_pipeline_streams_[p];
        owned_pipeline_streams_[p] = nullptr;
      }
      cuda_stream_ = pipeline_streams_[0];
      exec_stream_active_ = false;
      l2_window_base_ = nullptr;
    }
    exec_stream_ = stream;
  }

  /*! \brief per-tree bin-used mask (host copy) and whether sampling is active.
   *  The NCCL path uses these to all-reduce ONLY the bins this tree's
   *  feature_fraction sample can read: the rest are dead storage, and at
   *  feature_fraction=0.1 they are 90% of the message. */
  const std::vector<uint8_t>& host_bin_used_bytree() const { return host_bin_used_bytree_; }
  bool any_feature_unused_bytree() const { return any_feature_unused_bytree_; }


  /*! \brief number of independent (stream, event-pair) pipelines for hybrid
   *  level-batched growth; pairs of one level round-robin across them so their
   *  small histogram kernels can execute concurrently */
  static constexpr int kNumHistPipelines = 4;
  void SetActivePipeline(const int pipeline) { active_pipeline_ = pipeline; }
  cudaStream_t current_stream() const { return pipeline_streams_[active_pipeline_]; }
  const cudaEvent_t* construct_done_events() const { return construct_done_events_; }
  const cudaEvent_t* subtract_done_events() const { return subtract_done_events_; }
  /*! \brief True when per-leaf histogram constructs can run concurrently across pipeline_streams_[0..3]
   *  (requires no shared global-memory histogram scratch buffer and no large global det_slots slab that
   *  would thrash L2 when 4 streams execute concurrently). */
  bool CanPipelineVectorConstruct() const {
    return cuda_row_data_->NumLargeBinPartition() == 0 && det_dense_dy_ <= 0;
  }
  /*! \brief Order pipeline_streams_[1..kNumHistPipelines-1] after work enqueued on pipeline_streams_[0]. */
  void FanOutPipelinesFromPrimary();
  /*! \brief Order pipeline_streams_[0] after pipeline_streams_[1..used_pipelines-1], reset active_pipeline_ to 0,
   *  and record construct_done_events_[0] and subtract_done_events_[0] on pipeline_streams_[0]. */
  void JoinPipelinesToPrimary(int used_pipelines);
  void ZeroHistForLeaf(int leaf_index);

  /*! \brief Selective grow-then-prune: zero the histogram slots freed by
   *  collapsed subtrees so they can be reallocated to later right children
   *  (the construct kernels accumulate into assumed-zero slots). Async memsets
   *  on the legacy default stream: ordered before any subsequently enqueued
   *  construct kernel on the (blocking) histogram streams. */
  void ZeroHistSlots(const std::vector<int>& slots);
  /*! \brief ZeroHistSlots of two or more slots (cuda_plan key zero_slots_kernel): the slot list in one copy and one
   *  kernel on the legacy default stream instead of one memset per slot */
  void LaunchZeroHistSlotsKernel(const std::vector<int>& slots, size_t slot_size);
  /*! \brief cuda_plan key selective_r3_device: zero *d_count slots named in d_slots[0..*d_count-1] on stream
   *  (fixed grid for CUDA graph capture; exits immediately when *d_count == 0) */
  void ZeroHistSlotsDevice(const int* d_slots, const int* d_count, int max_slots, cudaStream_t stream);

  void ConstructHistogramForLeaf(
    const CUDALeafSplitsStruct* cuda_smaller_leaf_splits,
    const CUDALeafSplitsStruct* cuda_larger_leaf_splits,
    const data_size_t global_num_data_in_smaller_leaf,
    const data_size_t global_num_data_in_larger_leaf,
    const data_size_t num_data_in_smaller_leaf,
    const data_size_t num_data_in_larger_leaf,
    const double sum_hessians_in_smaller_leaf,
    const double sum_hessians_in_larger_leaf,
    const uint8_t num_bits_in_histogram_bins);

  void SubtractHistogramForLeaf(
    const CUDALeafSplitsStruct* cuda_smaller_leaf_splits,
    const CUDALeafSplitsStruct* cuda_larger_leaf_splits,
    const bool use_discretized_grad,
    const uint8_t parent_num_bits_in_histogram_bins,
    const uint8_t smaller_num_bits_in_histogram_bins,
    const uint8_t larger_num_bits_in_histogram_bins);

  /*! \brief stream the batched per-level histogram kernels run on; the hybrid
   *  learner uploads the per-level pair descriptors asynchronously on this
   *  stream so the copy is ordered before the construct kernel that reads them */
  cudaStream_t hist_stream() const { return cuda_stream_; }
  /*! \brief cuda_plan key device_levels: run the histogram stream's launches on \p stream (the device levels' one
   *  stream) until restored; returns the stream it replaces */
  cudaStream_t ExchangeHistStream(cudaStream_t stream) {
    cudaStream_t old = cuda_stream_;
    cuda_stream_ = stream;
    return old;
  }

  /*! \brief why the batched per-level construct/fix/subtract path does not support the
   *  current data layout (kNone: it does: dense shared-memory histograms, and quantized
   *  sparse shared-memory histograms under cuda_plan key sparse_batched_level). The compact
   *  column view (feature_fraction sampling gathered into a dense per-tree copy) is
   *  supported through the same batched dense kernel fed with the compact pointers/dims;
   *  it exists for 8-bit dense rows only (ScanCompactLayout), and 16-bit rows read the full matrix. */
  DeviceTreeReason BatchedLevelRefusal() const {
    if (NonquantClassicFallback()) {
      return DeviceTreeReason::kNoSharedMemory;
    }
    if (cuda_row_data_ == nullptr) {
      return DeviceTreeReason::kEmptyTaskList;  // no row data was built: no feature to search
    }
    if (cuda_row_data_->is_sparse() && !FalcataPlan::Get().sparse_batched_level) {
      return DeviceTreeReason::kSparseLayout;
    }
    if (cuda_row_data_->NumLargeBinPartition() != 0) {
      // A large-bin partition is one column exceeding a shared partition's bin budget (>= 2588 bins),
      // so shared-memory batched-level histogram construction cannot cover it.
      return DeviceTreeReason::kNonquantGt256Bins;
    }
    return DeviceTreeReason::kNone;
  }
  bool SupportsBatchedLevel() const { return BatchedLevelRefusal() == DeviceTreeReason::kNone; }

  /*! \brief whether the tree learner's per-tree column-view build can source its
   *  gather from this constructor's compact matrix (row-major-in-partition over
   *  the tree's sampled columns) instead of the full bin matrix */
  bool CompactViewSourceAvailable() const {
    return use_compact_view_;
  }
  const std::vector<int>& compact_src_cols() const { return compact_src_cols_host_; }
  const std::vector<size_t>& compact_slot_bytes() const { return compact_slot_byte_host_; }
  const std::vector<int>& compact_slot_strides() const { return compact_slot_stride_host_; }
  const std::vector<int>& compact_slot_cols() const { return compact_slot_col_host_; }
  /*! \brief whether the compact matrix is 4-bit packed (two columns per byte,
   *  per-partition even-column padding; mirrors CUDARowData::is_4bit_packed) */
  bool compact_src_is_4bit() const { return compact_is_4bit_; }
  /*! \brief the live compact view's address; its bytes may still be pending (cuda_plan key pair_code5): a reader
   *  calls EnsureNibbleView() before its kernels read them */
  const uint8_t* compact_data_device() const { return compact_data_uint8_t_.RawDataReadOnly(); }
  /*! \brief cuda_plan key pair_code5: when this tree's fused fill wrote only the code view, write the live nibble
   *  view now (the plain tiled fill from the code fill's own byte-slot tables, on the fill's stream); no-op otherwise */
  void EnsureNibbleView();
  /*! \brief the column-major nibble store (colmajor_direct's compact regime, or colmajor_fill's copy): column c
   *  is the two-rows-per-byte run at byte c * colmajor_pad() / 2; null when absent (the mask regime, or no copy) */
  const uint8_t* colmajor_bin() const { return colmajor_pad_ > 0 ? StoreBin() : nullptr; }
  size_t colmajor_pad() const { return colmajor_pad_; }

  /*! \brief colmajor_fill: whether this row data can take the column-major copy (plan key on, 4-bit packed rows
   *  resident on the device) and does not have it yet. The tree learner decides when to try. */
  bool ColMajorFillApplicable() const;
  /*! \brief colmajor_fill: make the column-major copy of the 4-bit packed row matrix that the per-tree compact
   *  fill gathers from, if free device memory still covers reserve_bytes once the copy exists; log the decision.
   *  Declining is never an error: the fill then reads the row-major matrix and writes the same bytes. */
  bool InitColMajorFill(size_t reserve_bytes);
  /*! \brief bytes the compact view buffers can still grow by in later trees (see the definition) */
  size_t CompactViewGrowthBytes() const;
  /*! \brief bytes the 64->32-bit compaction scratch can still grow by for levels of up to max_pairs pairs */
  size_t BitChangeScratchGrowthBytes(int max_pairs) const;
  /*! \brief cuda_plan key forest_batched: the quantized bit-change scratch sized for levels of up to max_pairs pairs
   *  now, unless that takes more than max_bytes (a growth during training stalls every forest slot) */
  void PresizeBitChangeScratch(const int max_pairs, const size_t max_bytes) {
    const size_t bytes = BitChangeScratchGrowthBytes(max_pairs);
    if (bytes > 0 && bytes <= max_bytes) {
      hist_buffer_for_num_bit_change_.ResizeDiscard(bytes / sizeof(hist_t));
    }
  }

  /*! \brief one-line gate dump for FALCATA_DEBUG=diag */
  std::string BatchedLevelGateDiag() const {
    char buf[256];
    snprintf(buf, sizeof(buf),
             "hist: row_data=%d sparse=%d sparse_batched=%d large_bin_parts=%d compact_view=%d "
             "bit_type=%d",
             static_cast<int>(cuda_row_data_ != nullptr),
             cuda_row_data_ != nullptr ? static_cast<int>(cuda_row_data_->is_sparse()) : -1,
             static_cast<int>(FalcataPlan::Get().sparse_batched_level),
             cuda_row_data_ != nullptr ? cuda_row_data_->NumLargeBinPartition() : -1,
             static_cast<int>(use_compact_view_),
             cuda_row_data_ != nullptr ? cuda_row_data_->bit_type() : -1);
    return std::string(buf);
  }

  /*! \brief Batched per-level histogram phase for hybrid growth: one construct, one
   *  fix and one subtract launch cover every sibling pair of a level (pairs indexed
   *  by a grid dimension). All kernels run on pipeline_streams_[0] (cuda_stream_) in
   *  order; subtract_done_events_[0] is recorded at the end so the best split finder
   *  can order its batched find kernel after the whole histogram phase.
   *  level_smaller_num_data is null in the classic (two-sync) flow, where
   *  max_num_data_in_smaller_leaf is the level's exact maximum smaller-leaf size.
   *  In the speculative (single-sync) flow it points at the device array of this
   *  level's actual smaller-child sizes (written by the batched apply kernels);
   *  max_num_data_in_smaller_leaf is then only an upper BOUND used to size the
   *  launch grid, and the construct kernel derives the exact per-thread row
   *  grouping on-device from the array so histograms are bit-identical to the
   *  classic sizing (non-quantized dense path only). */
  /*! \brief cuda_plan key pair_block_map: the host copy of the next ConstructHistogramsForLevel's pair descriptors
   *  (num_pairs of them, the leaf counts the device structs hold; nullptr: unknown), valid for that one call */
  void SetLevelHostPairDescs(const CUDAHybridPairDescriptor* host_pair_descs, const int num_pairs) {
    level_host_pair_descs_ = host_pair_descs;
    level_host_num_pairs_ = num_pairs;
  }

  void ConstructHistogramsForLevel(
    const CUDAHybridPairDescriptor* pair_descs,
    const int num_pairs,
    const data_size_t max_num_data_in_smaller_leaf,
    const bool any_pair_needs_bit_change_copy,
    const data_size_t* level_smaller_num_data = nullptr,
    const bool defer_subtract = false,
    const bool use_fused_root = false);

  /*! \brief cuda_plan key fused_root_hist: ask the next BuildCompactView to accumulate the root histogram inside
   *  the tiled 4-bit fill (the caller guarantees the root leaf is every row: no bagging), in the root's bit format
   *  (root_hist_16bit) and under the packed per-block row bound of the constructor's (effective) quant bins. false
   *  clears the request. code_view_only (cuda_plan key bagged_code_view): the root leaf is NOT every row (bagging);
   *  the fused fill runs only for the code view it writes (and not at all where the tree's columns decline the
   *  view: the plain tiled fill then), and its all-rows histogram is never used. */
  void RequestFusedRootHist(const bool request, const bool root_hist_16bit, const bool code_view_only = false) {
    fused_root_requested_ = request;
    fused_root_request_16bit_ = root_hist_16bit;
    fused_root_code_view_only_ = request && code_view_only;
  }
  /*! \brief cuda_plan key pair_code5: whether this tree's fused fill may write the code view instead of the nibble
   *  view; the learner clears it for trees whose split path reads the nibble view anyway (the one-byte split view
   *  built at tree start), which would only rewrite it right after */
  void AllowCode5View(const bool allow) { code5_allowed_ = allow; }

  /*! \brief true once per tree when this tree's fill accumulated the root histogram in the format of a root with
   *  root_hist_16bit; the root level then passes use_fused_root to ConstructHistogramsForLevel. */
  bool ConsumeFusedRootHist(const bool root_hist_16bit) {
    const bool ready = fused_root_ready_ && fused_root_bits16_ == root_hist_16bit;
    fused_root_ready_ = false;
    return ready;
  }

  /*! \brief cuda_plan key device_tree (pair chunking): a device level's construct over all its pairs (no per-pair
   *  scratch, no event, no fix/subtract); the caller runs SubtractHistogramsForLevel per pair chunk after it */
  void ConstructHistogramsForLevelOnly(const CUDAHybridPairDescriptor* pair_descs, const int num_pairs);

  /*! \brief whether non-quantized multi-plane vector-leaf level construction can run in batched mode
   *  (covering all pairs and all T gradient planes in a handful of level launches instead of per-pair/plane). */
  bool SupportsVectorBatchedLevel() const {
    if (use_quantized_grad_ || num_hist_planes_ <= 1 || cuda_row_data_ == nullptr ||
        subbyte_col_direct_ || cuda_row_data_->subbyte_columns_only() ||
        cuda_row_data_->is_sparse() || cuda_row_data_->NumLargeBinPartition() != 0 ||
        cuda_row_data_->dense_wide_hist() || cuda_row_data_->dense_row_stride() != 0) {
      return false;
    }
    const int cols = use_compact_view_ ? max_num_compact_cols_per_partition_
                                       : cuda_row_data_->max_num_column_per_partition();
    if (cols > NUM_THREADS_PER_BLOCK) {
      return false;
    }
    return hist_fp32_ || nq_fixed_supported_;
  }

  /*! \brief Batched multi-plane dense construct + convert + fix/subtract for non-quantized vector leaves. */
  void ConstructHistogramsForLevelVector(
    const CUDAHybridPairDescriptor* pair_descs,
    const int num_pairs,
    const int num_planes,
    const data_size_t max_num_data_in_smaller_leaf,
    const score_t* gradients,
    const score_t* hessians,
    const data_size_t* root_used_indices,
    const data_size_t root_num_data);

  /*! \brief Record subtract_done_events_[0] on cuda_stream_ (for empty/all-skipped levels). */
  void RecordSubtractDone() {
    CUDASUCCESS_OR_FATAL(cudaEventRecord(subtract_done_events_[0], cuda_stream_));
  }

  /*! \brief the deferred fix+subtract tail of ConstructHistogramsForLevel
   *  (defer_subtract=true). Multi-GPU inserts the level all-reduce of the
   *  smaller-leaf histograms between construct and this call: the mfb fix
   *  writes leaf_total - sum(other bins) with leaf-struct totals that are
   *  GLOBAL under NCCL, and the subtract derives the larger child from the
   *  (global) parent, so both are only correct on globally reduced smaller
   *  histograms. */
  void SubtractHistogramsForLevel(
    const CUDAHybridPairDescriptor* pair_descs,
    const int num_pairs,
    const bool any_pair_needs_bit_change_copy);

  /*! \brief cuda_plan key final_level_sub_in_find: on the final searched level of a complete quantized device_tree,
   *  skip SubtractHistogram and CopyChangedNumBitHistogram, running only FixHistogram on the smaller child when
   *  need-fix features exist, and record subtract_done_events_[0] so the finder's stream wait completes */
  void FixOnlyHistogramsForLevel(
    const CUDAHybridPairDescriptor* pair_descs,
    const int num_pairs);

  /*! \brief minimum rows-per-thread cap of the batched construct grid sizing
   *  (baked constant FalcataPlan::batch_construct_min_rows_per_thread;
   *  0 = per-leaf sizing). Shared by the host
   *  grid sizing and the device row-grouping replica. */
  static int BatchConstructMinRowsPerThread() {
    return FalcataPlan::Get().batch_construct_min_rows_per_thread;
  }

  /*! \brief device-saturation floor (total y-blocks shared across the level's
   *  pairs) of the batched construct grid sizing
   *  (FalcataPlan::batch_construct_saturation_floor: 160 at 170 SMs, scaled
   *  by the device's SM count in the tree learner's Init) */
  static int BatchConstructSaturationFloor() {
    return FalcataPlan::Get().batch_construct_saturation_floor;
  }

  /*! \brief interleaved float2 gradient/hessian copy for the non-quantized
   *  dense construct kernels: their scattered per-row reads then touch ONE
   *  32B sector per row instead of two (gradients and hessians live in two
   *  separate arrays). Values are bit-identical to the separate reads.
   *  cuda_plan=auto,gh_interleave:off disables; float score_t only. */
  static bool GHInterleaveEnabled() {
    return FalcataPlan::Get().gh_interleave && sizeof(score_t) == sizeof(float);
  }

  /*! \brief kill-switch of the small-leaf construct path
   *  (cuda_plan=auto,small_leaf_construct:off restores the shared-memory
   *  batched kernels for every level) */
  /*! \brief non-quantized training takes the deterministic constructs (the fixed-point batched one where the float
   *  atomics would run): the cuda_plan key nonquant_deterministic, or nonquant_hist_cost's choice where they are
   *  expected to be faster (DecideNonquantHistograms; never true under quantized training) */
  bool NonquantDet() const {
    return !use_quantized_grad_ && nonquant_ordered_;
  }

  // A scalar nonquantized run must never drop to float atomics when its fixed table cannot fit.
  bool NonquantClassicFallback() const { return NonquantDet() && num_hist_planes_ == 1 && !nq_fixed_supported_; }
  /*! \brief Force classic nonquantized fallback (used for cross-rank NCCL consensus on heterogeneous GPUs). */
  void ForceNonquantClassicFallback() { nq_fixed_supported_ = false; }
  /*! \brief Mark whether this constructor participates in NCCL data-parallel multi-GPU training
   *  (prevents dense-narrow all-rows shortcut from confusing global leaf count with rank-local rows). */
  void SetNCCLActive(const bool active) { nccl_active_ = active; }
  /*! \brief the batched dense construct accumulates in 64-bit fixed point (nonquant_deterministic, scalar trees;
   *  the levels the deterministic batched construct does not take) */
  bool NonquantFixedActive() const { return NonquantDet() && num_hist_planes_ == 1 && nq_fixed_supported_; }
  /*! \brief sub-byte direct construct only uses ~4 KB shared memory, so it stays in 64-bit fixed point even when
   *  the dense fixed-point table exceeds the GPU shared-memory limit (nq_fixed_supported_ == false) */
  bool SubByteNonquantFixedActive() const { return subbyte_col_direct_ && NonquantDet() && num_hist_planes_ == 1; }
  /*! \brief threads per block of the batched construct: 2 x 504 under the non-quantized fixed-point accumulator or
   *  quantized dynamic wide shared histogram (dense_wide_hist_96k), whose >48 KB shared table leaves room for one
   *  block per SM where the <=48 KB tables fit two */
  int BatchedConstructThreads() const {
    if (!use_quantized_grad_) {
      return NonquantFixedActive() ? 2 * NUM_THREADS_PER_BLOCK : NUM_THREADS_PER_BLOCK;
    }
    return (cuda_row_data_ != nullptr && cuda_row_data_->dense_wide_hist_dynamic())
      ? 2 * NUM_THREADS_PER_BLOCK : NUM_THREADS_PER_BLOCK;
  }

  static bool SmallLeafConstructEnabled() {
    return FalcataPlan::Get().small_leaf_construct;
  }

  /*! \brief leaf-size threshold of the DIRECT small-leaf construct body: a pair
   *  whose actual smaller-leaf size (device-side check) is at most this many
   *  rows skips the shared-memory histogram accumulation and adds straight to
   *  the global histogram (non-quantized training only). Default 0 = disabled:
   *  the direct body changes the float accumulation (per-row double adds vs
   *  per-block float partial sums), which trades the fraud 63/6 exact-quality
   *  reproduction for a measured ~1-2% fraud-deep gain -- not worth it.
   *  Permanently disabled; see the return-0 comment below. */
  // quant small-leaf direct threshold: FalcataPlan::quant_small_leaf_rows
  // (compile-time 1024; any value trains the same model).

  static data_size_t SmallLeafRowThreshold() {
    // Permanently 0 (disabled): the direct-add body is not bit-identical
    // (per-row double adds vs per-block float partial sums) for a measured
    // ~1-2% fraud-deep gain -- a results-affecting lever this marginal earns
    // neither a plan key (bit-identical only) nor a config param. Flip here
    // with fresh measurements if that changes.
    return 0;
  }


  void ResetTrainingData(const Dataset* train_data, TrainingShareStates* share_states);

  void ResetConfig(const Config* config);

  /*! \brief cuda_plan key partition_pack_gh: skip reserving/pinning the persisting L2 window on cuda_gradients_
   *  when quantized level >= 1 constructs read partition-ordered gh sequentially (pinning cuda_gradients_ would
   *  strand up to 2/3 of L2 on an unused buffer). Clears only this learner's stream windows; never modifies the
   *  device-global cudaLimitPersistingL2CacheSize. */
  void SetSkipGradL2Pin(const bool skip) {
    if (skip == skip_grad_l2_pin_) return;
    skip_grad_l2_pin_ = skip;
    if (skip && l2_window_base_ != nullptr) {
      cudaStreamAttrValue attr{};
      attr.accessPolicyWindow.base_ptr = nullptr;
      attr.accessPolicyWindow.num_bytes = 0;
      attr.accessPolicyWindow.hitRatio = 0.0f;
      attr.accessPolicyWindow.hitProp = cudaAccessPropertyNormal;
      attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
      for (int p = 0; p < kNumHistPipelines; ++p) {
        if (pipeline_streams_[p] != nullptr) {
          cudaStreamSetAttribute(pipeline_streams_[p], cudaStreamAttributeAccessPolicyWindow, &attr);
        }
      }
      l2_window_base_ = nullptr;
      l2_window_bytes_ = 0;
    }
  }
  size_t l2_persist_budget() const { return l2_persist_budget_; }
  int num_feature_partitions() const { return cuda_row_data_ != nullptr ? cuda_row_data_->num_feature_partitions() : 0; }
  bool is_4bit_rowdata() const { return cuda_row_data_ != nullptr && cuda_row_data_->is_4bit_packed(); }

  /*! \brief cuda_plan key device_levels: the device level state the batched construct, fix/subtract and copy
   *  launches read while the learner enqueues a device-driven level (nullptr otherwise) */
  void SetDeviceLevelState(const CUDADeviceLevelState* dls, const bool whole_tree = false) {
    device_level_state_ = dls;
    device_level_whole_tree_ = dls != nullptr && whole_tree;
  }
  /*! \brief cuda_plan key device_graph_indirect: per-tree runtime params in device memory (nullptr: direct args) */
  void SetDeviceTreeGraphParams(const CUDADeviceTreeGraphParams* params) {
    device_tree_graph_params_ = params;
  }
  /*! \brief cuda_plan key device_graph_indirect: true when compact-view histogram construct can vary per tree */
  bool UseDeviceGraphIndirect() const {
    return FalcataPlan::Get().device_graph_indirect && use_compact_view_;
  }
  /*! \brief cuda_plan key device_graph_indirect: populate histogram-side per-tree runtime params before upload */
  void FillDeviceTreeGraphParams(CUDADeviceTreeGraphParams* params,
                                 const CUDADeviceLevelConstructShape& shape) const;
  /*! \brief cuda_plan key device_graph_indirect: coarse bucket for dense compact column count per partition */
  static int BucketDenseCompactCols(const int cc) {
    if (cc <= 32) return std::max(1, cc);
    if (cc <= 64) return ((cc + 3) / 4) * 4;
    if (cc <= 128) return ((cc + 7) / 8) * 8;
    const int rounded = ((cc + 15) / 16) * 16;
    return cc <= NUM_THREADS_PER_BLOCK ? std::min(rounded, NUM_THREADS_PER_BLOCK) : rounded;
  }
  /*! \brief cuda_plan key device_graph_indirect: bucketed (block_dim_x, block_dim_y) for compact dense constructs */
  void BucketDenseCompactBlockDim(const int quant_bins, int* block_dim_x, int* block_dim_y) const {
    const int cc = BucketDenseCompactCols(std::max(1, max_num_compact_cols_per_partition_));
    const int bx = cc > NUM_THREADS_PER_BLOCK ? (cc + 1) / 2 : cc;
    int by = std::max(1, BatchedConstructThreads() / bx);
    by = HybridQuantConstructBlockDimY(by, quant_bins);
    *block_dim_x = bx;
    *block_dim_y = by;
  }
  /*! \brief cuda_plan key device_graph_indirect: coarse bucket for dynamic shared memory (4 KB granularity).
   *  Never shrinks below exact_bytes; caps rounded buckets at max_bytes to leave room for static shared memory. */
  static size_t BucketDeviceLevelSmemBytes(const size_t exact_bytes, const size_t max_bytes) {
    if (exact_bytes >= max_bytes) {
      return exact_bytes;
    }
    constexpr size_t kStep = 4096;
    const size_t rounded = ((exact_bytes + kStep - 1) / kStep) * kStep;
    return std::min(max_bytes, std::max(exact_bytes, rounded));
  }
  /*! \brief block threads of FixSubtractUsedFeaturesBatchedKernel (bucketed under device_graph_indirect) */
  int FixSubtractUsedFeaturesThreads(const bool indirect) const {
    if (!(any_feature_unused_bytree_ && used_feature_info_ok_ && FalcataPlan::Get().fix_subtract_fused)) {
      return 0;
    }
    const int threads = std::max(32, (num_used_feature_info_ + 31) / 32 * 32);
    if (!indirect) return threads;
    return threads <= 64 ? 64 : (threads <= 128 ? 128 : (threads <= 256 ? 256 : 512));
  }
  /*! \brief cuda_plan key device_levels: whether this tree's multi-pair level constructs take the dense batched
   *  kernel (the one with the device block map), not the pair-joint family */
  bool DeviceLevelConstructSupported();
  /*! \brief cuda_plan key device_level_graph: the pointers and per-tree shape a captured level search bakes in */
  void DeviceLevelGraphKey(std::vector<const void*>* key,
                           const CUDADeviceLevelConstructShape* shape = nullptr) const {
    const bool indirect = UseDeviceGraphIndirect() && shape != nullptr;
    // Whole-row code-word device constructs launch exclusively through LaunchDeviceLevelPairJoint. Their actual
    // block/grid/shared-memory/row-grouping shape replaces the preliminary per-partition maxima: neither maximum
    // is passed to that kernel, fix/subtract, or the finder. All true kernel args and buffer identities stay keyed.
    const bool whole_code_words = shape != nullptr && shape->pair_mode == 1 && shape->kernel_kind == 4 &&
      shape->whole_row_partitions > 0;
    // the per-tree pointers baked into captured construct kernel params (the compact metadata buffers grow to the
    // running-max sampled column count, so their pointers stabilize after the first few trees)
    key->push_back(use_compact_view_ ?
      static_cast<const void*>(compact_data_uint8_t_.RawDataReadOnly()) : nullptr);
    key->push_back(use_compact_view_ ?
      static_cast<const void*>(compact_column_hist_offsets_.RawDataReadOnly()) : nullptr);
    key->push_back(use_compact_view_ ?
      static_cast<const void*>(compact_feature_partition_column_index_offsets_.RawDataReadOnly()) : nullptr);
    key->push_back(use_compact_view_ ?
      static_cast<const void*>(compact_packed_partition_byte_offsets_.RawDataReadOnly()) : nullptr);
    // colmajor_direct: a tree without a compact view reads the full view, which is refilled across regimes
    key->push_back(use_compact_view_ ? nullptr : static_cast<const void*>(FullViewBuffer().RawDataReadOnly()));
    key->push_back(static_cast<const void*>(cuda_gradients_));
    key->push_back(static_cast<const void*>(cuda_hessians_));
    key->push_back(static_cast<const void*>(cuda_gradients_hessians_.RawDataReadOnly()));
    key->push_back(nq_fixed_prescale_valid_ ?
      static_cast<const void*>(cuda_nonquant_fixed_gh_.RawDataReadOnly()) : nullptr);
    key->push_back(static_cast<const void*>(cuda_is_feature_used_bytree_.RawDataReadOnly()));
    key->push_back(static_cast<const void*>(cuda_is_column_used_bytree_.RawDataReadOnly()));
    key->push_back(any_feature_unused_bytree_ ? static_cast<const void*>(cuda_bin_used_bytree_.RawDataReadOnly()) : nullptr);
    key->push_back(any_feature_unused_bytree_ ? this : nullptr);
    key->push_back(cuda_row_data_ != nullptr && cuda_row_data_->is_sparse() ?
      reinterpret_cast<const void*>(static_cast<uintptr_t>(1)) : nullptr);
    // quantized subtract scratch, baked into the captured subtract/copy params (presized by
    // EnsureDeviceLevelCapacity)
    key->push_back(use_quantized_grad_ ?
      static_cast<const void*>(hist_buffer_for_num_bit_change_.RawDataReadOnly()) : nullptr);
    if (indirect) {
      // cuda_plan key device_graph_indirect: per-tree counts (num_compact_columns_, whole_row_joint,
      // num_used_feature_info_, etc.) are read from CUDADeviceTreeGraphParams; only kernel selection,
      // buffer pointers, and bucketed launch geometry (grid/block/SMEM) remain in the graph key.
      key->push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(code5_valid_ ? 1 : 0)));
      key->push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(use_compact_view_ ? 1 : 0)));
      const int active_code5_bits = (shape->pair_mode == 1 && shape->kernel_kind == 4) ? code5_bits_ : 0;
      for (const int v : {active_code5_bits, compact_row_interleave_ ? 1 : 0,
                          FixSubtractUsedFeaturesThreads(/*indirect=*/true),
                          used_feature_info_ok_ ? 1 : 0, any_feature_unused_bytree_ ? 1 : 0,
                          nibble_pending_ ? 1 : 0}) {
        key->push_back(reinterpret_cast<const void*>(static_cast<intptr_t>(v)));
      }
      key->push_back(static_cast<const void*>(cuda_used_feature_info_.RawDataReadOnly()));
      // cuda_plan key pair_code5_flat_table: the marginal table the code-word epilogue takes by pointer (it grows to
      // the largest tree's entry count); the count itself is read from the graph params
      key->push_back(use_compact_view_ ?
        static_cast<const void*>(compact_pair_marginal_descs_.RawDataReadOnly()) : nullptr);
      if (FalcataDebug().diag) {
        fprintf(stderr, "[hybrid-diag] device_tree: layout partcols=%d partjoint=%d construct=%d\n",
                max_num_compact_cols_per_partition_, compact_pair_joint_max_, shape->kernel_kind);
      }
      for (const int v : {shape->pair_mode, shape->kernel_kind, shape->block_y, shape->grid_x, shape->block_x,
                          shape->smem_bytes, shape->slot, shape->slot_device_slots,
                          shape->whole_row_partitions > 0 ? 1 : 0,
                          shape->code5_flat, shape->code5_epilogue_mode}) {
        key->push_back(reinterpret_cast<const void*>(static_cast<intptr_t>(v)));
      }
      return;
    }
    // the compact view's construct block shape follows the per-tree sampled column count
    key->push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(
      whole_code_words || !use_compact_view_ ? 0 : std::max(1, max_num_compact_cols_per_partition_))));
    key->push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(code5_valid_ ? 1 : 0)));
    key->push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(use_compact_view_ ? 1 : 0)));
    key->push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(DenseVecNarrowEligible() ? 1 : 0)));
    // the per-tree layout values the construct and fix/subtract launches pass by value
    for (const int v : {num_compact_columns_, whole_code_words ? 0 : compact_pair_joint_max_,
                        compact_pair_joint_total_, compact_row_bytes_,
                        code5_row_words_, code5_bits_, compact_row_interleave_ ? 1 : 0, num_used_feature_info_,
                        used_feature_info_ok_ ? 1 : 0, any_feature_unused_bytree_ ? 1 : 0,
                        nibble_pending_ ? 1 : 0}) {
      key->push_back(reinterpret_cast<const void*>(static_cast<intptr_t>(v)));
    }
    key->push_back(static_cast<const void*>(cuda_used_feature_info_.RawDataReadOnly()));
    key->push_back(use_compact_view_ ?
      static_cast<const void*>(compact_pair_marginal_descs_.RawDataReadOnly()) : nullptr);
    key->push_back(reinterpret_cast<const void*>(static_cast<intptr_t>(compact_pair_num_marginals_)));
    if (shape != nullptr) {
      if (FalcataDebug().diag) {
        fprintf(stderr, "[hybrid-diag] device_tree: layout partcols=%d partjoint=%d construct=%d\n",
                max_num_compact_cols_per_partition_, compact_pair_joint_max_, shape->kernel_kind);
      }
      for (const int v : {shape->pair_mode, shape->kernel_kind, shape->block_y, shape->grid_x, shape->block_x,
                          shape->smem_bytes, shape->slot, shape->slot_device_slots, shape->slot_min_rows,
                          shape->slot_max_rows, shape->per_pair_min_grid, shape->per_pair_min_rows,
                          shape->whole_row_partitions, static_cast<int>(shape->whole_row_joint),
                          shape->code5_flat, shape->code5_epilogue_mode}) {
        key->push_back(reinterpret_cast<const void*>(static_cast<intptr_t>(v)));
      }
    }
  }
  /*! \brief cuda_plan key device_level_graph: a level search of this tree launches nothing but its kernels (no
   *  pending rewrite of the compact view, which the first nibble-view reader of a tree launches once) */
  bool DeviceLevelGraphCapturable();
  /*! \brief cuda_plan key device_levels: the construct shape this tree's multi-pair levels take (the dense kernel or
   *  the pair-joint family, LaunchConstructHistogramBatchedKernelInner0's tree-constant decisions) */
  void DeviceLevelConstructShape(CUDADeviceLevelConstructShape* shape);
  /*! \brief cuda_plan key device_levels: a device level's pair-joint construct launch (see DeviceLevelConstructShape) */
  void LaunchDeviceLevelPairJoint(const CUDAHybridPairDescriptor* pair_descs);
  /*! \brief cuda_plan key dense_vec_narrow: whether quantized dense constructs take the sub-warp TX x {32,64} kernel
   *  with aligned uint32 loads */
  bool DenseVecNarrowEligible() const {
    if (!FalcataPlan::Get().dense_vec_narrow || !use_quantized_grad_ ||
        use_compact_view_ || any_feature_unused_bytree_ || cuda_row_data_ == nullptr) {
      return false;
    }
    if (cuda_row_data_->dense_row_stride() <= 0) {
      return false;
    }
    const auto& part_hist = cuda_row_data_->host_partition_hist_offsets();
    if (part_hist.size() < 2) {
      return false;
    }
    const uint32_t num_items = part_hist[1] - part_hist[0];
    return static_cast<size_t>(num_items) * sizeof(int32_t) <=
           CurrentDeviceLaunchLimits().shared_bytes_per_block;
  }
  // Sub-warp TX x {32,64} block with aligned uint32 loads (TX = dense_row_stride / 4 threads per row).
  int DenseVecNarrowBlockX() const {
    return cuda_row_data_->dense_row_stride() / 4;
  }
  int DenseVecNarrowBlockY() const {
    const int tx = DenseVecNarrowBlockX();
    const int bins = use_quantized_grad_ ? num_grad_quant_bins_ : 0;
    // 256 threads/block (8, 32) at low quant_bins keeps shallow-level block counts above SM count;
    // at high quant_bins (>= 32, e.g. fixedpoint bins=64), 512 threads/block (8, 64) doubles shared zero/flush bandwidth
    // while keeping 94% of the packed-cell row budget (64 * 15 = 960 <= 1023).
    const int target_y = (tx >= 8 && bins < 32) ? 32 : 64;
    return HybridQuantConstructBlockDimY(target_y, bins);
  }
  size_t DenseVecNarrowSmemBytes() const {
    const auto& part_hist = cuda_row_data_->host_partition_hist_offsets();
    const uint32_t num_items = part_hist[1] - part_hist[0];
    const size_t bytes = static_cast<size_t>(std::max<uint32_t>(1u, num_items)) * sizeof(int32_t);
    return (bytes + 15) & ~size_t{15};
  }
  int DeviceLevelConstructMinGridDimY() const { return min_grid_dim_y_; }
  int DeviceLevelNumGradQuantBins() const { return use_quantized_grad_ ? num_grad_quant_bins_ : 0; }
  /*! \brief the learner resolved the quantization bin count again (CUDASingleGPUTreeLearner::ResetIsConstantHessian):
   *  every launch shape reads it per call */
  void SetNumGradQuantBins(const int num_grad_quant_bins) { num_grad_quant_bins_ = num_grad_quant_bins; }
  /*! \brief cuda_plan key device_level_graph, non-quantized training: the construct instantiation a captured level
   *  bakes in (fixed point, interleaved gradient pairs, fp32 histograms) */
  int NonquantDeviceLevelKey() const {
    return (NonquantFixedActive() ? 1 : 0) | (gh_interleave_valid_ ? 2 : 0) | (hist_fp32_ ? 4 : 0) |
           (nq_fixed_prescale_valid_ ? 8 : 0);
  }
  /*! \brief cuda_plan key device_levels: block rows (times the grid's x) a device level's construct launches */
  static int DeviceLevelConstructTargetBlocks();
  /*! \brief the 64->32-bit compaction scratch of a level of max_pairs pairs, in its hist_t (8 byte) storage units:
   *  every writer and reader (SubtractHistogramDiscretizedInner, SubtractDiscretizedBin, CopyChangedNumBitHistogram*,
   *  the fix+subtract kernels) accesses it through an int32_t pointer, one region of num_total_bin_ int32 entries per
   *  pair (blockIdx of the batched kernels) or per pipeline (the per-pair host path, sized at Init), and stores the
   *  packed 16+16-bit larger-leaf histogram entry, an int32 by construction */
  size_t BitChangeScratchEntries(const int max_pairs) const {
    return (static_cast<size_t>(std::max(max_pairs, 0)) * BitChangePairStride(num_total_bin_) + 1) / 2;
  }
  /*! \brief cuda_plan key device_levels: the bit-change scratch for a level of max_pairs pairs */
  void EnsureDeviceLevelCapacity(const int max_pairs) {
    if (!use_quantized_grad_) {
      return;
    }
    const size_t needed = BitChangeScratchEntries(max_pairs);
    if (hist_buffer_for_num_bit_change_.Size() < needed) {
      hist_buffer_for_num_bit_change_.ResizeDiscard(needed);
    }
  }

  void SetDetBatchedAllowed(bool allowed) { det_batched_allowed_ = allowed; }

  /*! \brief total slot rows of the deterministic dense slab */
  int det_dense_total_slot_rows() const {
    return kNumHistPipelines * det_dense_tile_cap_ * det_dense_dy_;
  }


  void BeforeTrain(const score_t* gradients, const score_t* hessians);

  /*! \brief vector-leaf mode: give every leaf histogram slot `planes`
   *  contiguous (grad, hess)-pair planes (one per target). Must be called
   *  before Init(); scales the pool allocation and the per-slot zeroing. */
  void SetNumHistPlanes(const int planes) {
    CHECK_GE(planes, 1);
    num_hist_planes_ = planes;
  }

  /*! \brief false for a grower that keeps its own histograms (oblivious vector-leaf trees): the per-leaf slab, which
   *  grows with leaves times planes, is then not allocated. Takes effect at the next Init(), ResetTrainingData() or
   *  ResetConfig(). */
  void SetKeepsLeafHistograms(const bool keeps) { keeps_leaf_histograms_ = keeps; }

  /*! \brief the training's max_depth, for nonquant_hist_cost's rule (levels per tree). Called before Init(); a
   *  later ResetConfig updates it without deciding again (like the fp32 layout, the choice is made at Init and at
   *  ResetTrainingData) */
  void SetMaxDepth(const int max_depth) { max_depth_ = max_depth; }

  /*! \brief vector-leaf mode: point the construct kernels at one target's
   *  gradient/hessian slices (pointer swap only; BeforeTrain remains the
   *  per-tree entry point and receives plane 0).
   *  `grad_only` marks a plane whose hessian cells nobody reads (the hessian is
   *  target-independent and every consumer takes it from plane 0), letting the
   *  deterministic dense construct skip half its slot traffic. Plane 0 must
   *  always be selected with grad_only=false. */
  void SelectGradientPlane(const score_t* gradients, const score_t* hessians,
                           const bool grad_only = false);

  /*! \brief number of leaf histogram slots the finished tree dirtied (== its
   *  final leaf count; leaf k's histogram is slot k). BeforeTrain only zeroes
   *  that prefix of cuda_hist_ instead of all num_leaves slots. -1 (initial /
   *  after resets, and kept on the NCCL path) zeroes everything. */
  void SetNumDirtyLeaves(const int num_dirty_leaves) { num_dirty_leaves_ = num_dirty_leaves; }

  /*! \brief cuda_plan key async_tree_start: drops the kept upload sources; only after a host synchronization that
   *  follows every upload so far (Train()'s tree-end device sync) */
  void ReleaseTreeStartUploads() { tree_start_uploads_.Release(); }

  // Per-tree feature sampling mask (host-side vector, length == num_features_).
  // Copied to cuda_is_feature_used_bytree_ so the histogram kernel can skip
  // features not selected by feature_fraction sampling.
  void SetFeatureUsedBytree(const std::vector<int8_t>& is_feature_used_bytree);

  struct PrecomputedFeatureState {
    bool any_feature_unused = false;
    bool used_feature_info_ok = false;
    int num_used_feature_info = 0;
  };
  bool PrecomputeSetFeatureUsedBytree(const std::vector<int8_t>& is_feature_used_bytree,
                                      PrefillMetaBatch* batch,
                                      PrecomputedFeatureState* out) const;
  void ApplyPrecomputedSetFeatureUsedBytree(const PrecomputedFeatureState& pre);

  /*! \brief Whether GPU compact data prefill into compact_data_uint8_t_alt_ avoids splitting a used fused root hist. */
  bool ShouldPrefillCompactData(bool root_is_every_row, bool fused_root_shape) const;

  /*! \brief Whether the alt compact buffer has been allocated (so a swap may hand a live buffer back to alt). */
  bool has_alt_compact_buffer() const { return compact_data_uint8_t_alt_.Size() > 0; }

  cudaStream_t prefetch_stream() const { return prefetch_stream_; }

  // Build a compact view of the bin matrix that contains ONLY the columns
  // selected by this tree's feature_fraction sample. Applies at ANY
  // 0 < feature_fraction < 1 (the only gates are "no columns sampled out" and
  // unsupported layouts); the win scales with the excluded fraction, since the
  // hist kernels then skip (1 - ff) of the row bytes on every level pass at
  // the cost of one per-tree repack: measured ~3.4x end-to-end at ff=0.1
  // (numerai-deep), ~1.3x at ff=0.3, ~1.1x at ff=0.6. When this returns true,
  // subsequent ConstructHistogramForLeaf launches use the compact buffers
  // (smaller block_dim_x, fewer warps per block). Falls back automatically to
  // the full-data path when sampling is disabled or the layout is unsupported.
  bool BuildCompactView(const std::vector<int8_t>& is_feature_used_bytree);

  /*! \brief Prefill the NEXT tree's compact column view (nibble, 8-bit, codec,
   *  or pair_code5/code6/radix view) and its compact metadata into the inactive
   *  (alt) buffers on low-priority prefetch_stream_, overlapping the current
   *  tree's GPU execution (cuda_plan key compact_prefill_dt / compact_prefill).
   *  The fill only reads static dataset storage and dedicated prefill metadata,
   *  leaving the active tree's buffers and metadata untouched. */
  void PrefillNextCompactView(const std::vector<int8_t>& is_feature_used_bytree,
                              bool allow_code5 = false);

  /*! \brief Drop any pending prefill (config/data/bagging reset or destructor). */
  void InvalidateCompactPrefill();
  /*! \brief Non-throwing variant of InvalidateCompactPrefill() for destructor teardown. */
  void InvalidateCompactPrefillNoThrow() noexcept;

  /*! \brief Record that the previous tree's stream-0 / blocking-stream work has
   *  been queued, so the next prefill into *_alt_ buffers waits for it on the GPU. */
  void RecordPrevTreeDone();

  /*! \brief Order `stream` after the prefill event that produced this tree's
   *  compact view (no-op if this tree's compact view was built synchronously). */
  void WaitForCompactPrefillOnStream(cudaStream_t stream);

  bool compact_view_active() const { return use_compact_view_; }

  /*! \brief packing codec of the ACTIVE compact view (uniform per tree).
   *  kNibble4 is the historical layout; anything else disables the packed
   *  split readers (the learner falls back to the classic column view). */
  PackCodecId compact_codec() const { return compact_codec_; }

  // Expose internal CUDARowData so the tree learner can build a per-tree compact
  // column view from the on-GPU row-major bin matrix.
  const CUDARowData* cuda_row_data_internal() const { return cuda_row_data_.get(); }
  /*! \brief cuda_plan key forest_batched: the row data (bin matrix), for a forest slot's constructor to share */
  const std::shared_ptr<CUDARowData>& row_data_shared() const { return cuda_row_data_; }
  /*! \brief Before Init: take this row data (another constructor's of the same data and config, read-only after its
   *  Init) instead of building a copy (a forest slot shares the booster learner's) */
  void ShareRowData(const std::shared_ptr<CUDARowData>& row_data) { shared_row_data_ = row_data; }
  /*! \brief Before Init, with colmajor_direct: read the bin matrix's one device copy (the column-major store of the
   *  compact regime, the full view of the mask regime) from source, another constructor of the same data and config
   *  (a forest slot's, the booster learner's), instead of building a copy: ChooseViewRegime takes the source's regime
   *  (FollowSourceViews again when the source chose anew). The source changes these views only in its
   *  ChooseViewRegime, which runs between trees. The compact regime's full view, filled on demand, stays this
   *  constructor's own. */
  void ShareViews(const CUDAHistogramConstructor* source) { view_source_ = source; }
  /*! \brief ShareViews: take the source's regime again if it changed since (a parameter reset re-chose it) */
  void FollowSourceViews();

  /*! \brief The bin matrix in the row-major layout, for every reader that reads it whole (the full-matrix construct
   *  kernels, the split view builder, colmajor_fill's transpose). Without colmajor_direct this is the row data's own
   *  matrix. With colmajor_direct there is none: this is the full view, the compact view of every column (same bytes
   *  and layout), resident in the mask regime and filled on demand in the compact regime (EnsureFullView); fatal if
   *  absent. */
  template <typename BIN_TYPE>
  const BIN_TYPE* RowMajorBin() const {
    if (!colmajor_direct_) {
      return cuda_row_data_->GetBin<BIN_TYPE>();
    }
    if (FullViewBuffer().Size() == 0) {
      Log::Fatal("colmajor_direct: the full view was read before it was built (EnsureFullView)");
    }
    return reinterpret_cast<const BIN_TYPE*>(FullViewBuffer().RawDataReadOnly());
  }
  /*! \brief colmajor_direct: make sure the full view exists and return RowMajorBin. In the compact regime it is
   *  filled from the column-major store and kept while consecutive trees read it (ReleaseUnusedFullView). Host code
   *  between trees: it allocates and synchronizes. reason names the reader for the diagnostic. */
  const uint8_t* EnsureFullView(const char* reason);
  /*! \brief colmajor_direct, compact regime: free the full view if the tree just trained did not read it */
  void ReleaseUnusedFullView();
  /*! \brief the full view's device address (nullptr when absent), for the callers' cache keys */
  const uint8_t* full_view_device() const { return FullViewBuffer().RawDataReadOnly(); }
  /*! \brief colmajor_direct: whether this training runs in the mask regime (see FalcataPlan::view_mode) */
  bool view_mask_regime() const { return colmajor_direct_ && view_mask_; }
  /*! \brief colmajor_direct: the bin matrix has no row-major copy; ChooseViewRegime decides which view holds it */
  bool colmajor_direct() const { return colmajor_direct_; }
  /*! \brief colmajor_direct: choose the regime and build its view (freeing the other's first): the static rule
   *  (FalcataPlan::view_mode / view_mask_ff / view_pair_rule, ViewMaskWanted). Under view_mode:auto the compact
   *  regime is taken only if its store + compact view (+ the one-byte split view of the sampled columns when
   *  one_byte_split_view, the tree learner's own predicate) + reserve_bytes fit in free device memory now (plus what
   *  the views hold, freed before the switch), and never when trees_read_full_matrix (every tree's per-leaf quantized
   *  construct reads the whole matrix); otherwise mask, with a diag line. why goes to the log. */
  void ChooseViewRegime(size_t reserve_bytes, bool one_byte_split_view, bool trees_read_full_matrix, const char* why);
  /*! \brief the regime the static rule picks for the current feature_fraction (true = mask) */
  bool ViewMaskWanted() const;
  /*! \brief cuda_plan key view_pair_rule below view_mask_ff: the lowest feature_fraction at which the rule may take
   *  the mask regime (the low edge of the removed tuner probe's band; calibrated 2026-10-15, see ViewMaskWanted) */
  static constexpr double kViewPairRuleLowFF = 0.5;
  /*! \brief cuda_plan key view_pair_rule: whether the pair-joint construct can serve the compact view of the current
   *  feature_fraction (its 48 KB joint tables and thread limit, predicted from the partitions; see the definition) */
  bool PairJointServesView() const;

  const hist_t* cuda_hist() const { return cuda_hist_.RawData(); }

  hist_t* cuda_hist_pointer() { return cuda_hist_.RawData(); }

  /*! \brief non-quantized global histograms are stored as float pairs in the
   *  leading half of each leaf's hist_t slot (FALCATA_FP32_HIST; slot strides
   *  and the leaf histogram pool arithmetic are unchanged) */
  bool hist_fp32() const { return hist_fp32_; }

  /*! \brief consumers the fp32 layout does not cover (large-bin global-memory
   *  find, forced splits, NCCL) make the tree learner fall back to fp64 */
  void DisableHistFP32() { hist_fp32_ = false; }
  bool sparse_row_data() const { return cuda_row_data_ != nullptr && cuda_row_data_->is_sparse(); }
  bool has_categorical_feature() const { return has_categorical_feature_; }

  /*! \brief disable fp32 float-atomic histogram storage when missing_value_policy
   *  uses local imputation (fp32 rounding in empty bins can perturb imputed-bin routing) */
  void SetMissingValueImputation(const bool enabled) { missing_value_imputation_ = enabled; }
  bool has_missing_numerical_feature() const { return has_missing_numerical_feature_; }
  bool nq_fixed_supported() const { return nq_fixed_supported_; }

  /*! \brief cuda_plan key forest_count_hist: whether this constructor can run the count construct in place of the
   *  deterministic one (non-quantized dense row data, no large-bin partition, fp64 histograms, one plane, the
   *  shared table fits the device) */
  bool CountConstructSupported() const { return count_supported_; }
  /*! \brief cuda_plan key forest_count_hist: the codes of this tree's gradients (nullptr: the deterministic construct);
   *  set per tree after BeforeTrain */
  void SetCountCodes(const CUDACountHistCodes* codes) {
    count_codes_ = (count_supported_ && !hist_fp32_ && det_dense_dy_ > 0) ? codes : nullptr;
    if (count_codes_ == nullptr) {
      count_scratch_dirty_ = true;  // this tree may run the deterministic construct in the slot slab
    }
  }
  /*! \brief the count scratch must be zeroed before its next use (an aborted tree may have left sums in it) */
  void MarkCountScratchDirty() { count_scratch_dirty_ = true; }

 private:
  void InitDeterministicTileScratch(data_size_t num_data);
  void InitDeterministicDenseScratch();

  void InitFeatureMetaInfo(const Dataset* train_data, const std::vector<uint32_t>& feature_hist_offsets);

  /*! \brief (re)build cuda_fix_mfb_mask_ from the need-fix feature metadata */
  void InitFixMFBMask();

  /*! \brief maximum safe rows-per-thread of the quantized construct kernels'
   *  packed 16+16-bit shared-memory accumulation (see the .cpp comment) */
  int QuantConstructMaxRowsPerThread(const int block_dim_y) const;

  void CalcConstructHistogramKernelDim(
    int* grid_dim_x,
    int* grid_dim_y,
    int* block_dim_x,
    int* block_dim_y,
    const data_size_t num_data_in_smaller_leaf);

  /*! \brief Grid sizing for the batched per-level construct kernel. Shares the
   *  min_grid_dim_y_ device-saturation floor across the level's pairs and caps
   *  the y-grid at a minimum rows-per-thread: every active block pays a fixed
   *  shared-histogram zero + global-merge cost, which dominates small leaves.
   *  Identical to the per-leaf sizing for single-pair levels and for leaves
   *  large enough that the cap is inactive. */
  void CalcConstructHistogramBatchedKernelDim(
    int* grid_dim_x,
    int* grid_dim_y,
    int* block_dim_x,
    int* block_dim_y,
    const data_size_t max_num_data_in_smaller_leaf,
    const int num_pairs);

  template <typename HIST_TYPE, size_t SHARED_HIST_SIZE>
  void LaunchConstructHistogramKernelInner(
    const CUDALeafSplitsStruct* cuda_smaller_leaf_splits,
    const data_size_t num_data_in_smaller_leaf,
    const uint8_t num_bits_in_histogram_bins);

  template <typename HIST_TYPE, size_t SHARED_HIST_SIZE, typename BIN_TYPE>
  void LaunchConstructHistogramKernelInner0(
    const CUDALeafSplitsStruct* cuda_smaller_leaf_splits,
    const data_size_t num_data_in_smaller_leaf,
    const uint8_t num_bits_in_histogram_bins);

  template <typename HIST_TYPE, size_t SHARED_HIST_SIZE, typename BIN_TYPE, typename PTR_TYPE>
  void LaunchConstructHistogramKernelInner1(
    const CUDALeafSplitsStruct* cuda_smaller_leaf_splits,
    const data_size_t num_data_in_smaller_leaf,
    const uint8_t num_bits_in_histogram_bins);

  template <typename HIST_TYPE, size_t SHARED_HIST_SIZE, typename BIN_TYPE, typename PTR_TYPE, bool USE_GLOBAL_MEM_BUFFER>
  void LaunchConstructHistogramKernelInner2(
    const CUDALeafSplitsStruct* cuda_smaller_leaf_splits,
    const data_size_t num_data_in_smaller_leaf,
    const uint8_t num_bits_in_histogram_bins);

  void LaunchConstructHistogramKernel(
    const CUDALeafSplitsStruct* cuda_smaller_leaf_splits,
    const data_size_t num_data_in_smaller_leaf,
    const uint8_t num_bits_in_histogram_bins);

  /*! \brief bin/offset sources for the deterministic dense construct; the
   *  default (nullptr source) reads the row data, the compact-view arm
   *  passes its sampled layout (same offset conventions: partition-relative
   *  column offsets + the SOURCE partition hist offsets as the global table,
   *  so slot positions land in the same global ranges). */
  struct DetDenseSource {
    const void* data;
    const uint32_t* column_hist_offsets;
    const int* partition_column_offsets;
    const int* packed_byte_offsets;  // nullptr unless 4-bit packed
    const int8_t* is_feature_used;   // nullptr = every column used
    bool is_4bit;
  };

  /*! \brief shared per-leaf deterministic dense construct+merge launch (the
   *  non-GM, GM, and compact-view per-leaf arms route here identically;
   *  pipeline-private region of the deterministic slot slab, launched on
   *  current_stream()) */
  template <typename BIN_TYPE>
  void LaunchConstructHistogramDenseDeterministic(
    const CUDALeafSplitsStruct* cuda_smaller_leaf_splits,
    const data_size_t num_data_in_smaller_leaf,
    const int grid_dim_x,
    const int block_dim_x,
    const DetDenseSource* source = nullptr);

  void LaunchSubtractHistogramKernel(
    const CUDALeafSplitsStruct* cuda_smaller_leaf_splits,
    const CUDALeafSplitsStruct* cuda_larger_leaf_splits,
    const bool use_discretized_grad,
    const uint8_t parent_num_bits_in_histogram_bins,
    const uint8_t smaller_num_bits_in_histogram_bins,
    const uint8_t larger_num_bits_in_histogram_bins);

  // ---- batched per-level launchers (hybrid growth) ----

  template <typename HIST_TYPE, size_t SHARED_HIST_SIZE>
  void LaunchConstructHistogramBatchedKernelInner(
    const CUDAHybridPairDescriptor* pair_descs,
    const int num_pairs,
    const data_size_t max_num_data_in_smaller_leaf,
    const data_size_t* level_smaller_num_data);

  /*! \brief Quantized batched level construct (independent of HIST_TYPE, SHARED_HIST_SIZE, and USE_GH2). */
  template <typename BIN_TYPE>
  void LaunchConstructHistogramBatchedQuantInner0(
    const CUDAHybridPairDescriptor* pair_descs,
    const int num_pairs,
    const data_size_t max_num_data_in_smaller_leaf,
    const data_size_t* level_smaller_num_data);

  /*! \brief USE_GH2: feed the construct kernel the interleaved float2
   *  gradient/hessian copy (see GHInterleaveEnabled); compile-time so the
   *  non-interleaved instantiation stays identical to the historical kernel */
  template <typename HIST_TYPE, size_t SHARED_HIST_SIZE, typename BIN_TYPE, bool USE_GH2>
  void LaunchConstructHistogramBatchedKernelInner0(
    const CUDAHybridPairDescriptor* pair_descs,
    const int num_pairs,
    const data_size_t max_num_data_in_smaller_leaf,
    const data_size_t* level_smaller_num_data);

  void LaunchConstructHistogramBatchedKernel(
    const CUDAHybridPairDescriptor* pair_descs,
    const int num_pairs,
    const data_size_t max_num_data_in_smaller_leaf,
    const data_size_t* level_smaller_num_data);

  /*! \brief nonquant_deterministic: converts the level's fixed-point smaller-leaf histograms (int64 words written by
   *  the fixed-point batched construct) in place to hist_t, under the construct's own per-pair gates (blockIdx.y =
   *  pair; a device level's launch exits past its live pairs). Returns the grid's x extent. */
  int LaunchConvertFixedHistBatched(
    const CUDAHybridPairDescriptor* pair_descs,
    const int num_pairs);

  void LaunchConvertFixedHistLeaf(
    const CUDALeafSplitsStruct* leaf_splits,
    cudaStream_t stream);

  /*! \brief dynamic shared bytes for a non-quantized batched construct launch: widest partition's (grad, hess)
   *  items x elem_bytes, raising the kernel's max-dynamic-shared attribute when > 48 KB */
  size_t NqBatchedSmem(const void* kernel, size_t elem_bytes);
  size_t NqVecBatchedSmem(const void* kernel, size_t elem_bytes, bool grad_only);
  void PrepareNonquantFixedVector(const score_t* gradients, const score_t* hessians,
                                  const data_size_t* used_indices, data_size_t num_used,
                                  cudaStream_t stream);

  /*! \brief dynamic shared bytes for quantized dense_wide_hist_96k launches (widest partition's packed bins * 4 B,
   *  raising the kernel's max-dynamic-shared attribute when > 48 KB) */
  size_t QuantDenseDynSmem(const void* kernel);

  /*! \brief whether the batched non-quantized construct of a num_pairs-wide
   *  level takes the deterministic dense construct+merge instead of the atomic
   *  kernel (shape gates mirror the per-leaf det arm; device levels and levels
   *  too wide for the slot slab keep the fixed-point / atomic kernel -- see the .cu) */
  bool DetDenseBatchedEligible(const int num_pairs) const;


  /*! \brief deterministic dense construct+merge for a whole hybrid level:
   *  blockIdx.z pair axis, per-pair disjoint regions carved from the FULL
   *  deterministic slot slab (the batched level runs on cuda_stream_ alone, so
   *  no pipeline concurrency contends for it) */
  template <typename BIN_TYPE>
  void LaunchConstructHistogramDenseBatchedDeterministic(
    const CUDAHybridPairDescriptor* pair_descs,
    const int num_pairs,
    const data_size_t max_num_data_in_smaller_leaf,
    const int grid_dim_x,
    const int block_dim_x);

  /*! \brief cuda_plan key forest_count_hist: per-leaf count construct + convert in place of
   *  LaunchConstructHistogramDenseDeterministic (same arms, same source; pipeline-private scratch row, launched on
   *  current_stream()) */
  template <typename BIN_TYPE>
  void LaunchConstructHistogramDenseCount(
    const CUDALeafSplitsStruct* cuda_smaller_leaf_splits,
    const data_size_t num_data_in_smaller_leaf,
    const int grid_dim_x,
    const int block_dim_x,
    const DetDenseSource* source = nullptr);

  /*! \brief cuda_plan key forest_count_hist: whether a level of the batched construct takes the count construct
   *  (count codes set, no compact view, not a device level, det batched allowed: the det arm's gates without the slot
   *  slab's pair cap) */
  bool CountBatchedEligible() const;

  /*! \brief cuda_plan key forest_count_hist: count construct + convert for a whole hybrid level (blockIdx.z pair
   *  axis), in chunks of pairs that fit the scratch, on cuda_stream_ */
  template <typename BIN_TYPE>
  void LaunchConstructHistogramDenseBatchedCount(
    const CUDAHybridPairDescriptor* pair_descs,
    const int num_pairs,
    const data_size_t max_num_data_in_smaller_leaf,
    const int grid_dim_x,
    const int block_dim_x);

  /*! \brief the count scratch: its base (zeroed first if a deterministic construct may have written the slab since)
   *  and the rows it holds in the current codes' layout */
  uint64_t* CountScratch(int* rows);
  /*! \brief bytes of one count scratch row and the count construct's dynamic shared bytes (widest partition) */
  size_t CountScratchRowBytes(bool wide) const;
  size_t CountSharedBytes(bool wide) const;
  /*! \brief decide count_supported_ for the current data (end of Init / ResetTrainingData) */
  void InitCountConstruct();

  /*! \brief nonquant_deterministic: whether this device gives a block the fixed-point table's shared memory (the
   *  widest partition's bins x 16 bytes + the kernel's static 1 KB, against the opt-in per-block limit: 99 KB on
   *  sm_86/89/120, 163-227 KB on sm_80/90/100, 64 KB on sm_75); warns once when it does not. Resets the per-kernel
   *  attribute cache (Init / ResetTrainingData). */
  void InitNonquantFixed();


  void LaunchSubtractHistogramBatchedKernel(
    const CUDAHybridPairDescriptor* pair_descs,
    const int num_pairs,
    const bool any_pair_needs_bit_change_copy);

  void LaunchFixOnlyHistogramBatchedKernel(
    const CUDAHybridPairDescriptor* pair_descs,
    const int num_pairs);

  // ---- small-leaf level launchers (hybrid growth, non-quantized only) ----

  /*! \brief fused fix + subtract of the small-leaf path: one launch does both
   *  the most-frequent-bin fix of the smaller leaf and the parent-minus-smaller
   *  subtraction of the larger leaf. Subtract blocks skip the fix features'
   *  most-frequent-bin entries (cuda_fix_mfb_mask_); the fix blocks write those
   *  for both leaves with the identical arithmetic, so the result is
   *  bit-identical to the sequential fix -> subtract launches. */
  /*! \brief grid.x of the fused small-leaf fix + subtract: its subtract blocks
   *  (one element per thread, or 16-byte vector per thread under hist_subtract_vec4)
   *  and its fix blocks (kFixGroupFeatures need-fix features each) */
  int FixSubtractSmallLeafSubtractBlocks() const {
    const int threads = FalcataPlan::Get().hist_subtract_vec4
      ? (hist_fp32_ ? (num_total_bin_ + 1) / 2 : num_total_bin_)
      : 2 * num_total_bin_;
    return (threads + FIX_HISTOGRAM_BLOCK_SIZE - 1) / FIX_HISTOGRAM_BLOCK_SIZE;
  }
  int FixSubtractSmallLeafGridX() const {
    const int num_need_fix = static_cast<int>(need_fix_histogram_features_.size());
    return FixSubtractSmallLeafSubtractBlocks() + (num_need_fix + kFixGroupFeatures - 1) / kFixGroupFeatures;
  }

  /*! \brief cuda_plan key fix_subtract_masked: the quantized level fix + subtract as one launch (subtract blocks
   *  skip the need-fix features' most-frequent bins, cuda_fix_mfb_mask_; one fix block per need-fix feature fixes
   *  the smaller leaf's bin and subtracts it). Only where some feature needs a fix: otherwise it is the subtract. */
  bool FixSubtractMaskedEnabled() const {
    return use_quantized_grad_ && !need_fix_histogram_features_.empty() && FalcataPlan::Get().fix_subtract_masked;
  }
  int FixSubtractMaskedSubtractBlocks() const {
    const int threads = FalcataPlan::Get().hist_subtract_vec4 ? (num_total_bin_ + 3) / 4 : num_total_bin_;
    return (threads + fix_subtract_masked_block_ - 1) / fix_subtract_masked_block_;
  }
  int FixSubtractMaskedGridX() const {
    return FixSubtractMaskedSubtractBlocks() + static_cast<int>(need_fix_histogram_features_.size());
  }
  void LaunchFixSubtractDiscretizedMaskedKernel(
    const CUDAHybridPairDescriptor* pair_descs,
    const int num_pairs);
  /*! \brief cuda_plan key device_tree_live_grid: grid rows of a live-pair launch whose rows have grid_x blocks: about
   *  device_tree_live_grid blocks per SM in all, at least 1 and at most the level's worst-case num_pairs */
  int LiveGridRows(const int grid_x, const int num_pairs) const {
    const int64_t budget = LiveGridBudget();
    const int64_t rows = (budget + std::max(grid_x, 1) - 1) / std::max(grid_x, 1);
    return static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(rows, std::max(num_pairs, 1))));
  }
  /*! \brief whether a level launch of grid_x blocks per pair over num_pairs worst-case pairs exceeds the live grid's
   *  block budget (only then do the live kernels run; below it the batched kernels' launch is already that small) */
  bool LiveGridPays(const int grid_x, const int num_pairs) const {
    const int64_t budget = LiveGridBudget();
    return budget > 0 && static_cast<int64_t>(grid_x) * static_cast<int64_t>(num_pairs) > budget;
  }
  /*! \brief device_tree_live_grid blocks per SM times the SM count (0 = off) */
  int64_t LiveGridBudget() const {
    const int64_t per_sm = FalcataPlan::Get().device_tree_live_grid;
    if (per_sm == 0) {
      return 0;
    }
    if (live_grid_num_sms_ == 0) {
      int sms = 1;  // a failed query counts one SM, as NumSMs does
      FalcataTryDeviceSMCount(gpu_device_id_ < 0 ? 0 : gpu_device_id_, kSMSiteLiveGridBudget, &sms);
      live_grid_num_sms_ = sms;
    }
    return per_sm * live_grid_num_sms_;
  }
  /*! \brief the device's SM count, cached in count_num_sms_ (the count construct's Init sets the same value) */
  int NumSMs() const {
    if (count_num_sms_ == 0) {
      int sms = 1;  // a failed query counts one SM (unchanged)
      FalcataTryDeviceSMCount(gpu_device_id_ < 0 ? 0 : gpu_device_id_, kSMSiteCountTiles, &sms);
      count_num_sms_ = sms;
    }
    return count_num_sms_;
  }

  void LaunchFixSubtractHistogramSmallLeafBatchedKernel(
    const CUDAHybridPairDescriptor* pair_descs,
    const int num_pairs);

  /*! \brief one tiny launch per speculative level: reduce the level's actual
   *  smaller-child sizes and apply the exact host grid-sizing formula, writing
   *  the effective row-grouping extent to cuda_hybrid_construct_dim_y_ */
  void LaunchComputeBatchedConstructDimYKernel(
    const data_size_t* level_smaller_num_data,
    const int num_pairs,
    const int block_dim_y);

  // Host memory

  /*! \brief size of training data */
  data_size_t num_data_;
  /*! \brief number of features in training data */
  int num_features_;
  /*! \brief maximum number of leaves */
  int num_leaves_;
  /*! \brief number of threads */
  int num_threads_;
  /*! \brief total number of bins in histogram */
  int num_total_bin_;
  /*! \brief vector-leaf mode: histogram planes per leaf slot (1 = scalar).
   *  Plane t of a leaf's slot starts at hist_in_leaf + t * 2 * num_total_bin_;
   *  the construct/fix/subtract kernels are plane-agnostic (they write through
   *  the leaf-splits struct's hist_in_leaf), only the pool sizing and the
   *  per-slot zeroing scale by this. */
  int num_hist_planes_ = 1;
  bool keeps_leaf_histograms_ = true;
  /*! \brief vector-leaf mode: the selected gradient plane carries no readable
   *  hessian (see SelectGradientPlane). Always false in scalar training, so the
   *  scalar construct instantiations are untouched. */
  bool grad_only_plane_ = false;
  /*! \brief number of bins per feature */
  std::vector<uint32_t> feature_num_bins_;
  /*! \brief offsets in histogram of all features */
  std::vector<uint32_t> feature_hist_offsets_;
  /*! \brief most frequent bins in each feature */
  std::vector<uint32_t> feature_most_freq_bins_;
  /*! \brief minimum number of data allowed per leaf */
  int min_data_in_leaf_;
  /*! \brief feature_fraction, so this class can size what the tree learner
   *  will still need before spending VRAM on an optional copy */
  double feature_fraction_;
  /*! \brief minimum sum value of hessians allowed per leaf */
  double min_sum_hessian_in_leaf_;
  /*! \brief cuda stream for histogram construction */
  cudaStream_t cuda_stream_ = nullptr;
  /*! \brief the streams and events Init creates (pipeline_streams_[0] is the stream it created as cuda_stream_);
   *  null until then, and released by the destructor */
  cudaStream_t pipeline_streams_[kNumHistPipelines] = {};
  cudaStream_t owned_pipeline_streams_[kNumHistPipelines] = {};
  cudaStream_t exec_stream_ = nullptr;
  bool exec_stream_active_ = false;
  cudaEvent_t construct_done_events_[kNumHistPipelines] = {};
  cudaEvent_t subtract_done_events_[kNumHistPipelines] = {};
  cudaEvent_t pipeline_fanout_event_ = nullptr;
  int active_pipeline_ = 0;
  /*! \brief indices of feature whose histograms need to be fixed */
  std::vector<int> need_fix_histogram_features_;
  /*! \brief aligned number of bins of the features whose histograms need to be fixed */
  std::vector<uint32_t> need_fix_histogram_features_num_bin_aligend_;
  /*! \brief minimum number of blocks allowed in the y dimension */
  const int min_grid_dim_y_ = 160;
  // cuda_plan key pair_block_map: see SetLevelHostPairDescs
  const CUDAHybridPairDescriptor* level_host_pair_descs_ = nullptr;
  int level_host_num_pairs_ = 0;
  /*! \brief leaf histogram slots dirtied by the previous tree (-1 = all) */
  int num_dirty_leaves_ = -1;
  /*! \brief dataset has categorical features (their find kernel reads hist_t;
   *  disables the fp32 histogram mode) */
  bool has_categorical_feature_ = false;
  bool has_missing_numerical_feature_ = false;
  /*! \brief non-quantized global histograms stored as float pairs (see hist_fp32()) */
  bool hist_fp32_ = false;
  /*! \brief true when missing_value_policy != default_direction (requires fp64 histograms) */
  bool missing_value_imputation_ = false;
  /*! \brief cuda_plan key device_levels: see SetDeviceLevelState */
  const CUDADeviceLevelState* device_level_state_ = nullptr;
  bool device_level_whole_tree_ = false;
  /*! \brief cuda_plan key device_graph_indirect: see SetDeviceTreeGraphParams */
  const CUDADeviceTreeGraphParams* device_tree_graph_params_ = nullptr;


  // CUDA memory, held by this object

  /*! \brief CUDA row wise data */
  std::shared_ptr<CUDARowData> cuda_row_data_;
  /*! \brief ShareRowData: the row data Init takes instead of building its own (nullptr: build) */
  std::shared_ptr<CUDARowData> shared_row_data_;
  /*! \brief ShareViews: the constructor whose views this one reads (nullptr: its own) */
  const CUDAHistogramConstructor* view_source_ = nullptr;
  /*! \brief ShareViews in force: colmajor_direct, and the views are the source's */
  bool BorrowsViews() const { return view_source_ != nullptr && colmajor_direct_; }
  /*! \brief the column-major store's device bytes (the source's under ShareViews) */
  const uint8_t* StoreBin() const {
    return BorrowsViews() ? view_source_->colmajor_bin_.RawDataReadOnly() : colmajor_bin_.RawDataReadOnly();
  }
  /*! \brief the full view in force: the source's in the mask regime under ShareViews, otherwise this one's */
  const CUDAVector<uint8_t>& FullViewBuffer() const {
    return BorrowsViews() && view_mask_ ? view_source_->full_view_ : full_view_;
  }
  /*! \brief ShareViews: take the source's regime (its store or full view read in place, none of this one's) */
  void AdoptSourceViews(const char* why);
  /*! \brief number of bins per feature */
  CUDAVector<uint32_t> cuda_feature_num_bins_;
  /*! \brief offsets in histogram of all features */
  CUDAVector<uint32_t> cuda_feature_hist_offsets_;
  /*! \brief most frequent bins in each feature */
  CUDAVector<uint32_t> cuda_feature_most_freq_bins_;
  /*! \brief CUDA histograms */
  CUDAVector<hist_t> cuda_hist_;
  void ResizeLeafHistograms();
  /*! \brief the gradient buffer and size of the L2 access-policy window the construct streams hold (BeforeTrain) */
  const void* l2_window_base_ = nullptr;
  size_t l2_window_bytes_ = 0;
  /*! \brief LaunchZeroHistSlotsKernel: the slot list on the device */
  CUDAVector<int> cuda_zero_slots_;
  /*! \brief CUDA histograms buffer for each block */
  CUDAVector<float> cuda_hist_buffer_;
  /*! \brief Per-row-tile partial histograms for the deterministic float-mode
   *  sparse construct, [pipeline][tile][2 * num_total_bin_]. det_sparse_tile_cap_
   *  is the allocated tile count per pipeline; launches clamp their grid to it.
   *  Unused by quantized training (integer atomics are order-invariant). */
  CUDAVector<hist_t> cuda_det_tile_partials_;
  /*! \brief Logical row-tile cap of the deterministic constructs,
   *  min(kDetTileCap, ceil(num_data / kDetRowsPerThread)); the dense det
   *  launches clamp to it as well. */
  int det_tile_alloc_ = 0;
  /*! \brief Tiles per pipeline actually allocated in cuda_det_tile_partials_
   *  (InitDeterministicTileScratch): det_tile_alloc_ under the byte budget
   *  kDetSparseTileBudget, fewer above it, 0 when no deterministic sparse
   *  construct can launch (quantized training or dense row data). Every sparse
   *  det launch clamps to and strides by THIS. */
  int det_sparse_tile_cap_ = 0;
  /*! \brief Dense deterministic construct: slot rows [tile * dy + row_group]
   *  [slot_stride] in double. Engaged (det_dense_dy_ > 0) only for
   *  non-quantized training whose widest partition exceeds the shared-memory
   *  construct's budget. */
  CUDAVector<hist_t> cuda_det_dense_slots_;
  int det_dense_dy_ = 0;
  /*! \brief Whether the BATCHED det construct may engage this run: the
   *  learner clears it whenever the hybrid graph prefix is usable (the graph
   *  loop's atomic construct and the det construct+merge must not interleave
   *  within one tree). */
  bool det_batched_allowed_ = true;
  // FALCATA_DEBUG=diag: the construct of the first host-launched non-quantized level was reported
  bool nq_host_construct_reported_ = false;
  /*! \brief Slot-row TILE cap for the dense det slab. Normally kDetTileCap;
   *  shrinks when one slot row alone approaches the budget (ultra-wide
   *  histograms floor dy at 1, and kDetTileCap rows of a multi-MB stride
   *  would blow kDetDenseSlotBudget by an order of magnitude). Every launch
   *  clamp and slab offset uses THIS, never the raw constant. */
  int det_dense_tile_cap_ = 0;
  uint32_t det_dense_slot_stride_ = 0;
  /*! \brief cuda_plan key forest_count_hist: whether the count construct can serve this data (InitCountConstruct),
   *  this tree's codes (nullptr: off) and the widest partition's bins. The integer scratch is the deterministic
   *  slot slab (cuda_det_dense_slots_, unused while the count construct replaces the deterministic one): rows of
   *  num_total_bin_ 64-bit words (packed S << 32 | n, or wide S), followed in the wide layout by num_total_bin_
   *  32-bit counts; zero between launches (the convert zeroes what it read). count_scratch_dirty_: a deterministic
   *  construct may have written the slab since the last zeroing. */
  bool count_supported_ = false;
  const CUDACountHistCodes* count_codes_ = nullptr;
  uint32_t count_max_partition_bins_ = 0;
  bool count_scratch_dirty_ = true;
  /*! \brief the device's SM count (NumSMs; 0 until first use) */
  mutable int count_num_sms_ = 0;
  /*! \brief the device's SM count as LiveGridBudget sees it (0 until first use) */
  mutable int live_grid_num_sms_ = 0;
  /*! \brief Per-tree feature mask (1 = feature in this tree's sample, 0 = skip), indexed by inner_feature_index
   *  (the fix/subtract kernels' need-fix features). */
  CUDAVector<int8_t> cuda_is_feature_used_bytree_;
  /*! \brief The same sample per bin-matrix COLUMN (1 = some feature of the column is sampled), indexed by
   *  column_index: what the construct kernels skip by. A column is a feature group (an EFB bundle of several
   *  features) or a multi-val group's feature, so column_index != inner_feature_index on bundled data. */
  CUDAVector<int8_t> cuda_is_column_used_bytree_;
  std::vector<int8_t> host_column_used_bytree_;
  /*! \brief inner_feature_index -> bin-matrix column (CUDARowData's numbering) */
  std::vector<int> feature_to_column_;
  /*! \brief the construct kernels' per-column mask, nullptr before the first tree */
  const int8_t* column_used_bytree_device() const {
    return cuda_is_column_used_bytree_.Size() > 0 ? cuda_is_column_used_bytree_.RawDataReadOnly() : nullptr;
  }
  /*! \brief column_mask[c] = 1 iff some sampled feature lives in column c */
  void ColumnsUsedByFeatures(const std::vector<int8_t>& feature_mask, std::vector<int8_t>* column_mask) const;
  /*! \brief effective row-grouping extent of the speculative batched construct
   *  launch (see LaunchComputeBatchedConstructDimYKernel) */
  CUDAVector<int> cuda_hybrid_construct_dim_y_;
  /*! \brief mask over the 2 * num_total_bin_ histogram entries marking the
   *  most-frequent-bin gradient/hessian slots of the need-fix features; the
   *  fused small-leaf fix+subtract kernel's subtract blocks skip these (the fix
   *  blocks own them) */
  CUDAVector<uint8_t> cuda_fix_mfb_mask_;
  // Packed (bin_start, meta) per feature for fused 1-warp-per-feature fix+subtract (span <= 256).
  CUDAVector<uint32_t> cuda_all_feature_fix_sub_info_;
  bool all_feature_warp_fix_sub_ok_ = false;
  bool warp_fix_only_ok_ = false;
  /*! \brief fix_subtract_masked's block size: the widest need-fix feature's power-of-two bin count, at least
   *  kFixSubtractMaskedMinBlock and at most FIX_HISTOGRAM_BLOCK_SIZE (the fix loop strides over wider features) */
  static constexpr int kFixSubtractMaskedMinBlock = 128;
  int fix_subtract_masked_block_ = FIX_HISTOGRAM_BLOCK_SIZE;
  /*! \brief per-tree bin-level used mask (1 = bin belongs to a feature in this
   *  tree's feature_fraction sample). The batched fix/subtract kernels and the
   *  batched construct's shared-histogram zero/merge skip unused bins: nothing
   *  of this tree ever reads them (the find kernels are feature-masked), so
   *  their content is dead storage. Only active when sampling is on. */
  std::vector<uint8_t> host_bin_used_bytree_;
  CUDAVector<uint8_t> cuda_bin_used_bytree_;
  bool any_feature_unused_bytree_ = false;
  /*! \brief cuda_plan key fix_subtract_fused: this tree's sampled features (the same features and bin ranges as
   *  host_bin_used_bytree_), two words each: the first histogram bin, and the bin span | num_bin << 8 |
   *  most-frequent bin << 16 | 1 << 24 for a feature whose most-frequent bin is fixed (need_fix_histogram_features_).
   *  used_feature_info_ok_: built and uploaded for this tree, at most 512 features, every span at most 8 bins and
   *  every fixed feature's bins and most-frequent bin within its span. */
  std::vector<uint32_t> host_used_feature_info_;
  CUDAVector<uint32_t> cuda_used_feature_info_;
  std::vector<uint8_t> need_fix_by_feature_;
  int num_used_feature_info_ = 0;
  bool used_feature_info_ok_ = false;
  /*! \brief every feature fits the register-accumulation bin cap (<= 8 bins);
   *  selects the contention-free construct body on the batched compact path
   *  (non-quantized only; FALCATA_BATCH_REGHIST=0 disables) */
  bool construct_reg_bins_ = false;
  /*! \brief integrated GPUs only: the pre-scaled fixed-point construct keeps its block histogram in planes
   *  (FixedHist<true>), also where construct_reg_bins_ would select the register body: that has one row per thread in
   *  flight, and there waits for memory longer than the eight-row batches take for their atomics. Integer sums:
   *  bit-identical either way */
  bool fixed_hist_planes_ = false;

  // FALCATA_DEBUG=diag: the batched quantized construct kernel last logged
  const char* construct_diag_kernel_ = nullptr;
  void DiagConstructKernel(const char* kernel) {
    if (FalcataDebug().diag && kernel != construct_diag_kernel_) {
      construct_diag_kernel_ = kernel;
      Log::Info("quantized construct: %s kernel", kernel);
    }
  }

  // =================================================================
  // Compact-view buffers: when feature_fraction < 1.0, build a contiguous
  // bin matrix containing only the sampled columns. Used by the histogram
  // kernel as a drop-in replacement when use_compact_view_ == true.
  // Single-partition layout: compact[row * num_compact_cols + i].
  // =================================================================
  /*! \brief uint8 bin matrix containing only used columns (per-partition compact layout).
   *  Double-buffered: while tree N trains using current, we async-fill next for tree N+1.
   *  cuda_stream_ waits on prefetch_event_[current] before starting histograms. */
  CUDAVector<uint8_t> compact_data_uint8_t_;
  CUDAVector<uint8_t> compact_data_uint8_t_alt_;
  cudaEvent_t fill_done_event_alt_ = nullptr;
  cudaEvent_t prefill_meta_done_event_ = nullptr;
  cudaEvent_t prev_tree_done_event_ = nullptr;
  cudaStream_t prefetch_stream_ = nullptr;

  // --- compact-view prefill (cuda_plan keys compact_prefill_dt / compact_prefill) ---
  /*! \brief Host layout scan shared by the sync fill and the prefill. */
  struct CompactLayout {
    std::vector<int> part_col_offsets;        // [P+1] cumulative compact cols
    std::vector<int> src_part_stride;         // [P] src cols per partition
    std::vector<int> src_local_col;           // [total] col idx within src partition
    std::vector<int> partition_for_slot;      // [total]
    std::vector<uint32_t> col_hist_offsets;   // [total]
    std::vector<int> packed_part_offsets;     // [P+1] 4-bit packed row widths
    int num_partitions = 0;
    int total_compact = 0;
    bool is_4bit = false;
    PackCodecId codec = PackCodecId::kNibble4;
    size_t data_bytes = 0;
    /*! \brief nibble rows stored contiguously across partitions (see PackedPartitionRows) */
    bool row_interleave = false;
  };
  struct PrefillHostState {
    std::vector<int> src_cols_host;
    std::vector<size_t> slot_byte_host;
    std::vector<int> slot_stride_host;
    std::vector<int> slot_col_host;
    int pair_joint_max = 0;
    int pair_joint_total = 0;
    bool row_interleave = false;
    int row_bytes = 0;
    int max_compact_per_p = 0;
    int total_compact = 0;
    bool is_4bit = false;
    PackCodecId codec = PackCodecId::kNibble4;
    bool code5_valid = false;
    int code5_row_words = 0;
    int code5_bits = 5;
    bool nibble_pending = false;
    int nibble_pending_slots = 0;
    const uint8_t* nibble_pending_src = nullptr;
    // the 4-bit fill the prefill launched, for the diagnostic line of the tree that takes it
    bool fill_tiled = false;
    int fill_byte_slots = 0;
    int fill_partitions = 0;
  };
  bool ScanCompactLayout(const std::vector<int8_t>& is_feature_used_bytree,
                         CompactLayout* layout) const;
  size_t CompactBufferUpperBound(const CompactLayout& layout) const;
  void EnsureCompactPartitionHistOffsets();
  void BuildCompactMetaHost(const CompactLayout& layout,
                            std::vector<int>* src_cols_host,
                            std::vector<size_t>* slot_byte_host,
                            std::vector<int>* slot_stride_host,
                            std::vector<int>* slot_col_host,
                            std::vector<uint32_t>* col_meta_h,
                            int* pair_joint_max,
                            int* pair_joint_total,
                            int* max_compact_per_p) const;
  /*! \brief Build fill metadata from a layout and launch the device fill
   *  kernel into dst on the given stream. */
  void LaunchCompactFill(const CompactLayout& layout, uint8_t* dst,
                         cudaStream_t stream, bool async_meta);
  /*! \brief bitmap the pending prefill was built for; empty = no prefill */
  std::vector<int8_t> prefill_bitmap_;
  bool prefill_valid_ = false;
  bool prefill_in_flight_ = false;
  bool prefill_meta_pending_ = false;
  bool prev_tree_done_recorded_ = false;
  bool compact_view_from_prefill_ = false;
  bool compact_partition_hist_offsets_uploaded_ = false;
  PrefillHostState prefill_host_;
  // Double-buffered compact layout & code5 metadata (swapped in lockstep with compact_data_uint8_t_alt_)
  CUDAVector<int> compact_packed_partition_byte_offsets_alt_;
  CUDAVector<int> compact_feature_partition_column_index_offsets_alt_;
  CUDAVector<uint32_t> compact_column_hist_offsets_alt_;
  CUDAVector<uint8_t> code5_table_alt_;
  CUDAVector<size_t> code5_bs_src_nib0_alt_;
  CUDAVector<size_t> code5_bs_src_nib1_alt_;
  CUDAVector<int> code5_bs_src_stride_nib_alt_;
  CUDAVector<size_t> code5_bs_dst_byte_alt_;
  CUDAVector<int> code5_bs_dst_stride_alt_;
  // Dedicated prefill-only fill metadata (never touched by live LaunchCompactFill)
  CUDAVector<size_t> prefill_bs_src_nib0_;
  CUDAVector<size_t> prefill_bs_src_nib1_;
  CUDAVector<int> prefill_bs_src_stride_nib_;
  CUDAVector<size_t> prefill_bs_dst_byte_;
  CUDAVector<int> prefill_bs_dst_stride_;
  CUDAVector<size_t> prefill_slot_src_byte_;
  CUDAVector<int> prefill_slot_src_stride_;
  CUDAVector<size_t> prefill_slot_dst_byte_;
  CUDAVector<int> prefill_slot_dst_stride_;
  CUDAVector<const uint8_t*> prefill_slot_src_col_ptr_;
  CUDAVector<uint8_t> prefill_slot_src_bit_type_;
  CUDAVector<size_t> prefill_col_src_nib_base_;
  CUDAVector<int> prefill_col_src_stride_nib_;
  CUDAVector<size_t> prefill_ws_dst_byte_;
  CUDAVector<int> prefill_ws_dst_stride_;
  CUDAVector<int> prefill_ws_first_col_;
  CUDAVector<uint8_t> prefill_ws_ndig_;
  /*! \brief global column-major nibble copy of the packed bin matrix
   *  (cuda_plan key colmajor_fill; empty = unavailable, colmajor_pad_ == 0).
   *  Fill metadata for it is stride-1 with base col*colmajor_pad_. */
  CUDAVector<uint8_t> colmajor_bin_;
  size_t colmajor_pad_ = 0;
  /*! \brief colmajor_direct engaged: the row data has no row-major matrix; colmajor_bin_ (compact regime) or
   *  full_view_ (mask regime) is the one device copy of the bin matrix, built from the Dataset's columns */
  bool colmajor_direct_ = false;
  /*! \brief colmajor_direct: the mask regime (full view resident, no store, no per-tree compact view) */
  bool view_mask_ = false;
  /*! \brief colmajor_direct: the compact view of every column, in the row-major layout */
  CUDAVector<uint8_t> full_view_;
  /*! \brief whether the current tree read the full view (BuildCompactView resets it) */
  bool full_view_used_ = false;
  /*! \brief whether the compact regime fit at the last ChooseViewRegime */
  bool compact_fits_ = false;
  /*! \brief feature_fraction clamped to (0, 1] as the views use it */
  double ViewFraction() const;
  /*! \brief columns a tree samples at the current feature_fraction (an upper bound: round(F x ff) features) */
  size_t SampledColumns() const;
  /*! \brief device bytes the compact regime needs (see ChooseViewRegime) */
  struct CompactRegimeBytes {
    size_t store = 0;
    size_t view = 0;
    size_t column_view = 0;
    size_t total() const { return store + view + column_view; }
  };
  CompactRegimeBytes CompactRegimeNeed(bool one_byte_split_view) const;
  /*! \brief device bytes the views hold now (freed before a regime change builds the other layout) */
  size_t HeldViewBytes() const;
  /*! \brief enter the compact regime: release the full view, upload the column-major store; why goes to the log */
  void EnterCompactRegime(const char* why);
  /*! \brief enter the mask regime: release the store and the compact views, fill the full view from the Dataset's
   *  columns; why goes to the log */
  void EnterMaskRegime(const char* why);
  /*! \brief fill full_view_ from the resident store (compact regime) */
  void FillFullViewFromStore();
  /*! \brief fill full_view_ from the Dataset's columns, a staging chunk of columns at a time (no store) */
  void FillFullViewFromColumns();
  /*! \brief the compact layout of every column (the row-major matrix's) */
  CompactLayout FullLayout() const;
  /*! \brief fused root histogram (cuda_plan key fused_root_hist): request for the next fill, whether this tree's
   *  fill produced the scratch (and in which format), the scratch (num_total_bin_ int64 or int32 entries) and the
   *  fused fill's per-tree metadata (first local bin of each slot's two columns, then each local bin's position). */
  bool fused_root_requested_ = false;
  bool fused_root_code_view_only_ = false;
  bool fused_root_request_16bit_ = false;
  bool fused_root_ready_ = false;
  bool fused_root_bits16_ = false;
  /*! \brief cuda_plan key pair_code5: whether the live compact buffer holds this tree's code view, written by the
   *  fused fill instead of the nibble view (code5_row_words_ 32-bit words per row); cleared when EnsureNibbleView
   *  writes the nibble view over it or the next fill rewrites the live buffer */
  bool code5_valid_ = false;
  bool code5_allowed_ = true;
  int code5_row_words_ = 0;
  /*! \brief cuda_plan key pair_code_wide: the code width (bits per joint cell) the live code view was written at
   *  (5, 6 or kCodeRadix (pair_code_radix), never anything else: Code5RowWords divides by Code5CodesPerWord; 5 and meaningless while code5_valid_
   *  is false) */
  int code5_bits_ = 5;
  /*! \brief the live nibble view was not written by this tree's fused fill (it wrote the code view instead):
   *  EnsureNibbleView writes it with the plain tiled fill from nibble_pending_src_ and the code fill's own byte-slot
   *  tables code5_bs_* (nibble_pending_slots_ slots, on nibble_pending_stream_). Only the code fill of the live
   *  buffer writes those tables, and it resets this state first, so they are always the pending view's. */
  bool nibble_pending_ = false;
  int nibble_pending_slots_ = 0;
  const uint8_t* nibble_pending_src_ = nullptr;
  cudaStream_t nibble_pending_stream_ = nullptr;
  /*! \brief the live nibble view for a kernel about to read it (materialized first if pending) */
  uint8_t* NibbleViewData() {
    EnsureNibbleView();
    return compact_data_uint8_t_.RawData();
  }
  CUDAVector<uint8_t> code5_table_;
  CUDAVector<size_t> code5_bs_src_nib0_;
  CUDAVector<size_t> code5_bs_src_nib1_;
  CUDAVector<int> code5_bs_src_stride_nib_;
  CUDAVector<size_t> code5_bs_dst_byte_;
  CUDAVector<int> code5_bs_dst_stride_;
  CUDAVector<hist_t> fused_root_scratch_;
  CUDAVector<int> fused_root_meta_;
  void LaunchApplyFusedRootHistogram(const CUDAHybridPairDescriptor* pair_descs);
  /*! \brief L2 persistence carve-out (cuda_plan key l2_policy; 0 = inactive) */
  size_t l2_carveout_bytes_ = 0;
  size_t l2_max_window_bytes_ = 0;
  size_t l2_persist_budget_ = 0;
  bool skip_grad_l2_pin_ = false;
  bool l2_limit_attempted_ = false;
  /*! \brief pinned staging for async metadata uploads (grown on demand) */
  void* prefill_pinned_ = nullptr;
  size_t prefill_pinned_bytes_ = 0;
  /*! \brief cuda_plan key async_tree_start: kept host copies of this tree's function-local metadata uploads */
  TreeStartUploads tree_start_uploads_;
  /*! \brief number of columns in the compact view (sum across partitions) */
  int num_compact_columns_;
  /*! \brief max compact cols per partition (sets block_dim_x for compact launches) */
  int max_num_compact_cols_per_partition_;

  /*! \brief whether compact view is active for current tree */
  bool use_compact_view_;
  /*! \brief packing codec of the active compact view (see pack_codecs.hpp) */
  PackCodecId compact_codec_ = PackCodecId::kNibble4;
  /*! \brief codec-fill metadata: per compact column source nibble base/stride,
   *  per destination word slot placement (see CUDAFillCompactCodecKernel) */
  CUDAVector<size_t> cuda_col_src_nib_base_;
  CUDAVector<int> cuda_col_src_stride_nib_;
  CUDAVector<size_t> cuda_ws_dst_byte_;
  CUDAVector<int> cuda_ws_dst_stride_;
  CUDAVector<int> cuda_ws_first_col_;
  CUDAVector<uint8_t> cuda_ws_ndig_;
  /*! \brief host copies of the compact layout (source column per slot and the
   *  row-major-in-partition placement), kept so the tree learner's per-tree
   *  column-view build can gather from the ~10x smaller compact matrix instead
   *  of re-reading the full bin matrix (see CompactViewSource*) */
  std::vector<int> compact_src_cols_host_;
  std::vector<size_t> compact_slot_byte_host_;
  std::vector<int> compact_slot_stride_host_;
  std::vector<int> compact_slot_col_host_;
  /*! \brief compact matrix is 4-bit packed (set iff the row data is packed) */
  bool compact_is_4bit_ = false;
  /*! \brief prefix over partitions of packed compact per-row byte widths (4-bit mode) */
  CUDAVector<int> compact_packed_partition_byte_offsets_;
  /*! \brief per destination-byte-slot metadata of the 4-bit compact fill kernel
   *  (source nibble bases of the byte's two columns, per-row nibble stride,
   *  destination byte base/stride) */
  CUDAVector<size_t> cuda_bs_src_nib0_;
  CUDAVector<size_t> cuda_bs_src_nib1_;
  CUDAVector<int> cuda_bs_src_stride_nib_;
  CUDAVector<size_t> cuda_bs_dst_byte_;
  CUDAVector<int> cuda_bs_dst_stride_;
  /*! \brief column_hist_offsets for compact view (length num_compact_columns+1);
   *  on the nibble view followed by the pair-joint layout (see BuildCompactView) */
  CUDAVector<uint32_t> compact_column_hist_offsets_;
  /*! \brief largest per-partition joint table of the pair_hist construct (cells), 0 when not built */
  int compact_pair_joint_max_ = 0;
  /*! \brief all partitions' joint tables together (cells), 0 when not built */
  int compact_pair_joint_total_ = 0;
  /*! \brief cuda_plan key pair_code5_flat_table: per-tree precomputed marginal descriptors for whole-row code-word
   *  pair-joint epilogue */
  CUDAVector<PairJointMarginalDesc> compact_pair_marginal_descs_;
  int compact_pair_num_marginals_ = 0;
  /*! \brief whether this tree's nibble compact view is row-interleaved, and its row width in bytes */
  bool compact_row_interleave_ = false;
  int compact_row_bytes_ = 0;
  /*! \brief partition_hist_offsets for compact view: [0, total_compact_bins] */
  CUDAVector<uint32_t> compact_partition_hist_offsets_;
  /*! \brief partition column offsets for compact view: [0, num_compact_columns] */
  CUDAVector<int> compact_feature_partition_column_index_offsets_;
  /*! \brief per-slot precomputed src/dst metadata for the new fill kernel. */
  CUDAVector<size_t> cuda_slot_src_byte_;
  CUDAVector<int> cuda_slot_src_stride_;
  CUDAVector<size_t> cuda_slot_dst_byte_;
  CUDAVector<int> cuda_slot_dst_stride_;
  CUDAVector<const uint8_t*> cuda_slot_src_col_ptr_;
  CUDAVector<uint8_t> cuda_slot_src_bit_type_;
  /*! \brief resident original 8-bit/nibble column-major pointers from CUDAColumnData (empty when unavailable) */
  std::vector<const uint8_t*> dense_8bit_col_ptrs_;
  std::vector<uint8_t> dense_8bit_col_bit_types_;
  /*! \brief indices of feature whose histograms need to be fixed */
  CUDAVector<int> cuda_need_fix_histogram_features_;
  /*! \brief aligned number of bins of the features whose histograms need to be fixed */
  CUDAVector<uint32_t> cuda_need_fix_histogram_features_num_bin_aligned_;
  /*! \brief histogram buffer used in histogram subtraction with different number of bits for histogram bins */
  CUDAVector<hist_t> hist_buffer_for_num_bit_change_;
  /*! \brief per-tree interleaved (gradient, hessian) pairs (see GHInterleaveEnabled);
   *  filled by BeforeTrain, consumed by the non-quantized dense construct kernels */
  CUDAVector<float2> cuda_gradients_hessians_;
  // nonquant_deterministic: the tree's integer power-of-two exponents S_g, S_h (read by the construct), their
  // inverse powers of two (double, read by the convert) and the max |g|, |h| bit patterns they come
  // from (order-free atomicMax)
  CUDAVector<int> nq_scale_;
  CUDAVector<double> nq_inv_scale_;
  CUDAVector<uint32_t> nq_absmax_bits_;
  // cuda_plan key nonquant_fixed_prescale: per-tree pre-scaled (grad, hess) fixed-point int64 pairs (lazily resized
  // to num_data_ only when fixed-point nonquant is active)
  CUDAVector<longlong2> cuda_nonquant_fixed_gh_;
  bool nq_fixed_prescale_valid_ = false;
  bool nq_fixed_prescale_oom_warned_ = false;
  bool nq_fixed_prescale_diag_logged_ = false;
  // Multi-plane fixed-point state for non-quantized vector-leaf batched level construct:
  // entries [0..T-1] are per-target gradient scales/prescaled arrays; entry [T] is plane-0 hessian.
  CUDAVector<uint32_t> nq_vec_absmax_bits_;
  CUDAVector<int> nq_vec_scale_;
  CUDAVector<double> nq_vec_inv_scale_;
  CUDAVector<int64_t> cuda_nq_vec_fixed_g_;
  bool nq_vec_fixed_valid_ = false;
  bool nq_vec_prescale_valid_ = false;
  // set while the batched construct launches its fixed-point instantiation: the kernel applies the exponents,
  // and the launch sites pass the fixed table's dynamic shared memory
  bool nq_fixed_launch_ = false;
  // set by the batched launcher when the fixed-point kernel (not a deterministic or count arm) built the level: the
  // only case whose words the convert may rewrite
  bool nq_fixed_kernel_launched_ = false;
  // the device gives a block the fixed-point table (InitNonquantFixed); otherwise scalar nonquantized training
  // uses the deterministic classic loop for every layout (NonquantClassicFallback)
  bool nq_fixed_supported_ = true;
  bool nccl_active_ = false;
  // non-quantized histograms from the deterministic constructs (NonquantDet): nonquant_deterministic, or the
  // nonquant_hist_cost rule's choice (DecideNonquantHistograms)
  bool nonquant_ordered_ = false;
  int max_depth_ = -1;
  /*! \brief resolves whether original 8-bit CUDAColumnData columns can serve the 8-bit compact fill */
  void InitDense8BitColPtrs(const Dataset* train_data);
  /*! \brief initializes direct per-column sub-byte (1/2/4/8-bit) GPU histogram state when active */
  void InitSubByteDirect(const Dataset* train_data, const TrainingShareStates* share_state);
  bool subbyte_col_direct_ = false;
  int sb_num_columns_ = 0;
  CUDAVector<const uint8_t*> d_sb_col_ptrs_;
  CUDAVector<uint8_t> d_sb_col_bt_;
  CUDAVector<uint32_t> d_sb_col_hist_off_;
  CUDAVector<uint32_t> d_sb_col_num_bin_;
  /*! \brief resolves the non-quantized construct and storage layout after InitNonquantFixed */
  void DecideNonquantHistograms();
  // widest partition's bin count and per-instance dynamic shared-memory opt-in records (NqBatchedSmem),
  // cleared on InitNonquantFixed so context resets never see stale process-wide opt-in entries
  uint32_t nq_max_partition_bins_ = 0;
  std::vector<std::pair<const void*, size_t>> nq_smem_set_;
  size_t quant_dense_dyn_smem_bytes_ = 0;
  /*! \brief whether cuda_gradients_hessians_ holds this tree's gradients */
  bool gh_interleave_valid_ = false;

  // CUDA memory, held by other object

  /*! \brief gradients on CUDA */
  const score_t* cuda_gradients_;
  /*! \brief hessians on CUDA */
  const score_t* cuda_hessians_;

  /*! \brief GPU device index */
  const int gpu_device_id_;
  /*! \brief use double precision histogram per block */
  const bool gpu_use_dp_;
  /*! \brief whether to use quantized gradients */
  const bool use_quantized_grad_;
  /*! \brief the number of bins to quantized gradients */
  int num_grad_quant_bins_;
};

}  // namespace Falcata

#endif  // USE_CUDA
#endif  // FALCATA_SRC_TREELEARNER_CUDA_CUDA_HISTOGRAM_CONSTRUCTOR_HPP_
