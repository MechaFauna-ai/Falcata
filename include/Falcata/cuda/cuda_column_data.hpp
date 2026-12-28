/*!
 * Copyright (c) 2021-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2021-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifndef FALCATA_INCLUDE_FALCATA_CUDA_CUDA_COLUMN_DATA_HPP_
#define FALCATA_INCLUDE_FALCATA_CUDA_CUDA_COLUMN_DATA_HPP_

#ifdef USE_CUDA

#include <Falcata/bin.h>
#include <Falcata/config.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#include <Falcata/cuda/cuda_lazy_vector.hpp>

namespace Falcata {

/*! \brief Column encoding for the device readers.
 *
 * 8, 16 and 32 are one value per row. This one is two rows per byte: row i
 * lives in byte i >> 1, in the low nibble when i is even and the high nibble
 * when it is odd. It is what a max_bin <= 16 dataset arrives as, and keeping it
 * halves every per-column structure on the device.
 *
 * Distinct from the `bit_type = 4` a CUDAHybridApplyDescriptor carries, which
 * addresses the histogram constructor's packed MATRIX -- one nibble per row at
 * a fixed shift, rows a stride apart. Same width, different addressing.
 */
/*!
 * \brief Compressed sparse per-column GPU encoding for unbundled SparseBin columns.
 *
 * Buffer layout (8-byte header + sorted non-default entries, zero dense num_data allocation):
 *   bytes [0..4):                          uint32_t nnz
 *   bytes [4..8):                          uint32_t reserved (0)
 *   bytes [8..8 + nnz*4):                  uint32_t row_indices[nnz] (strictly ascending)
 *   bytes [8 + nnz*4 .. + nnz*sizeof(T)):  BIN_TYPE bin_values[nnz]  (T = uint8/16/32)
 *
 * Absent rows evaluate to 0 (the feature's most-frequent bin in SparseBin encoding).
 */
constexpr uint8_t kSparse8ColumnBitType = 20;
constexpr uint8_t kSparse16ColumnBitType = 21;
constexpr uint8_t kSparse32ColumnBitType = 22;

inline bool IsSparseColumnBitType(uint8_t bit_type) {
  return bit_type == kSparse8ColumnBitType ||
         bit_type == kSparse16ColumnBitType ||
         bit_type == kSparse32ColumnBitType;
}

#ifdef __CUDACC__
template <typename BIN_TYPE>
__device__ __forceinline__ uint32_t ReadCUDASparseColumnBin(const uint8_t* __restrict__ ptr,
                                                            const data_size_t row) {
  const uint32_t nnz = __ldg(reinterpret_cast<const uint32_t*>(ptr));
  if (nnz == 0u) return 0u;
  const uint32_t* rows = reinterpret_cast<const uint32_t*>(ptr + 8);
  const uint32_t target = static_cast<uint32_t>(row);
  uint32_t lo = 0u;
  uint32_t hi = nnz;
  while (lo < hi) {
    const uint32_t mid = lo + ((hi - lo) >> 1);
    const uint32_t r = __ldg(rows + mid);
    if (r < target) {
      lo = mid + 1u;
    } else {
      hi = mid;
    }
  }
  if (lo < nnz && __ldg(rows + lo) == target) {
    const BIN_TYPE* vals = reinterpret_cast<const BIN_TYPE*>(
        ptr + 8 + static_cast<size_t>(nnz) * sizeof(uint32_t));
    return static_cast<uint32_t>(__ldg(vals + lo));
  }
  return 0u;
}

__device__ __forceinline__ uint32_t ReadCUDASparseColumnBinByType(
    const uint8_t* __restrict__ ptr, const uint8_t bit_type, const data_size_t row) {
  if (bit_type == kSparse8ColumnBitType) {
    return ReadCUDASparseColumnBin<uint8_t>(ptr, row);
  } else if (bit_type == kSparse16ColumnBitType) {
    return ReadCUDASparseColumnBin<uint16_t>(ptr, row);
  } else {
    return ReadCUDASparseColumnBin<uint32_t>(ptr, row);
  }
}

template <typename BIN_TYPE>
struct CUDASparseColumnReader {
  const uint8_t* ptr;
  __device__ __forceinline__ uint32_t operator[](const data_size_t i) const {
    return ReadCUDASparseColumnBin<BIN_TYPE>(ptr, i);
  }
};
#endif  // __CUDACC__

constexpr uint8_t kNibbleColumnBitType = 5;

/*! \brief 1-bit column-major packed encoding: 8 rows per byte, row r at bit (r & 7) of byte (r >> 3). */
constexpr uint8_t kBit1ColumnBitType = 10;

/*! \brief 2-bit column-major packed encoding: 4 rows per byte, row r at bits [(r & 3)*2 .. +1] of byte (r >> 2). */
constexpr uint8_t kBit2ColumnBitType = 11;

#ifdef __CUDACC__
__device__ __forceinline__ uint32_t ReadSubByteColumnBin(const uint8_t* ptr, uint8_t bit_type, data_size_t row) {
  if (bit_type == kBit1ColumnBitType) {
    return static_cast<uint32_t>((ptr[row >> 3] >> (row & 7)) & 0x1u);
  }
  if (bit_type == kBit2ColumnBitType) {
    return static_cast<uint32_t>((ptr[row >> 2] >> ((row & 3) << 1)) & 0x3u);
  }
  return static_cast<uint32_t>((ptr[row >> 1] >> ((row & 1) << 2)) & 0xfu);
}
#endif

/*!
 * \brief Width code of a per-tree packed-view column read as one BYTE of an 8-bit row-major matrix: column c's
 * bin for row r is packed_column_data(c)[r * packed_column_stride(c)]. The 8-bit counterpart of the
 * descriptor `bit_type = 4` (a nibble of the packed matrix): it lets the batched apply and the out-of-bag
 * traversal read the split column straight from the histogram constructor's compact (or full) 8-bit row
 * matrix instead of a per-tree column-major gather of every sampled column (cuda_plan key split_packed_read8).
 */
constexpr uint8_t kStrided8ColumnBitType = 6;

// CUDAColumnData skips its per-column device copies (the tree learner uses a
// compact view per tree) once the dense columns would exceed this many bytes.
// Dataset::Construct page-locks the host bins only at or below it.
constexpr size_t kCUDAPerColumnMaxBytes = static_cast<size_t>(8) * 1024 * 1024 * 1024;

class CUDAColumnData {
 public:
  CUDAColumnData(const data_size_t num_data, const int gpu_device_id);

  ~CUDAColumnData();

  /*!
   * \brief Initialize per-column device views from host bin data.
   * \param allow_zero_copy_host_alias When true on a coherent unified-memory GPU (CUDADeviceSharesHostMemory),
   *        dense 8/16/32-bit columns that are >= HostHugePageBytes() and huge-page-aligned are
   *        borrowed zero-copy instead of copied to device memory. Dataset::CreateCUDAColumnData()
   *        disables this by default under zerocopy_cols:auto on Jetson AGX Thor (ats_bandwidth_cliff).
   *        The caller MUST guarantee that borrowed host buffers remain immutable and outlive this
   *        CUDAColumnData and any views created via InitViewOf().
   */
  void Init(const int num_columns,
            const std::vector<const void*>& column_data,
            const std::vector<BinIterator*>& column_bin_iterator,
            const std::vector<uint8_t>& column_bit_type,
            const std::vector<uint32_t>& feature_max_bin,
            const std::vector<uint32_t>& feature_min_bin,
            const std::vector<uint32_t>& feature_offset,
            const std::vector<uint32_t>& feature_most_freq_bin,
            const std::vector<uint32_t>& feature_default_bin,
            const std::vector<uint8_t>& feature_missing_is_zero,
            const std::vector<uint8_t>& feature_missing_is_na,
            const std::vector<uint8_t>& feature_mfb_is_zero,
            const std::vector<uint8_t>& feature_mfb_is_na,
            const std::vector<int>& feature_to_column,
            bool allow_zero_copy_host_alias = false);

  /*!
   * \brief Make this object a second view of source's columns (cuda_plan key forest_batched): the same column
   *        buffers (not copied; source and any host buffers source borrowed via allow_zero_copy_host_alias must
   *        outlive this view) with a pointer table, bit types and compact or packed per-tree view of its own, so
   *        a learner growing a tree alongside others installs its per-tree view here without touching the view
   *        source publishes. Call on a freshly constructed object.
   */
  void InitViewOf(const CUDAColumnData* source);

  const uint8_t* GetColumnData(const int column_index) const {
    // Return what is PUBLISHED for this column, which is what
    // column_bit_type(column_index) describes. While a per-tree compact view is
    // active (SetCompactColumnView), a gathered dense column's published buffer
    // is its compact byte-per-row slot and its bit type is 8 -- the original
    // buffer may be nibble-packed, so handing it out here would let a caller
    // read nibbles with a byte kernel. Sparse-encoded columns and columns the
    // view does not cover keep their original buffer AND original bit type.
    // In the skip-allocation path data_by_column_[c] is null, so the view is
    // also the only valid pointer there.
    if (!column_is_sparse(column_index) && !compact_column_host_view_.empty()) {
      const uint8_t* view_ptr = compact_column_host_view_[column_index];
      if (view_ptr != nullptr || init_skipped_per_column_alloc_) {
        return view_ptr;
      }
    }
    return OriginalColumnPointer(column_index);
  }

  /*! \brief The original device buffer of a column (the view source's for a view made by InitViewOf; nullptr where
   *  the per-column allocation was skipped) */
  uint8_t* OriginalColumnPointer(const int column_index) const {
    if (view_source_ != nullptr) {
      return view_source_->OriginalColumnPointer(column_index);
    }
    const std::unique_ptr<CUDAVector<uint8_t>>& buffer = data_by_column_[column_index];
    return buffer ? reinterpret_cast<uint8_t*>(buffer->RawData()) : nullptr;
  }

  /*! \brief Whether this column's bins came from a sparse bin iterator rather
   *  than a dense buffer. Such a column stores 0 for every row at the feature's
   *  most-frequent bin, while the row-wise matrix stores that bin's real index
   *  -- so its bytes are NOT interchangeable with the row-data-derived compact
   *  view the split-apply kernels otherwise read. */
  bool column_is_sparse(const int column_index) const {
    return column_index < static_cast<int>(column_is_sparse_.size()) &&
           column_is_sparse_[column_index] != 0;
  }

  /*! \brief Set before Init: keep sparse columns as (row, value) pairs instead of one value per row. */
  void set_compress_sparse_columns(bool compress) { compress_sparse_columns_ = compress; }

  bool has_compressed_sparse_columns() const { return has_compressed_sparse_columns_; }

  size_t sparse_device_bytes() const { return sparse_device_bytes_; }

  void CopySubrow(const CUDAColumnData* full_set, const data_size_t* used_indices, const data_size_t num_used_indices);

  uint8_t* const* cuda_data_by_column() const { return cuda_data_by_column_.RawData(); }

  /*! \brief Persistent 4-slot pinned-host staging ring + reusable device scratch for
   *  CUDATree::LaunchAddPredictionToScoreKernel (cuda_plan key oob_node_table): eliminates
   *  steady-state per-tree cudaMalloc/cudaFree, pageable H2D copies, and host waits across
   *  numerical, categorical, and vector-leaf validation/OOB scoring (the 4 pinned host slots let
   *  back-to-back async scoring passes queue onto stream 0 without waiting for earlier H2D DMAs).
   *  Lazily allocated and geometrically grown on demand, and cleanly released in ~CUDAColumnData(). */
  struct ScoreNodeStaging {
    static constexpr int kNumSlots = 4;

    ScoreNodeStaging() = default;
    ScoreNodeStaging(const ScoreNodeStaging&) = delete;
    ScoreNodeStaging& operator=(const ScoreNodeStaging&) = delete;
    ~ScoreNodeStaging() { Release(); }

    uint8_t* AcquireHostSlot(size_t bytes, int gpu_device_id, int* out_slot, bool* out_pinned);
    uint8_t* UploadSlotToDevice(int slot_idx, size_t bytes, bool pinned, cudaStream_t stream = nullptr);
    void Release();

    uint8_t* host_slots[kNumSlots] = {nullptr, nullptr, nullptr, nullptr};
    size_t host_caps[kNumSlots] = {0, 0, 0, 0};
    bool host_pinned[kNumSlots] = {false, false, false, false};
    cudaEvent_t events[kNumSlots] = {nullptr, nullptr, nullptr, nullptr};
    bool event_pending[kNumSlots] = {false, false, false, false};
    int next_slot = 0;
    CUDAVector<uint8_t> device_scratch;
    std::mutex mutex;
    int device_id = -1;
    bool any_allocated = false;
    bool used_custom_stream = false;
  };

  ScoreNodeStaging* score_node_staging() const { return &score_node_staging_; }

  uint32_t feature_min_bin(const int feature_index) const { return feature_min_bin_[feature_index]; }

  uint32_t feature_max_bin(const int feature_index) const { return feature_max_bin_[feature_index]; }

  uint32_t feature_offset(const int feature_index) const { return feature_offset_[feature_index]; }

  uint32_t feature_most_freq_bin(const int feature_index) const { return feature_most_freq_bin_[feature_index]; }

  uint32_t feature_default_bin(const int feature_index) const { return feature_default_bin_[feature_index]; }

  uint8_t feature_missing_is_zero(const int feature_index) const { return feature_missing_is_zero_[feature_index]; }

  uint8_t feature_missing_is_na(const int feature_index) const { return feature_missing_is_na_[feature_index]; }

  uint8_t feature_mfb_is_zero(const int feature_index) const { return feature_mfb_is_zero_[feature_index]; }

  uint8_t feature_mfb_is_na(const int feature_index) const { return feature_mfb_is_na_[feature_index]; }

  const uint32_t* cuda_feature_min_bin() const { return cuda_feature_min_bin_.RawData(); }

  const uint32_t* cuda_feature_max_bin() const { return cuda_feature_max_bin_.RawData(); }

  const uint32_t* cuda_feature_offset() const { return cuda_feature_offset_.RawData(); }

  const uint32_t* cuda_feature_most_freq_bin() const { return cuda_feature_most_freq_bin_.RawData(); }

  const uint32_t* cuda_feature_default_bin() const { return cuda_feature_default_bin_.RawData(); }

  // Lazy owned snapshots; stable until metadata replacement or destruction.
  const uint8_t* cuda_feature_missing_is_zero() const { return cuda_feature_missing_is_zero_.Get(); }

  const uint8_t* cuda_feature_missing_is_na() const { return cuda_feature_missing_is_na_.Get(); }

  const uint8_t* cuda_feature_mfb_is_zero() const { return cuda_feature_mfb_is_zero_.Get(); }

  const uint8_t* cuda_feature_mfb_is_na() const { return cuda_feature_mfb_is_na_.Get(); }

  const int* cuda_feature_to_column() const { return cuda_feature_to_column_.RawData(); }

  const uint8_t* cuda_column_bit_type() const { return cuda_column_bit_type_.RawData(); }

  int feature_to_column(const int feature_index) const { return feature_to_column_[feature_index]; }

  uint8_t column_bit_type(const int column_index) const { return column_bit_type_[column_index]; }

  uint8_t original_column_bit_type(const int column_index) const {
    return original_column_bit_type_[column_index];
  }

  // ===== Per-tree compact column view =====
  // Set a compact column buffer for sampled features. Updates data_by_column_[c]
  // pointers for sampled features to point into compact_buf at strided offsets;
  // re-uploads cuda_data_by_column_. Non-sampled features get nullptr.
  // Compact layout: compact_buf[slot * num_data + r]; slot = compact index assigned
  // by the caller via column_to_compact_slot[c] (-1 if not in sample).
  void SetCompactColumnView(const std::vector<int>& column_to_compact_slot,
                            void* compact_buf,
                            size_t bytes_per_col,
                            cudaStream_t stream = nullptr);

  // Restore the GPU pointer table to the original per-column allocations.
  // Any consumer that reads columns the CURRENT tree did not sample -- tree
  // traversal over an older tree, above all -- must run against this view: a
  // per-tree compact view leaves non-sampled columns null and repoints sampled
  // ones at a scratch buffer the next tree overwrites.
  void RestoreOriginalColumnView();

  /*! \brief Whether the pointer table currently holds the original per-column
   *  allocations rather than a per-tree compact view. */
  bool original_column_view_active() const { return original_column_view_active_; }

  /*! \brief Whether original per-column buffers exist at all. They are skipped
   *  when they would not fit (see init_skipped_per_column_alloc_), and then only
   *  the per-tree compact views ever exist. */
  bool has_original_column_view() const { return !init_skipped_per_column_alloc_; }

  int gpu_device_id() const { return gpu_device_id_; }

  data_size_t num_data() const { return num_data_; }

  int num_columns() const { return num_columns_; }

  /*! \brief Number of dense columns aliased zero-copy directly to host THP bin memory on coherent UMA GPUs. */
  int num_aliased_host_columns() const { return num_aliased_host_columns_; }

  /*! \brief True when this object was populated via CopySubrow() (reusable subset buffer target). */
  bool is_copy_subrow_target() const { return copy_subrow_initialized_; }

  /*! \brief True when at least one live InitViewOf() view currently references this object
   *  (tracks InitViewOf() views only, not raw non-owning pointers). */
  bool has_active_views() const { return active_view_count_->load(std::memory_order_acquire) > 0; }

  /*! \brief Record that a raw non-owning pointer to this object was handed out via Dataset::cuda_column_data(). */
  void mark_pointer_handed_out() const { pointer_handed_out_.store(true, std::memory_order_release); }

  /*! \brief True when any external consumer (raw pointer handed out or active InitViewOf() view) may reference
   *  this object, requiring retirement rather than immediate destruction on replacement. */
  bool has_external_consumers() const {
    return pointer_handed_out_.load(std::memory_order_acquire) || has_active_views();
  }

  /*! \brief True when this CopySubrow target can be reused in-place for a gather from full_set of
   *  num_used_indices rows without reallocating buffers over an external consumer (handed-out raw
   *  pointer or active InitViewOf view) or violating column layout / allocation-mode compatibility.
   *  Unobserved targets (has_external_consumers() == false) may grow in-place via ResizeWhenCopySubrow().
   *  Note: in-place reuse preserves backing allocations, not prior row contents. */
  bool CanReuseForCopySubrow(const CUDAColumnData* full_set, data_size_t num_used_indices) const {
    return copy_subrow_initialized_ &&
           full_set != nullptr &&
           gpu_device_id_ == full_set->gpu_device_id_ &&
           num_columns_ == full_set->num_columns_ &&
           init_skipped_per_column_alloc_ == full_set->init_skipped_per_column_alloc_ &&
           (num_used_indices <= cur_subset_buffer_size_ || !has_external_consumers()) &&
           original_column_bit_type_ == full_set->original_column_bit_type_ &&
           column_is_sparse_ == full_set->column_is_sparse_;
  }

  static constexpr data_size_t kThorAtsStageMinRows = 4000000;
  static constexpr size_t kThorAtsStageMinBytes = size_t{24} << 20;
  static constexpr size_t kThorAtsStageMinBufBytes = size_t{48} << 20;

  /*! \brief True when a dense column upload on Jetson AGX Thor (ats_bandwidth_cliff) should stage
   *  through a >= 48 MiB cudaHostAllocDefault buffer to avoid unpinned H2D traffic and clear Thor's
   *  persistent ATS bandwidth cliff. 4M rows is a conservative cutoff: on Thor, unified_memory:on
   *  beats unified_memory:off by 11-17% at 1M x 200, 2M x 100 and 3M x 28, whereas >= 4M rows and
   *  >= 24 MiB dense columns (4M x 8 through 10M x 28) gain 1.13x-1.59x with Thor ATS mitigation
   *  (non-aliased columns + forced staging) over unmitigated master. */
  static bool ShouldForceThorAtsStage(bool ats_bandwidth_cliff,
                                      bool shares_host_memory,
                                      data_size_t num_data,
                                      size_t total_dense_bytes) {
    return ats_bandwidth_cliff &&
           shares_host_memory &&
           num_data >= kThorAtsStageMinRows &&
           total_dense_bytes >= kThorAtsStageMinBytes;
  }

  /*! \brief True when a dense host column buffer meets size and alignment eligibility for zero-copy
   *  GPU aliasing on a coherent UMA host (buffer length >= runtime huge_page_bytes and base pointer
   *  aligned to huge_page_bytes, matching CHAllocator / AllocatePinnedHost huge-page allocations).
   *  Excludes 4-bit columns because colmajor_direct random-gathers directly from CUDAColumnData inside
   *  hot histogram kernels where cudaMalloc (~3.23 Grd/s) beats ATS THP (~2.98 Grd/s) by ~8-10% on Thor. */
  static bool CanAliasHostColumn(const void* ptr, uint8_t bit_type, data_size_t num_data, size_t huge_page_bytes) {
    if (ptr == nullptr || huge_page_bytes == 0 || num_data <= 0) {
      return false;
    }
    if (bit_type != 8 && bit_type != 16 && bit_type != 32) {
      return false;
    }
    const size_t bytes = (static_cast<size_t>(num_data) * static_cast<size_t>(bit_type) + 7) / 8;
    return bytes >= huge_page_bytes && (reinterpret_cast<uintptr_t>(ptr) % huge_page_bytes) == 0;
  }

  /*! \brief Whether the published pointer table can serve reads of this column.
   *  False for a column the current tree did not sample, and for every column
   *  while a nibble-packed view is published (the plain readers cannot decode
   *  it). */
  bool ColumnAvailableInCurrentView(const int column_index) const {
    if (original_column_view_active_) {
      return true;
    }
    if (packed_column_view_active_) {
      return false;
    }
    return column_index >= 0 && column_index < static_cast<int>(compact_column_host_view_.size()) &&
           compact_column_host_view_[column_index] != nullptr;
  }

  /*! \brief Bumped on every change of the published pointer table, so callers
   *  that cache an installed view can tell when someone else replaced it. */
  uint64_t column_view_generation() const { return column_view_generation_; }

  // ===== Per-tree packed compact column view =====
  // Register the histogram constructor's 4-bit packed compact matrix as this
  // tree's column source. Dense columns serve bit_type 4: column c's bin for
  // row r is
  //   (packed_column_data(c)[r * packed_column_stride(c)] >> packed_column_shift(c)) & 0xf.
  // Sparse-encoded columns cannot be served from the row matrix (their own
  // buffer spells the most-frequent bin as 0 where the matrix carries the real
  // index, and the descriptor decision fields assume the former), so they are
  // pointed at their own materialized buffer at their real width
  // (packed_column_bit_type 8/16/32, plain row indexing).
  // Only the batched apply path (CUDAHybridApplyDescriptor / HybridLoadBin)
  // reads this view; callers needing a plain per-column buffer must first
  // re-register one via SetCompactColumnView (see the tree learner's lazy
  // classic fallback). Also nulls compact_column_host_view_ so a stale
  // GetColumnData pointer can never be consumed silently.
  void SetCompactPackedColumnView(const std::vector<int>& column_to_compact_slot,
                                  const uint8_t* packed_buf,
                                  const std::vector<size_t>& slot_base_byte,
                                  const std::vector<int>& slot_row_stride,
                                  const std::vector<uint8_t>& slot_shift,
                                  const uint8_t* colmajor_buf = nullptr,
                                  size_t colmajor_pad = 0,
                                  bool source_is_8bit = false);

  bool packed_column_view_active() const { return packed_column_view_active_; }

  const uint8_t* packed_column_data(const int column_index) const {
    return packed_column_ptr_[column_index];
  }

  int packed_column_stride(const int column_index) const {
    return packed_column_stride_[column_index];
  }

  uint8_t packed_column_shift(const int column_index) const {
    return packed_column_shift_[column_index];
  }

  uint8_t packed_column_bit_type(const int column_index) const {
    return packed_column_bit_type_[column_index];
  }

  // Device copies of the packed per-column descriptors, for kernels that
  // traverse the packed view directly (the out-of-bag score update under
  // bagging). Uploaded lazily; a stale generation re-uploads, so the tables
  // always describe the currently registered view.
  void EnsurePackedViewOnDevice();

  const uint8_t* const* cuda_packed_column_ptr() const {
    return cuda_packed_column_ptr_.RawDataReadOnly();
  }
  const int* cuda_packed_column_stride() const {
    return cuda_packed_column_stride_.RawDataReadOnly();
  }
  const uint8_t* cuda_packed_column_shift() const {
    return cuda_packed_column_shift_.RawDataReadOnly();
  }
  const uint8_t* cuda_packed_column_bit_type() const {
    return cuda_packed_column_bit_type_.RawDataReadOnly();
  }

  // Skip per-column allocation in Init? Used when caller will provide compact view.
  bool init_skipped_per_column_alloc_ = false;

 private:
  template <bool IS_SPARSE, bool IS_4BIT, typename BIN_TYPE>
  void InitOneColumnData(const void* in_column_data, BinIterator* bin_iterator, CUDAVector<uint8_t>* out_column_data_pointer);

  /*! \brief Upload a 1-, 2-, or 4-bit packed column without expanding it. */
  void InitOneSubByteColumnData(const void* in_column_data, uint8_t bits_per_val,
                                CUDAVector<uint8_t>* out_column_data_pointer);

  /*! \brief Upload a nibble-packed column without expanding it. */
  void InitOneNibbleColumnData(const void* in_column_data, CUDAVector<uint8_t>* out_column_data_pointer);

  template <typename BIN_TYPE>
  void InitOneSparseColumnData(BinIterator* bin_iterator,
                               CUDAVector<uint8_t>* out_column_data_pointer,
                               uint8_t* out_bit_type,
                               size_t* out_device_bytes,
                               bool* out_compressed);

  bool TryInitDenseColumnBatches(const std::vector<const void*>& column_data,
                                 const std::vector<uint8_t>& alias_host);

  void LaunchCopySubrowKernel(uint8_t* const* in_cuda_data_by_column);

  void InitColumnMetaInfo();
  void InitMissingFlagSnapshots();

  void ResizeWhenCopySubrow(const data_size_t num_used_indices);

  /*! \brief The original buffer of every column (OriginalColumnPointer) */
  std::vector<uint8_t*> OriginalColumnPointers() const {
    std::vector<uint8_t*> pointers(static_cast<size_t>(num_columns_), nullptr);
    for (int c = 0; c < num_columns_; ++c) {
      pointers[c] = OriginalColumnPointer(c);
    }
    return pointers;
  }

  std::vector<uint8_t*> GetDataByColumnPointers(const std::vector<std::unique_ptr<CUDAVector<uint8_t>>>& data_by_column) const {
    std::vector<uint8_t*> data_by_column_pointers(data_by_column.size(), nullptr);
    for (size_t i = 0; i < data_by_column.size(); ++i) {
      // unique_ptr can be null when init_skipped_per_column_alloc_ is set —
      // those slots are filled later by SetCompactColumnView().
      if (data_by_column[i]) {
        data_by_column_pointers[i] = reinterpret_cast<uint8_t*>(data_by_column[i]->RawData());
      }
    }
    return data_by_column_pointers;
  }

  /*! \brief InitViewOf: the object whose column buffers this view reads (nullptr: this object owns them) */
  const CUDAColumnData* view_source_ = nullptr;
  /*! \brief Shared atomic counter of live InitViewOf() views referencing this object (independent lifetime
   *  so destroying a view after its source never dereferences freed source memory). */
  std::shared_ptr<std::atomic<int>> active_view_count_ = std::make_shared<std::atomic<int>>(0);
  /*! \brief Handle to view_source_->active_view_count_ held only by InitViewOf() views. */
  std::shared_ptr<std::atomic<int>> source_view_count_;
  /*! \brief True once Dataset::cuda_column_data() has returned a raw pointer to this object. */
  mutable std::atomic<bool> pointer_handed_out_{false};
  int gpu_device_id_;
  int num_threads_;
  data_size_t num_data_;
  int num_columns_;
  int num_aliased_host_columns_ = 0;
  // Encoding of what is PUBLISHED in cuda_data_by_column_ right now; a compact
  // view swaps it to 8 for the columns it gathers.
  std::vector<uint8_t> column_bit_type_;
  // Encoding of the original per-column buffers, restored with them.
  std::vector<uint8_t> original_column_bit_type_;
  /*! \brief per column: bins came from a sparse bin iterator (see column_is_sparse) */
  std::vector<uint8_t> column_is_sparse_;
  bool compress_sparse_columns_ = false;
  bool has_compressed_sparse_columns_ = false;
  size_t sparse_device_bytes_ = 0;
  /*! \brief True once CopySubrow() has performed its initial subset buffer allocation. */
  bool copy_subrow_initialized_ = false;
  std::vector<uint32_t> feature_min_bin_;
  std::vector<uint32_t> feature_max_bin_;
  std::vector<uint32_t> feature_offset_;
  std::vector<uint32_t> feature_most_freq_bin_;
  std::vector<uint32_t> feature_default_bin_;
  std::vector<uint8_t> feature_missing_is_zero_;
  std::vector<uint8_t> feature_missing_is_na_;
  std::vector<uint8_t> feature_mfb_is_zero_;
  std::vector<uint8_t> feature_mfb_is_na_;
  CUDAVector<uint8_t*> cuda_data_by_column_;
  std::vector<int> feature_to_column_;
  // Owns the bytes behind the column views created by the batched upload.
  std::vector<std::unique_ptr<CUDAVector<uint8_t>>> dense_column_batches_;
  std::vector<std::unique_ptr<CUDAVector<uint8_t>>> data_by_column_;
  // Host mirror of the per-column device pointers when init_skipped_per_column_alloc_
  // is set: each entry points into the per-tree compact buffer (slot * num_data),
  // or nullptr for non-sampled columns. Populated by SetCompactColumnView so that
  // GetColumnData has a valid host-readable device pointer for the split column.
  std::vector<uint8_t*> compact_column_host_view_;
  // Per-tree packed compact view (see SetCompactPackedColumnView): host-side
  // per-column device base pointer / per-row byte stride / nibble shift. Only
  // consumed host-side when building batched apply descriptors.
  bool packed_column_view_active_ = false;
  // True while cuda_data_by_column_ holds the original per-column allocations.
  bool original_column_view_active_ = false;
  uint64_t column_view_generation_ = 0;

  // Process-wide monotonic generation prevents pointer-reuse ABA if a CUDAColumnData is destroyed and reconstructed at the same address.
  static uint64_t NextColumnViewGeneration() {
    static std::atomic<uint64_t> counter{0};
    return counter.fetch_add(1, std::memory_order_relaxed) + 1;
  }
  std::vector<const uint8_t*> packed_column_ptr_;
  std::vector<int> packed_column_stride_;
  std::vector<uint8_t> packed_column_shift_;
  // 4 for a dense column read as row-matrix nibbles; kStrided8ColumnBitType
  // for a dense column read as one byte of an 8-bit row matrix
  // (split_packed_read8); kNibbleColumnBitType for a dense column read from the
  // column-major nibble store of the bin matrix (colmajor_split); the column's
  // real bit type (8/16/32) for a sparse column served from its own buffer.
  std::vector<uint8_t> packed_column_bit_type_;
  // Device mirrors of the four vectors above (see EnsurePackedViewOnDevice);
  // valid while packed_view_device_generation_ == column_view_generation_.
  CUDAVector<const uint8_t*> cuda_packed_column_ptr_;
  CUDAVector<int> cuda_packed_column_stride_;
  CUDAVector<uint8_t> cuda_packed_column_shift_;
  CUDAVector<uint8_t> cuda_packed_column_bit_type_;
  uint64_t packed_view_device_generation_ = 0;

  mutable ScoreNodeStaging score_node_staging_;
  CUDAVector<uint8_t> cuda_column_bit_type_;
  CUDAVector<uint32_t> cuda_feature_min_bin_;
  CUDAVector<uint32_t> cuda_feature_max_bin_;
  CUDAVector<uint32_t> cuda_feature_offset_;
  CUDAVector<uint32_t> cuda_feature_most_freq_bin_;
  CUDAVector<uint32_t> cuda_feature_default_bin_;
  CUDALazyVector<uint8_t> cuda_feature_missing_is_zero_;
  CUDALazyVector<uint8_t> cuda_feature_missing_is_na_;
  CUDALazyVector<uint8_t> cuda_feature_mfb_is_zero_;
  CUDALazyVector<uint8_t> cuda_feature_mfb_is_na_;
  CUDAVector<int> cuda_feature_to_column_;

  // used when bagging with subset
  CUDAVector<data_size_t> cuda_used_indices_;
  data_size_t num_used_indices_;
  data_size_t cur_subset_buffer_size_;
};

template <typename BIN_TYPE>
void LaunchTransposeColumnsToRowPartitioned(
    uint8_t* const* d_col_ptrs,
    const uint8_t* d_col_bit_types,
    data_size_t num_data,
    const std::vector<int>& partition_col_offsets,
    BIN_TYPE* d_out,
    int row_stride = 0);  // > 0: dense_vec_narrow's padded row stride (single partition, zero-filled padding)

void LaunchTransposeColumnsToRowPacked4Bit(
    uint8_t* const* d_col_ptrs,
    const uint8_t* d_col_bit_types,
    data_size_t num_data,
    const std::vector<int>& partition_col_offsets,
    const std::vector<int>& packed_byte_offsets,
    uint8_t* d_out);

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_INCLUDE_FALCATA_CUDA_CUDA_COLUMN_DATA_HPP_
