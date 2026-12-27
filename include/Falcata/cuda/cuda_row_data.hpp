/*!
 * Copyright (c) 2021-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2021-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifndef FALCATA_INCLUDE_FALCATA_CUDA_CUDA_ROW_DATA_HPP_
#define FALCATA_INCLUDE_FALCATA_CUDA_CUDA_ROW_DATA_HPP_

#ifdef USE_CUDA

#include <Falcata/bin.h>
#include <Falcata/config.h>
#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/dataset.h>
#include <Falcata/train_share_states.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <cstdint>
#include <vector>

#define COPY_SUBROW_BLOCK_SIZE_ROW_DATA (1024)

#if CUDART_VERSION == 10000
#define DP_SHARED_HIST_SIZE (5176)
#else
#define DP_SHARED_HIST_SIZE (6144)
#endif
#define SP_SHARED_HIST_SIZE (DP_SHARED_HIST_SIZE * 2)

namespace Falcata {

/*! \brief Non-fatally verify and raise cudaFuncAttributeMaxDynamicSharedMemorySize on the quantized dense dynamic
 *  construct kernels for \p bit_type (8/16/32) on the active device. Clears any CUDA error and returns false if the
 *  driver rejects the requested size so CUDARowData can fall back to the 48 KB default shared-memory table. */
bool TryEnsureQuantDenseDynSharedMemory(uint8_t bit_type, size_t smem_bytes);

/*! \brief Static shared-memory footprint (bytes) of the non-quantized fixed-point histogram construct kernels. */
size_t NonquantFixedStaticSharedBytes();

class CUDARowData {
 public:
  CUDARowData(const Dataset* train_data,
              const TrainingShareStates* train_share_state,
              const int gpu_device_id,
              const bool gpu_use_dp);

  ~CUDARowData();

  void Init(const Dataset* train_data,
            TrainingShareStates* train_share_state);

  void CopySubrow(const CUDARowData* full_set, const data_size_t* used_indices, const data_size_t num_used_indices);

  void CopySubcol(const CUDARowData* full_set, const std::vector<int8_t>& is_feature_used, const Dataset* train_data);

  void CopySubrowAndSubcol(const CUDARowData* full_set, const data_size_t* used_indices,
    const data_size_t num_used_indices, const std::vector<bool>& is_feature_used, const Dataset* train_data);

  template <typename BIN_TYPE>
  const BIN_TYPE* GetBin() const;

  template <typename PTR_TYPE>
  const PTR_TYPE* GetPartitionPtr() const;

  template <typename PTR_TYPE>
  const PTR_TYPE* GetRowPtr() const;

  int NumLargeBinPartition() const { return static_cast<int>(large_bin_partitions_.size()); }

  int num_feature_partitions() const { return num_feature_partitions_; }

  int max_num_column_per_partition() const { return max_num_column_per_partition_; }

  bool is_sparse() const { return is_sparse_; }

  uint8_t bit_type() const { return bit_type_; }

  /*! \brief whether cuda_data_uint8_t_ stores two bin values per byte (see
   *  InitDense4BitData for the layout invariant); bit_type() stays 8 */
  bool is_4bit_packed() const { return is_4bit_packed_; }

  /*! \brief whether Init() populated dense row data via on-device GPU transpose from CUDAColumnData */
  bool used_device_transpose() const { return used_device_transpose_; }

  /*! \brief prefix over partitions of the packed per-row byte widths
   *  (ceil(num_columns_in_partition / 2)); only valid when is_4bit_packed() */
  const int* cuda_packed_partition_byte_offsets() const { return cuda_packed_partition_byte_offsets_.RawData(); }

  const std::vector<int>& host_packed_partition_byte_offsets() const { return packed_partition_byte_offsets_; }

  uint8_t row_ptr_bit_type() const { return row_ptr_bit_type_; }

  const int* cuda_feature_partition_column_index_offsets() const { return cuda_feature_partition_column_index_offsets_.RawData(); }

  const uint32_t* cuda_column_hist_offsets() const { return cuda_column_hist_offsets_.RawData(); }

  const uint32_t* cuda_partition_hist_offsets() const { return cuda_partition_hist_offsets_.RawData(); }

  int shared_hist_size() const { return shared_hist_size_; }

  /*! \brief cuda_plan key dense_wide_hist / dense_wide_hist_96k: the 16-bit slot count the quantized dense construct
   *  kernels' dynamic shared histogram (quant_hist_slots() / 2 packed int32 bins) is sized for: shared_hist_size_ (1x),
   *  2x it (48 KB default dynamic limit), or 4x/8x it (opt-in dynamic shared memory, dense_wide_hist_dynamic()). */
  int quant_hist_slots() const { return quant_hist_slots_; }
  bool dense_wide_hist() const { return quant_hist_slots_ != shared_hist_size_; }
  bool dense_wide_hist_dynamic() const { return quant_hist_slots_ > shared_hist_size_ * 2; }

  /*! \brief cuda_plan key dense_vec_narrow: padded per-row byte stride (4, 8, 16, or 32) for single-partition narrow
   *  8-bit quantized dense row data; 0 when unpadded (row stride == partition column count) */
  int dense_row_stride() const { return dense_row_stride_; }
  int dense_partition_row_stride(int p) const {
    return dense_row_stride_ > 0 ? dense_row_stride_ :
      (feature_partition_column_index_offsets_[p + 1] - feature_partition_column_index_offsets_[p]);
  }
  /*! \brief Set the training config's feature_fraction before Init so dense_vec_narrow padding and single-partition
   *  merging only engage when feature_fraction >= 1.0 (feature-sampled runs use compact/masked paths instead). */
  void SetFeatureFraction(const double feature_fraction) { feature_fraction_ = feature_fraction; }

  // Host-side accessors for the CompactView path in CUDAHistogramConstructor.
  const std::vector<int>& host_feature_partition_column_index_offsets() const { return feature_partition_column_index_offsets_; }
  const std::vector<uint32_t>& host_column_hist_offsets() const { return column_hist_offsets_; }
  const std::vector<uint32_t>& host_partition_hist_offsets() const { return partition_hist_offsets_; }
  data_size_t num_data() const { return num_data_; }
  // Compatibility accessors: row data has no host-mapped representation.
  bool is_data_host_mapped() const { return false; }
  const uint8_t* host_partitioned_data_uint8_t() const { return nullptr; }

  // --- colmajor_direct: the Dataset's 4-bit columns are the source of the device copy; no row-major matrix ---
  /*! \brief Ask Init to leave the 4-bit packed row-major matrix off the device when the Dataset's columns can
   *  serve instead (fast row data, dense non-multi-val groups, every column stored as 4 or 8 bits). The caller then
   *  builds its views from the columns (UploadDense4BitColumnsColMajor) and serves every row-major read itself.
   *  Call before Init. */
  void RequestDense4BitColumnsOnly(bool columns_only) { request_columns_only_ = columns_only; }
  /*! \brief whether Init left the 4-bit row-major matrix off the device; GetBin is fatal then */
  bool dense_4bit_columns_only() const { return dense_4bit_columns_only_; }
  /*! \brief whether Init left the row-major matrix off the device because 1-bit/2-bit sub-byte
   *  columns are served directly from CUDAColumnData (zero duplicate row-major VRAM). */
  bool subbyte_columns_only() const { return subbyte_columns_only_; }
  /*! \brief device bytes of the 4-bit packed row-major layout (packed row widths x rows) */
  size_t dense_4bit_bytes() const {
    return packed_partition_byte_offsets_.empty() ? 0 :
      static_cast<size_t>(packed_partition_byte_offsets_.back()) * static_cast<size_t>(num_data_);
  }
  /*! \brief bytes of one column in the column-major nibble layout: (num_data + 1) / 2 */
  size_t colmajor_column_bytes() const { return (static_cast<size_t>(num_data_) + 1) / 2; }
  /*! \brief Copy columns [col_begin, col_end) of the Dataset to device memory dst in the column-major nibble layout
   *  (column c is the colmajor_column_bytes() run at dst + (c - col_begin) * colmajor_column_bytes(), even row in
   *  the low nibble): the bytes of the Dataset's 4-bit column buffers; 8-bit columns are nibble-packed on the way.
   *  The nibble past the last row (odd row counts) is left as the Dataset has it. Only when
   *  dense_4bit_columns_only(). column_stride (0: colmajor_column_bytes()) is the distance between the columns'
   *  starts, at least colmajor_column_bytes(); the bytes between a column's end and the next start are zero
   *  where the columns are gathered on the host, and left unwritten where a column is copied straight. */
  void UploadDense4BitColumnsColMajor(uint8_t* dst, int col_begin, int col_end, size_t column_stride = 0) const;
  /*! \brief FALCATA_VERIFY=1: fatal unless device holds every column in that layout (pad nibbles zero), the
   *  columns column_stride bytes apart (0: colmajor_column_bytes()) */
  void VerifyDense4BitColMajor(const uint8_t* device, size_t column_stride = 0) const;
  /*! \brief FALCATA_VERIFY=1: fatal unless device holds exactly the 4-bit row-major matrix Init would have built
   *  (the host pack of the same columns); what names it in the log */
  void VerifyDense4BitRowMajor(const uint8_t* device, const char* what) const;

 private:
  void DivideCUDAFeatureGroups(const Dataset* train_data, TrainingShareStates* share_state);
  /*! \brief one division of the dense columns into feature partitions of at most max_num_bin_per_partition bins
   *  and column_cap columns (the host vectors; the device copies are made by the caller); returns the partition
   *  count */
  int DivideCUDAFeatureGroupsWithCap(const Dataset* train_data, const std::vector<uint32_t>& column_hist_offsets,
                                     const uint32_t max_num_bin_per_partition, const int column_cap);

  /*! \brief Initialize the dense row-wise data. Prefers the fast build directly from
   *  the Dataset's column bins (FALCATA_FAST_ROWDATA, default on); host_data (the
   *  row-wise multi-val bin) may be nullptr when Dataset::GetShareStates skipped its build. */
  template <typename BIN_TYPE>
  void InitDenseData(const Dataset* train_data, const BIN_TYPE* host_data, CUDAVector<BIN_TYPE>* cuda_data);

  /*! \brief Initialize the dense row-wise data in 4-bit packed form (two bin
   *  values per byte; every column has <= 16 bins). See the implementation for
   *  the per-partition alignment invariant. */
  void InitDense4BitData(const Dataset* train_data, const uint8_t* host_data);

  /*! \brief Return train_data's CUDAColumnData if all dense columns can be transposed on this GPU, else nullptr. */
  const CUDAColumnData* TryGetColumnDataForDeviceTranspose(
      const Dataset* train_data,
      const std::vector<uint8_t>& column_bit_types,
      int num_total_columns) const;

  /*! \brief Packed variant of BuildDensePartitionedFromColumns: writes nibbles. */
  void BuildDensePacked4BitFromColumns(const std::vector<const void*>& column_data,
    const std::vector<uint8_t>& column_bit_types, uint8_t* out_data) const;

  /*! \brief Init's colmajor_direct branch: record the columns and leave the row-major matrix off the device;
   *  false (build it now) when the columns do not qualify */
  bool InitDense4BitColumnsOnly(const Dataset* train_data);

  /*! \brief Pack an 8-bit partitioned row-major buffer into the 4-bit layout. */
  void Pack4BitFromPartitioned(const uint8_t* unpacked, uint8_t* packed) const;

  /*! \brief Collect the raw per-column bin data in multi-val column order.
   *  Returns false (fast build not applicable) on multi-val or sparse groups. */
  bool CollectDenseColumnData(const Dataset* train_data,
    std::vector<const void*>* column_data,
    std::vector<uint8_t>* column_bit_types) const;

  /*! \brief Build the partitioned row-major buffer directly from column bins
   *  with a cache-tiled parallel transpose, bypassing the host multi-val bin. */
  template <typename BIN_TYPE>
  void BuildDensePartitionedFromColumns(const std::vector<const void*>& column_data,
    const std::vector<uint8_t>& column_bit_types, BIN_TYPE* out_data) const;

  template <typename BIN_TYPE>
  void GetDenseDataPartitioned(const BIN_TYPE* row_wise_data, std::vector<BIN_TYPE>* partitioned_data);

  // In-place version: writes into a pre-sized buffer (e.g. a host-pinned vector).
  template <typename BIN_TYPE>
  void GetDenseDataPartitionedToBuffer(const BIN_TYPE* row_wise_data, BIN_TYPE* out_data);

  template <typename BIN_TYPE, typename ROW_PTR_TYPE>
  void GetSparseDataPartitioned(const BIN_TYPE* row_wise_data,
    const ROW_PTR_TYPE* row_ptr,
    std::vector<std::vector<BIN_TYPE>>* partitioned_data,
    std::vector<std::vector<ROW_PTR_TYPE>>* partitioned_row_ptr,
    std::vector<ROW_PTR_TYPE>* partition_ptr);

  template <typename BIN_TYPE, typename ROW_PTR_TYPE>
  void InitSparseData(const BIN_TYPE* host_data,
                      const ROW_PTR_TYPE* host_row_ptr,
                      CUDAVector<BIN_TYPE>* cuda_data,
                      CUDAVector<ROW_PTR_TYPE>* cuda_row_ptr,
                      CUDAVector<ROW_PTR_TYPE>* cuda_partition_ptr);

  /*! \brief number of threads to use */
  int num_threads_;
  /*! \brief number of training data */
  data_size_t num_data_;
  /*! \brief number of bins of all features */
  int num_total_bin_;
  /*! \brief number of feature groups in dataset */
  int num_feature_group_;
  /*! \brief number of features in dataset */
  int num_feature_;
  /*! \brief number of bits used to store each bin value */
  uint8_t bit_type_;
  /*! \brief number of bits used to store each row pointer value */
  uint8_t row_ptr_bit_type_;
  /*! \brief is sparse row wise data */
  bool is_sparse_;
  /*! \brief cuda_data_uint8_t_ stores two bin values per byte (all columns <= 16 bins) */
  bool is_4bit_packed_ = false;
  /*! \brief prefix over partitions of packed per-row byte widths (size P+1) */
  std::vector<int> packed_partition_byte_offsets_;
  /*! \brief start column index of each feature partition */
  std::vector<int> feature_partition_column_index_offsets_;
  /*! \brief histogram offset of each column */
  std::vector<uint32_t> column_hist_offsets_;
  /*! \brief hisotgram offset of each partition */
  std::vector<uint32_t> partition_hist_offsets_;
  /*! \brief maximum number of columns among all feature partitions */
  int max_num_column_per_partition_;
  /*! \brief number of partitions */
  int num_feature_partitions_;
  /*! \brief used when bagging with subset, number of used indices */
  data_size_t num_used_indices_;
  /*! \brief CUDA device ID */
  int gpu_device_id_;
  /*! \brief index of partitions with large bins that its histogram cannot fit into shared memory, each large bin partition contains a single column */
  std::vector<int> large_bin_partitions_;
  /*! \brief index of partitions with small bins */
  std::vector<int> small_bin_partitions_;
  /*! \brief shared memory size used by histogram */
  int shared_hist_size_;
  /*! \brief see quant_hist_slots() */
  int quant_hist_slots_ = 0;
  /*! \brief see dense_row_stride() */
  int dense_row_stride_ = 0;
  /*! \brief training feature_fraction (see SetFeatureFraction) */
  double feature_fraction_ = 1.0;
  /*! \brief whether to use double precision in histograms per block */
  bool gpu_use_dp_;
  /*! \brief colmajor_direct: Init may leave the 4-bit row-major matrix off the device */
  bool request_columns_only_ = false;
  /*! \brief the 4-bit row-major matrix is not on the device (see dense_4bit_columns_only()) */
  bool dense_4bit_columns_only_ = false;
  /*! \brief sub-byte 1-bit/2-bit column-direct mode: no row-major matrix allocated on device */
  bool subbyte_columns_only_ = false;
  /*! \brief whether Init() used on-device GPU transpose from CUDAColumnData */
  bool used_device_transpose_ = false;
  /*! \brief the Dataset's column buffers (host) the views are built from */
  std::vector<const void*> dense_column_data_;
  std::vector<uint8_t> dense_column_bit_types_;

  // CUDA memory

  /*! \brief row-wise data stored in CUDA, 8 bits */
  CUDAVector<uint8_t> cuda_data_uint8_t_;
  /*! \brief row-wise data stored in CUDA, 16 bits */
  CUDAVector<uint16_t> cuda_data_uint16_t_;
  /*! \brief row-wise data stored in CUDA, 32 bits */
  CUDAVector<uint32_t> cuda_data_uint32_t_;
  /*! \brief row pointer stored in CUDA, 16 bits */
  CUDAVector<uint16_t> cuda_row_ptr_uint16_t_;
  /*! \brief row pointer stored in CUDA, 32 bits */
  CUDAVector<uint32_t> cuda_row_ptr_uint32_t_;
  /*! \brief row pointer stored in CUDA, 64 bits */
  CUDAVector<uint64_t> cuda_row_ptr_uint64_t_;
  /*! \brief partition bin offsets, 16 bits */
  CUDAVector<uint16_t> cuda_partition_ptr_uint16_t_;
  /*! \brief partition bin offsets, 32 bits */
  CUDAVector<uint32_t> cuda_partition_ptr_uint32_t_;
  /*! \brief partition bin offsets, 64 bits */
  CUDAVector<uint64_t> cuda_partition_ptr_uint64_t_;
  /*! \brief start column index of each feature partition */
  CUDAVector<int> cuda_feature_partition_column_index_offsets_;
  /*! \brief prefix over partitions of packed per-row byte widths (4-bit mode) */
  CUDAVector<int> cuda_packed_partition_byte_offsets_;
  /*! \brief histogram offset of each column */
  CUDAVector<uint32_t> cuda_column_hist_offsets_;
  /*! \brief hisotgram offset of each partition */
  CUDAVector<uint32_t> cuda_partition_hist_offsets_;
};

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_INCLUDE_FALCATA_CUDA_CUDA_ROW_DATA_HPP_
