/*!
 * Copyright (c) 2021-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2021-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_row_data.hpp>
#include <Falcata/falcata_plan.h>
#include <Falcata/utils/threading.h>

#include <cstdio>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace Falcata {

namespace {

bool FastRowDataEnabled() {
  return FalcataPlan::Get().fast_rowdata;
}

bool FastRowDataVerifyEnabled() {
  return FalcataVerifyEnabled();
}

bool RowData4BitEnabled() {
  return FalcataPlan::Get().rowdata_4bit;
}

bool RowData4BitVerifyEnabled() {
  return FalcataVerifyEnabled();
}

bool IsEnvFlagOne(const char* name) {
  const char* val = std::getenv(name);
  return val != nullptr && std::strcmp(val, "1") == 0;
}

int QueryDeviceOptInSharedMemBytes(const int gpu_device_id) {
  int device = gpu_device_id;
  if (device < 0) {
    if (cudaGetDevice(&device) != cudaSuccess) {
      cudaGetLastError();
      device = 0;
    }
  }
  int opt_in_bytes = 0;
  if (cudaDeviceGetAttribute(&opt_in_bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) != cudaSuccess) {
    cudaGetLastError();
    opt_in_bytes = 0;
  }
  return opt_in_bytes;
}

// cuda_plan key dense_vec_narrow: row padding + streaming sub-warp gathers pay when the unpadded narrow 8-bit row
// matrix exceeds the GPU's L2 cache (random-row gathers spill to DRAM, where 32B sector splits cost up to 1.88x);
// L2-resident matrices (e.g. fraud 8.3 MB, covtype EFB 7.5 MB) keep the unpadded 2D kernel.
int DenseVecNarrowPaddedStride(const int num_cols) {
  return num_cols <= 4 ? 4 : (num_cols <= 8 ? 8 : (num_cols <= 16 ? 16 : 32));
}

bool DenseVecNarrowSpillsL2(const int gpu_device_id, const data_size_t num_data, const int num_cols) {
  const char* force = std::getenv("FALCATA_TEST_FORCE_DENSE_VEC_NARROW");
  if (force != nullptr && force[0] == '1') {
    return true;
  }
  int l2_bytes = 0;
  const int dev = gpu_device_id < 0 ? 0 : gpu_device_id;
  if (cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, dev) != cudaSuccess || l2_bytes <= 0) {
    return false;
  }
  return static_cast<uint64_t>(num_data) * static_cast<uint64_t>(num_cols) > static_cast<uint64_t>(l2_bytes);
}

// Keep generous training headroom before padding row stride (matching EnsureCompactColumnBuffer / ChooseViewRegime).
bool DenseVecNarrowFitsVRAM(const data_size_t num_data, const int num_cols) {
  if (num_data <= 0 || num_cols <= 0) {
    return false;
  }
  const size_t padded_bytes =
    static_cast<size_t>(num_data) * static_cast<size_t>(DenseVecNarrowPaddedStride(num_cols));
  size_t free_bytes = 0, total_bytes = 0;
  if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
    return false;
  }
  const int64_t cap_mib = FalcataDebug().vramfree_mib;
  if (cap_mib >= 0) {
    free_bytes = std::min(free_bytes, static_cast<size_t>(cap_mib) << 20);
  }
  const size_t headroom = std::max<size_t>(512ULL << 20, total_bytes / 8);
  return free_bytes > headroom && padded_bytes < free_bytes - headroom;
}

// Shape-specialized construct prototype: for low-bin, many-feature
// data (e.g. numerai ~6 bins/feature) the 504-column-per-partition cap forces
// block_dim_y = NUM_THREADS_PER_BLOCK / max_col_per_part = 1, i.e. every column
// thread walks one row at a time with no row-level ILP to hide the scattered bin
// read. Lowering the cap regroups columns into more, narrower partitions so
// block_dim_y rises (504/cap) -- each thread walks that many rows, overlapping
// the dependent bin-read latencies. Integer-atomic accumulation is order-
// invariant, so the histogram sums are BIT-IDENTICAL regardless of the column
// grouping (verified: covtype/numerai/RMSE md5 locks unchanged). Measured ~5-6%
// numerai-example wall / ~8% construct-kernel win; other benchmarks are bin-cap
// bound (few columns per partition already), so the auto-trigger is a no-op there.
//
// The cap comes from the baked plan constant FalcataPlan::construct_column_cap
// (-1 = auto: 252 when the low-bin shape is column-capped, else upstream 504;
// 0<N<504 forces cap N; anything else = 504, the upstream behavior). There is
// no user-reachable override; changing it requires a rebuild.
int ConstructColumnCap() {
  const int v = FalcataPlan::Get().construct_column_cap;
  if (v == -1) {
    return -1;  // auto
  }
  if (v <= 0 || v >= 504) {
    return 504;  // out-of-range -> upstream behavior (kill switch)
  }
  return v;
}

// Read one bin value out of a raw host column (bit type 1/2/4/8/16/32).
inline uint8_t FetchColumnBin(const void* column_data, uint8_t column_bit_type, data_size_t row) {
  if (column_bit_type == 1) {
    const uint8_t* in = reinterpret_cast<const uint8_t*>(column_data);
    return (in[row >> 3] >> (row & 7)) & 0x1;
  } else if (column_bit_type == 2) {
    const uint8_t* in = reinterpret_cast<const uint8_t*>(column_data);
    return (in[row >> 2] >> ((row & 3) << 1)) & 0x3;
  } else if (column_bit_type == 4) {
    const uint8_t* in = reinterpret_cast<const uint8_t*>(column_data);
    return (in[row >> 1] >> ((row & 1) << 2)) & 0xf;
  } else if (column_bit_type == 8) {
    return reinterpret_cast<const uint8_t*>(column_data)[row];
  } else if (column_bit_type == 16) {
    return static_cast<uint8_t>(reinterpret_cast<const uint16_t*>(column_data)[row]);
  } else {
    return static_cast<uint8_t>(reinterpret_cast<const uint32_t*>(column_data)[row]);
  }
}

template <typename BIN_TYPE>
void TransposeColumnTile1Bit(const void* column_data, data_size_t start, data_size_t end,
                             int row_stride, BIN_TYPE* out_data) {
  const uint8_t* in_data = reinterpret_cast<const uint8_t*>(column_data);
  for (data_size_t row = start; row < end; ++row) {
    out_data[static_cast<size_t>(row) * row_stride] =
      static_cast<BIN_TYPE>((in_data[row >> 3] >> (row & 7)) & 0x1);
  }
}

template <typename BIN_TYPE>
void TransposeColumnTile2Bit(const void* column_data, data_size_t start, data_size_t end,
                             int row_stride, BIN_TYPE* out_data) {
  const uint8_t* in_data = reinterpret_cast<const uint8_t*>(column_data);
  for (data_size_t row = start; row < end; ++row) {
    out_data[static_cast<size_t>(row) * row_stride] =
      static_cast<BIN_TYPE>((in_data[row >> 2] >> ((row & 3) << 1)) & 0x3);
  }
}

// Scatter one column's rows [start, end) into its slot of a row-major partition:
// out_data points at (partition base + local column index), row_stride is the
// number of columns in the partition.
template <typename BIN_TYPE, typename COLUMN_TYPE>
void TransposeColumnTile(const void* column_data, data_size_t start, data_size_t end,
                         int row_stride, BIN_TYPE* out_data) {
  const COLUMN_TYPE* in_data = reinterpret_cast<const COLUMN_TYPE*>(column_data);
  for (data_size_t row = start; row < end; ++row) {
    out_data[static_cast<size_t>(row) * row_stride] = static_cast<BIN_TYPE>(in_data[row]);
  }
}

template <typename BIN_TYPE>
void TransposeColumnTile4Bit(const void* column_data, data_size_t start, data_size_t end,
                             int row_stride, BIN_TYPE* out_data) {
  const uint8_t* in_data = reinterpret_cast<const uint8_t*>(column_data);
  for (data_size_t row = start; row < end; ++row) {
    out_data[static_cast<size_t>(row) * row_stride] =
      static_cast<BIN_TYPE>((in_data[row >> 1] >> ((row & 1) << 2)) & 0xf);
  }
}

}  // anonymous namespace

CUDARowData::CUDARowData(const Dataset* train_data,
                         const TrainingShareStates* train_share_state,
                         const int gpu_device_id,
                         const bool gpu_use_dp):
gpu_device_id_(gpu_device_id),
gpu_use_dp_(gpu_use_dp) {
  num_threads_ = OMP_NUM_THREADS();
  num_data_ = train_data->num_data();
  const auto& feature_hist_offsets = train_share_state->feature_hist_offsets();
  if (gpu_use_dp_) {
    shared_hist_size_ = DP_SHARED_HIST_SIZE;
  } else {
    shared_hist_size_ = SP_SHARED_HIST_SIZE;
  }
  if (feature_hist_offsets.empty()) {
    num_total_bin_ = 0;
  } else {
    num_total_bin_ = static_cast<int>(feature_hist_offsets.back());
  }
  num_feature_group_ = train_data->num_feature_groups();
  num_feature_ = train_data->num_features();
  if (gpu_device_id >= 0) {
    SetCUDADevice(gpu_device_id, __FILE__, __LINE__);
  } else {
    SetCUDADevice(0, __FILE__, __LINE__);
  }
}

CUDARowData::~CUDARowData() {}

void CUDARowData::Init(const Dataset* train_data, TrainingShareStates* train_share_state) {
  used_device_transpose_ = false;
  subbyte_columns_only_ = false;
  dense_4bit_columns_only_ = false;
  if (num_feature_ == 0) {
    return;
  }
  bit_type_ = 0;
  size_t total_size = 0;
  const void* host_row_ptr = nullptr;
  row_ptr_bit_type_ = 0;
  const void* host_data = train_share_state->GetRowWiseData(&bit_type_, &total_size, &is_sparse_, &host_row_ptr, &row_ptr_bit_type_);
  if (host_data == nullptr) {
    // Dataset::GetShareStates skipped the host multi-val bin build (FALCATA_FAST_ROWDATA):
    // the row-wise data is known to be dense; recover the bin bit width from the
    // per-column bin counts, exactly as MultiValBin::CreateMultiValDenseBin would.
    const std::vector<uint32_t>& column_hist_offsets = train_share_state->column_hist_offsets();
    uint32_t max_bin_per_column = 0;
    for (size_t i = 0; i + 1 < column_hist_offsets.size(); ++i) {
      max_bin_per_column = std::max(max_bin_per_column, column_hist_offsets[i + 1] - column_hist_offsets[i]);
    }
    is_sparse_ = false;
    bit_type_ = max_bin_per_column <= 256 ? 8 : (max_bin_per_column <= 65536 ? 16 : 32);
  }
  // the feature partitions (after the row-wise data's bit type and sparsity are known: dense_wide_hist reads them)
  DivideCUDAFeatureGroups(train_data, train_share_state);
  // 4-bit packed row data: eligible when the data is dense uint8 and EVERY
  // column fits in <= 16 bins (bin values index the per-column histogram span,
  // so they are < the column's hist-offset delta <= 16, i.e. nibble-sized).
  // Large-bin partitions are impossible under that cap, so the global-memory
  // histogram kernels (which do not unpack) are unreachable.
  is_4bit_packed_ = false;
  uint32_t widest_column_bins = 0;
  {
    const std::vector<uint32_t>& column_hist_offsets = train_share_state->column_hist_offsets();
    for (size_t i = 0; i + 1 < column_hist_offsets.size(); ++i) {
      widest_column_bins = std::max(widest_column_bins, column_hist_offsets[i + 1] - column_hist_offsets[i]);
    }
  }
  if (!is_sparse_ && bit_type_ == 8 && large_bin_partitions_.empty() &&
      num_feature_partitions_ > 0 && RowData4BitEnabled()) {
    is_4bit_packed_ = widest_column_bins <= 16;
  }
  // cuda_plan key dense_vec_narrow: pad single-partition narrow 8-bit quantized dense rows to 4/8/16/32 bytes when the
  // row matrix exceeds the GPU's L2 cache so TX = dense_row_stride / 4 threads per row coalesce into one aligned
  // 4..32B sector load without DRAM sector splits.
  dense_row_stride_ = 0;
  if (FalcataPlan::Get().dense_vec_narrow && FalcataPlan::Get().quant_training &&
      feature_fraction_ >= 1.0 &&
      !is_sparse_ && bit_type_ == 8 && !is_4bit_packed_ && large_bin_partitions_.empty() &&
      num_feature_partitions_ == 1) {
    const int num_cols = feature_partition_column_index_offsets_.back();
    const uint32_t num_bins = partition_hist_offsets_.back();
    if (num_cols >= 1 && num_cols <= 32 && num_bins <= 12288 &&
        DenseVecNarrowSpillsL2(gpu_device_id_, num_data_, num_cols) &&
        DenseVecNarrowFitsVRAM(num_data_, num_cols)) {
      dense_row_stride_ = DenseVecNarrowPaddedStride(num_cols);
    }
  }
  // The row-major device copy is the single largest allocation training makes,
  // and 4-bit packing halves it. The decision is all-or-nothing across the
  // dataset -- one wide column disqualifies every other -- so report it, and
  // report why when it does not engage. Otherwise a dataset that quietly costs
  // twice what it should looks exactly like one that does not.
  if (!is_sparse_) {
    const size_t bytes_per_value_x2 = is_4bit_packed_ ? 1 : (bit_type_ / 4);
    const double gib = dense_row_stride_ > 0
      ? static_cast<double>(num_data_) * dense_row_stride_ / static_cast<double>(1ULL << 30)
      : static_cast<double>(num_data_) * num_feature_ *
        bytes_per_value_x2 / 2.0 / static_cast<double>(1ULL << 30);
    if (is_4bit_packed_) {
      Log::Info("CUDARowData: 4-bit packed row data, %.2f GiB on the device.", gib);
    } else {
      const char* reason = !RowData4BitEnabled()  ? "disabled by cuda_plan (rowdata_4bit=0)"
                         : bit_type_ != 8         ? "a column needs more than 256 bins"
                         : !large_bin_partitions_.empty() ? "large-bin feature partitions present"
                         : num_feature_partitions_ <= 0   ? "no feature partitions"
                         : "the widest column has more than 16 bins";
      Log::Info("CUDARowData: %d-bit row data, %.2f GiB on the device -- not 4-bit packed "
                "because %s (widest column: %u bins). Packing would halve this.",
                static_cast<int>(bit_type_), gib, reason, widest_column_bins);
    }
  }
  if (!is_sparse_) {
    // Sub-byte 1-bit / 2-bit column-direct path: when any dense column uses 1-bit or 2-bit storage
    // and resident per-feature CUDAColumnData is available, skip allocating a duplicate 4-bit/8-bit
    // row-major matrix altogether. Each feature stays packed at its own optimal width (1/2/4/8/16/32 bits)
    // on GPU, enabling mixed-width omics and fitting up to 8x larger matrices in VRAM.
    if (bit_type_ == 8 && large_bin_partitions_.empty() && num_feature_partitions_ > 0 &&
        train_data->device_type() == "cuda") {
      std::vector<const void*> col_ptrs;
      std::vector<uint8_t> col_bts;
      if (CollectDenseColumnData(train_data, &col_ptrs, &col_bts)) {
        int n1 = 0, n2 = 0, n4 = 0, n8p = 0;
        size_t total_col_bytes = 0;
        for (const uint8_t bt : col_bts) {
          if (bt == 1) ++n1;
          else if (bt == 2) ++n2;
          else if (bt == 4) ++n4;
          else ++n8p;
          total_col_bytes += (static_cast<size_t>(num_data_) * static_cast<size_t>(bt) + 7) / 8;
        }
        const int num_total_cols = feature_partition_column_index_offsets_.back();
        if ((n1 > 0 || n2 > 0) &&
            TryGetColumnDataForDeviceTranspose(train_data, col_bts, num_total_cols) != nullptr) {
          subbyte_columns_only_ = true;
          is_4bit_packed_ = false;
          dense_row_stride_ = 0;
          Log::Info("CUDARowData: sub-byte column-direct mode (1-bit=%d, 2-bit=%d, 4-bit=%d, >=8-bit=%d cols), "
                    "0.00 GiB row-major overhead, %.3f GiB resident column VRAM.",
                    n1, n2, n4, n8p, static_cast<double>(total_col_bytes) / static_cast<double>(1ULL << 30));
          return;
        }
      }
    }
    if (is_4bit_packed_) {
      if (!(request_columns_only_ && InitDense4BitColumnsOnly(train_data))) {
        InitDense4BitData(train_data, reinterpret_cast<const uint8_t*>(host_data));
      }
    } else if (bit_type_ == 8) {
      InitDenseData<uint8_t>(train_data, reinterpret_cast<const uint8_t*>(host_data), &cuda_data_uint8_t_);
    } else if (bit_type_ == 16) {
      InitDenseData<uint16_t>(train_data, reinterpret_cast<const uint16_t*>(host_data), &cuda_data_uint16_t_);
    } else if (bit_type_ == 32) {
      InitDenseData<uint32_t>(train_data, reinterpret_cast<const uint32_t*>(host_data), &cuda_data_uint32_t_);
    } else {
      Log::Fatal("Unknown bit type = %d", bit_type_);
    }
  } else if (bit_type_ == 8) {
    if (row_ptr_bit_type_ == 16) {
      InitSparseData<uint8_t, uint16_t>(
        reinterpret_cast<const uint8_t*>(host_data),
        reinterpret_cast<const uint16_t*>(host_row_ptr),
        &cuda_data_uint8_t_,
        &cuda_row_ptr_uint16_t_,
        &cuda_partition_ptr_uint16_t_);
    } else if (row_ptr_bit_type_ == 32) {
      InitSparseData<uint8_t, uint32_t>(
        reinterpret_cast<const uint8_t*>(host_data),
        reinterpret_cast<const uint32_t*>(host_row_ptr),
        &cuda_data_uint8_t_,
        &cuda_row_ptr_uint32_t_,
        &cuda_partition_ptr_uint32_t_);
    } else if (row_ptr_bit_type_ == 64) {
      InitSparseData<uint8_t, uint64_t>(
        reinterpret_cast<const uint8_t*>(host_data),
        reinterpret_cast<const uint64_t*>(host_row_ptr),
        &cuda_data_uint8_t_,
        &cuda_row_ptr_uint64_t_,
        &cuda_partition_ptr_uint64_t_);
    } else {
      Log::Fatal("Unknown data ptr bit type %d", row_ptr_bit_type_);
    }
  } else if (bit_type_ == 16) {
    if (row_ptr_bit_type_ == 16) {
      InitSparseData<uint16_t, uint16_t>(
        reinterpret_cast<const uint16_t*>(host_data),
        reinterpret_cast<const uint16_t*>(host_row_ptr),
        &cuda_data_uint16_t_,
        &cuda_row_ptr_uint16_t_,
        &cuda_partition_ptr_uint16_t_);
    } else if (row_ptr_bit_type_ == 32) {
      InitSparseData<uint16_t, uint32_t>(
        reinterpret_cast<const uint16_t*>(host_data),
        reinterpret_cast<const uint32_t*>(host_row_ptr),
        &cuda_data_uint16_t_,
        &cuda_row_ptr_uint32_t_,
        &cuda_partition_ptr_uint32_t_);
    } else if (row_ptr_bit_type_ == 64) {
      InitSparseData<uint16_t, uint64_t>(
        reinterpret_cast<const uint16_t*>(host_data),
        reinterpret_cast<const uint64_t*>(host_row_ptr),
        &cuda_data_uint16_t_,
        &cuda_row_ptr_uint64_t_,
        &cuda_partition_ptr_uint64_t_);
    } else {
      Log::Fatal("Unknown data ptr bit type %d", row_ptr_bit_type_);
    }
  } else if (bit_type_ == 32) {
    if (row_ptr_bit_type_ == 16) {
      InitSparseData<uint32_t, uint16_t>(
        reinterpret_cast<const uint32_t*>(host_data),
        reinterpret_cast<const uint16_t*>(host_row_ptr),
        &cuda_data_uint32_t_,
        &cuda_row_ptr_uint16_t_,
        &cuda_partition_ptr_uint16_t_);
    } else if (row_ptr_bit_type_ == 32) {
      InitSparseData<uint32_t, uint32_t>(
        reinterpret_cast<const uint32_t*>(host_data),
        reinterpret_cast<const uint32_t*>(host_row_ptr),
        &cuda_data_uint32_t_,
        &cuda_row_ptr_uint32_t_,
        &cuda_partition_ptr_uint32_t_);
    } else if (row_ptr_bit_type_ == 64) {
      InitSparseData<uint32_t, uint64_t>(
        reinterpret_cast<const uint32_t*>(host_data),
        reinterpret_cast<const uint64_t*>(host_row_ptr),
        &cuda_data_uint32_t_,
        &cuda_row_ptr_uint64_t_,
        &cuda_partition_ptr_uint64_t_);
    } else {
      Log::Fatal("Unknown data ptr bit type %d", row_ptr_bit_type_);
    }
  } else {
    Log::Fatal("Unknown bit type = %d", bit_type_);
  }
  SynchronizeCUDADevice(__FILE__, __LINE__);
}

void CUDARowData::DivideCUDAFeatureGroups(const Dataset* train_data, TrainingShareStates* share_state) {
  uint32_t max_num_bin_per_partition = shared_hist_size_ / 2;
  const std::vector<uint32_t>& column_hist_offsets = share_state->column_hist_offsets();
  uint32_t max_bin_per_col = 0;
  for (size_t i = 0; i + 1 < column_hist_offsets.size(); ++i) {
    max_bin_per_col = std::max(max_bin_per_col, column_hist_offsets[i + 1] - column_hist_offsets[i]);
  }
  // On < 100 KiB opt-in SMEM GPUs (e.g. Turing T4 sm_75 at 64 KiB, Volta V100 sm_70 at 96 KiB),
  // SP_SHARED_HIST_SIZE / 2 = 6144 bins requires 96 KiB + static SMEM for the non-quantized 16 B/bin fixed-point
  // histogram table (2 * int64_t), forcing InitNonquantFixed() to fail and fall back to slower float-atomic / classic
  // kernels. When fixed-point construction may be selected, cap non-quantized dense partition bins to fit the device's
  // opt-in SMEM limit (using the exact static SMEM query from NonquantFixedStaticSharedBytes()), unless a single column
  // exceeds the cap (which would both disable fixed-point anyway and push that column onto the global-memory large-bin
  // path). Leaves >= 100 KiB SMs (sm_80/86/89/90/100/120, where 6144 * 16 + static <= 101376) and
  // FALCATA_TEST_FORCE_NONQUANT_64K untouched.
  const FalcataPlan& plan = FalcataPlan::Get();
  if (!plan.quant_training && !is_sparse_ &&
      (plan.nonquant_deterministic || plan.nonquant_hist_cost) &&
      !IsEnvFlagOne("FALCATA_TEST_FORCE_NONQUANT_64K")) {
    int opt_in_bytes = QueryDeviceOptInSharedMemBytes(gpu_device_id_);
    // Testing-only hook (absent from cuda_plan) to exercise the 64 KiB cap path on >= 100 KiB CI GPUs.
    if (IsEnvFlagOne("FALCATA_TEST_SIMULATE_64K_SMEM")) {
      opt_in_bytes = std::min(opt_in_bytes, 64 * 1024);
    }
    constexpr size_t kNqFixedBytesPerBin = 2 * sizeof(int64_t);  // grad + hess nq_fixed_t
    const size_t static_shared = NonquantFixedStaticSharedBytes();
    if (opt_in_bytes > static_cast<int>(static_shared) &&
        static_cast<size_t>(opt_in_bytes) <
            static_cast<size_t>(max_num_bin_per_partition) * kNqFixedBytesPerBin + static_shared) {
      const uint32_t fit_bins =
          static_cast<uint32_t>((static_cast<size_t>(opt_in_bytes) - static_shared) / kNqFixedBytesPerBin);
      // Never cap below a standard 256-bin feature or below the widest column (which would create large-bin partitions).
      if (fit_bins >= 256 && fit_bins < max_num_bin_per_partition && max_bin_per_col <= fit_bins) {
        max_num_bin_per_partition = fit_bins;
      }
    }
  }
  // Shape-specialized column cap (see ConstructColumnCap): 504 upstream, lower
  // for low-bin many-feature data to raise construct block_dim_y. Auto-trigger:
  // QUANT training AND per-column bins are small (<= kLowBinPerCol) AND there are
  // enough columns that the 504 cap would bind (forcing block_dim_y=1).
  // Bit-identical either way. Quant-only because the win is specific to the
  // quantized construct kernel (integer shared atomics over all columns):
  // measured +7% construct on quant numerai, but -2% wall on the NON-quant
  // numerai config, whose 4-bit compact view already skips unused columns and
  // pays for the doubled partition count instead. Explicit construct_column_cap
  // still forces the cap in either mode.
  const int column_cap = [&]() {
    const int cap = ConstructColumnCap();
    if (cap >= 0) {
      return cap;  // explicit plan-constant cap
    }
    if (FalcataPlan::Get().wide_partitions && FalcataPlan::Get().quant_training) {
      // wide partitions (cuda_plan key): let few-bin partitions hold up to
      // 2x504 columns; the discretized construct kernels give each thread a
      // second column. Quant-only (the non-quantized kernels assume <=504).
      return 1008;
    }
    if (!FalcataPlan::Get().quant_training) {
      return 504;  // upstream cap: the lowered cap only wins under quant
    }
    constexpr uint32_t kLowBinPerCol = 32;  // low-bin regime (numerai ~6)
    constexpr int kAutoCap = 252;           // block_dim_y=2; measured sweet spot
    // Would the 504 cap bind? Only if a partition could hold >504 columns without
    // hitting the bin cap first, i.e. 504 * max_bin_per_col <= shared bin cap.
    const bool col_cap_binds = num_feature_ > 504 &&
      static_cast<uint32_t>(504) * max_bin_per_col <= max_num_bin_per_partition;
    return (max_bin_per_col <= kLowBinPerCol && col_cap_binds) ? kAutoCap : 504;
  }();
  int num_partitions = DivideCUDAFeatureGroupsWithCap(train_data, column_hist_offsets, max_num_bin_per_partition, column_cap);
  quant_hist_slots_ = shared_hist_size_;
  // cuda_plan key dense_wide_hist: the quantized dense construct kernels can hold a 2x shared table (48 KB default
  // dynamic limit at the single-precision budget, requiring no opt-in attribute); 8-bit data (widest column > 16 bins:
  // not 4-bit packable) that the standard table splits into several partitions is divided against the 2x table when that
  // gives fewer partitions, of at most 504 columns (one column per construct thread). Dense row data only (the
  // sparse kernels keep their table); quantized training only (the non-quantized kernels' tables are not widened).
  if (FalcataPlan::Get().dense_wide_hist && FalcataPlan::Get().quant_training && !is_sparse_ &&
      max_bin_per_col > 16 && num_partitions > 1) {
    const int standard_max_columns = max_num_column_per_partition_;
    // the 504-thread construct block runs 504 / columns row lanes of one column per thread (the widest partition's
    // columns, see CalcConstructHistogramBatchedKernelDim). The 2x static division is kept only if its block has at
    // least two row lanes and at least as many threads as the standard one: with fewer threads per row sweep the
    // removed partition's per-row chain does not pay for the lost lanes (same binary off vs on: 300 columns at 31
    // bins, 198 x 2 -> 300 x 1 threads, 0.89x; 150 columns at 63 bins bagged, 97 x 5 -> 150 x 3, 0.977x; higgs' 28
    // columns, 24 x 21 -> 28 x 18 = 504 threads, 1.044x)
    const auto block_threads = [](const int columns) {
      const int c = std::max(1, columns);
      return c * std::max(1, 504 / c);
    };
    int best_mult = 1;
    int best_num_partitions = num_partitions;
    {
      const int wide_num_partitions = DivideCUDAFeatureGroupsWithCap(
        train_data, column_hist_offsets, max_num_bin_per_partition * 2, std::min(column_cap, 504));
      const int wide_max_columns = max_num_column_per_partition_;
      // cuda_plan key dense_vec_narrow: a single-partition narrow 8-bit dataset (<= 32 columns, <= 12288 bins) runs
      // the sub-warp TX x {32,64} vectorized kernel (aligned uint32 loads) rather than the 504-thread 2D block, so
      // merging into 1 partition always wins even when wide_max_columns does not evenly divide 504 (e.g. 25..32
      // columns except 28).
      const bool narrow_single_part = FalcataPlan::Get().dense_vec_narrow && feature_fraction_ >= 1.0 &&
        bit_type_ == 8 && large_bin_partitions_.empty() && wide_num_partitions == 1 && wide_max_columns <= 32 &&
        DenseVecNarrowSpillsL2(gpu_device_id_, num_data_, wide_max_columns) &&
        DenseVecNarrowFitsVRAM(num_data_, wide_max_columns);
      if (wide_num_partitions < best_num_partitions &&
          (narrow_single_part ||
           (504 / std::max(1, wide_max_columns) >= 2 &&
            block_threads(wide_max_columns) >= block_threads(standard_max_columns)))) {
        best_mult = 2;
        best_num_partitions = wide_num_partitions;
      }
    }
    // cuda_plan key dense_wide_hist_96k: opt-in dynamic shared memory up to 4x (96 KB, 24576 bins under SP) when the
    // active device gives >= 96 KB opt-in SMEM per block, and 8x (192 KB, 49152 bins under SP) when opt-in >= 196 KB.
    // The batched dynamic kernel launches 2 * 504 threads/block so 1 block/SM keeps ~30-32 warps/SM while reducing
    // partition count; keeping cand_partitions >= 4 preserves partition-axis SM parallelism on narrow few-partition
    // shapes (on Year 4->1 partitions regressed +12.8% steady due to 1 block/SM + smaller L1, whereas on Epsilon
    // 84->21 partitions won -4.1% steady), and 504 / max_columns >= 2 ensures >= 2 row lanes on 504-thread launches
    // and >= 4 on 1008-thread launches.
    if (FalcataPlan::Get().dense_wide_hist_96k && best_num_partitions > 4) {
      const int opt_in_bytes = QueryDeviceOptInSharedMemBytes(gpu_device_id_);
      int device = gpu_device_id_;
      if (device < 0) {
        if (cudaGetDevice(&device) != cudaSuccess) {
          cudaGetLastError();
          device = 0;
        }
      }
      int cc_major = 0;
      int cc_minor = 0;
      if (cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
          cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess) {
        cudaGetLastError();
        cc_major = 0;
        cc_minor = 0;
      }
      // On sm_80 (A100: 108 SMs, 2048 threads/SM, 163 KB opt-in SMEM), the 96 KB 1008-thread dynamic kernel compiles
      // to 64 regs/thread (65536 regs/block = 1 block/SM = 49% occupancy) and halves partition parallelism below SM
      // count, regressing wide dense workloads (e.g. epsilon shallow +7.9%, deep +1.3%) vs the 48 KB 504-thread 2x
      // table (2 blocks/SM). Because A100's 163 KB opt-in already excludes the 196 KB 8x tier, skipping mult == 4
      // keeps A100 on the 2x static tier while leaving sm_89/90/100/120 unchanged.
      const bool skip_4x_on_sm80 = (cc_major == 8 && cc_minor == 0);
      const int dyn_mults[] = {4, 8};
      for (const int mult : dyn_mults) {
        if (skip_4x_on_sm80 && mult == 4) {
          continue;
        }
        const size_t table_bytes =
            static_cast<size_t>(max_num_bin_per_partition) * static_cast<size_t>(mult) * sizeof(int32_t);
        const size_t min_opt_in = mult >= 8 ? table_bytes + 4 * 1024 : table_bytes;
        if (static_cast<size_t>(opt_in_bytes) < min_opt_in) {
          continue;
        }
        const int cand_partitions = DivideCUDAFeatureGroupsWithCap(
          train_data, column_hist_offsets, max_num_bin_per_partition * static_cast<uint32_t>(mult),
          std::min(column_cap, 504));
        const int cand_max_columns = max_num_column_per_partition_;
        if (cand_partitions < best_num_partitions && cand_partitions >= 4 &&
            504 / std::max(1, cand_max_columns) >= 2) {
          uint32_t cand_max_bins = 1;
          for (size_t p = 1; p < partition_hist_offsets_.size(); ++p) {
            cand_max_bins = std::max(cand_max_bins, partition_hist_offsets_[p] - partition_hist_offsets_[p - 1]);
          }
          const size_t cand_smem_bytes =
              ((static_cast<size_t>(cand_max_bins) * sizeof(int32_t)) + 15) & ~static_cast<size_t>(15);
          if (TryEnsureQuantDenseDynSharedMemory(bit_type_, cand_smem_bytes)) {
            best_mult = mult;
            best_num_partitions = cand_partitions;
          }
        }
      }
    }
    if (best_mult == 1) {
      num_partitions = DivideCUDAFeatureGroupsWithCap(train_data, column_hist_offsets, max_num_bin_per_partition, column_cap);
      quant_hist_slots_ = shared_hist_size_;
    } else {
      num_partitions = DivideCUDAFeatureGroupsWithCap(
        train_data, column_hist_offsets, max_num_bin_per_partition * static_cast<uint32_t>(best_mult),
        std::min(column_cap, 504));
      quant_hist_slots_ = shared_hist_size_ * best_mult;
    }
  }
  CHECK_EQ(num_partitions, num_feature_partitions_);

  cuda_feature_partition_column_index_offsets_.InitFromHostVector(feature_partition_column_index_offsets_);
  cuda_column_hist_offsets_.InitFromHostVector(column_hist_offsets_);
  cuda_partition_hist_offsets_.InitFromHostVector(partition_hist_offsets_);

  // Diagnostic-only (perf characterization; behind FALCATA_DEBUG=dump, no
  // behavior change): report the partitioning + binding constraint per benchmark.
  if (FalcataDebug().dump) {
    const uint32_t part_bin_cap = plan.quant_training ? (quant_hist_slots_ / 2) : max_num_bin_per_partition;
    uint32_t max_partition_bins = 0, min_partition_bins = 0xffffffffu;
    int col_capped = 0, bin_capped = 0;
    for (size_t i = 0; i + 1 < partition_hist_offsets_.size(); ++i) {
      const uint32_t pb = partition_hist_offsets_[i + 1] - partition_hist_offsets_[i];
      max_partition_bins = std::max(max_partition_bins, pb);
      min_partition_bins = std::min(min_partition_bins, pb);
      const int ncol = feature_partition_column_index_offsets_[i + 1] - feature_partition_column_index_offsets_[i];
      if (ncol >= column_cap) ++col_capped;
      if (pb + 8 > part_bin_cap) ++bin_capped;  // near the bin cap
    }
    fprintf(stderr, "[DUMP_PARTITIONS] num_feature=%d num_feature_group=%d num_partitions=%d "
      "max_col_per_part=%d column_cap=%d shared_hist_size=%d(bins=%u) quant_hist_slots=%d max_part_bins=%u min_part_bins=%u "
      "col_capped_parts=%d bin_capped_parts=%d bit_type=%d is_4bit_packed=%d small_parts=%zu large_parts=%zu\n",
      num_feature_, num_feature_group_, num_feature_partitions_, max_num_column_per_partition_,
      column_cap, shared_hist_size_, part_bin_cap, quant_hist_slots_, max_partition_bins,
      min_partition_bins == 0xffffffffu ? 0 : min_partition_bins,
      col_capped, bin_capped, static_cast<int>(bit_type_), is_4bit_packed_ ? 1 : 0,
      small_bin_partitions_.size(), large_bin_partitions_.size());
    fflush(stderr);
  }
}

int CUDARowData::DivideCUDAFeatureGroupsWithCap(const Dataset* train_data,
                                                const std::vector<uint32_t>& column_hist_offsets,
                                                const uint32_t max_num_bin_per_partition, const int column_cap) {
  std::vector<int> feature_group_num_feature_offsets;
  int offsets = 0;
  int prev_group_index = -1;
  for (int feature_index = 0; feature_index < num_feature_; ++feature_index) {
    const int feature_group_index = train_data->Feature2Group(feature_index);
    if (prev_group_index == -1 || feature_group_index != prev_group_index) {
      feature_group_num_feature_offsets.emplace_back(offsets);
      prev_group_index = feature_group_index;
    }
    ++offsets;
  }
  CHECK_EQ(offsets, num_feature_);
  feature_group_num_feature_offsets.emplace_back(offsets);

  uint32_t start_hist_offset = 0;
  feature_partition_column_index_offsets_.clear();
  column_hist_offsets_.clear();
  partition_hist_offsets_.clear();
  feature_partition_column_index_offsets_.emplace_back(0);
  partition_hist_offsets_.emplace_back(0);
  const int num_feature_groups = train_data->num_feature_groups();
  int column_index = 0;
  num_feature_partitions_ = 0;
  large_bin_partitions_.clear();
  small_bin_partitions_.clear();
  for (int feature_group_index = 0; feature_group_index < num_feature_groups; ++feature_group_index) {
    if (!train_data->IsMultiGroup(feature_group_index)) {
      const uint32_t column_feature_hist_start = column_hist_offsets[column_index];
      const uint32_t column_feature_hist_end = column_hist_offsets[column_index + 1];
      const uint32_t num_bin_in_dense_group = column_feature_hist_end - column_feature_hist_start;

      // if one column has too many bins, use a separate partition for that column
      if (num_bin_in_dense_group > max_num_bin_per_partition) {
        if (column_index > feature_partition_column_index_offsets_.back()) {
          feature_partition_column_index_offsets_.emplace_back(column_index);
          partition_hist_offsets_.emplace_back(column_feature_hist_start);
          small_bin_partitions_.emplace_back(num_feature_partitions_);
          ++num_feature_partitions_;
        }
        feature_partition_column_index_offsets_.emplace_back(column_index + 1);
        start_hist_offset = column_feature_hist_end;
        partition_hist_offsets_.emplace_back(start_hist_offset);
        large_bin_partitions_.emplace_back(num_feature_partitions_);
        ++num_feature_partitions_;
        column_hist_offsets_.emplace_back(0);
        ++column_index;
        continue;
      }

      // try if adding this column exceed the maximum number per partition
      const uint32_t cur_hist_num_bin = column_feature_hist_end - start_hist_offset;
      const int cur_partition_columns = column_index - feature_partition_column_index_offsets_.back();
      if (cur_hist_num_bin > max_num_bin_per_partition ||
          cur_partition_columns >= column_cap) {  // 504 upstream; column_cap tunable for low-bin shape-specialized construct
        feature_partition_column_index_offsets_.emplace_back(column_index);
        start_hist_offset = column_feature_hist_start;
        partition_hist_offsets_.emplace_back(start_hist_offset);
        small_bin_partitions_.emplace_back(num_feature_partitions_);
        ++num_feature_partitions_;
      }
      column_hist_offsets_.emplace_back(column_hist_offsets[column_index] - start_hist_offset);
      if (feature_group_index == num_feature_groups - 1) {
        feature_partition_column_index_offsets_.emplace_back(column_index + 1);
        partition_hist_offsets_.emplace_back(column_hist_offsets.back());
        small_bin_partitions_.emplace_back(num_feature_partitions_);
        ++num_feature_partitions_;
      }
      ++column_index;
    } else {
      const int group_feature_index_start = feature_group_num_feature_offsets[feature_group_index];
      const int num_feature_in_group = feature_group_num_feature_offsets[feature_group_index + 1] - group_feature_index_start;
      for (int sub_feature_index = 0; sub_feature_index < num_feature_in_group; ++sub_feature_index) {
        const int feature_index = group_feature_index_start + sub_feature_index;
        const uint32_t column_feature_hist_start = column_hist_offsets[column_index];
        const uint32_t column_feature_hist_end = column_hist_offsets[column_index + 1];
        const uint32_t num_bin_in_dense_group = column_feature_hist_end - column_feature_hist_start;

        // if one column has too many bins, use a separate partition for that column
        if (num_bin_in_dense_group > max_num_bin_per_partition) {
          if (column_index > feature_partition_column_index_offsets_.back()) {
            feature_partition_column_index_offsets_.emplace_back(column_index);
            partition_hist_offsets_.emplace_back(column_feature_hist_start);
            small_bin_partitions_.emplace_back(num_feature_partitions_);
            ++num_feature_partitions_;
          }
          feature_partition_column_index_offsets_.emplace_back(column_index + 1);
          start_hist_offset = column_feature_hist_end;
          partition_hist_offsets_.emplace_back(start_hist_offset);
          large_bin_partitions_.emplace_back(num_feature_partitions_);
          ++num_feature_partitions_;
          column_hist_offsets_.emplace_back(0);
          ++column_index;
          continue;
        }

        // try if adding this column exceed the maximum number per partition
        const uint32_t cur_hist_num_bin = column_feature_hist_end - start_hist_offset;
        const int cur_partition_columns = column_index - feature_partition_column_index_offsets_.back();
        if (cur_hist_num_bin > max_num_bin_per_partition ||
            cur_partition_columns >= column_cap) {  // 504 upstream; column_cap tunable for low-bin shape-specialized construct
          feature_partition_column_index_offsets_.emplace_back(column_index);
          start_hist_offset = column_feature_hist_start;
          partition_hist_offsets_.emplace_back(start_hist_offset);
          small_bin_partitions_.emplace_back(num_feature_partitions_);
          ++num_feature_partitions_;
        }
        column_hist_offsets_.emplace_back(column_hist_offsets[column_index] - start_hist_offset);
        if (feature_group_index == num_feature_groups - 1 && sub_feature_index == num_feature_in_group - 1) {
          CHECK_EQ(feature_index, num_feature_ - 1);
          feature_partition_column_index_offsets_.emplace_back(column_index + 1);
          partition_hist_offsets_.emplace_back(column_hist_offsets.back());
          small_bin_partitions_.emplace_back(num_feature_partitions_);
          ++num_feature_partitions_;
        }
        ++column_index;
      }
    }
  }
  column_hist_offsets_.emplace_back(column_hist_offsets.back() - start_hist_offset);
  max_num_column_per_partition_ = 0;
  for (size_t i = 0; i < feature_partition_column_index_offsets_.size() - 1; ++i) {
    const int num_column = feature_partition_column_index_offsets_[i + 1] - feature_partition_column_index_offsets_[i];
    if (num_column > max_num_column_per_partition_) {
      max_num_column_per_partition_ = num_column;
    }
  }
  if (max_num_column_per_partition_ == 0) {
    max_num_column_per_partition_ = 1;
  }
  return num_feature_partitions_;
}

template <typename BIN_TYPE>
void CUDARowData::GetDenseDataPartitionedToBuffer(const BIN_TYPE* row_wise_data, BIN_TYPE* out_data) {
  const int num_total_columns = feature_partition_column_index_offsets_.back();
  Threading::For<data_size_t>(0, num_data_, 512,
    [this, num_total_columns, row_wise_data, out_data] (int /*thread_index*/, data_size_t start, data_size_t end) {
      for (size_t i = 0; i < feature_partition_column_index_offsets_.size() - 1; ++i) {
        const int num_prev_columns = static_cast<int>(feature_partition_column_index_offsets_[i]);
        const size_t offset = static_cast<size_t>(num_data_) * static_cast<size_t>(num_prev_columns);
        const int partition_column_start = feature_partition_column_index_offsets_[i];
        const int partition_column_end = feature_partition_column_index_offsets_[i + 1];
        const int num_columns_in_cur_partition = partition_column_end - partition_column_start;
        const int row_stride = dense_row_stride_ > 0 ? dense_row_stride_ : num_columns_in_cur_partition;
        for (data_size_t data_index = start; data_index < end; ++data_index) {
          const size_t data_offset = offset + static_cast<size_t>(data_index) * row_stride;
          const size_t read_data_offset = static_cast<size_t>(data_index) * num_total_columns;
          for (int column_index = 0; column_index < num_columns_in_cur_partition; ++column_index) {
            const size_t true_column_index = read_data_offset + column_index + partition_column_start;
            const BIN_TYPE bin = row_wise_data[true_column_index];
            out_data[data_offset + column_index] = bin;
          }
          for (int column_index = num_columns_in_cur_partition; column_index < row_stride; ++column_index) {
            out_data[data_offset + column_index] = static_cast<BIN_TYPE>(0);
          }
        }
      }
    });
}

template <typename BIN_TYPE>
void CUDARowData::GetDenseDataPartitioned(const BIN_TYPE* row_wise_data, std::vector<BIN_TYPE>* partitioned_data) {
  const int num_total_columns = feature_partition_column_index_offsets_.back();
  const size_t total_elems = dense_row_stride_ > 0
    ? static_cast<size_t>(dense_row_stride_) * static_cast<size_t>(num_data_)
    : static_cast<size_t>(num_total_columns) * static_cast<size_t>(num_data_);
  partitioned_data->resize(total_elems, 0);
  BIN_TYPE* out_data = partitioned_data->data();
  GetDenseDataPartitionedToBuffer<BIN_TYPE>(row_wise_data, out_data);
}

bool CUDARowData::CollectDenseColumnData(const Dataset* train_data,
                                         std::vector<const void*>* column_data,
                                         std::vector<uint8_t>* column_bit_types) const {
  const int num_feature_groups = train_data->num_feature_groups();
  for (int group_index = 0; group_index < num_feature_groups; ++group_index) {
    if (train_data->IsMultiGroup(group_index)) {
      // multi-val group columns need per-feature most_freq_bin remapping,
      // which only the multi-val bin path implements
      return false;
    }
    uint8_t bit_type = 0;
    bool is_sparse = false;
    BinIterator* bin_iterator = nullptr;
    const void* one_column_data = train_data->GetColWiseData(group_index, -1, &bit_type, &is_sparse, &bin_iterator);
    if (bin_iterator != nullptr) {
      delete bin_iterator;
    }
    if (is_sparse || one_column_data == nullptr) {
      return false;
    }
    column_data->push_back(one_column_data);
    column_bit_types->push_back(bit_type);
  }
  CHECK_EQ(static_cast<int>(column_data->size()), feature_partition_column_index_offsets_.back());
  return true;
}

template <typename BIN_TYPE>
void CUDARowData::BuildDensePartitionedFromColumns(
    const std::vector<const void*>& column_data,
    const std::vector<uint8_t>& column_bit_types,
    BIN_TYPE* out_data) const {
  // For a non-multi-val dense group the multi-val bin stores the raw group bin
  // value unchanged (FeatureGroupIterator: min_bin == 1, most_freq_bin == 0, so
  // Get() is the identity), so the columns can be transposed directly.
  // Cache-tiled: per 512-row tile, each source column is read sequentially and
  // scattered into the row-major partition tile, which stays L2-resident.
  // 'static' so the lambda below can use it without capturing: MSVC (C3493)
  // requires a capture for a plain local constexpr, while GCC/Clang warn under
  // -Werror if it is captured. A static constexpr needs no capture on either.
  static constexpr data_size_t kRowTileSize = 512;
  Threading::For<data_size_t>(0, num_data_, kRowTileSize,
    [this, &column_data, &column_bit_types, out_data] (int /*thread_index*/, data_size_t start, data_size_t end) {
      for (data_size_t tile_start = start; tile_start < end; tile_start += kRowTileSize) {
        const data_size_t tile_end = std::min<data_size_t>(tile_start + kRowTileSize, end);
        for (size_t i = 0; i + 1 < feature_partition_column_index_offsets_.size(); ++i) {
          const int partition_column_start = feature_partition_column_index_offsets_[i];
          const int partition_column_end = feature_partition_column_index_offsets_[i + 1];
          const int num_columns_in_cur_partition = partition_column_end - partition_column_start;
          const int row_stride = dense_row_stride_ > 0 ? dense_row_stride_ : num_columns_in_cur_partition;
          BIN_TYPE* partition_out_data = out_data + static_cast<size_t>(num_data_) * static_cast<size_t>(partition_column_start);
          if (row_stride > num_columns_in_cur_partition) {
            std::memset(partition_out_data + static_cast<size_t>(tile_start) * row_stride, 0,
                        static_cast<size_t>(tile_end - tile_start) * static_cast<size_t>(row_stride) * sizeof(BIN_TYPE));
          }
          for (int column_index = partition_column_start; column_index < partition_column_end; ++column_index) {
            BIN_TYPE* column_out_data = partition_out_data + (column_index - partition_column_start);
            const void* one_column_data = column_data[column_index];
            const uint8_t column_bit_type = column_bit_types[column_index];
            if (column_bit_type == 1) {
              TransposeColumnTile1Bit<BIN_TYPE>(one_column_data, tile_start, tile_end, row_stride, column_out_data);
            } else if (column_bit_type == 2) {
              TransposeColumnTile2Bit<BIN_TYPE>(one_column_data, tile_start, tile_end, row_stride, column_out_data);
            } else if (column_bit_type == 4) {
              TransposeColumnTile4Bit<BIN_TYPE>(one_column_data, tile_start, tile_end, row_stride, column_out_data);
            } else if (column_bit_type == 8) {
              TransposeColumnTile<BIN_TYPE, uint8_t>(one_column_data, tile_start, tile_end, row_stride, column_out_data);
            } else if (column_bit_type == 16) {
              TransposeColumnTile<BIN_TYPE, uint16_t>(one_column_data, tile_start, tile_end, row_stride, column_out_data);
            } else if (column_bit_type == 32) {
              TransposeColumnTile<BIN_TYPE, uint32_t>(one_column_data, tile_start, tile_end, row_stride, column_out_data);
            } else {
              Log::Fatal("Unknown column bit type %d", static_cast<int>(column_bit_type));
            }
          }
        }
      }
    });
}

const CUDAColumnData* CUDARowData::TryGetColumnDataForDeviceTranspose(
    const Dataset* train_data,
    const std::vector<uint8_t>& column_bit_types,
    const int num_total_columns) const {
  if (num_data_ <= 0 || num_total_columns <= 0 || train_data->device_type() != "cuda") {
    return nullptr;
  }
  const int effective_gpu = gpu_device_id_ >= 0 ? gpu_device_id_ : 0;
  const int ds_gpu = train_data->gpu_device_id() >= 0 ? train_data->gpu_device_id() : 0;
  if (ds_gpu != effective_gpu) {
    return nullptr;
  }
  if (!train_data->has_cuda_column_data()) {
    size_t expected_total_bytes = 0;
    for (int c = 0; c < num_total_columns && c < static_cast<int>(column_bit_types.size()); ++c) {
      const uint8_t bt = column_bit_types[c];
      if (bt == 1 || bt == 2) {
        expected_total_bytes += (static_cast<size_t>(num_data_) * static_cast<size_t>(bt) + 7) / 8;
        continue;
      }
      const size_t bytes_per = (bt == 4 || bt == 8) ? 1 : (bt == 16 ? 2 : 4);
      expected_total_bytes += static_cast<size_t>(num_data_) * bytes_per;
    }
    if (expected_total_bytes > kCUDAPerColumnMaxBytes) {
      return nullptr;
    }
  }
  const CUDAColumnData* col_data = train_data->cuda_column_data();
  SetCUDADevice(effective_gpu, __FILE__, __LINE__);
  if (col_data == nullptr ||
      col_data->gpu_device_id() != effective_gpu ||
      col_data->num_data() < num_data_ ||
      !col_data->has_original_column_view() ||
      !col_data->original_column_view_active() ||
      col_data->num_columns() != num_total_columns) {
    return nullptr;
  }
  for (int c = 0; c < num_total_columns; ++c) {
    if (col_data->column_is_sparse(c) || col_data->OriginalColumnPointer(c) == nullptr) {
      return nullptr;
    }
  }
  return col_data;
}

template <typename BIN_TYPE>
void CUDARowData::InitDenseData(const Dataset* train_data, const BIN_TYPE* host_data, CUDAVector<BIN_TYPE>* cuda_data) {
  const bool fast_enabled = FastRowDataEnabled();
  std::vector<const void*> column_data;
  std::vector<uint8_t> column_bit_types;
  const bool use_fast_build = fast_enabled && CollectDenseColumnData(train_data, &column_data, &column_bit_types);
  const int num_total_columns = feature_partition_column_index_offsets_.back();
  // dense_vec_narrow pads each row of the (single) partition to dense_row_stride_ elements
  const size_t total_size = dense_row_stride_ > 0
    ? static_cast<size_t>(dense_row_stride_) * static_cast<size_t>(num_data_)
    : static_cast<size_t>(num_total_columns) * static_cast<size_t>(num_data_);
  if (use_fast_build) {
    // Prefer on-device GPU transpose from already-uploaded CUDAColumnData when
    // all dense columns are resident on this GPU (zero host staging buffer,
    // zero CPU transpose, zero duplicate PCIe transfer).
    const CUDAColumnData* col_data =
        total_size > 0 ? TryGetColumnDataForDeviceTranspose(train_data, column_bit_types, num_total_columns) : nullptr;
    if (col_data != nullptr) {
      Log::Debug("CUDARowData: on-device GPU transpose from CUDAColumnData (%d cols x %d rows)",
                 num_total_columns, num_data_);
      cuda_data->Resize(total_size);
      LaunchTransposeColumnsToRowPartitioned<BIN_TYPE>(
          col_data->cuda_data_by_column(),
          col_data->cuda_column_bit_type(),
          num_data_,
          feature_partition_column_index_offsets_,
          cuda_data->RawData(),
          dense_row_stride_);
      used_device_transpose_ = true;
      if (FastRowDataVerifyEnabled()) {
        std::unique_ptr<BIN_TYPE[]> expected(new BIN_TYPE[total_size]);
        BuildDensePartitionedFromColumns<BIN_TYPE>(column_data, column_bit_types, expected.get());
        std::unique_ptr<BIN_TYPE[]> actual(new BIN_TYPE[total_size]);
        CopyFromCUDADeviceToHost<BIN_TYPE>(actual.get(), cuda_data->RawData(), total_size, __FILE__, __LINE__);
        if (std::memcmp(expected.get(), actual.get(), total_size * sizeof(BIN_TYPE)) != 0) {
          Log::Fatal("FALCATA_FAST_ROWDATA_VERIFY: GPU-transposed dense row data differs from host transpose.");
        }
        if (host_data == nullptr) {
          Log::Fatal("FALCATA_FAST_ROWDATA_VERIFY=1 requires the host multi-val bin, but its build was skipped.");
        }
        std::vector<BIN_TYPE> reference;
        GetDenseDataPartitioned<BIN_TYPE>(host_data, &reference);
        CHECK_EQ(reference.size(), total_size);
        if (std::memcmp(reference.data(), actual.get(), total_size * sizeof(BIN_TYPE)) != 0) {
          Log::Fatal("FALCATA_FAST_ROWDATA_VERIFY: GPU-transposed dense row data differs from multi-val bin.");
        }
        Log::Info("FALCATA_FAST_ROWDATA_VERIFY: GPU-transposed dense row data matches reference (%d cols, %d rows).",
                  num_total_columns, num_data_);
      }
      return;
    }
    Log::Debug("CUDARowData: fast dense row data build from column bins (disable with FALCATA_FAST_ROWDATA=0)");
    // new[] leaves the staging buffer uninitialized on purpose; the transpose writes every element
    std::unique_ptr<BIN_TYPE[]> buffer(new BIN_TYPE[total_size]);
    BuildDensePartitionedFromColumns<BIN_TYPE>(column_data, column_bit_types, buffer.get());
    if (FastRowDataVerifyEnabled()) {
      if (host_data == nullptr) {
        Log::Fatal("FALCATA_FAST_ROWDATA_VERIFY=1 requires the host multi-val bin, but its build was skipped.");
      }
      std::vector<BIN_TYPE> reference;
      GetDenseDataPartitioned<BIN_TYPE>(host_data, &reference);
      CHECK_EQ(reference.size(), total_size);
      if (std::memcmp(reference.data(), buffer.get(), total_size * sizeof(BIN_TYPE)) != 0) {
        Log::Fatal("FALCATA_FAST_ROWDATA_VERIFY: fast dense row data differs from the multi-val bin path.");
      }
      Log::Info("FALCATA_FAST_ROWDATA_VERIFY: fast dense row data matches the multi-val bin path (%d columns, %d rows).",
                feature_partition_column_index_offsets_.back(), num_data_);
    }
    cuda_data->InitFromHostMemory(buffer.get(), total_size);
    return;
  }
  if (host_data == nullptr) {
    Log::Fatal("The host multi-val bin build was skipped but the fast dense row data build is not applicable.");
  }
  if (fast_enabled) {
    // fallback repack from the host multi-val bin, but without the redundant zero-fill
    std::unique_ptr<BIN_TYPE[]> buffer(new BIN_TYPE[total_size]);
    GetDenseDataPartitionedToBuffer<BIN_TYPE>(host_data, buffer.get());
    cuda_data->InitFromHostMemory(buffer.get(), total_size);
  } else {
    std::vector<BIN_TYPE> partitioned_data;
    GetDenseDataPartitioned<BIN_TYPE>(host_data, &partitioned_data);
    cuda_data->InitFromHostVector(partitioned_data);
  }
}

void CUDARowData::BuildDensePacked4BitFromColumns(
    const std::vector<const void*>& column_data,
    const std::vector<uint8_t>& column_bit_types,
    uint8_t* out_data) const {
  // Same cache-tiled transpose as BuildDensePartitionedFromColumns, but the
  // output is the packed layout. Columns of a partition are processed in order
  // by the same thread, so the even column assigns its byte (initializing it)
  // and the odd column ORs its high nibble in -- no read-modify-write hazard.
  // 'static' so the lambda below can use it without capturing: MSVC (C3493)
  // requires a capture for a plain local constexpr, while GCC/Clang warn under
  // -Werror if it is captured. A static constexpr needs no capture on either.
  static constexpr data_size_t kRowTileSize = 512;
  Threading::For<data_size_t>(0, num_data_, kRowTileSize,
    [this, &column_data, &column_bit_types, out_data] (int /*thread_index*/, data_size_t start, data_size_t end) {
      for (data_size_t tile_start = start; tile_start < end; tile_start += kRowTileSize) {
        const data_size_t tile_end = std::min<data_size_t>(tile_start + kRowTileSize, end);
        for (size_t i = 0; i + 1 < feature_partition_column_index_offsets_.size(); ++i) {
          const int partition_column_start = feature_partition_column_index_offsets_[i];
          const int partition_column_end = feature_partition_column_index_offsets_[i + 1];
          const int packed_width = packed_partition_byte_offsets_[i + 1] - packed_partition_byte_offsets_[i];
          uint8_t* partition_out_data = out_data +
            static_cast<size_t>(num_data_) * static_cast<size_t>(packed_partition_byte_offsets_[i]);
          for (int column_index = partition_column_start; column_index < partition_column_end; ++column_index) {
            const int local_column = column_index - partition_column_start;
            uint8_t* column_out_data = partition_out_data + (local_column >> 1);
            const void* one_column_data = column_data[column_index];
            const uint8_t column_bit_type = column_bit_types[column_index];
            if ((local_column & 1) == 0) {
              // even column initializes the byte (high nibble 0 covers odd-width padding)
              for (data_size_t row = tile_start; row < tile_end; ++row) {
                column_out_data[static_cast<size_t>(row) * packed_width] =
                  FetchColumnBin(one_column_data, column_bit_type, row);
              }
            } else {
              for (data_size_t row = tile_start; row < tile_end; ++row) {
                column_out_data[static_cast<size_t>(row) * packed_width] |=
                  static_cast<uint8_t>(FetchColumnBin(one_column_data, column_bit_type, row) << 4);
              }
            }
          }
        }
      }
    });
}

void CUDARowData::Pack4BitFromPartitioned(const uint8_t* unpacked, uint8_t* packed) const {
  Threading::For<data_size_t>(0, num_data_, 512,
    [this, unpacked, packed] (int /*thread_index*/, data_size_t start, data_size_t end) {
      for (size_t i = 0; i + 1 < feature_partition_column_index_offsets_.size(); ++i) {
        const int partition_column_start = feature_partition_column_index_offsets_[i];
        const int num_columns = feature_partition_column_index_offsets_[i + 1] - partition_column_start;
        const int packed_width = packed_partition_byte_offsets_[i + 1] - packed_partition_byte_offsets_[i];
        const uint8_t* in_partition = unpacked +
          static_cast<size_t>(num_data_) * static_cast<size_t>(partition_column_start);
        uint8_t* out_partition = packed +
          static_cast<size_t>(num_data_) * static_cast<size_t>(packed_partition_byte_offsets_[i]);
        for (data_size_t row = start; row < end; ++row) {
          const uint8_t* in_row = in_partition + static_cast<size_t>(row) * num_columns;
          uint8_t* out_row = out_partition + static_cast<size_t>(row) * packed_width;
          for (int j = 0; j < num_columns; j += 2) {
            const uint8_t lo = in_row[j];
            const uint8_t hi = j + 1 < num_columns ? in_row[j + 1] : 0;
            out_row[j >> 1] = static_cast<uint8_t>(lo | (hi << 4));
          }
        }
      }
    });
}

bool CUDARowData::InitDense4BitColumnsOnly(const Dataset* train_data) {
  // The views are built from the Dataset's own column buffers (the ones the fast row data build packs), so the same
  // conditions apply: fast row data on, dense non-multi-val groups. 4- and 8-bit columns only: the upload reads
  // exactly those two encodings.
  if (!FastRowDataEnabled()) {
    return false;
  }
  std::vector<const void*> column_data;
  std::vector<uint8_t> column_bit_types;
  if (!CollectDenseColumnData(train_data, &column_data, &column_bit_types)) {
    return false;
  }
  for (const uint8_t bit_type : column_bit_types) {
    if (bit_type != 1 && bit_type != 2 && bit_type != 4 && bit_type != 8) {
      return false;
    }
  }
  // the packed row-major layout the views use (the same rule InitDense4BitData applies)
  packed_partition_byte_offsets_.assign(1, 0);
  for (size_t i = 0; i + 1 < feature_partition_column_index_offsets_.size(); ++i) {
    const int num_columns = feature_partition_column_index_offsets_[i + 1] - feature_partition_column_index_offsets_[i];
    packed_partition_byte_offsets_.emplace_back(packed_partition_byte_offsets_.back() + ((num_columns + 1) >> 1));
  }
  cuda_packed_partition_byte_offsets_.InitFromHostVector(packed_partition_byte_offsets_);
  dense_column_data_ = std::move(column_data);
  dense_column_bit_types_ = std::move(column_bit_types);
  dense_4bit_columns_only_ = true;
  return true;
}

void CUDARowData::UploadDense4BitColumnsColMajor(uint8_t* dst, const int col_begin, const int col_end,
                                                 const size_t column_stride) const {
  CHECK(dense_4bit_columns_only_);
  CHECK(0 <= col_begin && col_begin <= col_end && col_end <= feature_partition_column_index_offsets_.back());
  // A 4-bit Dataset column is (num_data + 1) / 2 bytes, two rows per byte, even row in the low nibble: exactly one
  // column of the layout, and consecutive columns are contiguous in it. Columns of 1 MiB or more are copied
  // straight from the Dataset; smaller ones, and every 8-bit column (nibble-packed here), are gathered on the host
  // into runs of up to 16 MiB first, because each pageable copy has a fixed cost of tens of microseconds.
  const size_t column_bytes = colmajor_column_bytes();
  const size_t stride = column_stride == 0 ? column_bytes : column_stride;
  CHECK_GE(stride, column_bytes);
  constexpr size_t kDirectCopyBytes = size_t{1} << 20;
  const size_t gather_bytes = std::max(size_t{16} << 20, stride);
  std::unique_ptr<uint8_t[]> gather;
  std::vector<int> run_columns;
  auto out_of = [&](int c) { return dst + static_cast<size_t>(c - col_begin) * stride; };
  auto flush_run = [&]() {
    if (run_columns.empty()) return;
    if (gather == nullptr) gather.reset(new uint8_t[gather_bytes]);
    Threading::For<int>(0, static_cast<int>(run_columns.size()), 1, [&](int, int start, int end) {
      for (int i = start; i < end; ++i) {
        const int c = run_columns[i];
        uint8_t* out = gather.get() + static_cast<size_t>(i) * stride;
        std::memset(out + column_bytes, 0, stride - column_bytes);
        if (dense_column_bit_types_[c] == 4) {
          std::memcpy(out, dense_column_data_[c], column_bytes);
        } else {
          for (size_t b = 0; b < column_bytes; ++b) {
            const data_size_t row = static_cast<data_size_t>(2 * b);
            const uint8_t lo = FetchColumnBin(dense_column_data_[c], dense_column_bit_types_[c], row) & 0xf;
            const uint8_t hi = row + 1 < num_data_
                ? static_cast<uint8_t>(FetchColumnBin(dense_column_data_[c], dense_column_bit_types_[c], row + 1) & 0xf)
                : 0;
            out[b] = static_cast<uint8_t>(lo | (hi << 4));
          }
        }
      }
    });
    CopyFromHostToCUDADevice<uint8_t>(out_of(run_columns.front()), gather.get(), run_columns.size() * stride,
                                      __FILE__, __LINE__);
    run_columns.clear();
  };
  for (int c = col_begin; c < col_end; ++c) {
    if (dense_column_bit_types_[c] == 4 && column_bytes >= kDirectCopyBytes) {
      flush_run();
      CopyFromHostToCUDADevice<uint8_t>(out_of(c), reinterpret_cast<const uint8_t*>(dense_column_data_[c]),
                                        column_bytes, __FILE__, __LINE__);
    } else {
      if ((run_columns.size() + 1) * stride > gather_bytes) flush_run();
      run_columns.push_back(c);
    }
  }
  flush_run();
}

void CUDARowData::VerifyDense4BitColMajor(const uint8_t* device, const size_t column_stride) const {
  const int num_columns = feature_partition_column_index_offsets_.back();
  const size_t column_bytes = colmajor_column_bytes();
  const size_t stride = column_stride == 0 ? column_bytes : column_stride;
  const size_t total = static_cast<size_t>(num_columns) * column_bytes;
  std::unique_ptr<uint8_t[]> expected(new uint8_t[total]);
  Threading::For<int>(0, num_columns, 1, [&](int, int start, int end) {
    for (int c = start; c < end; ++c) {
      for (size_t b = 0; b < column_bytes; ++b) {
        const data_size_t row = static_cast<data_size_t>(2 * b);
        const uint8_t lo = FetchColumnBin(dense_column_data_[c], dense_column_bit_types_[c], row) & 0xf;
        const uint8_t hi = row + 1 < num_data_ ?
          (FetchColumnBin(dense_column_data_[c], dense_column_bit_types_[c], row + 1) & 0xf) : 0;
        expected[static_cast<size_t>(c) * column_bytes + b] = static_cast<uint8_t>(lo | (hi << 4));
      }
    }
  });
  std::unique_ptr<uint8_t[]> got(new uint8_t[total]);
  for (int c = 0; c < num_columns; ++c) {
    CopyFromCUDADeviceToHost<uint8_t>(got.get() + static_cast<size_t>(c) * column_bytes,
                                      device + static_cast<size_t>(c) * stride, column_bytes, __FILE__, __LINE__);
  }
  if (std::memcmp(expected.get(), got.get(), total) != 0) {
    Log::Fatal("FALCATA_VERIFY: the column-major 4-bit store differs from the Dataset's columns.");
  }
  Log::Info("FALCATA_VERIFY: column-major 4-bit store matches the Dataset's columns (%zu bytes).", total);
}

void CUDARowData::VerifyDense4BitRowMajor(const uint8_t* device, const char* what) const {
  const size_t packed_total = dense_4bit_bytes();
  std::unique_ptr<uint8_t[]> host_packed(new uint8_t[packed_total]);
  BuildDensePacked4BitFromColumns(dense_column_data_, dense_column_bit_types_, host_packed.get());
  std::unique_ptr<uint8_t[]> got(new uint8_t[packed_total]);
  CopyFromCUDADeviceToHost<uint8_t>(got.get(), device, packed_total, __FILE__, __LINE__);
  if (std::memcmp(host_packed.get(), got.get(), packed_total) != 0) {
    Log::Fatal("FALCATA_VERIFY: the %s differs from the host-packed 4-bit row data.", what);
  }
  Log::Info("FALCATA_VERIFY: the %s matches the host-packed 4-bit row data (%zu bytes).", what, packed_total);
}

void CUDARowData::InitDense4BitData(const Dataset* train_data, const uint8_t* host_data) {
  // Packed layout invariant: each partition's packed row width is
  // ceil(num_columns_in_partition / 2) bytes, i.e. the column count is padded
  // to an even number PER PARTITION, so every (row, partition) segment starts
  // byte-aligned even when partitions start at odd global column offsets.
  // Within a partition, column j lives in byte (j >> 1), nibble (j & 1)
  // (low nibble = even column, matching DenseBin<uint8_t, IS_4BIT=true>).
  packed_partition_byte_offsets_.clear();
  packed_partition_byte_offsets_.emplace_back(0);
  for (size_t i = 0; i + 1 < feature_partition_column_index_offsets_.size(); ++i) {
    const int num_columns = feature_partition_column_index_offsets_[i + 1] - feature_partition_column_index_offsets_[i];
    packed_partition_byte_offsets_.emplace_back(packed_partition_byte_offsets_.back() + ((num_columns + 1) >> 1));
  }
  const int num_total_columns = feature_partition_column_index_offsets_.back();
  const size_t packed_total = static_cast<size_t>(packed_partition_byte_offsets_.back()) * static_cast<size_t>(num_data_);
  const size_t unpacked_total = static_cast<size_t>(num_total_columns) * static_cast<size_t>(num_data_);
  std::vector<const void*> column_data;
  std::vector<uint8_t> column_bit_types;
  const bool use_fast_build = FastRowDataEnabled() && CollectDenseColumnData(train_data, &column_data, &column_bit_types);
  if (use_fast_build) {
    const CUDAColumnData* col_data =
        packed_total > 0 ? TryGetColumnDataForDeviceTranspose(train_data, column_bit_types, num_total_columns)
                         : nullptr;
    if (col_data != nullptr) {
      Log::Debug("CUDARowData: on-device GPU 4-bit packed transpose from CUDAColumnData (%d cols x %d rows)",
                 num_total_columns, num_data_);
      cuda_data_uint8_t_.Resize(packed_total);
      LaunchTransposeColumnsToRowPacked4Bit(
          col_data->cuda_data_by_column(),
          col_data->cuda_column_bit_type(),
          num_data_,
          feature_partition_column_index_offsets_,
          packed_partition_byte_offsets_,
          cuda_data_uint8_t_.RawData());
      cuda_packed_partition_byte_offsets_.InitFromHostVector(packed_partition_byte_offsets_);
      used_device_transpose_ = true;
      if (RowData4BitVerifyEnabled()) {
        std::unique_ptr<uint8_t[]> expected(new uint8_t[packed_total]);
        BuildDensePacked4BitFromColumns(column_data, column_bit_types, expected.get());
        std::unique_ptr<uint8_t[]> actual(new uint8_t[packed_total]);
        CopyFromCUDADeviceToHost<uint8_t>(actual.get(), cuda_data_uint8_t_.RawData(), packed_total, __FILE__, __LINE__);
        if (std::memcmp(expected.get(), actual.get(), packed_total) != 0) {
          Log::Fatal("FALCATA_ROWDATA_4BIT_VERIFY: GPU-transposed 4-bit row data differs from host pack.");
        }
        Log::Info("FALCATA_ROWDATA_4BIT_VERIFY: GPU-transposed 4-bit row data matches host pack (%d cols, %d rows).",
                  num_total_columns, num_data_);
      }
      return;
    }
  }
  std::unique_ptr<uint8_t[]> packed(new uint8_t[packed_total]);
  if (use_fast_build) {
    BuildDensePacked4BitFromColumns(column_data, column_bit_types, packed.get());
  } else {
    if (host_data == nullptr) {
      Log::Fatal("The host multi-val bin build was skipped but the fast dense row data build is not applicable.");
    }
    std::unique_ptr<uint8_t[]> staging(new uint8_t[unpacked_total]);
    GetDenseDataPartitionedToBuffer<uint8_t>(host_data, staging.get());
    Pack4BitFromPartitioned(staging.get(), packed.get());
  }
  if (RowData4BitVerifyEnabled()) {
    // build the exact 8-bit representation the non-packed path would produce and
    // compare element-wise after unpacking (the layouts differ by design)
    std::unique_ptr<uint8_t[]> reference(new uint8_t[unpacked_total]);
    if (use_fast_build) {
      BuildDensePartitionedFromColumns<uint8_t>(column_data, column_bit_types, reference.get());
    } else {
      GetDenseDataPartitionedToBuffer<uint8_t>(host_data, reference.get());
    }
    std::vector<int> thread_mismatch(num_threads_, 0);
    Threading::For<data_size_t>(0, num_data_, 512,
      [this, &reference, &packed, &thread_mismatch] (int thread_index, data_size_t start, data_size_t end) {
        for (size_t i = 0; i + 1 < feature_partition_column_index_offsets_.size(); ++i) {
          const int partition_column_start = feature_partition_column_index_offsets_[i];
          const int num_columns = feature_partition_column_index_offsets_[i + 1] - partition_column_start;
          const int packed_width = packed_partition_byte_offsets_[i + 1] - packed_partition_byte_offsets_[i];
          const uint8_t* ref_partition = reference.get() +
            static_cast<size_t>(num_data_) * static_cast<size_t>(partition_column_start);
          const uint8_t* packed_partition = packed.get() +
            static_cast<size_t>(num_data_) * static_cast<size_t>(packed_partition_byte_offsets_[i]);
          for (data_size_t row = start; row < end; ++row) {
            const uint8_t* ref_row = ref_partition + static_cast<size_t>(row) * num_columns;
            const uint8_t* packed_row = packed_partition + static_cast<size_t>(row) * packed_width;
            for (int j = 0; j < num_columns; ++j) {
              const uint8_t unpacked_value = (packed_row[j >> 1] >> ((j & 1) << 2)) & 0xf;
              if (unpacked_value != ref_row[j]) {
                thread_mismatch[thread_index] = 1;
              }
            }
          }
        }
      });
    for (int t = 0; t < num_threads_; ++t) {
      if (thread_mismatch[t] != 0) {
        Log::Fatal("FALCATA_ROWDATA_4BIT_VERIFY: packed row data differs from the 8-bit representation.");
      }
    }
    Log::Info("FALCATA_ROWDATA_4BIT_VERIFY: 4-bit packed row data matches the 8-bit representation (%d columns, %d rows).",
              feature_partition_column_index_offsets_.back(), num_data_);
  }
  Log::Debug("CUDARowData: 4-bit packed dense row data engaged (%d partitions, %d -> %d bytes per row; disable with FALCATA_ROWDATA_4BIT=0)",
             num_feature_partitions_, feature_partition_column_index_offsets_.back(), packed_partition_byte_offsets_.back());
  cuda_data_uint8_t_.InitFromHostMemory(packed.get(), packed_total);
  cuda_packed_partition_byte_offsets_.InitFromHostVector(packed_partition_byte_offsets_);
}

template <typename BIN_TYPE, typename DATA_PTR_TYPE>
void CUDARowData::GetSparseDataPartitioned(
  const BIN_TYPE* row_wise_data,
  const DATA_PTR_TYPE* row_ptr,
  std::vector<std::vector<BIN_TYPE>>* partitioned_data,
  std::vector<std::vector<DATA_PTR_TYPE>>* partitioned_row_ptr,
  std::vector<DATA_PTR_TYPE>* partition_ptr) {
  const int num_partitions = static_cast<int>(feature_partition_column_index_offsets_.size()) - 1;
  partitioned_data->resize(num_partitions);
  partitioned_row_ptr->resize(num_partitions);
  std::vector<int> thread_max_elements_per_row(num_threads_, 0);
  Threading::For<int>(0, num_partitions, 1,
    [partitioned_data, partitioned_row_ptr, row_ptr, row_wise_data, &thread_max_elements_per_row, this] (int thread_index, int start, int end) {
      for (int partition_index = start; partition_index < end; ++partition_index) {
        std::vector<BIN_TYPE>& data_for_this_partition = partitioned_data->at(partition_index);
        std::vector<DATA_PTR_TYPE>& row_ptr_for_this_partition = partitioned_row_ptr->at(partition_index);
        const int partition_hist_start = partition_hist_offsets_[partition_index];
        const int partition_hist_end = partition_hist_offsets_[partition_index + 1];
        DATA_PTR_TYPE offset = 0;
        row_ptr_for_this_partition.clear();
        data_for_this_partition.clear();
        row_ptr_for_this_partition.emplace_back(offset);
        for (data_size_t data_index = 0; data_index < num_data_; ++data_index) {
          const DATA_PTR_TYPE row_start = row_ptr[data_index];
          const DATA_PTR_TYPE row_end = row_ptr[data_index + 1];
          const BIN_TYPE* row_data_start = row_wise_data + row_start;
          const BIN_TYPE* row_data_end = row_wise_data + row_end;
          const size_t partition_start_in_row = std::lower_bound(row_data_start, row_data_end, partition_hist_start) - row_data_start;
          const size_t partition_end_in_row = std::lower_bound(row_data_start, row_data_end, partition_hist_end) - row_data_start;
          for (size_t pos = partition_start_in_row; pos < partition_end_in_row; ++pos) {
            const BIN_TYPE bin = row_data_start[pos];
            CHECK_GE(bin, static_cast<BIN_TYPE>(partition_hist_start));
            data_for_this_partition.emplace_back(bin - partition_hist_start);
          }
          CHECK_GE(partition_end_in_row, partition_start_in_row);
          const data_size_t num_elements_in_row = partition_end_in_row - partition_start_in_row;
          offset += static_cast<DATA_PTR_TYPE>(num_elements_in_row);
          row_ptr_for_this_partition.emplace_back(offset);
          if (num_elements_in_row > thread_max_elements_per_row[thread_index]) {
            thread_max_elements_per_row[thread_index] = num_elements_in_row;
          }
        }
      }
    });
  partition_ptr->clear();
  DATA_PTR_TYPE offset = 0;
  partition_ptr->emplace_back(offset);
  for (size_t i = 0; i < partitioned_row_ptr->size(); ++i) {
    offset += partitioned_row_ptr->at(i).back();
    partition_ptr->emplace_back(offset);
  }
  max_num_column_per_partition_ = 0;
  for (int thread_index = 0; thread_index < num_threads_; ++thread_index) {
    if (thread_max_elements_per_row[thread_index] > max_num_column_per_partition_) {
      max_num_column_per_partition_ = thread_max_elements_per_row[thread_index];
    }
  }
  if (max_num_column_per_partition_ == 0) {
    max_num_column_per_partition_ = 1;
  }
}

template <typename BIN_TYPE, typename ROW_PTR_TYPE>
void CUDARowData::InitSparseData(const BIN_TYPE* host_data,
                                 const ROW_PTR_TYPE* host_row_ptr,
                                 CUDAVector<BIN_TYPE>* cuda_data,
                                 CUDAVector<ROW_PTR_TYPE>* cuda_row_ptr,
                                 CUDAVector<ROW_PTR_TYPE>* cuda_partition_ptr) {
  std::vector<std::vector<BIN_TYPE>> partitioned_data;
  std::vector<std::vector<ROW_PTR_TYPE>> partitioned_data_ptr;
  std::vector<ROW_PTR_TYPE> partition_ptr;
  GetSparseDataPartitioned<BIN_TYPE, ROW_PTR_TYPE>(host_data, host_row_ptr, &partitioned_data, &partitioned_data_ptr, &partition_ptr);
  cuda_partition_ptr->InitFromHostVector(partition_ptr);
  cuda_data->Resize(partition_ptr.back());
  cuda_row_ptr->Resize((num_data_ + 1) * partitioned_data_ptr.size());
  for (size_t i = 0; i < partitioned_data.size(); ++i) {
    const std::vector<ROW_PTR_TYPE>& data_ptr_for_this_partition = partitioned_data_ptr[i];
    const std::vector<BIN_TYPE>& data_for_this_partition = partitioned_data[i];
    CopyFromHostToCUDADevice<BIN_TYPE>(cuda_data->RawData() + partition_ptr[i], data_for_this_partition.data(), data_for_this_partition.size(), __FILE__, __LINE__);
    CopyFromHostToCUDADevice<ROW_PTR_TYPE>(cuda_row_ptr->RawData() + i * (num_data_ + 1), data_ptr_for_this_partition.data(), data_ptr_for_this_partition.size(), __FILE__, __LINE__);
  }
}

template <typename BIN_TYPE>
const BIN_TYPE* CUDARowData::GetBin() const {
  if (dense_4bit_columns_only_) {
    // colmajor_direct: there is no row-major matrix on the device; a reader that needs the row-major layout reads
    // the histogram constructor's full view (CUDAHistogramConstructor::RowMajorBin) instead of a null pointer
    Log::Fatal("CUDARowData: the 4-bit row-major matrix was read, but colmajor_direct keeps no row-major matrix "
               "here; the reader must go through CUDAHistogramConstructor::RowMajorBin.");
  }
  if (bit_type_ == 8) {
    return reinterpret_cast<const BIN_TYPE*>(cuda_data_uint8_t_.RawData());
  } else if (bit_type_ == 16) {
    return reinterpret_cast<const BIN_TYPE*>(cuda_data_uint16_t_.RawData());
  } else if (bit_type_ == 32) {
    return reinterpret_cast<const BIN_TYPE*>(cuda_data_uint32_t_.RawData());
  } else {
    Log::Fatal("Unknown bit_type %d for GetBin.", bit_type_);
  }
}

template const uint8_t* CUDARowData::GetBin<uint8_t>() const;

template const uint16_t* CUDARowData::GetBin<uint16_t>() const;

template const uint32_t* CUDARowData::GetBin<uint32_t>() const;

template <typename PTR_TYPE>
const PTR_TYPE* CUDARowData::GetRowPtr() const {
  if (row_ptr_bit_type_ == 16) {
    return reinterpret_cast<const PTR_TYPE*>(cuda_row_ptr_uint16_t_.RawData());
  } else if (row_ptr_bit_type_ == 32) {
    return reinterpret_cast<const PTR_TYPE*>(cuda_row_ptr_uint32_t_.RawData());
  } else if (row_ptr_bit_type_ == 64) {
    return reinterpret_cast<const PTR_TYPE*>(cuda_row_ptr_uint64_t_.RawData());
  } else {
    Log::Fatal("Unknown row_ptr_bit_type = %d for GetRowPtr.", row_ptr_bit_type_);
  }
}

template const uint16_t* CUDARowData::GetRowPtr<uint16_t>() const;

template const uint32_t* CUDARowData::GetRowPtr<uint32_t>() const;

template const uint64_t* CUDARowData::GetRowPtr<uint64_t>() const;

template <typename PTR_TYPE>
const PTR_TYPE* CUDARowData::GetPartitionPtr() const {
  if (row_ptr_bit_type_ == 16) {
    return reinterpret_cast<const PTR_TYPE*>(cuda_partition_ptr_uint16_t_.RawData());
  } else if (row_ptr_bit_type_ == 32) {
    return reinterpret_cast<const PTR_TYPE*>(cuda_partition_ptr_uint32_t_.RawData());
  } else if (row_ptr_bit_type_ == 64) {
    return reinterpret_cast<const PTR_TYPE*>(cuda_partition_ptr_uint64_t_.RawData());
  } else {
    Log::Fatal("Unknown row_ptr_bit_type = %d for GetPartitionPtr.", row_ptr_bit_type_);
  }
}

template const uint16_t* CUDARowData::GetPartitionPtr<uint16_t>() const;

template const uint32_t* CUDARowData::GetPartitionPtr<uint32_t>() const;

template const uint64_t* CUDARowData::GetPartitionPtr<uint64_t>() const;

}  // namespace Falcata

#endif  // USE_CUDA
