/*!
 * Copyright (c) 2021-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2021-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */


#ifdef USE_CUDA

#include <Falcata/cuda/cuda_column_data.hpp>

#include <vector>

#define COPY_SUBROW_BLOCK_SIZE_COLUMN_DATA (1024)

namespace Falcata {

__global__ void CUDAWarmupKernel() {}

// Force the lazy CUDA module load (the whole library's device code is one
// device-linked module) while the Dataset is being constructed. Without this,
// the first kernel launch of the process pays the full module load (~37 ms on
// a 34 MB library), and that first launch happens inside the tree learner's
// first Train() call, i.e. inside any training wall-clock measurement. Dataset
// construction is the natural warm spot: it already initializes the CUDA
// context, and it runs before the booster/learner exists.
void WarmupCUDAKernelModule() {
  CUDAWarmupKernel<<<1, 1>>>();
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  CUDASUCCESS_OR_FATAL(cudaDeviceSynchronize());
}

__global__ void CopySubrowKernel_ColumnData(
  uint8_t* const* in_cuda_data_by_column,
  const uint8_t* cuda_column_bit_type,
  const data_size_t* cuda_used_indices,
  const data_size_t num_used_indices,
  const int num_column,
  uint8_t** out_cuda_data_by_column) {
  const data_size_t local_data_index = static_cast<data_size_t>(threadIdx.x + blockIdx.x * blockDim.x);
  if (local_data_index < num_used_indices) {
    for (int column_index = 0; column_index < num_column; ++column_index) {
      const uint8_t* in_column_data = in_cuda_data_by_column[column_index];
      uint8_t* out_column_data = out_cuda_data_by_column[column_index];
      if (in_column_data == nullptr || out_column_data == nullptr) {
        continue;
      }
      const uint8_t bit_type = cuda_column_bit_type[column_index];
      if (bit_type == kBit1ColumnBitType) {
        if ((local_data_index & 7) == 0) {
          uint8_t packed = 0u;
          for (int k = 0; k < 8 && (local_data_index + k) < num_used_indices; ++k) {
            const data_size_t src_idx = cuda_used_indices[local_data_index + k];
            const uint8_t b = static_cast<uint8_t>((in_column_data[src_idx >> 3] >> (src_idx & 7)) & 0x1u);
            packed = static_cast<uint8_t>(packed | (b << k));
          }
          out_column_data[local_data_index >> 3] = packed;
        }
      } else if (bit_type == kBit2ColumnBitType) {
        if ((local_data_index & 3) == 0) {
          uint8_t packed = 0u;
          for (int k = 0; k < 4 && (local_data_index + k) < num_used_indices; ++k) {
            const data_size_t src_idx = cuda_used_indices[local_data_index + k];
            const uint8_t b = static_cast<uint8_t>((in_column_data[src_idx >> 2] >> ((src_idx & 3) << 1)) & 0x3u);
            packed = static_cast<uint8_t>(packed | (b << (k << 1)));
          }
          out_column_data[local_data_index >> 2] = packed;
        }
      } else if (bit_type == kNibbleColumnBitType) {
        // Two output rows share a byte, so let the even thread compose both
        // nibbles and write once -- the alternative is two threads writing the
        // same byte.
        if ((local_data_index & 1) == 0) {
          const data_size_t first = cuda_used_indices[local_data_index];
          uint8_t packed = static_cast<uint8_t>((in_column_data[first >> 1] >> ((first & 1) << 2)) & 0xf);
          if (local_data_index + 1 < num_used_indices) {
            const data_size_t second = cuda_used_indices[local_data_index + 1];
            const uint8_t high = static_cast<uint8_t>((in_column_data[second >> 1] >> ((second & 1) << 2)) & 0xf);
            packed = static_cast<uint8_t>(packed | (high << 4));
          }
          out_column_data[local_data_index >> 1] = packed;
        }
      } else if (bit_type == 8) {
        const uint8_t* true_in_column_data = reinterpret_cast<const uint8_t*>(in_column_data);
        uint8_t* true_out_column_data = reinterpret_cast<uint8_t*>(out_column_data);
        const data_size_t global_data_index = cuda_used_indices[local_data_index];
        true_out_column_data[local_data_index] = true_in_column_data[global_data_index];
      } else if (bit_type == 16) {
        const uint16_t* true_in_column_data = reinterpret_cast<const uint16_t*>(in_column_data);
        uint16_t* true_out_column_data = reinterpret_cast<uint16_t*>(out_column_data);
        const data_size_t global_data_index = cuda_used_indices[local_data_index];
        true_out_column_data[local_data_index] = true_in_column_data[global_data_index];
      } else if (bit_type == 32) {
        const uint32_t* true_in_column_data = reinterpret_cast<const uint32_t*>(in_column_data);
        uint32_t* true_out_column_data = reinterpret_cast<uint32_t*>(out_column_data);
        const data_size_t global_data_index = cuda_used_indices[local_data_index];
        true_out_column_data[local_data_index] = true_in_column_data[global_data_index];
      }
    }
  }
}

void CUDAColumnData::LaunchCopySubrowKernel(uint8_t* const* in_cuda_data_by_column) {
  // an empty subset (or no columns) has nothing to copy, and its grid would be empty, an invalid launch
  if (num_used_indices_ <= 0 || num_columns_ <= 0) {
    return;
  }
  const int num_blocks = CUDABlockCount(num_used_indices_, COPY_SUBROW_BLOCK_SIZE_COLUMN_DATA);
  CopySubrowKernel_ColumnData<<<num_blocks, COPY_SUBROW_BLOCK_SIZE_COLUMN_DATA>>>(
    in_cuda_data_by_column,
    cuda_column_bit_type_.RawData(),
    cuda_used_indices_.RawData(),
    num_used_indices_,
    num_columns_,
    cuda_data_by_column_.RawData());
  // a launch error is not sticky: report it here rather than at whichever later check reads it
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

namespace {

template <typename BIN_TYPE>
__device__ __forceinline__ void LoadColumnTileToShared(
    uint8_t* const* __restrict__ d_col_ptrs,
    const uint8_t* __restrict__ d_col_bit_types,
    const data_size_t num_data,
    const int col_start,
    const int width,
    const data_size_t tile_r,
    const int tile_c,
    const int tx,
    const int ty,
    BIN_TYPE (&smem)[32][33]) {
  const data_size_t r_read = tile_r + tx;
  if (r_read < num_data) {
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int lc = ty + k * 8;
      const int c = tile_c + lc;
      if (c < width) {
        const int gcol = col_start + c;
        const uint8_t* ptr = d_col_ptrs[gcol];
        const uint8_t bt = d_col_bit_types[gcol];
        BIN_TYPE val = 0;
        if (bt == kBit1ColumnBitType) {
          val = static_cast<BIN_TYPE>((ptr[r_read >> 3] >> (r_read & 7)) & 0x1u);
        } else if (bt == kBit2ColumnBitType) {
          val = static_cast<BIN_TYPE>((ptr[r_read >> 2] >> ((r_read & 3) << 1)) & 0x3u);
        } else if (bt == kNibbleColumnBitType) {
          val = static_cast<BIN_TYPE>((ptr[r_read >> 1] >> ((r_read & 1) << 2)) & 0xf);
        } else if (bt == 8) {
          val = static_cast<BIN_TYPE>(ptr[r_read]);
        } else if (bt == 16) {
          val = static_cast<BIN_TYPE>(reinterpret_cast<const uint16_t*>(ptr)[r_read]);
        } else {
          val = static_cast<BIN_TYPE>(reinterpret_cast<const uint32_t*>(ptr)[r_read]);
        }
        smem[lc][tx] = val;
      }
    }
  }
}

template <typename BIN_TYPE>
__global__ void TransposePartitionKernel(
    uint8_t* const* __restrict__ d_col_ptrs,
    const uint8_t* __restrict__ d_col_bit_types,
    const data_size_t num_data,
    const int col_start,
    const int width,
    const int out_stride,
    BIN_TYPE* __restrict__ out_partition) {
  // 33-element stride avoids 32-way shared-memory bank conflicts for uint32_t (harmless for uint8_t/uint16_t).
  __shared__ BIN_TYPE smem[32][33];
  const data_size_t tile_r = static_cast<data_size_t>(blockIdx.x) * 32;
  const int tile_c = static_cast<int>(blockIdx.y) * 32;
  const int tx = static_cast<int>(threadIdx.x);
  const int ty = static_cast<int>(threadIdx.y);
  LoadColumnTileToShared<BIN_TYPE>(
      d_col_ptrs, d_col_bit_types, num_data, col_start, width, tile_r, tile_c, tx, ty, smem);
  __syncthreads();
  const int c_write = tile_c + tx;
  if (c_write < width) {
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int lr = ty + k * 8;
      const data_size_t r_write = tile_r + lr;
      if (r_write < num_data) {
        out_partition[static_cast<size_t>(r_write) * static_cast<size_t>(out_stride) + c_write] =
            smem[tx][lr];
      }
    }
  }
}

__global__ void TransposePartitionPacked4BitKernel(
    uint8_t* const* __restrict__ d_col_ptrs,
    const uint8_t* __restrict__ d_col_bit_types,
    const data_size_t num_data,
    const int col_start,
    const int width,
    const int packed_width,
    uint8_t* __restrict__ out_partition) {
  // 33-element stride matches TransposePartitionKernel (harmless for uint8_t).
  __shared__ uint8_t smem[32][33];
  const data_size_t tile_r = static_cast<data_size_t>(blockIdx.x) * 32;
  const int tile_c = static_cast<int>(blockIdx.y) * 32;
  const int tx = static_cast<int>(threadIdx.x);
  const int ty = static_cast<int>(threadIdx.y);
  LoadColumnTileToShared<uint8_t>(
      d_col_ptrs, d_col_bit_types, num_data, col_start, width, tile_r, tile_c, tx, ty, smem);
  __syncthreads();
  if (tx < 16) {
    const int c_even = tile_c + (tx << 1);
    if (c_even < width) {
      const bool has_odd = (c_even + 1 < width);
      const int out_byte_col = (tile_c >> 1) + tx;
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int lr = ty + k * 8;
        const data_size_t r_write = tile_r + lr;
        if (r_write < num_data) {
          const uint8_t lo = smem[tx << 1][lr];
          const uint8_t hi = has_odd ? smem[(tx << 1) + 1][lr] : 0;
          out_partition[static_cast<size_t>(r_write) * static_cast<size_t>(packed_width) + out_byte_col] =
              static_cast<uint8_t>(lo | (hi << 4));
        }
      }
    }
  }
}

}  // namespace

template <typename BIN_TYPE>
void LaunchTransposeColumnsToRowPartitioned(
    uint8_t* const* d_col_ptrs,
    const uint8_t* d_col_bit_types,
    data_size_t num_data,
    const std::vector<int>& partition_col_offsets,
    BIN_TYPE* d_out,
    const int row_stride) {
  if (num_data <= 0 || partition_col_offsets.size() < 2) {
    return;
  }
  if (row_stride > 0) {
    // dense_vec_narrow's padded rows: one partition, padding bytes are zero
    CHECK_EQ(partition_col_offsets.size(), 2u);
    CHECK_GE(row_stride, partition_col_offsets[1] - partition_col_offsets[0]);
    SetCUDAMemory<BIN_TYPE>(d_out, 0, static_cast<size_t>(num_data) * static_cast<size_t>(row_stride),
                            __FILE__, __LINE__);
  }
  const dim3 block(32, 8);
  const unsigned int grid_x = static_cast<unsigned int>((static_cast<int64_t>(num_data) + 31) / 32);
  for (size_t p = 0; p + 1 < partition_col_offsets.size(); ++p) {
    const int col_start = partition_col_offsets[p];
    const int width = partition_col_offsets[p + 1] - col_start;
    if (width <= 0) {
      continue;
    }
    const dim3 grid(grid_x, static_cast<unsigned int>((width + 31) / 32));
    BIN_TYPE* out_partition = d_out + static_cast<size_t>(num_data) * static_cast<size_t>(col_start);
    TransposePartitionKernel<BIN_TYPE><<<grid, block>>>(
        d_col_ptrs, d_col_bit_types, num_data, col_start, width, row_stride > 0 ? row_stride : width, out_partition);
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
  }
  SynchronizeCUDADevice(__FILE__, __LINE__);
}

void LaunchTransposeColumnsToRowPacked4Bit(
    uint8_t* const* d_col_ptrs,
    const uint8_t* d_col_bit_types,
    data_size_t num_data,
    const std::vector<int>& partition_col_offsets,
    const std::vector<int>& packed_byte_offsets,
    uint8_t* d_out) {
  if (num_data <= 0 || partition_col_offsets.size() < 2) {
    return;
  }
  const dim3 block(32, 8);
  const unsigned int grid_x = static_cast<unsigned int>((static_cast<int64_t>(num_data) + 31) / 32);
  for (size_t p = 0; p + 1 < partition_col_offsets.size(); ++p) {
    const int col_start = partition_col_offsets[p];
    const int width = partition_col_offsets[p + 1] - col_start;
    const int packed_width = packed_byte_offsets[p + 1] - packed_byte_offsets[p];
    if (width <= 0) {
      continue;
    }
    const dim3 grid(grid_x, static_cast<unsigned int>((width + 31) / 32));
    uint8_t* out_partition = d_out + static_cast<size_t>(num_data) * static_cast<size_t>(packed_byte_offsets[p]);
    TransposePartitionPacked4BitKernel<<<grid, block>>>(
        d_col_ptrs, d_col_bit_types, num_data, col_start, width, packed_width, out_partition);
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
  }
  SynchronizeCUDADevice(__FILE__, __LINE__);
}

template void LaunchTransposeColumnsToRowPartitioned<uint8_t>(
    uint8_t* const*, const uint8_t*, data_size_t, const std::vector<int>&, uint8_t*, int);
template void LaunchTransposeColumnsToRowPartitioned<uint16_t>(
    uint8_t* const*, const uint8_t*, data_size_t, const std::vector<int>&, uint16_t*, int);
template void LaunchTransposeColumnsToRowPartitioned<uint32_t>(
    uint8_t* const*, const uint8_t*, data_size_t, const std::vector<int>&, uint32_t*, int);

}  // namespace Falcata

#endif  // USE_CUDA
