/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_TREELEARNER_CUDA_CUDA_HISTOGRAM_CONSTRUCTOR_PAIR_JOINT_COMMON_CUH_
#define FALCATA_TREELEARNER_CUDA_CUDA_HISTOGRAM_CONSTRUCTOR_PAIR_JOINT_COMMON_CUH_

#ifdef USE_CUDA

#include "cuda_histogram_constructor_pair_joint.hpp"
#include "cuda_pdl_launch.hpp"

#include <algorithm>

namespace Falcata {

// The gradient source of a batch is ONE pointer with a selected offset: gh_base is the gradient buffer, read at the
// row indices, or (cuda_plan key partition_pack_gh, packed_gh) the leaf's gradients in partition order, read at
// gh_pos + j * gh_step. Two pointers with a branch around two unrolled sets of loads keep both sets live in every
// batch size and cost the pair-joint kernels up to 36 registers (CUDA 13.2, sm_120: the device-level kernels
// 72 -> 108), which lowers PairJointMaxThreadsPerBlock and takes the whole-row and code-word constructs away from
// every shape whose row block needs more threads.
template <int N, bool PREFETCH, bool CODE5 = false>
__device__ __forceinline__ void ConstructPairRowBatch(
    const data_size_t (&idx)[N], const int32_t* gh_base,
    const bool packed_gh, const data_size_t gh_pos, const data_size_t gh_step,
    const uint8_t* data_ptr, const int row_stride, const int byte_idx, const uint32_t hi_span, const uint32_t hi_mask,
    int32_t* joint,
    const data_size_t* next_src = nullptr, const data_size_t next_step = 0, data_size_t* next_idx = nullptr) {
  int32_t g[N];
  uint32_t cells[N];
#pragma unroll
  for (int j = 0; j < N; ++j) g[j] = __ldg(gh_base + (packed_gh ? gh_pos + j * gh_step : idx[j]));
  if constexpr (PREFETCH) {
#pragma unroll
    for (int j = 0; j < N; ++j) next_idx[j] = __ldg(next_src + j * next_step);
  }
#pragma unroll
  for (int j = 0; j < N; ++j) {
    if constexpr (CODE5) {
      const uint32_t w = __ldcs(reinterpret_cast<const uint32_t*>(data_ptr + static_cast<size_t>(idx[j]) * row_stride));
      cells[j] = (w >> hi_span) & 31u;
    } else {
      const uint32_t v = static_cast<uint32_t>(__ldcs(data_ptr + static_cast<size_t>(idx[j]) * row_stride + byte_idx));
      cells[j] = (v & 0xfu) * hi_span + ((v >> 4) & hi_mask);
    }
  }
#pragma unroll
  for (int j = 0; j < N; ++j) atomicAdd_block(joint + cells[j], g[j]);
}

template <bool USE_16BIT_HIST, bool DIRECT, int kB, bool CODE5 = false>
__device__ __forceinline__ void ConstructDiscretizedHistogramPairJointInner(
  const CUDALeafSplitsStruct* smaller_leaf_splits,
  int32_t* shared_joint,
  const int32_t* cuda_gradients_and_hessians,
  const uint8_t* data,
  const uint32_t* column_meta,
  const int num_compact_columns,
  const uint32_t* column_hist_offsets_full,
  const int* feature_partition_column_index_offsets,
  const int* packed_partition_byte_offsets,
  const data_size_t num_data,
  const int dim_y,
  const int whole_row_partitions,
  const uint32_t whole_row_joint,
  const data_size_t min_rows_per_thread,
  const int block_y) {
  const data_size_t num_data_in_smaller_leaf = smaller_leaf_splits->num_data_in_leaf;
  const data_size_t num_data_per_thread = max((num_data_in_smaller_leaf + dim_y - 1) / dim_y, min_rows_per_thread);
  const size_t block_start_wide = (static_cast<size_t>(block_y) * blockDim.y) * static_cast<size_t>(num_data_per_thread);
  if (block_start_wide >= static_cast<size_t>(num_data_in_smaller_leaf)) {
    return;
  }
  const data_size_t block_start = static_cast<data_size_t>(block_start_wide);
  const data_size_t* data_indices_ref = smaller_leaf_splits->data_indices_in_leaf;
  const unsigned int num_threads_per_block = blockDim.x * blockDim.y;
  // whole_row_partitions > 0 (cuda_plan key pair_hist_rows, row-interleaved view): the block covers every
  // partition's bytes of its rows, thread x owning byte x of the full row; its partition is the one whose byte run
  // holds x, and the joint tables of all partitions are laid out back to back ([3T, 4T) of column_meta)
  int part = static_cast<int>(blockIdx.x);
  int part_byte = static_cast<int>(threadIdx.x);
  if (whole_row_partitions > 0) {
    part = 0;
    while (part + 1 < whole_row_partitions && part_byte >= packed_partition_byte_offsets[part + 1]) ++part;
    if (part > 0) part_byte -= packed_partition_byte_offsets[part];
  }
  const int partition_column_start = feature_partition_column_index_offsets[part];
  const int partition_column_end = feature_partition_column_index_offsets[part + 1];
  const int num_columns_in_partition = partition_column_end - partition_column_start;
  int row_stride = 0;
  const uint8_t* data_ptr = data + (whole_row_partitions > 0 ? 0 :
      PackedPartitionRows(packed_partition_byte_offsets, blockIdx.x, num_data, &row_stride));
  if (whole_row_partitions > 0) row_stride = -packed_partition_byte_offsets[0];
  const uint32_t partition_hist_start = column_hist_offsets_full[part];
  const uint32_t* spans = column_meta + num_compact_columns;
  const uint32_t* joint_offsets = spans + num_compact_columns + (whole_row_partitions > 0 ? num_compact_columns : 0);
  uint32_t num_joint = 0;
  if (whole_row_partitions > 0) {
    num_joint = whole_row_joint;
  } else if (num_columns_in_partition > 0) {
    const int last_lo = partition_column_start + ((num_columns_in_partition - 1) & ~1);
    const uint32_t last_hi_span = last_lo + 1 < partition_column_end ? spans[last_lo + 1] : 1u;
    num_joint = joint_offsets[last_lo] + spans[last_lo] * last_hi_span;
  }
  const unsigned int thread_idx = threadIdx.x + threadIdx.y * blockDim.x;
  for (unsigned int i = thread_idx; i < num_joint; i += num_threads_per_block) {
    shared_joint[i] = 0;
  }
  __syncthreads();
  const data_size_t* data_indices_ref_this_block = data_indices_ref + block_start;
  (void)data_indices_ref_this_block;
  // cuda_plan key partition_pack_gh: the leaf's gradients in partition order (see ConstructPairRowBatch)
  const bool packed_gh = !DIRECT && smaller_leaf_splits->leaf_gh_in_leaf != nullptr;
  const int32_t* const gh_base = packed_gh ? smaller_leaf_splits->leaf_gh_in_leaf + block_start :
                                             cuda_gradients_and_hessians;
  const data_size_t block_num_data = max(0, min(num_data_in_smaller_leaf - block_start, num_data_per_thread * static_cast<data_size_t>(blockDim.y)));
  const data_size_t num_iteration_total = (block_num_data + blockDim.y - 1) / blockDim.y;
  const data_size_t remainder = block_num_data % blockDim.y;
  const data_size_t num_iteration_this = remainder == 0 ? num_iteration_total : num_iteration_total - static_cast<data_size_t>(threadIdx.y >= remainder);
  data_size_t inner_data_index = static_cast<data_size_t>(threadIdx.y);
  const int byte_idx = static_cast<int>(threadIdx.x);
  const int lo_col = partition_column_start + 2 * part_byte;
  const bool active = (whole_row_partitions == 0 || byte_idx < row_stride) && lo_col < partition_column_end;
  const bool has_hi = lo_col + 1 < partition_column_end;
  const uint32_t lo_span = active ? spans[lo_col] : 0u;
  const uint32_t hi_span = has_hi ? spans[lo_col + 1] : 1u;
  int32_t* joint = shared_joint + (active ? joint_offsets[lo_col] : 0u);
  // CODE5: this byte's code word of row 0, the code row's bytes as the stride, the code's bit offset for the span
  int row_byte = byte_idx;
  uint32_t row_hi = hi_span;
  if constexpr (CODE5) {
    data_ptr = data + 4 * (byte_idx / 6);
    row_stride = 4 * Code5RowWords(row_stride);
    row_byte = 0;
    row_hi = static_cast<uint32_t>(5 * (byte_idx % 6));
  }
  if (active) {
    const uint32_t hi_mask = has_hi ? 0xfu : 0u;
    const data_size_t by = static_cast<data_size_t>(blockDim.y);
    data_size_t i = 0;
    // kB rows in flight per thread (16 in the default build; the per-column kernel uses 8): with half as many
    // threads per row, the gathered levels are bound by the latency of the index -> gradient / bin chain, and the
    // 16-row batch measured -11% against 8 (cuda_plan key pair_capped_rows: a register-capped build, see below)
    if constexpr (DIRECT) {
      for (; i + kB <= num_iteration_this; i += kB) {
        data_size_t idx[kB];
#pragma unroll
        for (int j = 0; j < kB; ++j) idx[j] = block_start + inner_data_index + j * by;
        ConstructPairRowBatch<kB, false, CODE5>(idx, gh_base, false, 0, by, data_ptr, row_stride,
                                                row_byte, row_hi, hi_mask, joint);
        inner_data_index += kB * by;
      }
    } else {
      if (i + kB <= num_iteration_this) {
        data_size_t idx[kB];
#pragma unroll
        for (int j = 0; j < kB; ++j) idx[j] = __ldg(data_indices_ref_this_block + inner_data_index + j * by);
        for (; i + kB <= num_iteration_this; i += kB) {
          // without a next batch, re-read the current (valid) positions; the values go unused
          const bool has_next = i + 2 * kB <= num_iteration_this;
          const data_size_t* next_src = data_indices_ref_this_block + inner_data_index + (has_next ? kB * by : 0);
          data_size_t next_idx[kB];
          ConstructPairRowBatch<kB, true, CODE5>(idx, gh_base, packed_gh, inner_data_index, by, data_ptr, row_stride,
                                                 row_byte, row_hi, hi_mask, joint, next_src, has_next ? by : 0, next_idx);
#pragma unroll
          for (int j = 0; j < kB; ++j) idx[j] = next_idx[j];
          inner_data_index += kB * by;
        }
      }
    }
    if constexpr (kB > 16) {
      if (i + 16 <= num_iteration_this) {
        data_size_t idx[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          if constexpr (DIRECT) {
            idx[j] = block_start + inner_data_index + j * by;
          } else {
            idx[j] = __ldg(data_indices_ref_this_block + inner_data_index + j * by);
          }
        }
        ConstructPairRowBatch<16, false, CODE5>(idx, gh_base, packed_gh, inner_data_index, by, data_ptr, row_stride,
                                                row_byte, row_hi, hi_mask, joint);
        inner_data_index += 16 * by;
        i += 16;
      }
    }
    if constexpr (kB > 8) {
      if (i + 8 <= num_iteration_this) {
        data_size_t idx[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          if constexpr (DIRECT) {
            idx[j] = block_start + inner_data_index + j * by;
          } else {
            idx[j] = __ldg(data_indices_ref_this_block + inner_data_index + j * by);
          }
        }
        ConstructPairRowBatch<8, false, CODE5>(idx, gh_base, packed_gh, inner_data_index, by, data_ptr, row_stride,
                                               row_byte, row_hi, hi_mask, joint);
        inner_data_index += 8 * by;
        i += 8;
      }
    }
    if constexpr (kB > 4) {
      if (i + 4 <= num_iteration_this) {
        data_size_t idx[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if constexpr (DIRECT) {
            idx[j] = block_start + inner_data_index + j * by;
          } else {
            idx[j] = __ldg(data_indices_ref_this_block + inner_data_index + j * by);
          }
        }
        ConstructPairRowBatch<4, false, CODE5>(idx, gh_base, packed_gh, inner_data_index, by, data_ptr, row_stride,
                                               row_byte, row_hi, hi_mask, joint);
        inner_data_index += 4 * by;
        i += 4;
      }
    }
    for (; i < num_iteration_this; ++i) {
      data_size_t idx[1];
      if constexpr (DIRECT) {
        idx[0] = block_start + inner_data_index;
      } else {
        idx[0] = data_indices_ref_this_block[inner_data_index];
      }
      ConstructPairRowBatch<1, false, CODE5>(idx, gh_base, packed_gh, inner_data_index, by, data_ptr, row_stride,
                                             row_byte, row_hi, hi_mask, joint);
      inner_data_index += by;
    }
  }
  __syncthreads();
  if (!active) {
    return;
  }
  // marginals: low column bin b = joint row b, high column bin b = joint column b; empty bins are skipped as in
  // the per-column flush (adding zero is a no-op)
  const uint32_t num_marginal = lo_span + (has_hi ? hi_span : 0u);
  for (uint32_t m = threadIdx.y; m < num_marginal; m += blockDim.y) {
    const bool is_lo = m < lo_span;
    const uint32_t b = is_lo ? m : m - lo_span;
    const uint32_t count = is_lo ? hi_span : lo_span;
    const uint32_t stride = is_lo ? 1u : hi_span;
    const int32_t* cell = joint + (is_lo ? b * hi_span : b);
    uint32_t sum = 0;
    for (uint32_t k = 0; k < count; ++k) {
      sum += static_cast<uint32_t>(cell[k * stride]);
    }
    const int32_t packed_grad_hess = static_cast<int32_t>(sum);
    if (packed_grad_hess == 0) continue;
    const uint32_t hist_pos = partition_hist_start + column_meta[is_lo ? lo_col : lo_col + 1] + b;
    if constexpr (USE_16BIT_HIST) {
      atomicAdd(reinterpret_cast<int32_t*>(smaller_leaf_splits->hist_in_leaf) + hist_pos, packed_grad_hess);
    } else {
      const int64_t packed_grad_hess_int64 = (static_cast<int64_t>(static_cast<int16_t>(packed_grad_hess >> 16)) << 32) | (static_cast<int64_t>(packed_grad_hess & 0x0000ffff));
      atomicAdd(reinterpret_cast<atomic_add_long_t*>(smaller_leaf_splits->hist_in_leaf) + hist_pos, (atomic_add_long_t)(packed_grad_hess_int64));
    }
  }
}

struct Code5Radix {
  uint32_t n[4];
  uint32_t magic[4];
};

template <bool FLAT, int CODE_BITS>
__device__ __forceinline__ void Code5WordAdd(int32_t* shared_joint,
                                             const uint32_t (&joint_base)[Code5CodesPerWord(CODE_BITS)],
                                             const uint32_t valid_mask, const uint32_t w, const int32_t g,
                                             const Code5Radix& radix) {
  if constexpr (CODE_BITS == kCodeRadix) {
    // cuda_plan key pair_code_radix: the mixed-radix digits of the two 16-bit halves, exact quotients by multiply
    const uint32_t lo = w & 0xffffu;
    const uint32_t hi = w >> 16;
    const uint32_t lo1 = __umulhi(lo << 10, radix.magic[0]);
    const uint32_t hi1 = __umulhi(hi << 10, radix.magic[2]);
    const uint32_t lo2 = __umulhi(lo1 << 10, radix.magic[1]);
    const uint32_t hi2 = __umulhi(hi1 << 10, radix.magic[3]);
    uint32_t c[6];
    c[0] = lo - radix.n[0] * lo1;
    c[1] = lo1 - radix.n[1] * lo2;
    c[2] = lo2;
    c[3] = hi - radix.n[2] * hi1;
    c[4] = hi1 - radix.n[3] * hi2;
    c[5] = hi2;
    if constexpr (FLAT) {
      char* const joint_bytes = reinterpret_cast<char*>(shared_joint);
#pragma unroll
      for (int j = 0; j < 6; ++j) {
        atomicAdd_block(reinterpret_cast<int32_t*>(joint_bytes + (joint_base[j] + (c[j] << 2))), g);
      }
    } else {
#pragma unroll
      for (int j = 0; j < 6; ++j) {
        if ((valid_mask >> j) & 1u) {
          atomicAdd_block(shared_joint + joint_base[j] + c[j], g);
        }
      }
    }
  } else {
    constexpr int kCodesPerWord = Code5CodesPerWord(CODE_BITS);
    constexpr uint32_t kCodeMask = (1u << CODE_BITS) - 1u;
    if constexpr (FLAT) {
      char* const joint_bytes = reinterpret_cast<char*>(shared_joint);
#pragma unroll
      for (int j = 0; j < kCodesPerWord; ++j) {
        const uint32_t cell_bytes = (j == 0 ? (w << 2) : (w >> (CODE_BITS * j - 2))) & (kCodeMask << 2);
        atomicAdd_block(reinterpret_cast<int32_t*>(joint_bytes + (joint_base[j] + cell_bytes)), g);
      }
    } else {
#pragma unroll
      for (int j = 0; j < kCodesPerWord; ++j) {
        if ((valid_mask >> j) & 1u) {
          atomicAdd_block(shared_joint + joint_base[j] + ((w >> (CODE_BITS * j)) & kCodeMask), g);
        }
      }
    }
  }
}

template <bool USE_16BIT_HIST, int kB, bool FLAT, int EPILOGUE_MODE, int CODE_BITS, bool DIRECT = false>
__device__ __forceinline__ void ConstructDiscretizedHistogramPairJointCode5WordInner(
  const CUDALeafSplitsStruct* smaller_leaf_splits,
  int32_t* shared_joint,
  const int32_t* cuda_gradients_and_hessians,
  const uint8_t* data,
  const uint32_t* column_meta,
  const int num_compact_columns,
  const uint32_t* column_hist_offsets_full,
  const int* feature_partition_column_index_offsets,
  const int* packed_partition_byte_offsets,
  const int dim_y,
  const int whole_row_partitions,
  const uint32_t whole_row_joint,
  const data_size_t min_rows_per_thread,
  const int block_y,
  const PairJointMarginalDesc* marginal_descs,
  const int num_marginals) {
  constexpr int kCodesPerWord = Code5CodesPerWord(CODE_BITS);
  const data_size_t num_data_in_smaller_leaf = smaller_leaf_splits->num_data_in_leaf;
  const data_size_t num_data_per_thread = max((num_data_in_smaller_leaf + dim_y - 1) / dim_y, min_rows_per_thread);
  const size_t block_start_wide = (static_cast<size_t>(block_y) * blockDim.y) * static_cast<size_t>(num_data_per_thread);
  if (block_start_wide >= static_cast<size_t>(num_data_in_smaller_leaf)) {
    return;
  }
  const data_size_t block_start = static_cast<data_size_t>(block_start_wide);
  const unsigned int num_threads_per_block = blockDim.x * blockDim.y;
  const int row_bytes = -packed_partition_byte_offsets[0];
  const int row_words = Code5RowWords(row_bytes, CODE_BITS);
  const uint32_t* spans = column_meta + num_compact_columns;
  const uint32_t* joint_offsets = spans + 2 * num_compact_columns;
  const unsigned int thread_idx = threadIdx.x + threadIdx.y * blockDim.x;
  for (unsigned int i = thread_idx; i < whole_row_joint; i += num_threads_per_block) {
    shared_joint[i] = 0;
  }
  // the thread's kCodesPerWord byte slots: the partition whose byte run holds the byte, its low column, its joint table
  const int k = static_cast<int>(threadIdx.x);
  uint32_t joint_base[kCodesPerWord];
  uint32_t valid_mask = 0;
  // cuda_plan key pair_code_radix: the slots' cell counts as the fill computed them (code_table: lo span x hi span
  // of a slot with columns, 1 for a slot past the row)
  uint32_t slot_cells[kCodesPerWord];
  (void)slot_cells;
#pragma unroll
  for (int j = 0; j < kCodesPerWord; ++j) {
    joint_base[j] = 0;
    if constexpr (CODE_BITS == kCodeRadix) {
      slot_cells[j] = 1;
    }
    const int b = kCodesPerWord * k + j;
    if (b < row_bytes) {
      int part = 0;
      while (part + 1 < whole_row_partitions && b >= packed_partition_byte_offsets[part + 1]) ++part;
      const int part_byte = part > 0 ? b - packed_partition_byte_offsets[part] : b;
      const int lo_col = feature_partition_column_index_offsets[part] + 2 * part_byte;
      if (lo_col < feature_partition_column_index_offsets[part + 1]) {
        joint_base[j] = joint_offsets[lo_col];
        valid_mask |= 1u << j;
        if constexpr (CODE_BITS == kCodeRadix) {
          const bool has_hi = lo_col + 1 < feature_partition_column_index_offsets[part + 1];
          slot_cells[j] = spans[lo_col] * (has_hi ? spans[lo_col + 1] : 1u);
        }
      }
    }
    if constexpr (FLAT) {
      // byte offsets; a slot without columns adds into the dummy cells past the tables
      joint_base[j] = static_cast<uint32_t>(sizeof(int32_t)) *
                      (((valid_mask >> j) & 1u) ? joint_base[j] : whole_row_joint);
    }
  }
  Code5Radix radix = {};
  if constexpr (CODE_BITS == kCodeRadix) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int d = 0; d < 2; ++d) {
        radix.n[2 * h + d] = slot_cells[(3 * h + d) % kCodesPerWord];
        radix.magic[2 * h + d] = Code5RadixMagic(radix.n[2 * h + d]);
      }
    }
  }
  __syncthreads();
  const data_size_t* data_indices_ref_this_block = smaller_leaf_splits->data_indices_in_leaf + block_start;
  (void)data_indices_ref_this_block;
  const data_size_t block_num_data = max(0, min(num_data_in_smaller_leaf - block_start, num_data_per_thread * static_cast<data_size_t>(blockDim.y)));
  const data_size_t num_iteration_total = (block_num_data + blockDim.y - 1) / blockDim.y;
  const data_size_t remainder = block_num_data % blockDim.y;
  const data_size_t num_iteration_this = remainder == 0 ? num_iteration_total : num_iteration_total - static_cast<data_size_t>(threadIdx.y >= remainder);
  data_size_t inner_data_index = static_cast<data_size_t>(threadIdx.y);
  const uint32_t* code_ptr = reinterpret_cast<const uint32_t*>(data) + k;
  if (valid_mask != 0) {
    const data_size_t by = static_cast<data_size_t>(blockDim.y);
    data_size_t i = 0;
    if constexpr (DIRECT) {
      for (; i + kB <= num_iteration_this; i += kB) {
        int32_t g[kB];
        uint32_t w[kB];
        const data_size_t base_row = block_start + inner_data_index;
#pragma unroll
        for (int j = 0; j < kB; ++j) {
          const data_size_t row = base_row + j * by;
          g[j] = __ldg(cuda_gradients_and_hessians + row);
          w[j] = __ldcs(code_ptr + static_cast<size_t>(row) * row_words);
        }
#pragma unroll
        for (int j = 0; j < kB; ++j) Code5WordAdd<FLAT, CODE_BITS>(shared_joint, joint_base, valid_mask, w[j], g[j], radix);
        inner_data_index += kB * by;
      }
      if constexpr (FLAT) {
        if (i < num_iteration_this) {
          const data_size_t rest = num_iteration_this - i;
          const data_size_t base_row = block_start + inner_data_index;
          int32_t g[kB];
          uint32_t w[kB];
#pragma unroll
          for (int j = 0; j < kB; ++j) {
            const data_size_t row = base_row + (j < rest ? j * by : 0);
            g[j] = j < rest ? __ldg(cuda_gradients_and_hessians + row) : 0;
            w[j] = __ldcs(code_ptr + static_cast<size_t>(row) * row_words);
          }
#pragma unroll
          for (int j = 0; j < kB; ++j) Code5WordAdd<FLAT, CODE_BITS>(shared_joint, joint_base, valid_mask, w[j], g[j], radix);
        }
      } else {
        for (; i < num_iteration_this; ++i) {
          const data_size_t row = block_start + inner_data_index;
          const int32_t g = __ldg(cuda_gradients_and_hessians + row);
          const uint32_t w = __ldcs(code_ptr + static_cast<size_t>(row) * row_words);
          Code5WordAdd<FLAT, CODE_BITS>(shared_joint, joint_base, valid_mask, w, g, radix);
          inner_data_index += by;
        }
      }
    } else {
      // cuda_plan key partition_pack_gh: the leaf's gradients in partition order, one base pointer with a selected
      // offset (see ConstructPairRowBatch)
      const int32_t* const leaf_gh_ptr = smaller_leaf_splits->leaf_gh_in_leaf;
      const bool use_packed_gh = leaf_gh_ptr != nullptr;
      const int32_t* const gh_base = use_packed_gh ? (leaf_gh_ptr + block_start) : cuda_gradients_and_hessians;
      if (i + kB <= num_iteration_this) {
        data_size_t idx[kB];
#pragma unroll
        for (int j = 0; j < kB; ++j) idx[j] = __ldg(data_indices_ref_this_block + inner_data_index + j * by);
        for (; i + kB <= num_iteration_this; i += kB) {
          int32_t g[kB];
          uint32_t w[kB];
#pragma unroll
          for (int j = 0; j < kB; ++j) g[j] = __ldg(gh_base + (use_packed_gh ? (inner_data_index + j * by) : idx[j]));
#pragma unroll
          for (int j = 0; j < kB; ++j) w[j] = __ldcs(code_ptr + static_cast<size_t>(idx[j]) * row_words);
          // the next batch's positions (without one, the current valid positions again; the values go unused)
          const bool has_next = i + 2 * kB <= num_iteration_this;
          const data_size_t* next_src = data_indices_ref_this_block + inner_data_index + (has_next ? kB * by : 0);
#pragma unroll
          for (int j = 0; j < kB; ++j) idx[j] = __ldg(next_src + j * (has_next ? by : 0));
#pragma unroll
          for (int j = 0; j < kB; ++j) Code5WordAdd<FLAT, CODE_BITS>(shared_joint, joint_base, valid_mask, w[j], g[j], radix);
          inner_data_index += kB * by;
        }
      }
      if constexpr (FLAT) {
        if (i < num_iteration_this) {
          // the last (fewer than kB) rows as one batch: a position past them repeats the first and adds a zero gradient
          // (adding 0 changes no cell), so the tail costs one round trip instead of one per row
          const data_size_t rest = num_iteration_this - i;
          data_size_t idx[kB];
#pragma unroll
          for (int j = 0; j < kB; ++j) {
            idx[j] = __ldg(data_indices_ref_this_block + inner_data_index + (j < rest ? j * by : 0));
          }
          int32_t g[kB];
          uint32_t w[kB];
#pragma unroll
          for (int j = 0; j < kB; ++j) {
            g[j] = j < rest ? __ldg(gh_base + (use_packed_gh ? (inner_data_index + j * by) : idx[j])) : 0;
          }
#pragma unroll
          for (int j = 0; j < kB; ++j) w[j] = __ldcs(code_ptr + static_cast<size_t>(idx[j]) * row_words);
#pragma unroll
          for (int j = 0; j < kB; ++j) Code5WordAdd<FLAT, CODE_BITS>(shared_joint, joint_base, valid_mask, w[j], g[j], radix);
        }
      } else {
        for (; i < num_iteration_this; ++i) {
          const data_size_t row = __ldg(data_indices_ref_this_block + inner_data_index);
          const int32_t g = __ldg(gh_base + (use_packed_gh ? inner_data_index : row));
          const uint32_t w = __ldcs(code_ptr + static_cast<size_t>(row) * row_words);
          Code5WordAdd<FLAT, CODE_BITS>(shared_joint, joint_base, valid_mask, w, g, radix);
          inner_data_index += by;
        }
      }
    }
  }
  __syncthreads();
  // marginals of each of the thread's bytes, by the per-byte rule of ConstructDiscretizedHistogramPairJointInner.
  // EPILOGUE_MODE == 2 (cuda_plan key pair_code5_flat_table): precomputed per-marginal table, all threads in block
  // flush with coalesced 8B descriptor loads and coalesced global atomics, zero partition walks.
  // EPILOGUE_MODE == 1 (cuda_plan key pair_code5_epilogue): flat (slot, marginal) threadIdx.y-strided index.
  // EPILOGUE_MODE == 0: 6 serial per-slot passes.
  if constexpr (EPILOGUE_MODE == 2) {
    for (int m = static_cast<int>(thread_idx); m < num_marginals; m += static_cast<int>(num_threads_per_block)) {
      const uint2 raw = __ldg(reinterpret_cast<const uint2*>(marginal_descs) + m);
      const uint32_t meta = raw.x;
      const uint32_t hist_pos = raw.y;
      const int32_t* cell = shared_joint + (meta & 0xffffu);
      const uint32_t count = (meta >> 16) & 0xffu;
      const uint32_t stride = meta >> 24;
      uint32_t sum = 0;
      for (uint32_t c = 0; c < count; ++c) {
        sum += static_cast<uint32_t>(cell[c * stride]);
      }
      const int32_t packed_grad_hess = static_cast<int32_t>(sum);
      if (packed_grad_hess == 0) continue;
      if constexpr (USE_16BIT_HIST) {
        atomicAdd(reinterpret_cast<int32_t*>(smaller_leaf_splits->hist_in_leaf) + hist_pos, packed_grad_hess);
      } else {
        const int64_t packed_grad_hess_int64 =
            (static_cast<int64_t>(static_cast<int16_t>(packed_grad_hess >> 16)) << 32) |
            (static_cast<int64_t>(packed_grad_hess & 0x0000ffff));
        atomicAdd(reinterpret_cast<atomic_add_long_t*>(smaller_leaf_splits->hist_in_leaf) + hist_pos,
                  (atomic_add_long_t)(packed_grad_hess_int64));
      }
    }
  } else if constexpr (EPILOGUE_MODE == 1) {
    // pass 1: the per-slot item counts only, to get the flat range and its per-slot offsets (selected below by
    // compile-time-unrolled comparison, never by a runtime index into a register array, which would spill to
    // local memory). The other per-slot fields are not kept here: pass 2 recomputes them for the one winning slot.
    uint32_t slot_offset[kCodesPerWord];
    uint32_t total_marginal = 0;
#pragma unroll
    for (int j = 0; j < kCodesPerWord; ++j) {
      slot_offset[j] = total_marginal;
      if (((valid_mask >> j) & 1u) == 0) continue;
      const int b = kCodesPerWord * k + j;
      int part = 0;
      while (part + 1 < whole_row_partitions && b >= packed_partition_byte_offsets[part + 1]) ++part;
      const int part_byte = part > 0 ? b - packed_partition_byte_offsets[part] : b;
      const int partition_column_end = feature_partition_column_index_offsets[part + 1];
      const int lo_col = feature_partition_column_index_offsets[part] + 2 * part_byte;
      const bool has_hi = lo_col + 1 < partition_column_end;
      const uint32_t lo_span = spans[lo_col];
      const uint32_t hi_span = has_hi ? spans[lo_col + 1] : 1u;
      total_marginal += lo_span + (has_hi ? hi_span : 0u);
    }
    // pass 2: one thread per flat item; resolve the winning slot j and its joint-table base by the same
    // unrolled-comparison selection (j itself stays a small runtime int, never used to index a register array),
    // then recompute that slot's lo_col/spans/hist-start rule exactly as the non-flat path does, for one slot
    // per item instead of once per slot.
    for (uint32_t item = threadIdx.y; item < total_marginal; item += blockDim.y) {
      int j = 0;
      uint32_t sel_offset = slot_offset[0];
      uint32_t sel_joint_base = joint_base[0];
#pragma unroll
      for (int jj = 1; jj < kCodesPerWord; ++jj) {
        if (item >= slot_offset[jj]) {
          j = jj;
          sel_offset = slot_offset[jj];
          sel_joint_base = joint_base[jj];
        }
      }
      const uint32_t m = item - sel_offset;
      const int b = kCodesPerWord * k + j;
      int part = 0;
      while (part + 1 < whole_row_partitions && b >= packed_partition_byte_offsets[part + 1]) ++part;
      const int part_byte = part > 0 ? b - packed_partition_byte_offsets[part] : b;
      const int partition_column_end = feature_partition_column_index_offsets[part + 1];
      const int lo_col = feature_partition_column_index_offsets[part] + 2 * part_byte;
      const bool has_hi = lo_col + 1 < partition_column_end;
      const uint32_t lo_span = spans[lo_col];
      const uint32_t hi_span = has_hi ? spans[lo_col + 1] : 1u;
      const uint32_t hist_start = column_hist_offsets_full[part];
      const bool is_lo = m < lo_span;
      const uint32_t bin = is_lo ? m : m - lo_span;
      const uint32_t count = is_lo ? hi_span : lo_span;
      const uint32_t stride = is_lo ? 1u : hi_span;
      // (FLAT: the table's cell offset read again, so the adds keep only the byte offsets)
      const int32_t* joint = shared_joint + (FLAT ? joint_offsets[lo_col] : sel_joint_base);
      const int32_t* cell = joint + (is_lo ? bin * hi_span : bin);
      uint32_t sum = 0;
      for (uint32_t c = 0; c < count; ++c) {
        sum += static_cast<uint32_t>(cell[c * stride]);
      }
      const int32_t packed_grad_hess = static_cast<int32_t>(sum);
      if (packed_grad_hess == 0) continue;
      const uint32_t hist_pos = hist_start + column_meta[is_lo ? lo_col : lo_col + 1] + bin;
      if constexpr (USE_16BIT_HIST) {
        atomicAdd(reinterpret_cast<int32_t*>(smaller_leaf_splits->hist_in_leaf) + hist_pos, packed_grad_hess);
      } else {
        const int64_t packed_grad_hess_int64 = (static_cast<int64_t>(static_cast<int16_t>(packed_grad_hess >> 16)) << 32) | (static_cast<int64_t>(packed_grad_hess & 0x0000ffff));
        atomicAdd(reinterpret_cast<atomic_add_long_t*>(smaller_leaf_splits->hist_in_leaf) + hist_pos, (atomic_add_long_t)(packed_grad_hess_int64));
      }
    }
  } else {
    for (int j = 0; j < kCodesPerWord; ++j) {
      if (((valid_mask >> j) & 1u) == 0) continue;
      const int b = kCodesPerWord * k + j;
      int part = 0;
      while (part + 1 < whole_row_partitions && b >= packed_partition_byte_offsets[part + 1]) ++part;
      const int part_byte = part > 0 ? b - packed_partition_byte_offsets[part] : b;
      const int partition_column_end = feature_partition_column_index_offsets[part + 1];
      const int lo_col = feature_partition_column_index_offsets[part] + 2 * part_byte;
      const bool has_hi = lo_col + 1 < partition_column_end;
      const uint32_t lo_span = spans[lo_col];
      const uint32_t hi_span = has_hi ? spans[lo_col + 1] : 1u;
      const uint32_t partition_hist_start = column_hist_offsets_full[part];
      // (FLAT: the table's cell offset read again, so the adds keep only the byte offsets)
      const int32_t* joint = shared_joint + (FLAT ? joint_offsets[lo_col] : joint_base[j]);
      const uint32_t num_marginal = lo_span + (has_hi ? hi_span : 0u);
      for (uint32_t m = threadIdx.y; m < num_marginal; m += blockDim.y) {
        const bool is_lo = m < lo_span;
        const uint32_t bin = is_lo ? m : m - lo_span;
        const uint32_t count = is_lo ? hi_span : lo_span;
        const uint32_t stride = is_lo ? 1u : hi_span;
        const int32_t* cell = joint + (is_lo ? bin * hi_span : bin);
        uint32_t sum = 0;
        for (uint32_t c = 0; c < count; ++c) {
          sum += static_cast<uint32_t>(cell[c * stride]);
        }
        const int32_t packed_grad_hess = static_cast<int32_t>(sum);
        if (packed_grad_hess == 0) continue;
        const uint32_t hist_pos = partition_hist_start + column_meta[is_lo ? lo_col : lo_col + 1] + bin;
        if constexpr (USE_16BIT_HIST) {
          atomicAdd(reinterpret_cast<int32_t*>(smaller_leaf_splits->hist_in_leaf) + hist_pos, packed_grad_hess);
        } else {
          const int64_t packed_grad_hess_int64 = (static_cast<int64_t>(static_cast<int16_t>(packed_grad_hess >> 16)) << 32) | (static_cast<int64_t>(packed_grad_hess & 0x0000ffff));
          atomicAdd(reinterpret_cast<atomic_add_long_t*>(smaller_leaf_splits->hist_in_leaf) + hist_pos, (atomic_add_long_t)(packed_grad_hess_int64));
        }
      }
    }
  }
}

#define FALCATA_PAIR_JOINT_BATCHED_PARAMS \
  const CUDAHybridPairDescriptor* pair_descs, \
  const int32_t* cuda_gradients_and_hessians, \
  const uint8_t* data, \
  const uint32_t* column_meta, \
  const int num_compact_columns, \
  const uint32_t* column_hist_offsets_full, \
  const int* feature_partition_column_index_offsets, \
  const int* packed_partition_byte_offsets, \
  const data_size_t num_data, \
  const data_size_t min_data_in_leaf, \
  const double min_sum_hessian_in_leaf, \
  const int per_pair_min_grid_dim_y, \
  const int min_rows_per_thread, \
  const int saturation_floor_total, \
  const int num_grad_quant_bins, \
  const int whole_row_partitions, \
  const uint32_t whole_row_joint, \
  const data_size_t level_min_rows_per_thread, \
  const PairJointBlockPrefix block_prefix, \
  const PairJointMarginalDesc* marginal_descs, \
  const int num_marginals, \
  const CUDADeviceLevelState* dls, \
  const CUDADeviceTreeGraphParams* graph_params

#define FALCATA_PAIR_JOINT_BATCHED_ARGS \
  pair_descs, cuda_gradients_and_hessians, data, column_meta, num_compact_columns, column_hist_offsets_full, \
  feature_partition_column_index_offsets, packed_partition_byte_offsets, num_data, min_data_in_leaf, \
  min_sum_hessian_in_leaf, per_pair_min_grid_dim_y, min_rows_per_thread, saturation_floor_total, \
  num_grad_quant_bins, whole_row_partitions, whole_row_joint, level_min_rows_per_thread, block_prefix, \
  marginal_descs, num_marginals, dls, graph_params

template <bool ALL_ROWS, int BATCH, bool CODE5 = false, bool WORDS = false, bool FLAT = false, int EPILOGUE_MODE = 0,
          int CODE_BITS = 5>  // NOLINT(whitespace/indent_namespace)
__device__ __forceinline__ void PairJointBatchedBlock(FALCATA_PAIR_JOINT_BATCHED_PARAMS, int32_t* shared_joint,
                                                      const unsigned int pair_index, const int block_y,
                                                      const int level_grid_y, const int level_num_pairs) {
  const CUDAHybridPairDescriptor* desc = pair_descs + pair_index;
  if (!desc->construct_valid) {
    return;
  }
  const CUDALeafSplitsStruct* smaller_struct = desc->smaller_struct;
  const data_size_t num_data_smaller = smaller_struct->num_data_in_leaf;
  const data_size_t gate_num_data_smaller = desc->num_data_in_smaller_leaf > 0 ?
    desc->num_data_in_smaller_leaf : num_data_smaller;
  const double sum_hessians_smaller = smaller_struct->sum_of_hessians;
  const CUDALeafSplitsStruct* larger_struct = desc->larger_struct;
  const bool has_larger = larger_struct->leaf_index >= 0;
  const data_size_t num_data_larger = has_larger ? larger_struct->num_data_in_leaf : 0;
  const data_size_t gate_num_data_larger = has_larger ?
    (desc->num_data_in_larger_leaf > 0 ? desc->num_data_in_larger_leaf : num_data_larger) : 0;
  const double sum_hessians_larger = has_larger ? larger_struct->sum_of_hessians : 0.0;
  if ((gate_num_data_smaller <= min_data_in_leaf || sum_hessians_smaller <= min_sum_hessian_in_leaf) &&
      (gate_num_data_larger <= min_data_in_leaf || sum_hessians_larger <= min_sum_hessian_in_leaf)) {
    return;
  }
  // cuda_plan key per_pair_rows (per_pair_min_grid_dim_y > 0): the grid's y extent is the level formula at the
  // level's LARGEST smaller leaf; each pair instead groups its rows by the same formula at its OWN size (never more
  // blocks, as the formula is monotone in the size), so a small leaf of a deep level is not cut into many blocks of
  // a few rows each paying the full joint-table zeroing and flush. The formula keeps the packed-cell row cap.
  int pair_grid_y = level_grid_y;
  if (per_pair_min_grid_dim_y > 0) {
    const int y = HybridBatchedConstructGridDimYQuant(
      num_data_smaller, level_num_pairs, static_cast<int>(blockDim.y), per_pair_min_grid_dim_y,
      min_rows_per_thread, saturation_floor_total, num_grad_quant_bins);
    pair_grid_y = max(1, min(pair_grid_y, y));
    if (block_y >= pair_grid_y) {
      return;
    }
  }
  const int dim_y = pair_grid_y * static_cast<int>(blockDim.y);
  // a leaf of num_data distinct rows of the num_data-row matrix holds every row (see the inner DIRECT case)
#define FALCATA_PAIR_JOINT_INNER(B16, DIRECT) \
    if constexpr (WORDS) { \
      ConstructDiscretizedHistogramPairJointCode5WordInner<B16, BATCH, FLAT, EPILOGUE_MODE, CODE_BITS, DIRECT>( \
        smaller_struct, shared_joint, cuda_gradients_and_hessians, data, column_meta, num_compact_columns, \
        column_hist_offsets_full, feature_partition_column_index_offsets, packed_partition_byte_offsets, \
        dim_y, whole_row_partitions, whole_row_joint, level_min_rows_per_thread, block_y, \
        marginal_descs, num_marginals); \
    } else { \
      ConstructDiscretizedHistogramPairJointInner<B16, DIRECT, BATCH, CODE5>( \
        smaller_struct, shared_joint, cuda_gradients_and_hessians, data, column_meta, num_compact_columns, \
        column_hist_offsets_full, feature_partition_column_index_offsets, packed_partition_byte_offsets, \
        num_data, dim_y, whole_row_partitions, whole_row_joint, level_min_rows_per_thread, block_y); \
    }
  if (desc->smaller_num_bits <= 16) {
    if constexpr (ALL_ROWS) {
      if (num_data_smaller == num_data) {
        FALCATA_PAIR_JOINT_INNER(true, true);
      } else {
        FALCATA_PAIR_JOINT_INNER(true, false);
      }
    } else {
      FALCATA_PAIR_JOINT_INNER(true, false);
    }
  } else {
    if constexpr (ALL_ROWS) {
      if (num_data_smaller == num_data) {
        FALCATA_PAIR_JOINT_INNER(false, true);
      } else {
        FALCATA_PAIR_JOINT_INNER(false, false);
      }
    } else {
      FALCATA_PAIR_JOINT_INNER(false, false);
    }
  }
#undef FALCATA_PAIR_JOINT_INNER
}

template <bool ALL_ROWS, int BATCH, bool CODE5 = false, bool WORDS = false, bool FLAT = false, int EPILOGUE_MODE = 0,
          int CODE_BITS = 5, bool DL = false>  // NOLINT(whitespace/indent_namespace)
__device__ __forceinline__ void PairJointBatchedBody(FALCATA_PAIR_JOINT_BATCHED_PARAMS) {
  PdlLaunchDependents();  // cuda_plan key pdl_level_chain: the next level-chain kernel may get resident
  extern __shared__ int32_t shared_joint[];
  if constexpr (DL) {
    // cuda_plan key device_levels: the level's block map, grid y and rows-per-thread floor from the device
    // (DeviceLevelPairsKernel: the host's pair_block_map / pair_code5_slots / level_row_blocks math on the host's
    // descriptors); the launch's y extent is a fixed count of block rows that strides over the map's
    const int total = dls->construct_total_blocks;
    if (total == 0) {
      return;
    }
    const int eff_num_compact_columns = graph_params != nullptr ? graph_params->num_compact_columns : num_compact_columns;
    const int eff_per_pair_min_grid = graph_params != nullptr ? graph_params->per_pair_min_grid : per_pair_min_grid_dim_y;
    const int eff_per_pair_min_rows = graph_params != nullptr ? graph_params->per_pair_min_rows : min_rows_per_thread;
    const int eff_num_grad_quant_bins = graph_params != nullptr ? graph_params->num_grad_quant_bins : num_grad_quant_bins;
    const int eff_whole_row_partitions = graph_params != nullptr ? graph_params->whole_row_partitions : whole_row_partitions;
    const uint32_t eff_whole_row_joint = graph_params != nullptr ? graph_params->whole_row_joint : whole_row_joint;
    // (cuda_plan key pair_code5_flat_table: the marginal table is rewritten in place every tree, its length with it)
    const int eff_num_marginals = graph_params != nullptr ? graph_params->num_pair_marginals : num_marginals;
    const data_size_t level_min_rows = dls->construct_min_rows;
    const bool direct = total <= static_cast<int>(gridDim.y);
    __shared__ int s_block_row;
    // One processing callsite for both modes. The direct mode never claims or waits on a reuse barrier;
    // overflow retains the original initial/next claim and both CTA barriers in their original order.
    int* claim = gridDim.x <= kDeviceLevelClaimColumns ?
      const_cast<CUDADeviceLevelState*>(dls)->construct_next_block + blockIdx.x : nullptr;
    for (int k = 0;; ++k) {
      int vb = static_cast<int>(blockIdx.y);
      if (!direct) {
        if (threadIdx.x == 0 && threadIdx.y == 0) {
          s_block_row = claim != nullptr ? atomicAdd(claim, 1) :
            static_cast<int>(blockIdx.y) + k * static_cast<int>(gridDim.y);
        }
        __syncthreads();
        vb = s_block_row;
      }
      if (vb >= total) {
        break;
      }
      const int pair = DeviceLevelBlockPair(dls, vb);
      PairJointBatchedBlock<ALL_ROWS, BATCH, CODE5, WORDS, FLAT, EPILOGUE_MODE, CODE_BITS>(
        pair_descs, cuda_gradients_and_hessians, data, column_meta, eff_num_compact_columns, column_hist_offsets_full,
        feature_partition_column_index_offsets, packed_partition_byte_offsets, num_data, min_data_in_leaf,
        min_sum_hessian_in_leaf, eff_per_pair_min_grid, eff_per_pair_min_rows, saturation_floor_total,
        eff_num_grad_quant_bins, eff_whole_row_partitions, eff_whole_row_joint, level_min_rows, block_prefix,
        marginal_descs, eff_num_marginals, dls, graph_params, shared_joint,
        static_cast<unsigned int>(pair), vb - dls->construct_block_start[pair], dls->construct_grid_y,
        dls->live_pairs);
      if (direct) {
        break;
      }
      __syncthreads();  // the next mapped block row reuses the joint tables (and s_block_row)
    }
  } else {
    // cuda_plan key pair_block_map: the pair and block row this block stands for (see BlockPrefix)
    unsigned int pair_index = blockIdx.z;
    int block_y = static_cast<int>(blockIdx.y);
    int level_grid_y = static_cast<int>(gridDim.y);
    int level_num_pairs = static_cast<int>(gridDim.z);
    if (block_prefix.num_pairs > 0) {
      BlockPrefixLookup(block_prefix, &pair_index, &block_y);
      level_grid_y = block_prefix.grid_y;
      level_num_pairs = block_prefix.num_pairs;
    }
    PairJointBatchedBlock<ALL_ROWS, BATCH, CODE5, WORDS, FLAT, EPILOGUE_MODE, CODE_BITS>(
      FALCATA_PAIR_JOINT_BATCHED_ARGS, shared_joint, pair_index, block_y, level_grid_y, level_num_pairs);
  }
}

template <bool ALL_ROWS, bool CODE5 = false, bool DL = false>
__global__ void CUDAConstructDiscretizedHistogramPairJointBatchedKernel(FALCATA_PAIR_JOINT_BATCHED_PARAMS) {
  PairJointBatchedBody<ALL_ROWS, 16, CODE5, false, false, 0, 5, DL>(FALCATA_PAIR_JOINT_BATCHED_ARGS);
}

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
constexpr bool kPairJointCappedBuild = true;
#define FALCATA_PAIR_JOINT_MAXNREG(n) __maxnreg__(n)
#else
constexpr bool kPairJointCappedBuild = false;
#define FALCATA_PAIR_JOINT_MAXNREG(n)
#endif

template <bool ALL_ROWS, int BATCH, int MAXREG, bool CODE5 = false, bool DL = false>
__global__ void FALCATA_PAIR_JOINT_MAXNREG(MAXREG)
CUDAConstructDiscretizedHistogramPairJointCappedKernel(FALCATA_PAIR_JOINT_BATCHED_PARAMS) {
  PairJointBatchedBody<ALL_ROWS, BATCH, CODE5, false, false, 0, 5, DL>(FALCATA_PAIR_JOINT_BATCHED_ARGS);
}

#undef FALCATA_PAIR_JOINT_MAXNREG

template <int BATCH, bool FLAT, int EPILOGUE_MODE, int CODE_BITS, bool DL = false, bool ALL_ROWS = false>
__global__ void CUDAConstructDiscretizedHistogramPairJointCode5WordKernel(FALCATA_PAIR_JOINT_BATCHED_PARAMS) {
  PairJointBatchedBody<ALL_ROWS, BATCH, true, true, FLAT, EPILOGUE_MODE, CODE_BITS, DL>(FALCATA_PAIR_JOINT_BATCHED_ARGS);
}

#undef FALCATA_PAIR_JOINT_BATCHED_ARGS
#undef FALCATA_PAIR_JOINT_BATCHED_PARAMS

}  // namespace Falcata

#endif  // USE_CUDA
#endif  // FALCATA_TREELEARNER_CUDA_CUDA_HISTOGRAM_CONSTRUCTOR_PAIR_JOINT_COMMON_CUH_
