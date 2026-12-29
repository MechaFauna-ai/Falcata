/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include "cuda_honest_tree.hpp"

#include <Falcata/network.h>
#include <Falcata/tree_split_math.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/log.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Falcata {

namespace {

constexpr int kHonestBlockSize = 256;
constexpr uint8_t kHonestFlagHasMissing = 1u;
constexpr uint8_t kHonestFlagDefaultLeft = 2u;
constexpr uint8_t kHonestFlagIsCat = 4u;

__host__ __device__ __forceinline__ uint64_t HonestMix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

inline double HonestLeafOutput(
    double sum_g, double sum_h, int32_t cnt, double parent_out,
    double l1, double l2, double max_delta, double ps) {
  if (cnt <= 0) return parent_out;
  const data_size_t num_data = static_cast<data_size_t>(cnt);
  if (!(sum_h + l2 > kEpsilon)) {
    return (ps > kEpsilon) ? SplitGainMath::ApplyPathSmoothing(0.0, ps, num_data, parent_out) : 0.0;
  }
  const bool use_max = (max_delta > 0.0);
  const bool use_smooth = (ps > kEpsilon);
  if (use_max) {
    if (use_smooth) {
      return SplitGainMath::CalculateLeafOutput<true, true, true>(
          sum_g, sum_h, l1, l2, max_delta, ps, num_data, parent_out);
    }
    return SplitGainMath::CalculateLeafOutput<true, true, false>(
        sum_g, sum_h, l1, l2, max_delta, ps, num_data, parent_out);
  }
  if (use_smooth) {
    return SplitGainMath::CalculateLeafOutput<true, false, true>(
        sum_g, sum_h, l1, l2, max_delta, ps, num_data, parent_out);
  }
  return SplitGainMath::CalculateLeafOutput<true, false, false>(
      sum_g, sum_h, l1, l2, max_delta, ps, num_data, parent_out);
}

template <bool USE_INDICES>
__global__ void HonestSplitCountKernel(
    const data_size_t* __restrict__ active_indices,
    const data_size_t num_active,
    const data_size_t row_offset,
    const uint64_t key_base,
    const uint64_t est_thresh,
    uint8_t* __restrict__ is_est,
    int32_t* __restrict__ block_struct_cnt,
    int32_t* __restrict__ block_est_cnt,
    int32_t* __restrict__ totals) {
  __shared__ int32_t s_sc[kHonestBlockSize];
  __shared__ int32_t s_ec[kHonestBlockSize];
  const data_size_t i = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int32_t sc = 0, ec = 0;
  if (i < num_active) {
    const data_size_t row = USE_INDICES ? __ldg(active_indices + i) : i;
    const uint64_t global_row = static_cast<uint64_t>(row) + static_cast<uint64_t>(row_offset);
    const uint64_t h = HonestMix64(key_base ^ (global_row * 0x9e3779b97f4a7c15ULL));
    const bool est = (h < est_thresh);
    is_est[i] = est ? 1u : 0u;
    sc = est ? 0 : 1;
    ec = est ? 1 : 0;
  }
  s_sc[threadIdx.x] = sc;
  s_ec[threadIdx.x] = ec;
  __syncthreads();
  for (int off = kHonestBlockSize >> 1; off > 0; off >>= 1) {
    if (threadIdx.x < off) {
      s_sc[threadIdx.x] += s_sc[threadIdx.x + off];
      s_ec[threadIdx.x] += s_ec[threadIdx.x + off];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    block_struct_cnt[blockIdx.x] = s_sc[0];
    block_est_cnt[blockIdx.x] = s_ec[0];
    atomicAdd(&totals[0], s_sc[0]);
    atomicAdd(&totals[1], s_ec[0]);
  }
}

template <bool USE_INDICES>
__global__ void HonestScatterIndicesKernel(
    const data_size_t* __restrict__ active_indices,
    const data_size_t num_active,
    const uint8_t* __restrict__ is_est,
    const int32_t* __restrict__ block_struct_off,
    const int32_t* __restrict__ block_est_off,
    data_size_t* __restrict__ struct_indices,
    data_size_t* __restrict__ est_indices) {
  __shared__ int32_t s_sscan[kHonestBlockSize];
  __shared__ int32_t s_escan[kHonestBlockSize];

  const data_size_t i = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const bool valid = (i < num_active);
  const bool est = valid && (is_est[i] != 0u);
  s_sscan[threadIdx.x] = (valid && !est) ? 1 : 0;
  s_escan[threadIdx.x] = est ? 1 : 0;
  __syncthreads();

  for (int off = 1; off < kHonestBlockSize; off <<= 1) {
    const int32_t sv = (threadIdx.x >= off) ? s_sscan[threadIdx.x - off] : 0;
    const int32_t ev = (threadIdx.x >= off) ? s_escan[threadIdx.x - off] : 0;
    __syncthreads();
    s_sscan[threadIdx.x] += sv;
    s_escan[threadIdx.x] += ev;
    __syncthreads();
  }

  if (valid) {
    const data_size_t row = USE_INDICES ? __ldg(active_indices + i) : i;
    if (est) {
      const int32_t pos = block_est_off[blockIdx.x] + s_escan[threadIdx.x] - 1;
      est_indices[pos] = row;
    } else {
      const int32_t pos = block_struct_off[blockIdx.x] + s_sscan[threadIdx.x] - 1;
      struct_indices[pos] = row;
    }
  }
}

__device__ __forceinline__ uint32_t HonestReadBin(const HonestNodeDesc& node_desc, const data_size_t row) {
  const uint8_t* ptr = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(node_desc.col_ptr_addr));
  uint32_t bin = 0;
  if (node_desc.bit_type == 8u) {
    bin = static_cast<uint32_t>(__ldg(ptr + row));
  } else if (node_desc.bit_type == kBit1ColumnBitType) {
    const uint8_t packed = __ldg(ptr + (row >> 3));
    bin = static_cast<uint32_t>((packed >> (row & 7)) & 0x1u);
  } else if (node_desc.bit_type == kBit2ColumnBitType) {
    const uint8_t packed = __ldg(ptr + (row >> 2));
    bin = static_cast<uint32_t>((packed >> ((row & 3) << 1)) & 0x3u);
  } else if (node_desc.bit_type == kNibbleColumnBitType) {
    const uint8_t packed = __ldg(ptr + (row >> 1));
    bin = static_cast<uint32_t>((packed >> ((row & 1) << 2)) & 0xfu);
  } else if (node_desc.bit_type == kSparse8ColumnBitType ||
             node_desc.bit_type == kSparse16ColumnBitType ||
             node_desc.bit_type == kSparse32ColumnBitType) {
    bin = ReadCUDASparseColumnBinByType(ptr, static_cast<uint8_t>(node_desc.bit_type), row);
  } else if (node_desc.bit_type == 4u) {
    bin = static_cast<uint32_t>((__ldg(ptr + static_cast<size_t>(row) * node_desc.col_stride) >> node_desc.col_shift) & 0xfu);
  } else if (node_desc.bit_type == kStrided8ColumnBitType) {
    bin = static_cast<uint32_t>(__ldg(ptr + static_cast<size_t>(row) * node_desc.col_stride));
  } else if (node_desc.bit_type == 16u) {
    bin = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(ptr) + row));
  } else {
    bin = __ldg(reinterpret_cast<const uint32_t*>(ptr) + row);
  }
  return (bin >= node_desc.min_bin && bin <= node_desc.max_bin) ? (bin + node_desc.delta) : node_desc.most_freq_bin;
}

template <bool CONST_HESS>
__global__ void HonestEstimateLeavesKernel(
    const data_size_t* __restrict__ est_indices,
    const data_size_t num_est,
    const HonestNodeDesc* __restrict__ nodes,
    const uint32_t* __restrict__ cat_words,
    const int num_leaves,
    const score_t* __restrict__ gradients,
    const score_t* __restrict__ hessians,
    double* __restrict__ leaf_grad,
    double* __restrict__ leaf_hess,
    int32_t* __restrict__ leaf_cnt,
    int32_t* __restrict__ est_leaf_ids) {
  const data_size_t i = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= num_est) return;
  const data_size_t row = __ldg(est_indices + i);
  int node = 0;
  if (num_leaves > 1) {
    while (node >= 0) {
      const HonestNodeDesc node_desc = nodes[node];
      const uint32_t bin = HonestReadBin(node_desc, row);
      bool go_left = false;
      if ((node_desc.flags & kHonestFlagIsCat) != 0u) {
        const uint32_t word_idx = bin >> 5;
        if (word_idx < node_desc.param1) {
          go_left = ((__ldg(cat_words + node_desc.param0 + word_idx) >> (bin & 31u)) & 1u) != 0u;
        }
      } else {
        if ((node_desc.flags & kHonestFlagHasMissing) != 0u && bin == node_desc.param0) {
          go_left = ((node_desc.flags & kHonestFlagDefaultLeft) != 0u);
        } else {
          go_left = (bin <= node_desc.param1);
        }
      }
      node = go_left ? node_desc.left_child : node_desc.right_child;
    }
    node = ~node;
  }
  est_leaf_ids[i] = node;
  const double g = static_cast<double>(__ldg(gradients + row));
  const double h = CONST_HESS ? 1.0 : static_cast<double>(__ldg(hessians + row));
  atomicAdd(&leaf_grad[node], g);
  atomicAdd(&leaf_hess[node], h);
  atomicAdd(&leaf_cnt[node], 1);
}

__global__ void HonestAssignEstLeavesKernel(
    const data_size_t* __restrict__ est_indices,
    const data_size_t num_est,
    const HonestNodeDesc* __restrict__ nodes,
    const uint32_t* __restrict__ cat_words,
    const int num_leaves,
    int32_t* __restrict__ est_leaf_ids) {
  const data_size_t i = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= num_est) return;
  const data_size_t row = __ldg(est_indices + i);
  int node = 0;
  if (num_leaves > 1) {
    while (node >= 0) {
      const HonestNodeDesc node_desc = nodes[node];
      const uint32_t bin = HonestReadBin(node_desc, row);
      bool go_left = false;
      if ((node_desc.flags & kHonestFlagIsCat) != 0u) {
        const uint32_t word_idx = bin >> 5;
        if (word_idx < node_desc.param1) {
          go_left = ((__ldg(cat_words + node_desc.param0 + word_idx) >> (bin & 31u)) & 1u) != 0u;
        }
      } else {
        if ((node_desc.flags & kHonestFlagHasMissing) != 0u && bin == node_desc.param0) {
          go_left = ((node_desc.flags & kHonestFlagDefaultLeft) != 0u);
        } else {
          go_left = (bin <= node_desc.param1);
        }
      }
      node = go_left ? node_desc.left_child : node_desc.right_child;
    }
    node = ~node;
  }
  est_leaf_ids[i] = node;
}

template <bool CONST_HESS>
__global__ void HonestReduceLeavesDetKernel(
    const data_size_t* __restrict__ est_indices,
    const int32_t* __restrict__ est_leaf_ids,
    const data_size_t num_est,
    const score_t* __restrict__ gradients,
    const score_t* __restrict__ hessians,
    double* __restrict__ leaf_grad,
    double* __restrict__ leaf_hess,
    int32_t* __restrict__ leaf_cnt) {
  const int leaf = static_cast<int>(blockIdx.x);
  __shared__ double s_g[kHonestBlockSize];
  __shared__ double s_h[kHonestBlockSize];
  __shared__ int32_t s_c[kHonestBlockSize];
  double g_acc = 0.0;
  double h_acc = 0.0;
  int32_t c_acc = 0;
  for (int64_t i = static_cast<int64_t>(threadIdx.x); i < static_cast<int64_t>(num_est);
       i += static_cast<int64_t>(blockDim.x)) {
    if (__ldg(est_leaf_ids + i) == leaf) {
      const data_size_t row = __ldg(est_indices + i);
      g_acc += static_cast<double>(__ldg(gradients + row));
      h_acc += CONST_HESS ? 1.0 : static_cast<double>(__ldg(hessians + row));
      ++c_acc;
    }
  }
  s_g[threadIdx.x] = g_acc;
  s_h[threadIdx.x] = h_acc;
  s_c[threadIdx.x] = c_acc;
  __syncthreads();
  for (int off = kHonestBlockSize >> 1; off > 0; off >>= 1) {
    if (threadIdx.x < off) {
      s_g[threadIdx.x] += s_g[threadIdx.x + off];
      s_h[threadIdx.x] += s_h[threadIdx.x + off];
      s_c[threadIdx.x] += s_c[threadIdx.x + off];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    leaf_grad[leaf] = s_g[0];
    leaf_hess[leaf] = s_h[0];
    leaf_cnt[leaf] = s_c[0];
  }
}

__global__ void HonestAddEstScoreKernel(
    const data_size_t* __restrict__ est_indices,
    const int32_t* __restrict__ est_leaf_ids,
    const data_size_t num_est,
    const double* __restrict__ leaf_value,
    double* __restrict__ out_score) {
  const data_size_t i = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < num_est) {
    const data_size_t row = __ldg(est_indices + i);
    const int32_t leaf = __ldg(est_leaf_ids + i);
    out_score[row] += __ldg(leaf_value + leaf);
  }
}

}  // namespace

bool CUDAHonestTreeHelper::SplitActiveIndices(
    const data_size_t* active_indices,
    const data_size_t num_active,
    const int honest_seed,
    const uint64_t sep_id,
    const double est_ratio,
    const bool fixed_separation,
    cudaStream_t stream,
    const data_size_t row_offset
#ifdef USE_NCCL
    , ncclComm_t nccl_comm
#endif
) {
#ifdef USE_NCCL
  const bool use_nccl = (nccl_comm != nullptr);
#else
  const bool use_nccl = false;
#endif  // USE_NCCL
  if (!use_nccl && num_active < 2) {
    fixed_cache_valid_ = false;
    num_struct_ = num_active;
    num_est_ = 0;
    global_num_struct_ = num_active;
    global_num_est_ = 0;
    return false;
  }
  if (fixed_separation && active_indices == nullptr && fixed_cache_valid_ &&
      cached_num_active_ == num_active && cached_seed_ == honest_seed &&
      cached_ratio_ == est_ratio) {
    return (global_num_struct_ > 0 && global_num_est_ > 0);
  }
  // Invalidate cached fixed separation before overwriting the shared partition buffers.
  fixed_cache_valid_ = false;

  const size_t n_u = static_cast<size_t>(std::max<data_size_t>(0, num_active));
  const size_t min_alloc = std::max<size_t>(1, n_u);
  if (d_struct_indices_.Size() < min_alloc) {
    d_struct_indices_.Resize(min_alloc);
    d_est_indices_.Resize(min_alloc);
  }
  if (n_u > 0 && d_is_est_.Size() < n_u) {
    d_is_est_.Resize(n_u);
    d_est_leaf_ids_.Resize(n_u);
  }
  const int n_blocks = std::max<int>(1, CUDABlockCount(std::max<data_size_t>(1, num_active), kHonestBlockSize));
  if (d_block_struct_cnt_.Size() < static_cast<size_t>(n_blocks)) {
    d_block_struct_cnt_.Resize(static_cast<size_t>(n_blocks));
    d_block_est_cnt_.Resize(static_cast<size_t>(n_blocks));
  }
  if (d_totals_.Size() < 2) {
    d_totals_.Resize(2);
  }
  CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_totals_.RawData(), 0, 2 * sizeof(int32_t), stream));

  const uint64_t key_base = HonestMix64(
      (static_cast<uint64_t>(static_cast<uint32_t>(honest_seed)) << 32) ^
      (sep_id * 0x517cc1b727220a95ULL) ^ 0x243f6a8885a308d3ULL);
  const long double scaled = static_cast<long double>(est_ratio) * 18446744073709551616.0L;
  const uint64_t est_thresh = (scaled >= 18446744073709551615.0L)
                                  ? UINT64_MAX
                                  : static_cast<uint64_t>(scaled);

  if (num_active > 0) {
    if (active_indices != nullptr) {
      HonestSplitCountKernel<true><<<n_blocks, kHonestBlockSize, 0, stream>>>(
          active_indices, num_active, row_offset, key_base, est_thresh,
          d_is_est_.RawData(), d_block_struct_cnt_.RawData(),
          d_block_est_cnt_.RawData(), d_totals_.RawData());
    } else {
      HonestSplitCountKernel<false><<<n_blocks, kHonestBlockSize, 0, stream>>>(
          nullptr, num_active, row_offset, key_base, est_thresh,
          d_is_est_.RawData(), d_block_struct_cnt_.RawData(),
          d_block_est_cnt_.RawData(), d_totals_.RawData());
    }
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
  }

  int32_t totals[2] = {0, 0};
  std::vector<int32_t> h_sc(static_cast<size_t>(n_blocks), 0);
  std::vector<int32_t> h_ec(static_cast<size_t>(n_blocks), 0);
  if (num_active > 0) {
    CopyFromCUDADeviceToHostAsync<int32_t>(totals, d_totals_.RawDataReadOnly(), 2, stream, __FILE__, __LINE__);
    CopyFromCUDADeviceToHostAsync<int32_t>(h_sc.data(), d_block_struct_cnt_.RawDataReadOnly(),
                                           static_cast<size_t>(n_blocks), stream, __FILE__, __LINE__);
    CopyFromCUDADeviceToHostAsync<int32_t>(h_ec.data(), d_block_est_cnt_.RawDataReadOnly(),
                                           static_cast<size_t>(n_blocks), stream, __FILE__, __LINE__);
  }
  int32_t global_totals[2] = {0, 0};
#ifdef USE_NCCL
  if (nccl_comm != nullptr) {
    NCCLAllReduce<int32_t>(d_totals_.RawDataReadOnly(), d_totals_.RawData(), 2, ncclInt32, ncclSum, nccl_comm, stream);
    CopyFromCUDADeviceToHostAsync<int32_t>(global_totals, d_totals_.RawDataReadOnly(), 2, stream, __FILE__, __LINE__);
  }
#endif  // USE_NCCL
  SynchronizeCUDAStream(stream, __FILE__, __LINE__);

  num_struct_ = totals[0];
  num_est_ = totals[1];
  global_num_struct_ = use_nccl ? global_totals[0] : totals[0];
  global_num_est_ = use_nccl ? global_totals[1] : totals[1];
  if (global_num_struct_ <= 0 || global_num_est_ <= 0) {
    return false;
  }

  if (num_active > 0) {
    int32_t s_off = 0, e_off = 0;
    for (int b = 0; b < n_blocks; ++b) {
      const int32_t cs = h_sc[static_cast<size_t>(b)];
      const int32_t ce = h_ec[static_cast<size_t>(b)];
      h_sc[static_cast<size_t>(b)] = s_off;
      h_ec[static_cast<size_t>(b)] = e_off;
      s_off += cs;
      e_off += ce;
    }
    CopyFromHostToCUDADeviceAsync<int32_t>(d_block_struct_cnt_.RawData(), h_sc.data(),
                                           static_cast<size_t>(n_blocks), stream, __FILE__, __LINE__);
    CopyFromHostToCUDADeviceAsync<int32_t>(d_block_est_cnt_.RawData(), h_ec.data(),
                                           static_cast<size_t>(n_blocks), stream, __FILE__, __LINE__);

    if (active_indices != nullptr) {
      HonestScatterIndicesKernel<true><<<n_blocks, kHonestBlockSize, 0, stream>>>(
          active_indices, num_active, d_is_est_.RawDataReadOnly(),
          d_block_struct_cnt_.RawDataReadOnly(), d_block_est_cnt_.RawDataReadOnly(),
          d_struct_indices_.RawData(), d_est_indices_.RawData());
    } else {
      HonestScatterIndicesKernel<false><<<n_blocks, kHonestBlockSize, 0, stream>>>(
          nullptr, num_active, d_is_est_.RawDataReadOnly(),
          d_block_struct_cnt_.RawDataReadOnly(), d_block_est_cnt_.RawDataReadOnly(),
          d_struct_indices_.RawData(), d_est_indices_.RawData());
    }
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
  }

  if (fixed_separation && active_indices == nullptr) {
    fixed_cache_valid_ = true;
    cached_num_active_ = num_active;
    cached_seed_ = honest_seed;
    cached_ratio_ = est_ratio;
  }
  return true;
}

void CUDAHonestTreeHelper::ReestimateLeaves(
    CUDATree* tree,
    const Dataset* train_data,
    const CUDAColumnData* column_data,
    const Config* config,
    const score_t* gradients,
    const score_t* hessians,
    const bool is_constant_hessian,
    cudaStream_t stream
#ifdef USE_NCCL
    , ncclComm_t nccl_comm
#endif
) {
  CHECK_NOTNULL(tree);
  CHECK_NOTNULL(train_data);
  CHECK_NOTNULL(column_data);
  CHECK_NOTNULL(config);
  if (global_num_est_ <= 0 || tree->num_leaves() <= 0) {
    return;
  }

  const int num_leaves = tree->num_leaves();
  const int num_nodes = num_leaves - 1;
  std::vector<HonestNodeDesc> h_nodes(static_cast<size_t>(std::max(0, num_nodes)));
  std::vector<uint32_t> h_cat_words;

  const bool use_packed = !column_data->original_column_view_active() && column_data->packed_column_view_active();
  for (int u = 0; u < num_nodes; ++u) {
    const int inner = tree->split_feature_inner(u);
    const int col = column_data->feature_to_column(inner);
    const uint8_t* ptr = use_packed ? column_data->packed_column_data(col) : column_data->GetColumnData(col);
    uint8_t bt = use_packed ? column_data->packed_column_bit_type(col) : column_data->column_bit_type(col);
    uint32_t stride = use_packed ? static_cast<uint32_t>(std::max(0, column_data->packed_column_stride(col))) : 0u;
    uint8_t shift = use_packed ? column_data->packed_column_shift(col) : 0u;
    if (ptr == nullptr) {
      ptr = column_data->OriginalColumnPointer(col);
      bt = column_data->original_column_bit_type(col);
      stride = 0u;
      shift = 0u;
    }
    CHECK_NOTNULL(ptr);
    const uint32_t min_bin = column_data->feature_min_bin(inner);
    const uint32_t max_bin = column_data->feature_max_bin(inner);
    const uint32_t offset = column_data->feature_offset(inner);
    const int8_t dt = tree->decision_type(u);

    HonestNodeDesc node_desc{};
    node_desc.col_ptr_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr));
    node_desc.col_stride = stride;
    node_desc.bit_type = bt;
    node_desc.col_shift = shift;
    node_desc.min_bin = min_bin;
    node_desc.max_bin = max_bin;
    node_desc.delta = offset - min_bin;
    node_desc.most_freq_bin = column_data->feature_most_freq_bin(inner);
    node_desc.left_child = tree->left_child(u);
    node_desc.right_child = tree->right_child(u);

    if ((dt & kCategoricalMask) != 0) {
      node_desc.flags = kHonestFlagIsCat;
      const int cat_idx = static_cast<int>(tree->threshold_in_bin(u));
      const int b0 = tree->cat_boundaries_inner(cat_idx);
      const int b1 = tree->cat_boundaries_inner(cat_idx + 1);
      node_desc.param0 = static_cast<uint32_t>(h_cat_words.size());
      node_desc.param1 = static_cast<uint32_t>(b1 - b0);
      for (int k = b0; k < b1; ++k) {
        h_cat_words.push_back(tree->cat_threshold_inner(k));
      }
    } else {
      const int8_t mt = (dt >> 2) & 3;
      node_desc.flags = ((mt == 1 || mt == 2) ? kHonestFlagHasMissing : 0u) |
                        (((dt & kDefaultLeftMask) != 0) ? kHonestFlagDefaultLeft : 0u);
      node_desc.param0 = (mt == 1) ? column_data->feature_default_bin(inner)
                                   : ((mt == 2) ? (max_bin - min_bin + offset) : 0u);
      node_desc.param1 = tree->threshold_in_bin(u);
    }
    h_nodes[static_cast<size_t>(u)] = node_desc;
  }

  if (num_nodes > 0) {
    if (d_nodes_.Size() < h_nodes.size()) d_nodes_.Resize(h_nodes.size());
    CopyFromHostToCUDADeviceAsync<HonestNodeDesc>(
        d_nodes_.RawData(), h_nodes.data(), h_nodes.size(), stream, __FILE__, __LINE__);
  }
  if (!h_cat_words.empty()) {
    if (d_cat_words_.Size() < h_cat_words.size()) d_cat_words_.Resize(h_cat_words.size());
    CopyFromHostToCUDADeviceAsync<uint32_t>(
        d_cat_words_.RawData(), h_cat_words.data(), h_cat_words.size(), stream, __FILE__, __LINE__);
  }
  if (d_leaf_grad_.Size() < static_cast<size_t>(num_leaves)) {
    d_leaf_grad_.Resize(static_cast<size_t>(num_leaves));
    d_leaf_hess_.Resize(static_cast<size_t>(num_leaves));
    d_leaf_cnt_.Resize(static_cast<size_t>(num_leaves));
  }
  CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_leaf_grad_.RawData(), 0, static_cast<size_t>(num_leaves) * sizeof(double), stream));
  CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_leaf_hess_.RawData(), 0, static_cast<size_t>(num_leaves) * sizeof(double), stream));
  CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_leaf_cnt_.RawData(), 0, static_cast<size_t>(num_leaves) * sizeof(int32_t), stream));

  if (num_est_ > 0) {
    const int n_blocks = std::max<int>(1, CUDABlockCount(num_est_, kHonestBlockSize));
    if (config != nullptr && config->deterministic) {
      HonestAssignEstLeavesKernel<<<n_blocks, kHonestBlockSize, 0, stream>>>(
          d_est_indices_.RawDataReadOnly(), num_est_,
          num_nodes > 0 ? d_nodes_.RawDataReadOnly() : nullptr,
          h_cat_words.empty() ? nullptr : d_cat_words_.RawDataReadOnly(),
          num_leaves, d_est_leaf_ids_.RawData());
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
      if (is_constant_hessian) {
        HonestReduceLeavesDetKernel<true><<<num_leaves, kHonestBlockSize, 0, stream>>>(
            d_est_indices_.RawDataReadOnly(), d_est_leaf_ids_.RawDataReadOnly(), num_est_,
            gradients, hessians,
            d_leaf_grad_.RawData(), d_leaf_hess_.RawData(), d_leaf_cnt_.RawData());
      } else {
        HonestReduceLeavesDetKernel<false><<<num_leaves, kHonestBlockSize, 0, stream>>>(
            d_est_indices_.RawDataReadOnly(), d_est_leaf_ids_.RawDataReadOnly(), num_est_,
            gradients, hessians,
            d_leaf_grad_.RawData(), d_leaf_hess_.RawData(), d_leaf_cnt_.RawData());
      }
    } else if (is_constant_hessian) {
      HonestEstimateLeavesKernel<true><<<n_blocks, kHonestBlockSize, 0, stream>>>(
          d_est_indices_.RawDataReadOnly(), num_est_,
          num_nodes > 0 ? d_nodes_.RawDataReadOnly() : nullptr,
          h_cat_words.empty() ? nullptr : d_cat_words_.RawDataReadOnly(),
          num_leaves, gradients, hessians,
          d_leaf_grad_.RawData(), d_leaf_hess_.RawData(), d_leaf_cnt_.RawData(),
          d_est_leaf_ids_.RawData());
    } else {
      HonestEstimateLeavesKernel<false><<<n_blocks, kHonestBlockSize, 0, stream>>>(
          d_est_indices_.RawDataReadOnly(), num_est_,
          num_nodes > 0 ? d_nodes_.RawDataReadOnly() : nullptr,
          h_cat_words.empty() ? nullptr : d_cat_words_.RawDataReadOnly(),
          num_leaves, gradients, hessians,
          d_leaf_grad_.RawData(), d_leaf_hess_.RawData(), d_leaf_cnt_.RawData(),
          d_est_leaf_ids_.RawData());
    }
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
  }

#ifdef USE_NCCL
  if (nccl_comm != nullptr) {
    NCCLAllReduce<double>(d_leaf_grad_.RawDataReadOnly(), d_leaf_grad_.RawData(),
                          static_cast<size_t>(num_leaves), ncclFloat64, ncclSum, nccl_comm, stream);
    NCCLAllReduce<double>(d_leaf_hess_.RawDataReadOnly(), d_leaf_hess_.RawData(),
                          static_cast<size_t>(num_leaves), ncclFloat64, ncclSum, nccl_comm, stream);
    NCCLAllReduce<int32_t>(d_leaf_cnt_.RawDataReadOnly(), d_leaf_cnt_.RawData(),
                           static_cast<size_t>(num_leaves), ncclInt32, ncclSum, nccl_comm, stream);
  }
#endif  // USE_NCCL

  std::vector<double> h_lg(static_cast<size_t>(num_leaves));
  std::vector<double> h_lh(static_cast<size_t>(num_leaves));
  std::vector<int32_t> h_lc(static_cast<size_t>(num_leaves));
  CopyFromCUDADeviceToHostAsync<double>(h_lg.data(), d_leaf_grad_.RawDataReadOnly(),
                                        static_cast<size_t>(num_leaves), stream, __FILE__, __LINE__);
  CopyFromCUDADeviceToHostAsync<double>(h_lh.data(), d_leaf_hess_.RawDataReadOnly(),
                                        static_cast<size_t>(num_leaves), stream, __FILE__, __LINE__);
  CopyFromCUDADeviceToHostAsync<int32_t>(h_lc.data(), d_leaf_cnt_.RawDataReadOnly(),
                                         static_cast<size_t>(num_leaves), stream, __FILE__, __LINE__);
  SynchronizeCUDAStream(stream, __FILE__, __LINE__);
  if (Network::num_machines() > 1) {
    // Honest CUDA training currently rejects multi-machine/multi-GPU modes up front; guard
    // against future feature-parallel enablement summing replicated rows across workers.
    CHECK_NE(config->tree_learner, std::string("feature"));
    h_lg = Network::GlobalSum(&h_lg);
    h_lh = Network::GlobalSum(&h_lh);
    h_lc = Network::GlobalSum(&h_lc);
  }

  const double l1 = config->lambda_l1;
  const double l2 = config->lambda_l2;
  const double max_delta = config->max_delta_step;
  const double ps = config->path_smooth;

  if (num_leaves == 1) {
    if (h_lc[0] > 0) {
      tree->SetLeafOutput(0, HonestLeafOutput(h_lg[0], h_lh[0], h_lc[0], 0.0, l1, l2, max_delta, 0.0));
    }
    tree->SyncLeafOutputFromHostToCUDA(stream);
    return;
  }

  // Build topological order from root (node 0) for bottom-up estimation sums and
  // top-down path-smoothed / empty-leaf ancestor fallback.
  std::vector<int> topo;
  topo.reserve(static_cast<size_t>(num_nodes));
  topo.push_back(0);
  for (size_t idx = 0; idx < topo.size(); ++idx) {
    const int u = topo[idx];
    const int lc = tree->left_child(u);
    const int rc = tree->right_child(u);
    if (lc >= 0) topo.push_back(lc);
    if (rc >= 0) topo.push_back(rc);
  }
  std::vector<double> node_g(static_cast<size_t>(num_nodes), 0.0);
  std::vector<double> node_h(static_cast<size_t>(num_nodes), 0.0);
  std::vector<int32_t> node_c(static_cast<size_t>(num_nodes), 0);
  for (int idx = static_cast<int>(topo.size()) - 1; idx >= 0; --idx) {
    const int u = topo[static_cast<size_t>(idx)];
    const int lc = tree->left_child(u);
    const int rc = tree->right_child(u);
    const double lg = (lc < 0) ? h_lg[static_cast<size_t>(~lc)] : node_g[static_cast<size_t>(lc)];
    const double lh = (lc < 0) ? h_lh[static_cast<size_t>(~lc)] : node_h[static_cast<size_t>(lc)];
    const int32_t ln = (lc < 0) ? h_lc[static_cast<size_t>(~lc)] : node_c[static_cast<size_t>(lc)];
    const double rg = (rc < 0) ? h_lg[static_cast<size_t>(~rc)] : node_g[static_cast<size_t>(rc)];
    const double rh = (rc < 0) ? h_lh[static_cast<size_t>(~rc)] : node_h[static_cast<size_t>(rc)];
    const int32_t rn = (rc < 0) ? h_lc[static_cast<size_t>(~rc)] : node_c[static_cast<size_t>(rc)];
    node_g[static_cast<size_t>(u)] = lg + rg;
    node_h[static_cast<size_t>(u)] = lh + rh;
    node_c[static_cast<size_t>(u)] = ln + rn;
  }

  std::vector<double> node_out(static_cast<size_t>(num_nodes), 0.0);
  for (size_t idx = 0; idx < topo.size(); ++idx) {
    const int u = topo[idx];
    const double parent_out = (u == 0) ? 0.0 : node_out[static_cast<size_t>(u)];
    const double cur_out = (node_c[static_cast<size_t>(u)] > 0)
        ? HonestLeafOutput(node_g[static_cast<size_t>(u)], node_h[static_cast<size_t>(u)],
                           node_c[static_cast<size_t>(u)], parent_out, l1, l2, max_delta,
                           (u == 0) ? 0.0 : ps)
        : parent_out;
    node_out[static_cast<size_t>(u)] = cur_out;
    const int lc = tree->left_child(u);
    const int rc = tree->right_child(u);
    if (lc >= 0) {
      node_out[static_cast<size_t>(lc)] = cur_out;
    } else {
      const int leaf = ~lc;
      const double out = (h_lc[static_cast<size_t>(leaf)] > 0)
          ? HonestLeafOutput(h_lg[static_cast<size_t>(leaf)], h_lh[static_cast<size_t>(leaf)],
                             h_lc[static_cast<size_t>(leaf)], cur_out, l1, l2, max_delta, ps)
          : cur_out;
      tree->SetLeafOutput(leaf, out);
    }
    if (rc >= 0) {
      node_out[static_cast<size_t>(rc)] = cur_out;
    } else {
      const int leaf = ~rc;
      const double out = (h_lc[static_cast<size_t>(leaf)] > 0)
          ? HonestLeafOutput(h_lg[static_cast<size_t>(leaf)], h_lh[static_cast<size_t>(leaf)],
                             h_lc[static_cast<size_t>(leaf)], cur_out, l1, l2, max_delta, ps)
          : cur_out;
      tree->SetLeafOutput(leaf, out);
    }
  }
  tree->SyncLeafOutputFromHostToCUDA(stream);
}

void CUDAHonestTreeHelper::AddEstimationPredictionToScore(
    const double* cuda_leaf_value,
    double* out_score,
    cudaStream_t stream) const {
  if (num_est_ <= 0) return;
  const int n_blocks = std::max<int>(1, CUDABlockCount(num_est_, kHonestBlockSize));
  HonestAddEstScoreKernel<<<n_blocks, kHonestBlockSize, 0, stream>>>(
      d_est_indices_.RawDataReadOnly(),
      d_est_leaf_ids_.RawDataReadOnly(),
      num_est_,
      cuda_leaf_value,
      out_score);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

__global__ void HonestFilterNonPositiveWeightKernel(
    const data_size_t* __restrict__ est_indices,
    const label_t* __restrict__ weights,
    const data_size_t num_est,
    const int32_t* __restrict__ est_leaf_ids,
    int32_t* __restrict__ out_leaf_ids) {
  const data_size_t i = static_cast<data_size_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < num_est) {
    const data_size_t row = est_indices[i];
    out_leaf_ids[i] = (weights[row] > static_cast<label_t>(0)) ? est_leaf_ids[i] : -1;
  }
}

void CUDAHonestTreeHelper::BuildEstimationRenewalWindows(
    const Tree* tree,
    const ObjectiveFunction* obj,
    const data_size_t* bagging_mapper,
    cudaStream_t stream,
    std::vector<data_size_t>* out_host_sorted_indices,
    std::vector<data_size_t>* out_bucket_starts,
    std::vector<data_size_t>* out_bucket_counts,
    std::vector<int>* out_leaf_to_bucket,
    std::vector<std::vector<int>>* out_disjoint_batches,
#ifdef USE_NCCL
    ncclComm_t nccl_comm,
#endif
    const label_t* cuda_weights
) {
  const int num_leaves = (tree != nullptr) ? tree->num_leaves() : 0;
  out_host_sorted_indices->clear();
  out_bucket_starts->clear();
  out_bucket_counts->clear();
  out_leaf_to_bucket->assign(static_cast<size_t>(std::max(0, num_leaves)), -1);
  out_disjoint_batches->clear();
  if (global_num_est_ <= 0 || num_leaves <= 0) {
    return;
  }
  std::vector<data_size_t> h_est_idx(static_cast<size_t>(std::max<data_size_t>(0, num_est_)));
  std::vector<int32_t> h_est_leaf(static_cast<size_t>(std::max<data_size_t>(0, num_est_)));
  if (num_est_ > 0) {
    const bool filter_weights_on_device =
        obj->HasRenewalRowFilter() && !obj->HasMissingLabels() &&
        bagging_mapper == nullptr && cuda_weights != nullptr;
    const int32_t* d_leaf_src = d_est_leaf_ids_.RawDataReadOnly();
    if (filter_weights_on_device) {
      if (d_est_leaf_filtered_.Size() < static_cast<size_t>(num_est_)) {
        d_est_leaf_filtered_.Resize(static_cast<size_t>(num_est_));
      }
      const int n_blocks = std::max<int>(1, CUDABlockCount(num_est_, kHonestBlockSize));
      HonestFilterNonPositiveWeightKernel<<<n_blocks, kHonestBlockSize, 0, stream>>>(
          d_est_indices_.RawDataReadOnly(), cuda_weights, num_est_,
          d_est_leaf_ids_.RawDataReadOnly(), d_est_leaf_filtered_.RawData());
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
      d_leaf_src = d_est_leaf_filtered_.RawDataReadOnly();
    }
    CopyFromCUDADeviceToHostAsync<data_size_t>(
        h_est_idx.data(), d_est_indices_.RawDataReadOnly(), static_cast<size_t>(num_est_), stream, __FILE__, __LINE__);
    CopyFromCUDADeviceToHostAsync<int32_t>(
        h_est_leaf.data(), d_leaf_src, static_cast<size_t>(num_est_), stream, __FILE__, __LINE__);
    SynchronizeCUDAStream(stream, __FILE__, __LINE__);
    if (obj->HasRenewalRowFilter() && !filter_weights_on_device) {
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (data_size_t i = 0; i < num_est_; ++i) {
        if (!obj->HasLabelledRow(&h_est_idx[static_cast<size_t>(i)], bagging_mapper, 1)) {
          h_est_leaf[static_cast<size_t>(i)] = -1;
        }
      }
    }
  }

  std::vector<data_size_t> leaf_counts(static_cast<size_t>(num_leaves), 0);
  for (data_size_t i = 0; i < num_est_; ++i) {
    const int leaf = h_est_leaf[static_cast<size_t>(i)];
    if (leaf >= 0 && leaf < num_leaves) {
      ++leaf_counts[static_cast<size_t>(leaf)];
    }
  }
  std::vector<data_size_t> global_leaf_counts = leaf_counts;
#ifdef USE_NCCL
  if (nccl_comm != nullptr) {
    CUDAVector<data_size_t> d_lc(static_cast<size_t>(num_leaves));
    CopyFromHostToCUDADeviceAsync<data_size_t>(
        d_lc.RawData(), leaf_counts.data(), static_cast<size_t>(num_leaves), stream, __FILE__, __LINE__);
    NCCLAllReduce<data_size_t>(d_lc.RawDataReadOnly(), d_lc.RawData(),
                               static_cast<size_t>(num_leaves), ncclInt32, ncclSum, nccl_comm, stream);
    CopyFromCUDADeviceToHostAsync<data_size_t>(
        global_leaf_counts.data(), d_lc.RawDataReadOnly(), static_cast<size_t>(num_leaves), stream, __FILE__, __LINE__);
    SynchronizeCUDAStream(stream, __FILE__, __LINE__);
  }
#endif  // USE_NCCL

  // Compute DFS leaf order, parent links, and node depths so every internal subtree is one
  // contiguous range inside [0, num_est_) with zero row duplication.
  const int n_nodes = std::max(0, num_leaves - 1);
  std::vector<int> dfs_leaves;
  dfs_leaves.reserve(static_cast<size_t>(num_leaves));
  std::vector<int> node_parent(static_cast<size_t>(n_nodes), -1);
  std::vector<int> node_depth(static_cast<size_t>(n_nodes), 0);
  std::vector<int> leaf_parent_arr(static_cast<size_t>(num_leaves), -1);
  std::vector<int> bfs;
  if (num_leaves == 1) {
    dfs_leaves.push_back(0);
  } else {
    bfs.reserve(static_cast<size_t>(n_nodes));
    bfs.push_back(0);
    for (size_t q = 0; q < bfs.size(); ++q) {
      const int u = bfs[q];
      const int lc = tree->left_child(u);
      const int rc = tree->right_child(u);
      if (lc >= 0) {
        node_parent[static_cast<size_t>(lc)] = u;
        node_depth[static_cast<size_t>(lc)] = node_depth[static_cast<size_t>(u)] + 1;
        bfs.push_back(lc);
      } else {
        leaf_parent_arr[static_cast<size_t>(~lc)] = u;
      }
      if (rc >= 0) {
        node_parent[static_cast<size_t>(rc)] = u;
        node_depth[static_cast<size_t>(rc)] = node_depth[static_cast<size_t>(u)] + 1;
        bfs.push_back(rc);
      } else {
        leaf_parent_arr[static_cast<size_t>(~rc)] = u;
      }
    }
    std::vector<int> stack;
    stack.reserve(static_cast<size_t>(num_leaves));
    stack.push_back(0);
    while (!stack.empty()) {
      const int u = stack.back();
      stack.pop_back();
      if (u < 0) {
        dfs_leaves.push_back(~u);
      } else {
        stack.push_back(tree->right_child(u));
        stack.push_back(tree->left_child(u));
      }
    }
  }

  std::vector<data_size_t> leaf_starts(static_cast<size_t>(num_leaves), 0);
  std::vector<data_size_t> cursor(static_cast<size_t>(num_leaves), 0);
  std::vector<int> leaf_batch;
  data_size_t offset = 0;
  bool has_empty_leaf = false;
  for (int l : dfs_leaves) {
    leaf_starts[static_cast<size_t>(l)] = offset;
    cursor[static_cast<size_t>(l)] = offset;
    const data_size_t local_cnt = leaf_counts[static_cast<size_t>(l)];
    const data_size_t global_cnt = global_leaf_counts[static_cast<size_t>(l)];
    if (global_cnt > 0) {
      const int bucket_id = static_cast<int>(out_bucket_starts->size());
      (*out_leaf_to_bucket)[static_cast<size_t>(l)] = bucket_id;
      out_bucket_starts->push_back(offset);
      out_bucket_counts->push_back(local_cnt);
      leaf_batch.push_back(bucket_id);
    } else {
      has_empty_leaf = true;
    }
    offset += local_cnt;
  }
  out_host_sorted_indices->resize(static_cast<size_t>(offset));
  for (data_size_t i = 0; i < num_est_; ++i) {
    const int leaf = h_est_leaf[static_cast<size_t>(i)];
    if (leaf >= 0 && leaf < num_leaves) {
      (*out_host_sorted_indices)[static_cast<size_t>(cursor[static_cast<size_t>(leaf)]++)] =
          h_est_idx[static_cast<size_t>(i)];
    }
  }
  if (!leaf_batch.empty()) {
    out_disjoint_batches->push_back(std::move(leaf_batch));
  }

  // For globally empty estimation leaves, register their nearest globally-nonempty ancestor subtrees.
  // Each ancestor subtree is an exact contiguous slice [node_start[u], node_start[u] + node_cnt[u])
  // inside out_host_sorted_indices, and ancestors at the same depth are pairwise disjoint.
  if (has_empty_leaf && num_leaves > 1 && global_num_est_ > 0) {
    std::vector<data_size_t> node_start(static_cast<size_t>(n_nodes), 0);
    std::vector<data_size_t> node_cnt(static_cast<size_t>(n_nodes), 0);
    std::vector<data_size_t> global_node_cnt(static_cast<size_t>(n_nodes), 0);
    for (auto it = bfs.rbegin(); it != bfs.rend(); ++it) {
      const int u = *it;
      const int lc = tree->left_child(u);
      const int rc = tree->right_child(u);
      const data_size_t l_start = (lc >= 0) ? node_start[static_cast<size_t>(lc)] : leaf_starts[static_cast<size_t>(~lc)];
      const data_size_t l_cnt = (lc >= 0) ? node_cnt[static_cast<size_t>(lc)] : leaf_counts[static_cast<size_t>(~lc)];
      const data_size_t r_start = (rc >= 0) ? node_start[static_cast<size_t>(rc)] : leaf_starts[static_cast<size_t>(~rc)];
      const data_size_t r_cnt = (rc >= 0) ? node_cnt[static_cast<size_t>(rc)] : leaf_counts[static_cast<size_t>(~rc)];
      const data_size_t gl_cnt = (lc >= 0) ? global_node_cnt[static_cast<size_t>(lc)] : global_leaf_counts[static_cast<size_t>(~lc)];
      const data_size_t gr_cnt = (rc >= 0) ? global_node_cnt[static_cast<size_t>(rc)] : global_leaf_counts[static_cast<size_t>(~rc)];
      node_start[static_cast<size_t>(u)] = (l_cnt > 0) ? l_start : r_start;
      node_cnt[static_cast<size_t>(u)] = l_cnt + r_cnt;
      global_node_cnt[static_cast<size_t>(u)] = gl_cnt + gr_cnt;
    }
    std::unordered_map<int, int> ancestor_to_bucket;
    std::unordered_map<int, std::vector<int>> depth_to_buckets;
    int max_ancestor_depth = -1;
    for (int l = 0; l < num_leaves; ++l) {
      if ((*out_leaf_to_bucket)[static_cast<size_t>(l)] >= 0) continue;
      int u = leaf_parent_arr[static_cast<size_t>(l)];
      while (u >= 0 && global_node_cnt[static_cast<size_t>(u)] == 0) {
        u = node_parent[static_cast<size_t>(u)];
      }
      if (u < 0) continue;
      auto it = ancestor_to_bucket.find(u);
      if (it != ancestor_to_bucket.end()) {
        (*out_leaf_to_bucket)[static_cast<size_t>(l)] = it->second;
        continue;
      }
      const int bucket_id = static_cast<int>(out_bucket_starts->size());
      ancestor_to_bucket[u] = bucket_id;
      (*out_leaf_to_bucket)[static_cast<size_t>(l)] = bucket_id;
      out_bucket_starts->push_back(node_start[static_cast<size_t>(u)]);
      out_bucket_counts->push_back(node_cnt[static_cast<size_t>(u)]);
      const int d = node_depth[static_cast<size_t>(u)];
      depth_to_buckets[d].push_back(bucket_id);
      if (d > max_ancestor_depth) max_ancestor_depth = d;
    }
    for (int d = 0; d <= max_ancestor_depth; ++d) {
      auto it = depth_to_buckets.find(d);
      if (it != depth_to_buckets.end() && !it->second.empty()) {
        out_disjoint_batches->push_back(std::move(it->second));
      }
    }
  }
  if (!out_host_sorted_indices->empty()) {
    if (d_renew_sorted_indices_.Size() < out_host_sorted_indices->size()) {
      d_renew_sorted_indices_.Resize(out_host_sorted_indices->size());
    }
    CopyFromHostToCUDADeviceAsync<data_size_t>(
        d_renew_sorted_indices_.RawData(), out_host_sorted_indices->data(),
        out_host_sorted_indices->size(), stream, __FILE__, __LINE__);
    SynchronizeCUDAStream(stream, __FILE__, __LINE__);
  }
}

void CUDAHonestTreeHelper::UploadRenewalBatch(
    const std::vector<int>& batch_buckets,
    const std::vector<data_size_t>& bucket_starts,
    const std::vector<data_size_t>& bucket_counts,
    cudaStream_t stream) {
  const size_t n = batch_buckets.size();
  if (n == 0) return;
  std::vector<data_size_t> starts(n);
  std::vector<data_size_t> counts(n);
  for (size_t i = 0; i < n; ++i) {
    const int b = batch_buckets[i];
    starts[i] = bucket_starts[static_cast<size_t>(b)];
    counts[i] = bucket_counts[static_cast<size_t>(b)];
  }
  if (d_renew_nonempty_starts_.Size() < n) {
    d_renew_nonempty_starts_.Resize(n);
    d_renew_nonempty_counts_.Resize(n);
    d_renew_nonempty_values_.Resize(n);
  }
  CopyFromHostToCUDADeviceAsync<data_size_t>(
      d_renew_nonempty_starts_.RawData(), starts.data(), n, stream, __FILE__, __LINE__);
  CopyFromHostToCUDADeviceAsync<data_size_t>(
      d_renew_nonempty_counts_.RawData(), counts.data(), n, stream, __FILE__, __LINE__);
  SynchronizeCUDAStream(stream, __FILE__, __LINE__);
}

}  // namespace Falcata

#endif  // USE_CUDA
