/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include "cuda_histogram_constructor_pair_joint.hpp"
#include "cuda_histogram_constructor_pair_joint_common.cuh"

#include <Falcata/cuda/cuda_device_sm.hpp>
#include <Falcata/utils/log.h>

#include <algorithm>
#include <vector>

namespace Falcata {

const PairJointLimits& PairJointDeviceLimits() {
  static thread_local std::vector<PairJointLimits> by_device;
  int device = 0;
  CUDASUCCESS_OR_FATAL(cudaGetDevice(&device));
  if (static_cast<size_t>(device) >= by_device.size()) {
    by_device.resize(static_cast<size_t>(device) + 1);
  }
  PairJointLimits& limits = by_device[device];
  if (!limits.ready) {
    // Every instantiation launched with the shapes these limits bound: the host-launched gather and direct kernels,
    // and the device-level gather and code-view kernels (cuda_plan key device_levels), which use the same block
    // shape. Their register counts differ, and depend on the compiler (CUDA 13.2 gives the device-level kernels 72
    // registers, so they cannot launch 1024 threads where the host-launched ones can).
    using KernelFn = decltype(&CUDAConstructDiscretizedHistogramPairJointBatchedKernel<false>);
    const KernelFn kernels[] = {
      CUDAConstructDiscretizedHistogramPairJointBatchedKernel<false>,
      CUDAConstructDiscretizedHistogramPairJointBatchedKernel<true>,
      CUDAConstructDiscretizedHistogramPairJointBatchedKernel<false, false, true>,
      CUDAConstructDiscretizedHistogramPairJointBatchedKernel<false, true, true>,
    };
    int regs = 1;
    int max_threads = 1024;
    for (const KernelFn kernel : kernels) {
      cudaFuncAttributes attr;
      CUDASUCCESS_OR_FATAL(cudaFuncGetAttributes(&attr, kernel));
      regs = std::max(regs, attr.numRegs);
      max_threads = std::min(max_threads, attr.maxThreadsPerBlock);
    }
    int regs_per_sm = 0;
    int threads_per_sm = 0;
    CUDASUCCESS_OR_FATAL(cudaDeviceGetAttribute(&regs_per_sm, cudaDevAttrMaxRegistersPerMultiprocessor, device));
    CUDASUCCESS_OR_FATAL(cudaDeviceGetAttribute(&threads_per_sm, cudaDevAttrMaxThreadsPerMultiProcessor, device));
    const int regs_per_warp = (regs * 32 + 255) / 256 * 256;
    limits.warps_by_regs = std::max(1, regs_per_sm / regs_per_warp);
    limits.warps_per_sm = std::max(1, threads_per_sm / 32);
    limits.max_threads = max_threads;
    limits.ready = true;
  }
  return limits;
}

int PairJointMaxThreadsPerBlock() {
  return PairJointDeviceLimits().max_threads;
}

int PairJointResidentWarps(const int threads) {
  const PairJointLimits& limits = PairJointDeviceLimits();
  const int block_warps = std::max(1, (threads + 31) / 32);
  return std::min(limits.warps_by_regs / block_warps, limits.warps_per_sm / block_warps) * block_warps;
}

PairJointCappedBuild PairJointCapped() {
  return {CUDAConstructDiscretizedHistogramPairJointCappedKernel<false, 15, 48>,
          CUDAConstructDiscretizedHistogramPairJointCappedKernel<true, 12, 48>,
          CUDAConstructDiscretizedHistogramPairJointCappedKernel<false, 12, 48, true>};
}

PairJointCappedDLBuild PairJointCappedDL() {
  return {CUDAConstructDiscretizedHistogramPairJointCappedKernel<false, 15, 48, false, true>,
          CUDAConstructDiscretizedHistogramPairJointCappedKernel<false, 12, 48, true, true>};
}

int PairJointCode5MaxThreads(const PairJointKernelFn kernel) {
  struct Entry {
    int device;
    PairJointKernelFn kernel;
    int max_threads;
  };
  static thread_local std::vector<Entry> entries;
  int device = 0;
  CUDASUCCESS_OR_FATAL(cudaGetDevice(&device));
  for (const Entry& e : entries) {
    if (e.device == device && e.kernel == kernel) return e.max_threads;
  }
  cudaFuncAttributes attr;
  CUDASUCCESS_OR_FATAL(cudaFuncGetAttributes(&attr, kernel));
  entries.push_back({device, kernel, attr.maxThreadsPerBlock});
  return attr.maxThreadsPerBlock;
}

PairJointCode5WordShape PairJointCode5WordShapeFor(const int row_words, const size_t smem_bytes,
                                                   const int num_grad_quant_bins, const bool flat,
                                                   const bool tallest, const int epilogue_mode,
                                                   const int code_bits, const bool all_rows,
                                                   const bool device_level) {
  struct Entry {
    int device;
    int code_bits;
    bool flat;
    int row_words;
    size_t smem_bytes;
    int bins;
    bool tallest;
    int epilogue_mode;
    bool all_rows;
    bool device_level;
    PairJointCode5WordShape shape;
  };
  static thread_local std::vector<Entry> entries;
  int device = 0;
  CUDASUCCESS_OR_FATAL(cudaGetDevice(&device));
  for (const Entry& e : entries) {
    if (e.device == device && e.code_bits == code_bits && e.flat == flat && e.row_words == row_words &&
        e.smem_bytes == smem_bytes &&
        e.bins == num_grad_quant_bins && e.tallest == tallest && e.epilogue_mode == epilogue_mode &&
        e.all_rows == all_rows && e.device_level == device_level) {
      return e.shape;
    }
  }
  const PairJointKernelFn kernel = device_level ?
    PairJointCode5WordKernelDL(flat, epilogue_mode, code_bits) :
    (all_rows ? PairJointCode5WordKernelDirect(flat, epilogue_mode, code_bits) :
                PairJointCode5WordKernel(flat, epilogue_mode, code_bits));
  cudaFuncAttributes attr;
  CUDASUCCESS_OR_FATAL(cudaFuncGetAttributes(&attr, kernel));
  // the kernel's largest block on this device (registers included), in warps of the device's width
  const int max_threads = attr.maxThreadsPerBlock;
  const int warp_size = CurrentDeviceLaunchLimits().warp_size;
  int best_rows = 0;
  int best_warps = 0;
  int best_blocks = 0;
  for (int c = 1; row_words > 0 && row_words * c <= max_threads &&
       HybridQuantConstructBlockDimY(c, num_grad_quant_bins) == c; ++c) {
    int blocks = 0;
    CUDASUCCESS_OR_FATAL(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, row_words * c, smem_bytes));
    const int warps = blocks * ((row_words * c + warp_size - 1) / warp_size);
    if (blocks > 0 && (tallest || warps >= best_warps)) {
      best_warps = warps;
      best_rows = c;
      best_blocks = blocks;
    }
  }
  const int num_sms = FalcataDeviceSMCount(device, kSMSitePairJointShape);
  const PairJointCode5WordShape shape{best_rows, best_rows > 0 ? best_blocks * std::max(1, num_sms) : 0};
  entries.push_back({device, code_bits, flat, row_words, smem_bytes, num_grad_quant_bins, tallest, epilogue_mode, all_rows, device_level, shape});
  return shape;
}

data_size_t PairJointSlotRowsPerThread(const std::vector<data_size_t>& counts, const int block_rows,
                                       const int slots, const data_size_t min_rows, const data_size_t max_rows) {
  const auto blocks_at = [&](const data_size_t r) {
    const int64_t block_span = static_cast<int64_t>(block_rows) * r;
    int64_t total = 0;
    for (const data_size_t n : counts) total += (static_cast<int64_t>(n) + block_span - 1) / block_span;
    return total;
  };
  data_size_t lo = std::max<data_size_t>(1, std::min(min_rows, max_rows));
  data_size_t hi = std::max<data_size_t>(lo, max_rows);
  if (blocks_at(hi) > slots) return hi;
  while (lo < hi) {
    const data_size_t mid = lo + (hi - lo) / 2;
    if (blocks_at(mid) <= slots) {
      hi = mid;
    } else {
      lo = mid + 1;
    }
  }
  return lo;
}

static int PairJointOccupancyWarps(PairJointKernelFn gather, PairJointKernelFn direct, const int threads,
                                   const size_t smem_bytes) {
  int blocks_gather = 0;
  int blocks_direct = 0;
  CUDASUCCESS_OR_FATAL(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_gather, gather, threads, smem_bytes));
  CUDASUCCESS_OR_FATAL(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_direct, direct, threads, smem_bytes));
  return std::min(blocks_gather, blocks_direct) * ((threads + 31) / 32);
}

int PairJointCappedRows(const int row_bytes, const size_t smem_bytes, const int default_y,
                        const int num_grad_quant_bins) {
  if (!kPairJointCappedBuild) {
    return 0;  // built without the register cap (CUDA < 12.4): it would not raise occupancy
  }
  struct Entry {
    int device = -1;
    int row_bytes = -1;
    size_t smem_bytes = 0;
    int default_y = 0;
    int bins = 0;
    int y = 0;
  };
  static thread_local Entry memo;
  int device = 0;
  CUDASUCCESS_OR_FATAL(cudaGetDevice(&device));
  if (memo.device == device && memo.row_bytes == row_bytes && memo.smem_bytes == smem_bytes &&
      memo.default_y == default_y && memo.bins == num_grad_quant_bins) {
    return memo.y;
  }
  const PairJointCappedBuild capped = PairJointCapped();
  // cuda_plan key shape_memo: every shape's choice is kept (the joint-table bytes change with the column sample, so
  // the one-entry memo above missed at nearly every tree); a hit re-sets the capped build's carveout only when it
  // is not the one this shape chose (the attribute is per kernel, shared by all shapes)
  struct ShapeEntry {
    Entry key;
    int percent = cudaSharedmemCarveoutDefault;
  };
  static thread_local std::vector<ShapeEntry> shapes;
  static thread_local int set_device = -1;
  static thread_local int set_percent = cudaSharedmemCarveoutDefault;
  const bool shape_memo = FalcataPlan::Get().shape_memo;
  if (shape_memo) {
    for (const ShapeEntry& e : shapes) {
      if (e.key.device == device && e.key.row_bytes == row_bytes && e.key.smem_bytes == smem_bytes &&
          e.key.default_y == default_y && e.key.bins == num_grad_quant_bins) {
        if (e.key.y > 0 && (set_device != device || set_percent != e.percent)) {
          CUDASUCCESS_OR_FATAL(cudaFuncSetAttribute(capped.gather, cudaFuncAttributePreferredSharedMemoryCarveout,
                                                    e.percent));
          CUDASUCCESS_OR_FATAL(cudaFuncSetAttribute(capped.direct, cudaFuncAttributePreferredSharedMemoryCarveout,
                                                    e.percent));
          set_device = device;
          set_percent = e.percent;
        }
        memo = e.key;
        return e.key.y;
      }
    }
  }
  int chosen_percent = cudaSharedmemCarveoutDefault;
  // occupancy at the default carveout (a previous shape's carveout must not bound this one's choice)
  CUDASUCCESS_OR_FATAL(cudaFuncSetAttribute(capped.gather, cudaFuncAttributePreferredSharedMemoryCarveout,
                                            cudaSharedmemCarveoutDefault));
  CUDASUCCESS_OR_FATAL(cudaFuncSetAttribute(capped.direct, cudaFuncAttributePreferredSharedMemoryCarveout,
                                            cudaSharedmemCarveoutDefault));
  cudaFuncAttributes attr_gather, attr_direct;
  CUDASUCCESS_OR_FATAL(cudaFuncGetAttributes(&attr_gather, capped.gather));
  CUDASUCCESS_OR_FATAL(cudaFuncGetAttributes(&attr_direct, capped.direct));
  const int max_threads = std::min(1024, std::min(attr_gather.maxThreadsPerBlock, attr_direct.maxThreadsPerBlock));
  const int default_warps = PairJointOccupancyWarps(CUDAConstructDiscretizedHistogramPairJointBatchedKernel<false>,
                                                    CUDAConstructDiscretizedHistogramPairJointBatchedKernel<true>,
                                                    row_bytes * default_y, smem_bytes);
  int best_y = 0;
  int best_warps = default_warps;
  for (int c = 1; row_bytes * c <= max_threads && HybridQuantConstructBlockDimY(c, num_grad_quant_bins) == c; ++c) {
    const int warps = PairJointOccupancyWarps(capped.gather, capped.direct, row_bytes * c, smem_bytes);
    if (warps > best_warps || (best_y > 0 && warps == best_warps)) {
      best_warps = warps;
      best_y = c;
    }
  }
  if (best_y > 0) {
    int smem_per_sm = 0;
    int reserved = 0;
    CUDASUCCESS_OR_FATAL(cudaDeviceGetAttribute(&smem_per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, device));
    CUDASUCCESS_OR_FATAL(cudaDeviceGetAttribute(&reserved, cudaDevAttrReservedSharedMemoryPerBlock, device));
    const int blocks = std::max(1, best_warps / ((row_bytes * best_y + 31) / 32));
    const int64_t need = static_cast<int64_t>(blocks) * (static_cast<int64_t>(smem_bytes) + reserved);
    const int percent = static_cast<int>(std::min<int64_t>(100, (need * 100 + std::max(1, smem_per_sm) - 1) /
                                                                std::max(1, smem_per_sm)));
    // the extra warps pay off only while the gathers keep at least half of the unified L1: at most 64% of the SM's
    // shared memory for the tables (the 64 KB tier of 100 KB on sm_120); past it the carveout jumps to the full
    // 100 KB, L1 falls to a quarter, and the capped build measured slower in every such shape (3 blocks of 22 KB
    // tables -0.7%, 4 blocks of 18 KB at 40 registers -4.5%), so the default build is kept. On 64 KB SMEM GPUs
    // (e.g. Turing sm_75, 96 KB unified L1/SMEM with 32 KB / 64 KB hardware tiers), anything above 50% rounds up to
    // 64 KB and leaves only 32 KB (one third) as L1, so cap at 50% to preserve the same >= 50% L1 invariant
    // (derived from the hardware carveout tiers rather than separately benchmarked on T4).
    const int max_carveout_pct = (smem_per_sm <= 65536) ? 50 : 64;
    if (percent > max_carveout_pct) {
      best_y = 0;
    } else {
      CUDASUCCESS_OR_FATAL(cudaFuncSetAttribute(capped.gather, cudaFuncAttributePreferredSharedMemoryCarveout, percent));
      CUDASUCCESS_OR_FATAL(cudaFuncSetAttribute(capped.direct, cudaFuncAttributePreferredSharedMemoryCarveout, percent));
      chosen_percent = percent;
    }
  }
  memo = {device, row_bytes, smem_bytes, default_y, num_grad_quant_bins, best_y};
  set_device = device;
  set_percent = chosen_percent;
  if (shape_memo) {
    if (shapes.size() >= 256) shapes.clear();
    shapes.push_back({memo, chosen_percent});
  }
  return best_y;
}

PairJointKernelFn PairJointBatchedKernel(const bool all_rows, const bool code5, const bool dl) {
  if (dl) {
    CHECK(!all_rows);
    return code5 ? CUDAConstructDiscretizedHistogramPairJointBatchedKernel<false, true, true>
                 : CUDAConstructDiscretizedHistogramPairJointBatchedKernel<false, false, true>;
  }
  if (all_rows) {
    CHECK(!code5);
    return CUDAConstructDiscretizedHistogramPairJointBatchedKernel<true, false, false>;
  }
  return code5 ? CUDAConstructDiscretizedHistogramPairJointBatchedKernel<false, true, false>
               : CUDAConstructDiscretizedHistogramPairJointBatchedKernel<false, false, false>;
}

void LaunchPairJointKernel(const PairJointKernelFn kernel, const dim3 grid, const dim3 block, const size_t smem_bytes,
                           const cudaStream_t stream, const PairJointLaunchArgs& a) {
  kernel<<<grid, block, smem_bytes, stream>>>(
      a.pair_descs, a.cuda_gradients_and_hessians, a.data, a.column_meta, a.num_compact_columns,
      a.column_hist_offsets_full, a.feature_partition_column_index_offsets, a.packed_partition_byte_offsets,
      a.num_data, a.min_data_in_leaf, a.min_sum_hessian_in_leaf, a.per_pair_min_grid_dim_y, a.min_rows_per_thread,
      a.saturation_floor_total, a.num_grad_quant_bins, a.whole_row_partitions, a.whole_row_joint,
      a.level_min_rows_per_thread, a.block_prefix, a.marginal_descs, a.num_marginals, a.dls, a.graph_params);
}

}  // namespace Falcata

#endif  // USE_CUDA
