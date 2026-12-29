/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 *
 * \brief cuda_plan key device_levels: the select and pairs kernels of the device-driven level prefix (see
 *  cuda_device_levels.hpp). Each replays, for one level, exactly the host decisions of the two-sync level loop it
 *  stands in for (CollectSplittableLeaves + ApplyLevelBatched + SplitLevelBatched; EnqueueLevelBestSplitSearch +
 *  LaunchConstructHistogramBatchedKernel's grid math), so the kernels after them see the same descriptors.
 */

#ifdef USE_CUDA

#include "cuda_device_levels.hpp"
#include "cuda_device_levels.cuh"

#include <Falcata/cuda/cuda_utils.hu>

#include <algorithm>

#include <Falcata/cuda/cuda_split_info.hpp>
#include <Falcata/cuda/cuda_tree.hpp>

#include "cuda_data_partition.hpp"
#include "cuda_histogram_constructor.hpp"
#include "cuda_leaf_splits.hpp"
#include "cuda_pdl_launch.hpp"

namespace Falcata {

namespace {

__device__ __forceinline__ void DeviceLevelResetBody(const CUDADeviceLevelConfig& cfg, const int num_leaves) {
  CUDADeviceLevelState* st = cfg.state;
  if (threadIdx.x == 0) {
    if (cfg.whole_tree && cfg.tree_leaf_value != nullptr) {
      // Root search has consumed the initialized fixed root struct on this stream. Preserve its exact output
      // before the first tree record saves leaf 0 as internal_value[0]. The select event orders the record stream.
      cfg.tree_leaf_value[0] = cfg.root_struct->leaf_value;
    } else if (cfg.tree_leaf_value_zero != nullptr) {
      cfg.tree_leaf_value_zero[0] = 0.0;
    }
    if (cfg.tree_leaf_weight != nullptr) {
      cfg.tree_leaf_weight[0] = 0.0;
    }
    if (cfg.tree_leaf_parent != nullptr) {
      cfg.tree_leaf_parent[0] = -1;
    }
    if (cfg.tree_leaf_depth != nullptr) {
      cfg.tree_leaf_depth[0] = 0;
    }
    if (cfg.tree_leaf_count != nullptr) {
      cfg.tree_leaf_count[0] = 0;
    }
    st->live_splits = 0;
    st->total_flat_blocks = 0;
    st->num_gaps = 0;
    st->gap_flat_blocks = 0;
    st->split_info_base = 0;
    st->num_leaves = num_leaves;
    st->root_num_data = cfg.leaf_num_data[0];
    if (cfg.global_leaf_num_data != nullptr) {
      cfg.global_leaf_num_data[0] = cfg.global_root_num_data;
    }
    st->levels_applied = 0;
    st->done = 0;
    st->live_pairs = 0;
    st->construct_grid_y = 0;
    st->construct_min_rows = 0;
    st->construct_total_blocks = 0;
    st->max_smaller = 0;
    st->sync_blocks_done = 0;
    st->live_num_splits = 0;
    st->cat_split_base = 0;
    st->live_cat_splits = 0;
    st->construct_block_start = cfg.construct_block_start;
  }
  if (threadIdx.x < kDeviceLevelJournalHeader) {
    cfg.journal[threadIdx.x] = 0;
  }
  for (int c = static_cast<int>(threadIdx.x); c < kDeviceLevelClaimColumns; c += blockDim.x) {
    st->construct_next_block[c] = 0;
  }
}

__global__ void DeviceLevelResetKernel(const CUDADeviceLevelConfig cfg, const int num_leaves) {
  DeviceLevelResetBody(cfg, num_leaves);
}

__global__ void DeviceLevelResetIndirectKernel(const CUDADeviceLevelConfig* cfg_ptr, const int num_leaves) {
  DeviceLevelResetBody(*cfg_ptr, num_leaves);
}

// One level's host decisions between its search and its apply (cuda_device_levels.cuh), as a launch of its own where
// the level's sync does not run them in its last block (the prefix's root level, or every level when the sync kernel
// is not the used-task one). MAX_SPLITS: kDeviceLevelMaxPairs for the prefix (never binding: DeviceLevelSelectBlockFast,
// the body the fused copy runs), kDeviceTreeSharedSplits for a whole tree (DeviceLevelSelectBlock, whose final level
// has up to 2^(max_depth - 1) splits and may bind); GLOBAL: a whole tree's level wider than kDeviceTreeSharedSplits
// (the select's arrays in global scratch)
template <int MAX_SPLITS, bool GLOBAL = false>
__global__ void DeviceLevelSelectKernel(const CUDADeviceLevelConfig cfg, const int level) {
  PdlWaitForProducer();  // cuda_plan key pdl_level_chain: the level sync's leaf entries are complete and visible
  if constexpr (GLOBAL || MAX_SPLITS == kDeviceTreeSharedSplits) {
    DeviceLevelSelectBlock<MAX_SPLITS, GLOBAL>(cfg, level);
  } else {
    DeviceLevelSelectBlockFast<MAX_SPLITS>(cfg, level);
  }
}

template <int MAX_SPLITS, bool GLOBAL = false>
__global__ void DeviceLevelSelectIndirectKernel(const CUDADeviceLevelConfig* cfg_ptr, const int level) {
  PdlWaitForProducer();  // cuda_plan key pdl_level_chain: the level sync's leaf entries are complete and visible
  __shared__ CUDADeviceLevelConfig s_cfg;
  static_assert(sizeof(CUDADeviceLevelConfig) % sizeof(uint64_t) == 0, "the config is copied as 8-byte words");
  constexpr int kCfgWords = static_cast<int>(sizeof(CUDADeviceLevelConfig) / sizeof(uint64_t));
  for (int w = static_cast<int>(threadIdx.x); w < kCfgWords; w += static_cast<int>(blockDim.x)) {
    reinterpret_cast<uint64_t*>(&s_cfg)[w] = reinterpret_cast<const uint64_t*>(cfg_ptr)[w];
  }
  __syncthreads();
  if constexpr (GLOBAL || MAX_SPLITS == kDeviceTreeSharedSplits) {
    DeviceLevelSelectBlock<MAX_SPLITS, GLOBAL>(s_cfg, level);
  } else {
    DeviceLevelSelectBlockFast<MAX_SPLITS>(s_cfg, level);
  }
}

// The children's search descriptors of the level just applied (DeviceLevelPairsBlock, cuda_device_levels.cuh), as a
// launch of its own where the apply does not run it beside its partition
__global__ void DeviceLevelPairsKernel(const CUDADeviceLevelConfig cfg, const int level) {
  PdlWaitForProducer();  // cuda_plan key pdl_level_chain: the apply's counts and child structs are complete and visible
  DeviceLevelPairsBlock(cfg, level);
}

__global__ void DeviceLevelPairsIndirectKernel(const CUDADeviceLevelConfig* cfg_ptr, const int level) {
  PdlWaitForProducer();  // cuda_plan key pdl_level_chain: the apply's counts and child structs are complete and visible
  __shared__ CUDADeviceLevelConfig s_cfg;
  static_assert(sizeof(CUDADeviceLevelConfig) % sizeof(uint64_t) == 0, "the config is copied as 8-byte words");
  constexpr int kCfgWords = static_cast<int>(sizeof(CUDADeviceLevelConfig) / sizeof(uint64_t));
  for (int w = static_cast<int>(threadIdx.x); w < kCfgWords; w += static_cast<int>(blockDim.x)) {
    reinterpret_cast<uint64_t*>(&s_cfg)[w] = reinterpret_cast<const uint64_t*>(cfg_ptr)[w];
  }
  __syncthreads();
  DeviceLevelPairsBlock(s_cfg, level);
}

// The end of a selective segment: whether the select after its last level applied splits (and the counts)
__global__ void DeviceLevelSegmentEndKernel(const CUDADeviceLevelConfig cfg, int* flag) {
  if (threadIdx.x == 0) {
    flag[1] = cfg.journal[0];
    flag[2] = cfg.journal[1];
    flag[3] = cfg.journal[3];
    flag[0] = cfg.state->done != 0 ? 0 : 1;
  }
}

__global__ void DeviceLevelSegmentEndIndirectKernel(const CUDADeviceLevelConfig* cfg_ptr, int* flag) {
  if (threadIdx.x == 0) {
    flag[1] = cfg_ptr->journal[0];
    flag[2] = cfg_ptr->journal[1];
    flag[3] = cfg_ptr->journal[3];
    flag[0] = cfg_ptr->state->done != 0 ? 0 : 1;
  }
}

// ---- cuda_plan key device_bynode_masks ----

constexpr int kDeviceBynodeThreads = 128;

// ColSampler::MixKey (splitmix64's finalizer)
__device__ __forceinline__ uint64_t DeviceBynodeMixKey(uint64_t z) {
  z += 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

// One node's sample (ColSampler::GetByNodeKeyed with Random::Sample), its mask row and its task list. Thread 0 runs
// the generator's draws in Random::Sample's order (each draw depends on the ones before it); the block clears and
// writes the row and compacts the task list in ascending task index.
__device__ __forceinline__ void DeviceBynodeDrawNode(const CUDADeviceBynodeConfig& cfg, const uint64_t key,
                                                     const int leaf, const int slot, const int depth) {
  extern __shared__ uint32_t s_bits[];
  __shared__ int s_warp[32];
  __shared__ int s_total;
  const int tid = static_cast<int>(threadIdx.x);
  const int nt = static_cast<int>(blockDim.x);
  const int* sample = cfg.sample;
  const int N = sample[0];
  const int K = sample[1];
  const int mode = sample[2];
  const int* candidate_inner = sample + 5 + static_cast<size_t>(depth) * static_cast<size_t>(cfg.depth_stride);
  const int words = (N + 31) >> 5;
  for (int w = tid; w < words; w += nt) {
    uint32_t bits = 0;
    if (mode == 1) {
      // K == N: every candidate, in order
      const int left = N - (w << 5);
      bits = left >= 32 ? 0xFFFFFFFFu : ((1u << left) - 1u);
    }
    s_bits[w] = bits;
  }
  __syncthreads();
  if (tid == 0 && (mode == 2 || mode == 3)) {
    const uint64_t seed_mix = static_cast<uint64_t>(static_cast<uint32_t>(sample[3])) |
      (static_cast<uint64_t>(static_cast<uint32_t>(sample[4])) << 32);
    // Random(static_cast<int>(static_cast<uint32_t>(mixed >> 32))): the generator's state is those 32 bits
    uint32_t x = static_cast<uint32_t>(DeviceBynodeMixKey(seed_mix ^ key) >> 32);
    if (mode == 2) {
      // for i in [0, N): take i when NextFloat() < (K - taken) / double(N - i). NextFloat() is r / 32768 with
      // r = (x >> 16) & 0x7FFF, exact in float and double; the compare equals r * (N - i) < (K - taken) * 32768 in
      // integers: a quotient above r / 32768 exceeds it by at least 2^-15 / (N - i), far more than half an ulp, so
      // its rounding never reaches r / 32768, and one at or below it never rounds above it
      int taken = 0;
      for (int i = 0; i < N && taken < K; ++i) {
        x = 214013u * x + 2531011u;
        const uint64_t r = static_cast<uint64_t>((x >> 16) & 0x7FFFu);
        if (r * static_cast<uint64_t>(N - i) < (static_cast<uint64_t>(K - taken) << 15)) {
          s_bits[i >> 5] |= 1u << (i & 31);
          ++taken;
        }
      }
    } else {
      // Floyd: for r in [N - K, N): v = NextInt(0, r + 1); insert v, or r when v is already in
      for (int r = N - K; r < N; ++r) {
        x = 214013u * x + 2531011u;
        const int v = static_cast<int>(x & 0x7FFFFFFFu) % (r + 1);
        const int pick = ((s_bits[v >> 5] >> (v & 31)) & 1u) ? r : v;
        s_bits[pick >> 5] |= 1u << (pick & 31);
      }
    }
  }
  int8_t* row = cfg.rows + static_cast<size_t>(slot) * static_cast<size_t>(cfg.num_features);
  for (int f = tid; f < cfg.num_features; f += nt) {
    row[f] = 0;
  }
  __syncthreads();
  for (int i = tid; i < N; i += nt) {
    if ((s_bits[i >> 5] >> (i & 31)) & 1u) {
      row[candidate_inner[i]] = 1;
    }
  }
  __syncthreads();
  // the tasks of the sampled features, ascending (CommitLevelNodeMasks sorts each row's tasks)
  int* list = cfg.tasks + 2 * cfg.num_slots + static_cast<size_t>(slot) * static_cast<size_t>(cfg.max_tasks);
  int count = 0;
  for (int base = 0; base < cfg.num_tasks; base += nt) {
    const int t = base + tid;
    const int flag = (t < cfg.num_tasks && row[cfg.task_inner_feature[t]] != 0) ? 1 : 0;
    const int pos = count + DeviceLevelBlockScan(flag, s_warp, &s_total);
    if (flag && pos < cfg.max_tasks) {
      list[pos] = t;
    }
    count += s_total;
  }
  if (tid == 0) {
    // int range: PlanDeviceTreeChunks caps the chunk so 2 * num_slots + row slots * max_tasks fits (64-bit math here)
    cfg.tasks[2 * leaf] = static_cast<int>(2 * static_cast<int64_t>(cfg.num_slots) +
                                           static_cast<int64_t>(slot) * cfg.max_tasks);
    cfg.tasks[2 * leaf + 1] = min(count, cfg.max_tasks);
    if (cfg.table != nullptr) {
      cfg.table[leaf] = row;  // pair chunking: the leaf's row lives in its chunk slot
    }
  }
}

__global__ void DeviceBynodeRootMaskKernel(const CUDADeviceBynodeConfig cfg, const uint64_t root_key) {
  if (threadIdx.x == 0) {
    cfg.keys[0] = root_key;
  }
  DeviceBynodeDrawNode(cfg, root_key, 0, 0, 0);
}

// block (k, side): side 0 the left child of the level's split chunk_base + k (the parent's leaf index), side 1 the
// right child. Pair chunking (cfg.table): the child's row slot is 1 + 2 k + side within the chunk; otherwise its leaf
__global__ void DeviceBynodeLevelMasksKernel(const CUDADeviceBynodeConfig cfg, const CUDADeviceLevelState* st,
                                             const CUDAHybridApplyDescriptor* apply_descs, const int level,
                                             const int chunk_base) {
  const int k = chunk_base + static_cast<int>(blockIdx.x);
  if (k >= st->live_pairs) {
    return;
  }
  const CUDAHybridApplyDescriptor& a = apply_descs[k];
  const int left = a.left_leaf_index;
  const int leaf = blockIdx.y == 0 ? left : a.right_leaf_index;
  const int eff_level = level >= 0 ? level : (st->levels_applied - 1);
  // CUDASingleGPUTreeLearner::BynodeKeySplit
  const uint64_t parent = cfg.keys[static_cast<size_t>(eff_level & 1) * cfg.num_slots + left];
  const uint64_t key = DeviceBynodeMixKey(parent ^ (blockIdx.y == 0 ? 0x6A09E667F3BCC908ULL : 0xBB67AE8584CAA73BULL));
  if (threadIdx.x == 0) {
    cfg.keys[static_cast<size_t>((eff_level + 1) & 1) * cfg.num_slots + leaf] = key;
  }
  DeviceBynodeDrawNode(cfg, key, leaf, cfg.table != nullptr ? 1 + 2 * static_cast<int>(blockIdx.x) +
                                                                  static_cast<int>(blockIdx.y) : leaf, eff_level + 1);
}

}  // anonymous namespace

void LaunchDeviceBynodeRootMask(const CUDADeviceBynodeConfig& config, const uint64_t root_key, cudaStream_t stream) {
  DeviceBynodeRootMaskKernel<<<1, kDeviceBynodeThreads, DeviceBynodeSharedBytes(config.num_features), stream>>>(
    config, root_key);
}

void LaunchDeviceBynodeLevelMasks(const CUDADeviceBynodeConfig& config, const CUDADeviceLevelState* state,
                                  const CUDAHybridApplyDescriptor* apply_descs, const int level, const int max_splits,
                                  const int chunk_base, cudaStream_t stream) {
  DeviceBynodeLevelMasksKernel<<<dim3(max_splits, 2), kDeviceBynodeThreads,
                                 DeviceBynodeSharedBytes(config.num_features), stream>>>(
    config, state, apply_descs, level, chunk_base);
}

void LaunchDeviceLevelReset(const CUDADeviceLevelConfig& config, const int num_leaves, cudaStream_t stream,
                            const CUDADeviceLevelConfig* cfg_device) {
  if (cfg_device != nullptr) {
    DeviceLevelResetIndirectKernel<<<1, 32, 0, stream>>>(cfg_device, num_leaves);
  } else {
    DeviceLevelResetKernel<<<1, 32, 0, stream>>>(config, num_leaves);
  }
}

template <typename KernelFn>
int ClampDeviceLevelThreads(KernelFn fn, const int requested) {
  cudaFuncAttributes attr = {};
  CUDASUCCESS_OR_FATAL(cudaFuncGetAttributes(&attr, fn));
  CHECK_GE(attr.maxThreadsPerBlock, 32);
  const int cap = attr.maxThreadsPerBlock & ~31;
  return std::min(requested, cap);
}

void LaunchDeviceLevelSelect(const CUDADeviceLevelConfig& config, const int level, const int max_splits,
                             cudaStream_t stream, const int max_leaves, const CUDADeviceLevelConfig* cfg_device) {
  // the select holds MAX_SPLITS splits of 2 * MAX_SPLITS leaves: the register-batched block kDeviceLevelMaxPairs
  // (nonbinding levels only), the shared block kDeviceTreeSharedSplits, the global one config.select_capacity
  const int leaves = max_leaves > 0 ? max_leaves : 2 * max_splits;
  const int req_threads = DeviceLevelThreads(max_splits);
  // cuda_plan key pdl_level_chain: a programmatic dependent of the level sync launched just before on this stream.
  // Wide select kernels can compile to >64 registers depending on CUDA toolkit and SM architecture (e.g. 70-80 regs
  // under CUDA 13.0 on sm_75/80/89/90/120, whereas CUDA 13.2 sm_120 builds fit 1024 threads), capping their maximum
  // legal block size below 1024. Every loop in DeviceLevelSelectBlock strides by blockDim.x and its scan accepts any
  // multiple of 32 threads, so clamping against cudaFuncAttributes::maxThreadsPerBlock avoids
  // cudaErrorLaunchOutOfResources without altering builds where 1024 threads fit.
  if (cfg_device != nullptr) {
    if (leaves > 2 * kDeviceTreeSharedSplits || max_splits > kDeviceTreeSharedSplits) {
      constexpr auto kFn = DeviceLevelSelectIndirectKernel<kDeviceTreeSharedSplits, true>;
      LaunchLevelChainKernel(
        PdlLevelChainEnabled(), kFn, dim3(1),
        dim3(ClampDeviceLevelThreads(kFn, std::min(req_threads, kDeviceLevelIndirectWideSelectThreads))),
        0, stream, cfg_device, level);
    } else if (config.whole_tree || config.cat.infos != nullptr || leaves > 2 * kDeviceLevelMaxPairs ||
               max_splits > kDeviceLevelMaxPairs) {
      constexpr auto kFn = DeviceLevelSelectIndirectKernel<kDeviceTreeSharedSplits>;
      LaunchLevelChainKernel(PdlLevelChainEnabled(), kFn, dim3(1), dim3(ClampDeviceLevelThreads(kFn, req_threads)),
                             0, stream, cfg_device, level);
    } else {
      constexpr auto kFastFn = DeviceLevelSelectIndirectKernel<kDeviceLevelMaxPairs>;
      const int fast_threads = ClampDeviceLevelThreads(kFastFn, std::min(req_threads, kDeviceLevelFastSelectThreads));
      // DeviceLevelSelectBlockFast holds at most 4 leaves per thread (CHUNK = 4); if the fast kernel's register limit
      // ever clamps below ceil(leaves / 4) threads, fall back to the general shared-memory select instead of failing.
      if (4 * fast_threads >= leaves) {
        LaunchLevelChainKernel(PdlLevelChainEnabled(), kFastFn, dim3(1), dim3(fast_threads), 0, stream, cfg_device,
                               level);
      } else {
        constexpr auto kFn = DeviceLevelSelectIndirectKernel<kDeviceTreeSharedSplits>;
        LaunchLevelChainKernel(PdlLevelChainEnabled(), kFn, dim3(1), dim3(ClampDeviceLevelThreads(kFn, req_threads)),
                               0, stream, cfg_device, level);
      }
    }
    return;
  }
  if (leaves > 2 * kDeviceTreeSharedSplits || max_splits > kDeviceTreeSharedSplits) {
    // a level wider than the shared select: the same select over global scratch (DeviceLevelBitonicSortGlobal)
    constexpr auto kFn = DeviceLevelSelectKernel<kDeviceTreeSharedSplits, true>;
    LaunchLevelChainKernel(PdlLevelChainEnabled(), kFn, dim3(1), dim3(ClampDeviceLevelThreads(kFn, req_threads)),
                           0, stream, config, level);
  } else if (config.whole_tree || config.cat.infos != nullptr || leaves > 2 * kDeviceLevelMaxPairs ||
             max_splits > kDeviceLevelMaxPairs) {
    constexpr auto kFn = DeviceLevelSelectKernel<kDeviceTreeSharedSplits>;
    LaunchLevelChainKernel(PdlLevelChainEnabled(), kFn, dim3(1), dim3(ClampDeviceLevelThreads(kFn, req_threads)),
                           0, stream, config, level);
  } else {
    // the register-batched block (~150 registers per thread) launches at most 256 threads, as the copy fused into the
    // sync kernel does: CHUNK = 4 leaves and splits per thread cover 1024 leaves (more threads exceed the register file)
    constexpr auto kFastFn = DeviceLevelSelectKernel<kDeviceLevelMaxPairs>;
    const int fast_threads = ClampDeviceLevelThreads(kFastFn, std::min(req_threads, kDeviceLevelFastSelectThreads));
    if (4 * fast_threads >= leaves) {
      LaunchLevelChainKernel(PdlLevelChainEnabled(), kFastFn, dim3(1), dim3(fast_threads), 0, stream, config, level);
    } else {
      constexpr auto kFn = DeviceLevelSelectKernel<kDeviceTreeSharedSplits>;
      LaunchLevelChainKernel(PdlLevelChainEnabled(), kFn, dim3(1), dim3(ClampDeviceLevelThreads(kFn, req_threads)),
                             0, stream, config, level);
    }
  }
}

void LaunchDeviceLevelSegmentEnd(const CUDADeviceLevelConfig& config, int* flag, cudaStream_t stream,
                                 const CUDADeviceLevelConfig* cfg_device) {
  // a plain launch: it starts after every kernel before it on the stream completed (the select's state is final)
  if (cfg_device != nullptr) {
    DeviceLevelSegmentEndIndirectKernel<<<1, 32, 0, stream>>>(cfg_device, flag);
  } else {
    DeviceLevelSegmentEndKernel<<<1, 32, 0, stream>>>(config, flag);
  }
}

void LaunchDeviceLevelPairs(const CUDADeviceLevelConfig& config, const int level, const int max_splits,
                            cudaStream_t stream, const CUDADeviceLevelConfig* cfg_device) {
  // cuda_plan key pdl_level_chain: a programmatic dependent of the apply's partition kernel launched just before
  const int req_threads = DeviceLevelThreads(max_splits);
  if (cfg_device != nullptr) {
    constexpr auto kFn = DeviceLevelPairsIndirectKernel;
    LaunchLevelChainKernel(PdlLevelChainEnabled(), kFn, dim3(1), dim3(ClampDeviceLevelThreads(kFn, req_threads)),
                           0, stream, cfg_device, level);
  } else {
    constexpr auto kFn = DeviceLevelPairsKernel;
    LaunchLevelChainKernel(PdlLevelChainEnabled(), kFn, dim3(1), dim3(ClampDeviceLevelThreads(kFn, req_threads)),
                           0, stream, config, level);
  }
}

}  // namespace Falcata

#endif  // USE_CUDA
