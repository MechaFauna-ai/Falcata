/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 *
 * Feature importances for thousands of regression targets that share one feature matrix (gene regulatory network
 * inference: GRNBoost2 and GENIE3). No model is kept, only each target's importances.
 *
 * Boosting (shallow trees, any number of rows): every feature is stored presorted without its most frequent value.
 * One warp scans one (feature, node) for 32 targets, one per lane, so the 32 targets share each fetched entry and read
 * neighbouring words of the residual matrix. Splits are exact; the scan uses no histogram and no atomic.
 * With many rows that matrix no longer fits the L2 cache, so features with few distinct values are scanned tile by tile
 * of rows instead (TileKernel): one bin per distinct value keeps the splits exact, and every feature reads a tile while
 * it is cached.
 * Forests (deep trees, few rows): one warp grows one whole tree depth first in shared memory, also with exact splits.
 *
 * Results are deterministic for a given configuration: float sums run in a fixed order, cross-thread sums are integers.
 */
#ifdef USE_CUDA

#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include "../many_target.hpp"

namespace Falcata {
namespace many_target {
namespace {

constexpr uint32_t kRowMask = 0x7fffffffu;
constexpr uint32_t kCodeMask = 15u;  // low mantissa bits of a residual word: 3 bits node, 1 bit out-of-bag
constexpr uint32_t kOobBit = 8u;
constexpr double kFixedScale = 1073741824.0;  // 2^30; targets are standardised, so |residual| <= sqrt(rows)

template <typename T>
struct DeviceArray {
  T* p = nullptr;
  size_t n = 0;
  DeviceArray() = default;
  DeviceArray(const DeviceArray&) = delete;
  DeviceArray& operator=(const DeviceArray&) = delete;
  ~DeviceArray() {
    if (p != nullptr) {
      cudaFree(p);
    }
  }
  void Alloc(size_t count) {
    n = count;
    CUDASUCCESS_OR_FATAL(cudaMalloc(&p, std::max<size_t>(count, 1) * sizeof(T)));
  }
  void Upload(const T* src, size_t count) {
    CUDASUCCESS_OR_FATAL(cudaMemcpy(p, src, count * sizeof(T), cudaMemcpyHostToDevice));
  }
  void Download(T* dst, size_t count) const {
    CUDASUCCESS_OR_FATAL(cudaMemcpy(dst, p, count * sizeof(T), cudaMemcpyDeviceToHost));
  }
  void Zero() { CUDASUCCESS_OR_FATAL(cudaMemset(p, 0, n * sizeof(T))); }
};

__device__ __forceinline__ void AddFixed(int64_t* sum, const double value) {
  using Atomic64 = unsigned long long;  // NOLINT(runtime/int)
  atomicAdd(reinterpret_cast<Atomic64*>(sum), static_cast<Atomic64>(llrint(value * kFixedScale)));
}

__host__ __device__ inline uint64_t Mix(uint64_t x) {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}
// Maps a hash to [0, n). __umulhi rather than (h >> 32) * n >> 32: nvcc 13.2 and 13.5 fold that form into a 32-bit low multiply
// when the result indexed shared memory in ForestKernel, which sends the index out of bounds.
__device__ inline uint32_t Below(uint64_t hash, uint32_t n) {
  return __umulhi(static_cast<uint32_t>(hash >> 32), n);
}
__host__ __device__ inline uint64_t Key(uint64_t seed, uint64_t a, uint64_t b) {
  return Mix(Mix(seed + 0x9e3779b97f4a7c15ULL * (a + 1)) + 0xd1342543de82ef95ULL * (b + 1));
}

/*! \brief k-th element of a keyed random permutation of [0, n): sampling without replacement with no stored state. */
__device__ __forceinline__ uint32_t PermutedIndex(uint32_t k, uint32_t n, int half_bits, uint64_t key) {
  const uint32_t mask = (1u << half_bits) - 1u;
  uint32_t x = k;
  do {
    uint32_t l = x >> half_bits, r = x & mask;
    for (int round = 0; round < 6; ++round) {
      const uint32_t f = static_cast<uint32_t>(Mix(key + (static_cast<uint64_t>(round + 1) << 40) + r)) & mask;
      const uint32_t t = l ^ f;
      l = r;
      r = t;
    }
    x = (l << half_bits) | r;
  } while (x >= n);
  return x;
}

constexpr int kTiledMinRows = 32768;   // below this a group's residuals fit the cache anyway
// Default number of targets trained at once. More keep the GPU busier on few rows (10 repeats x 12,182 targets on 11,537
// rows: 130 s with 2048, 82 s with 8192) but cost time on many (11,923 targets on 161,764 rows: 340 s and 583 s).
constexpr int kSlotsFewRows = 8192, kSlotsTiled = 2048;
constexpr int kTileRows = 8192;        // 8192 rows x 32 targets x 4 bytes = 1 MB per group
constexpr uint32_t kMaxTiledBins = 256;  // features with more distinct values keep the presorted scan

struct SplitOut {  // what one lane found for one (feature, node)
  float gain;      // left^2/n_left + right^2/n_right, or < 0 when there is no split
  uint32_t entry;  // the last entry on the scanned side, or its code (tiled scan); bit 31: scanned from the top
  float grad;      // sum on the scanned side
  int count;       // rows on the scanned side
};
struct NodeSplit {
  uint16_t feature, threshold;
  uint32_t valid;
};  // a row goes left when code <= threshold

struct BoostView {
  int n, f, b, half_bits, per_node;
  const uint32_t* entries;  // row | end-of-equal-values flag
  const int64_t* lo_begin;
  const int64_t* lo_end;
  const int64_t* hi_end;  // [lo_begin, lo_end) ascending, [lo_end, hi_end) descending
  const uint16_t* codes;  // [feature * n + row]
  float* words;           // [row * b + slot] residual with the row's node in its low bits
  float* node_grad;
  int* node_count;     // [node * b + slot]
  SplitOut* found;     // [(node * per_node + k) * b + slot]
  NodeSplit* splits;   // [level][node * b + slot]: 8 nodes per level
  double* importance;  // [slot * f + feature]
  int* self_feature;
  uint8_t* active;
  int* root_count;
  uint64_t* slot_key;  // per slot
  int64_t* sum_grad;
  int64_t* sum_oob;
  int* cnt_bag;
  int* cnt_oob;  // per slot, filled by the advance pass
  uint64_t seed;
  // tiled scan (tiles > 0): each tile's entries by feature, then by value, without the most frequent value
  int tiles, bins;                // bins: the most distinct values of a tiled feature
  const uint32_t* tile_entries;   // row | end-of-equal-values flag
  const int64_t* tile_begin;      // [tile * (f + 1) + feature]
  const uint16_t* num_values;     // per feature: distinct values
  const uint16_t* common_value;   // per feature: the code left out
  int64_t* bin_grad;              // [(item * bins + code) * b + slot]
  int* bin_count;
};

__device__ __forceinline__ bool Tiled(const BoostView& v, const uint32_t feature) {
  return v.tiles > 0 && v.num_values[feature] <= kMaxTiledBins;
}

__device__ __forceinline__ uint64_t SampleKey(const BoostView& v, uint64_t step, int level, int group, int node) {
  return Key(v.seed, (step << 4) | static_cast<uint64_t>(level),
             (static_cast<uint64_t>(group) << 4) | static_cast<uint64_t>(node));
}

/*! \brief One block (one warp) scans one feature of one node for the 32 targets of a group. */
__global__ void ScanKernel(const BoostView v, const uint64_t step, const int level) {
  const int nodes = 1 << level, items = nodes * v.per_node;
  const int group = blockIdx.x / items,
            item = blockIdx.x % items;  // blocks of a group are adjacent: they share cached words
  const int node = item / v.per_node, k = item % v.per_node;
  const int slot = group * 32 + threadIdx.x;
  const uint32_t feature = PermutedIndex(k, v.f, v.half_bits, SampleKey(v, step, level, group, node));
  SplitOut best;
  best.gain = -1.0f;
  best.entry = 0;
  best.grad = 0.0f;
  best.count = 0;
  const float total = v.node_grad[node * v.b + slot];
  const int count = v.node_count[node * v.b + slot];
  if (Tiled(v, feature)) {
    return;  // BinKernel fills this one in
  }
  const bool on = v.active[slot] != 0 && count >= 2 && v.self_feature[slot] != static_cast<int>(feature);
  if (__any_sync(0xffffffffu, on)) {
    const float* words = v.words + slot;
    for (int side = 0; side < 2; ++side) {
      const int64_t begin = side == 0 ? v.lo_begin[feature] : v.lo_end[feature];
      const int64_t end = side == 0 ? v.lo_end[feature] : v.hi_end[feature];
      float g = 0.0f;
      int c = 0;
      int64_t e = begin;
      while (e < end) {
        // four loads in flight per warp hide most of the memory latency
        uint32_t ent[4];
        float w[4];
        const int m = static_cast<int>(end - e < 4 ? end - e : 4);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          ent[i] = i < m ? v.entries[e + i] : 0u;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          w[i] = i < m ? words[static_cast<int64_t>(ent[i] & kRowMask) * v.b] : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if (i >= m) {
            break;
          }
          const uint32_t bits = __float_as_uint(w[i]);
          const bool mine = (bits & kCodeMask) == static_cast<uint32_t>(node);
          g += mine ? __uint_as_float(bits & ~kCodeMask) : 0.0f;
          c += mine ? 1 : 0;
          if ((ent[i] >> 31) != 0u && c > 0 && c < count) {
            const float rest = total - g;
            const float gain = g * g / static_cast<float>(c) + rest * rest / static_cast<float>(count - c);
            if (gain > best.gain) {
              best.gain = gain;
              best.entry = static_cast<uint32_t>(e + i - v.lo_begin[feature]) | (static_cast<uint32_t>(side) << 31);
              best.grad = g;
              best.count = c;
            }
          }
        }
        e += 4;
      }
    }
    if (!on) {
      best.gain = -1.0f;
    }
  }
  v.found[static_cast<int64_t>(item) * v.b + slot] = best;
}

/*! \brief Sums of one (feature, node) over one tile of rows, for the 32 targets of a group. */
__global__ void TileKernel(const BoostView v, const uint64_t step, const int level) {
  const int items = v.per_node << level;
  const int item = blockIdx.x % items, tile = (blockIdx.x / items) % v.tiles, group = blockIdx.x / items / v.tiles;
  const int node = item / v.per_node, k = item % v.per_node;
  const int slot = group * 32 + threadIdx.x;
  const uint32_t feature = PermutedIndex(k, v.f, v.half_bits, SampleKey(v, step, level, group, node));
  if (!Tiled(v, feature)) {
    return;
  }
  const bool on = v.active[slot] != 0 && v.node_count[node * v.b + slot] >= 2;
  if (!__any_sync(0xffffffffu, on)) {
    return;
  }
  const float* words = v.words + slot;
  const uint16_t* codes = v.codes + static_cast<int64_t>(feature) * v.n;
  const int64_t* range = v.tile_begin + static_cast<int64_t>(tile) * (v.f + 1) + feature;
  const int64_t end = range[1];
  float g = 0.0f;
  int c = 0;
  for (int64_t e = range[0]; e < end; e += 8) {
    uint32_t ent[8];
    float w[8];
    const int m = static_cast<int>(end - e < 8 ? end - e : 8);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      ent[i] = i < m ? v.tile_entries[e + i] : 0u;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      w[i] = i < m ? words[static_cast<int64_t>(ent[i] & kRowMask) * v.b] : 0.0f;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (i >= m) {
        break;
      }
      const uint32_t bits = __float_as_uint(w[i]);
      const bool mine = (bits & kCodeMask) == static_cast<uint32_t>(node);
      g += mine ? __uint_as_float(bits & ~kCodeMask) : 0.0f;
      c += mine ? 1 : 0;
      if ((ent[i] >> 31) != 0u) {
        if (on && c > 0) {
          const int64_t at = (static_cast<int64_t>(item) * v.bins + codes[ent[i] & kRowMask]) * v.b + slot;
          AddFixed(v.bin_grad + at, g);
          atomicAdd(v.bin_count + at, c);
        }
        g = 0.0f;
        c = 0;
      }
    }
  }
}

/*! \brief Best split of one (feature, node) from its bins, in the order ScanKernel visits them; clears the bins. */
__global__ void BinKernel(const BoostView v, const uint64_t step, const int level) {
  const int items = v.per_node << level;
  const int group = blockIdx.x / items, item = blockIdx.x % items;
  const int node = item / v.per_node, k = item % v.per_node;
  const int slot = group * 32 + threadIdx.x;
  const uint32_t feature = PermutedIndex(k, v.f, v.half_bits, SampleKey(v, step, level, group, node));
  if (!Tiled(v, feature)) {
    return;
  }
  SplitOut best;
  best.gain = -1.0f;
  best.entry = 0;
  best.grad = 0.0f;
  best.count = 0;
  const float total = v.node_grad[node * v.b + slot];
  const int count = v.node_count[node * v.b + slot];
  if (v.active[slot] != 0 && count >= 2) {
    const bool usable = v.self_feature[slot] != static_cast<int>(feature);
    const int values = v.num_values[feature], common = v.common_value[feature];
    const int64_t base = static_cast<int64_t>(item) * v.bins;
    for (int side = 0; side < 2; ++side) {
      int64_t sum = 0;
      int c = 0;
      const int stride = side == 0 ? 1 : -1;
      for (int code = side == 0 ? 0 : values - 1; code != common; code += stride) {
        const int64_t at = (base + code) * v.b + slot;
        const int here = v.bin_count[at];
        if (here == 0) {
          continue;
        }
        sum += v.bin_grad[at];
        c += here;
        v.bin_grad[at] = 0;
        v.bin_count[at] = 0;
        if (usable && c < count) {
          const float g = static_cast<float>(static_cast<double>(sum) / kFixedScale), rest = total - g;
          const float gain = g * g / static_cast<float>(c) + rest * rest / static_cast<float>(count - c);
          if (gain > best.gain) {
            best.gain = gain;
            best.entry = static_cast<uint32_t>(code) | (static_cast<uint32_t>(side) << 31);
            best.grad = g;
            best.count = c;
          }
        }
      }
    }
  }
  v.found[static_cast<int64_t>(item) * v.b + slot] = best;
}

/*! \brief Per target and node: the best of the sampled features, the children's sums, and the importance. */
__global__ void PickKernel(const BoostView v, const uint64_t step, const int level) {
  const int slot = blockIdx.x * blockDim.x + threadIdx.x;
  if (slot >= v.b) {
    return;
  }
  const int nodes = 1 << level;
  float cg[16];
  int cc[16];
  for (int node = 0; node < nodes; ++node) {
    const float total = v.node_grad[node * v.b + slot];
    const int count = v.node_count[node * v.b + slot];
    SplitOut best;
    best.gain = -1.0f;
    best.entry = 0;
    best.grad = 0.0f;
    best.count = 0;
    int best_k = -1;
    if (v.active[slot]) {
      for (int k = 0; k < v.per_node; ++k) {
        const SplitOut s = v.found[static_cast<int64_t>(node * v.per_node + k) * v.b + slot];
        if (s.gain > best.gain) {
          best = s;
          best_k = k;
        }
      }
    }
    NodeSplit split;
    split.feature = 0;
    split.threshold = 0xffffu;
    split.valid = 0;
    const float parent = count > 0 ? total * total / static_cast<float>(count) : 0.0f;
    const float improvement = best.gain - parent;
    if (best_k >= 0 && improvement > 1e-7f * parent && improvement > 0.0f) {
      const uint32_t feature = PermutedIndex(best_k, v.f, v.half_bits, SampleKey(v, step, level, slot / 32, node));
      const bool top = (best.entry >> 31) != 0u;
      uint32_t code = best.entry & kRowMask;
      if (!Tiled(v, feature)) {
        const uint32_t row = v.entries[v.lo_begin[feature] + code] & kRowMask;
        code = v.codes[static_cast<int64_t>(feature) * v.n + row];
      }
      split.feature = static_cast<uint16_t>(feature);
      split.valid = 1;
      split.threshold = static_cast<uint16_t>(top ? code - 1u : code);
      const float gl = top ? total - best.grad : best.grad;
      const int cl = top ? count - best.count : best.count;
      cg[2 * node] = gl;
      cc[2 * node] = cl;
      cg[2 * node + 1] = total - gl;
      cc[2 * node + 1] = count - cl;
      v.importance[static_cast<int64_t>(slot) * v.f + feature] += static_cast<double>(improvement) / v.root_count[slot];
    } else {  // stays one leaf: every row goes left, and the child keeps the sums as its leaf value
      cg[2 * node] = total;
      cc[2 * node] = count;
      cg[2 * node + 1] = 0.0f;
      cc[2 * node + 1] = 0;
    }
    v.splits[(level * 8 + node) * static_cast<int64_t>(v.b) + slot] = split;
  }
  for (int c = 0; c < 2 * nodes; ++c) {
    v.node_grad[c * v.b + slot] = cg[c];
    v.node_count[c * v.b + slot] = cc[c];
  }
}

__device__ __forceinline__ uint32_t Child(const BoostView& v, const int level, const uint32_t node, const int slot,
                                          const int row) {
  const NodeSplit s = v.splits[(level * 8 + node) * static_cast<int64_t>(v.b) + slot];
  return 2u * node + (v.codes[static_cast<int64_t>(s.feature) * v.n + row] > s.threshold ? 1u : 0u);
}

constexpr int kRowsPerBlock = 256;

/*! \brief Route rows (in and out of the bag) one level down. */
__global__ void RouteKernel(const BoostView v, const int level) {
  const int slot = blockIdx.x * 32 + threadIdx.x;
  if (!v.active[slot]) {
    return;
  }
  const int begin = blockIdx.y * kRowsPerBlock, end = min(begin + kRowsPerBlock, v.n);
  for (int row = begin; row < end; ++row) {
    float* p = v.words + static_cast<int64_t>(row) * v.b + slot;
    const uint32_t bits = __float_as_uint(*p);
    *p = __uint_as_float((bits & ~7u) | Child(v, level, bits & 7u, slot, row));
  }
}

__device__ __forceinline__ bool InBag(const uint64_t slot_key, const uint32_t tree, const int row,
                                      const uint32_t keep) {
  return static_cast<uint32_t>(Mix(slot_key + (static_cast<uint64_t>(tree) << 32) + static_cast<uint32_t>(row)) >> 32) <
         keep;
}

/*! \brief Finish a tree (last routing, leaf update, out-of-bag improvement) and draw the next tree's bag in one pass.
 */
__global__ void AdvanceKernel(const BoostView v, const int last_level, const float rate, const uint32_t keep,
                              const int* tree_of_slot) {
  const int slot = blockIdx.x * 32 + threadIdx.x;
  if (!v.active[slot]) {
    return;
  }
  const int begin = blockIdx.y * kRowsPerBlock, end = min(begin + kRowsPerBlock, v.n);
  const uint64_t key = v.slot_key[slot];
  const uint32_t next_tree = tree_of_slot[slot] + 1;
  double grad = 0.0, oob = 0.0;
  int bag_rows = 0, oob_rows = 0;
  for (int row = begin; row < end; ++row) {
    float* p = v.words + static_cast<int64_t>(row) * v.b + slot;
    const uint32_t bits = __float_as_uint(*p);
    const uint32_t leaf = Child(v, last_level, bits & 7u, slot, row);
    const int leaf_rows = v.node_count[leaf * v.b + slot];
    const float value = leaf_rows > 0 ? v.node_grad[leaf * v.b + slot] / static_cast<float>(leaf_rows) : 0.0f;
    const float r = __uint_as_float(bits & ~kCodeMask), next = r - rate * value;
    if (bits & kOobBit) {
      oob += static_cast<double>(r - next) * static_cast<double>(r + next);
      ++oob_rows;
    }
    const bool in = InBag(key, next_tree, row, keep);
    const uint32_t stored = (__float_as_uint(next) & ~kCodeMask) | (in ? 0u : kOobBit);
    *p = __uint_as_float(stored);
    if (in) {
      grad += __uint_as_float(stored & ~kCodeMask);
      ++bag_rows;
    }
  }
  AddFixed(v.sum_grad + slot, grad);
  AddFixed(v.sum_oob + slot, oob);
  atomicAdd(v.cnt_bag + slot, bag_rows);
  atomicAdd(v.cnt_oob + slot, oob_rows);
}

/*! \brief Load standardised targets into slots and draw their first bags. */
__global__ void LoadKernel(const BoostView v, const float* staged, const int* slot_of, const uint32_t keep) {
  const int slot = slot_of[blockIdx.x];
  const float* y = staged + static_cast<int64_t>(blockIdx.x) * v.n;
  const uint64_t key = v.slot_key[slot];
  double grad = 0.0;
  int rows = 0;
  for (int row = threadIdx.x; row < v.n; row += blockDim.x) {
    const bool in = InBag(key, 0u, row, keep);
    const uint32_t stored = (__float_as_uint(y[row]) & ~kCodeMask) | (in ? 0u : kOobBit);
    v.words[static_cast<int64_t>(row) * v.b + slot] = __uint_as_float(stored);
    if (in) {
      grad += __uint_as_float(stored & ~kCodeMask);
      ++rows;
    }
  }
  AddFixed(v.sum_grad + slot, grad);
  atomicAdd(v.cnt_bag + slot, rows);
}

/*! \brief Turn the integer sums into the next root and clear them. out_oob: mean out-of-bag improvement of the last
 * tree. */
__global__ void RootKernel(const BoostView v, float* out_oob) {
  const int slot = blockIdx.x * blockDim.x + threadIdx.x;
  if (slot >= v.b) {
    return;
  }
  if (v.active[slot]) {
    v.node_grad[slot] = static_cast<float>(static_cast<double>(v.sum_grad[slot]) / kFixedScale);
    v.node_count[slot] = v.cnt_bag[slot];
    v.root_count[slot] = max(v.cnt_bag[slot], 1);
    out_oob[slot] = v.cnt_oob[slot] > 0
                        ? static_cast<float>(static_cast<double>(v.sum_oob[slot]) / kFixedScale / v.cnt_oob[slot])
                        : 0.0f;
  }
  v.sum_grad[slot] = 0;
  v.sum_oob[slot] = 0;
  v.cnt_bag[slot] = 0;
  v.cnt_oob[slot] = 0;
}

/*! \brief Move the gains of finished slots into consecutive rows, each normalised to its scale, and clear them. */
__global__ void CollectKernel(const BoostView v, const int* slot_of, const float* scale, float* out) {
  double* gain = v.importance + static_cast<int64_t>(slot_of[blockIdx.x]) * v.f;
  double sum = 0.0;  // one thread per row adds in feature order, so the result is reproducible
  for (int i = 0; i < v.f; ++i) {
    sum += gain[i];
  }
  out += static_cast<int64_t>(blockIdx.x) * v.f;
  for (int i = 0; i < v.f; ++i) {
    out[i] = sum > 0.0 ? static_cast<float>(gain[i] / sum * scale[blockIdx.x]) : 0.0f;
    gain[i] = 0.0;
  }
}

// ---------------------------------------------------------------- forests

struct ForestView {
  int n, f, tries, trees;
  uint64_t seed;
  int64_t key_offset;     // added to the target's number in its random stream
  const uint16_t* codes;  // [feature * n + row] dense ranks
  const float* targets;   // [target * n + row], standardised
  const float* max_abs;
  const int* self_feature;
  int64_t* importance;  // [target * f + feature], fixed point, each tree normalised to one
};

struct Lane {
  uint32_t code;
  int q, w;
};

/*! \brief One warp grows one bootstrap tree to purity, depth first. */
__global__ void ForestKernel(const ForestView v, const int first_target, const int smem_n) {
  extern __shared__ char smem[];
  const int lane = threadIdx.x, n = v.n;
  const int target = first_target + blockIdx.y, tree = blockIdx.x;
  int* q = reinterpret_cast<int*>(smem);  // integer target
  int* bin_sum = q + smem_n;
  int* bin_cnt = bin_sum + smem_n;
  float* imp = reinterpret_cast<float*>(bin_cnt + smem_n);
  uint16_t* rows = reinterpret_cast<uint16_t*>(imp + v.f);
  uint16_t* tmp = rows + smem_n;
  uint16_t* perm = tmp + smem_n;
  uint8_t* weight = reinterpret_cast<uint8_t*>(perm + v.f + (v.f & 1));
  uint32_t* small = reinterpret_cast<uint32_t*>(weight + ((smem_n + 3) & ~3));  // [32 * 3]
  uint32_t* stack = small + 96;                                                 // [24] begin | end << 16
  const uint64_t key = Key(v.seed, target + v.key_offset, tree);
  const float* y = v.targets + static_cast<int64_t>(target) * n;
  const float scale = 1073741824.0f / (static_cast<float>(n) * v.max_abs[target]);
  for (int i = lane; i < n; i += 32) {
    q[i] = static_cast<int>(rintf(y[i] * scale));
    bin_cnt[i] = 0;
  }
  for (int i = lane; i < v.f; i += 32) {
    imp[i] = 0.0f;
    perm[i] = static_cast<uint16_t>(i);
  }
  __syncthreads();
  for (int i = lane; i < n; i += 32) {
    atomicAdd(bin_cnt + Below(Mix(key + i), n), 1);
  }
  __syncthreads();
  int m = 0;
  for (int i = 0; i < n; i += 32) {
    const int r = i + lane;
    const int w = r < n ? bin_cnt[r] : 0;
    if (r < n) {
      weight[r] = static_cast<uint8_t>(min(w, 255));
    }
    const uint32_t mask = __ballot_sync(0xffffffffu, w > 0);
    if (w > 0) {
      rows[m + __popc(mask & ((1u << lane) - 1u))] = static_cast<uint16_t>(r);
    }
    m += __popc(mask);
  }
  int depth = 1;
  uint32_t draw = 0;
  if (lane == 0) {
    stack[0] = static_cast<uint32_t>(m) << 16;
  }
  __syncthreads();
  const int self = v.self_feature[target];
  while (depth > 0) {
    const uint32_t seg = stack[--depth];
    const int begin = seg & 0xffffu, size = static_cast<int>(seg >> 16) - begin;
    if (size < 2) {
      continue;
    }
    int sum = 0, cnt = 0, lo = INT32_MAX, hi = INT32_MIN;
    for (int i = lane; i < size; i += 32) {
      const int r = rows[begin + i], w = weight[r];
      sum += q[r] * w;
      cnt += w;
      lo = min(lo, q[r]);
      hi = max(hi, q[r]);
    }
    for (int s = 16; s > 0; s >>= 1) {
      sum += __shfl_xor_sync(0xffffffffu, sum, s);
      cnt += __shfl_xor_sync(0xffffffffu, cnt, s);
      lo = min(lo, __shfl_xor_sync(0xffffffffu, lo, s));
      hi = max(hi, __shfl_xor_sync(0xffffffffu, hi, s));
    }
    if (lo == hi) {
      continue;  // pure
    }
    const float parent = static_cast<float>(sum) * static_cast<float>(sum) / static_cast<float>(cnt);
    float best_gain = -1.0f;
    int best_feature = -1;
    uint32_t best_code = 0;
    Lane me;
    me.code = 0xffffffffu;
    me.q = 0;
    me.w = 0;
    const bool tiny = size <= 32;
    if (tiny && lane < size) {
      const int r = rows[begin + lane];
      me.w = weight[r];
      me.q = q[r] * me.w;
    }
    if (tiny) {
      small[32 + lane] = static_cast<uint32_t>(me.q);
      small[64 + lane] = static_cast<uint32_t>(me.w);
    }
    int left = v.f, tried = 0;
    while (left > 0 && (tried < v.tries || best_feature < 0)) {
      // as scikit-learn: constant features count as tried, but at least one feature must be able to split
      const int pick = static_cast<int>(Below(Mix(key ^ (0x5851f42d4c957f2dULL + (++draw))), left));
      __syncthreads();
      const int feature = perm[pick], last = perm[left - 1];
      __syncthreads();
      if (lane == 0) {
        perm[pick] = static_cast<uint16_t>(last);
        perm[left - 1] = static_cast<uint16_t>(feature);
      }
      --left;
      if (feature == self) {
        continue;
      }
      ++tried;
      const uint16_t* code = v.codes + static_cast<int64_t>(feature) * n;
      float gain = -1.0f;
      uint32_t cut = 0;
      if (tiny) {
        me.code = lane < size ? code[rows[begin + lane]] : 0xffffffffu;
        small[lane] = me.code;
        __syncthreads();
        int sl = 0, cl = 0;
        for (int j = 0; j < size; ++j) {
          if (small[j] <= me.code) {
            sl += static_cast<int>(small[32 + j]);
            cl += static_cast<int>(small[64 + j]);
          }
        }
        if (lane < size && cl < cnt) {
          const float a = static_cast<float>(sl), b = static_cast<float>(sum - sl);
          gain = a * a / static_cast<float>(cl) + b * b / static_cast<float>(cnt - cl);
          cut = me.code;
        }
      } else {
        for (int i = lane; i < n; i += 32) {
          bin_sum[i] = 0;
          bin_cnt[i] = 0;
        }
        __syncthreads();
        for (int i = lane; i < size; i += 32) {
          const int r = rows[begin + i], c = code[r], w = weight[r];
          atomicAdd(bin_sum + c, q[r] * w);
          atomicAdd(bin_cnt + c, w);
        }
        __syncthreads();
        int sum_before = 0, cnt_before = 0;
        for (int i = 0; i < n && cnt_before < cnt; i += 32) {
          const int c = i + lane;
          const int own = c < n ? bin_cnt[c] : 0;
          int sl = c < n ? bin_sum[c] : 0, cl = own;
          for (int s = 1; s < 32; s <<= 1) {
            const int ps = __shfl_up_sync(0xffffffffu, sl, s), pc = __shfl_up_sync(0xffffffffu, cl, s);
            if (lane >= s) {
              sl += ps;
              cl += pc;
            }
          }
          sl += sum_before;
          cl += cnt_before;
          if (own > 0 && cl < cnt) {
            const float a = static_cast<float>(sl), b = static_cast<float>(sum - sl);
            const float g = a * a / static_cast<float>(cl) + b * b / static_cast<float>(cnt - cl);
            if (g > gain) {
              gain = g;
              cut = c;
            }
          }
          sum_before = __shfl_sync(0xffffffffu, sl, 31);
          cnt_before = __shfl_sync(0xffffffffu, cl, 31);
        }
      }
      float top = gain;
      for (int s = 16; s > 0; s >>= 1) {
        top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, s));
      }
      if (top > best_gain) {
        const int who = __ffs(__ballot_sync(0xffffffffu, gain == top)) - 1;
        best_gain = top;
        best_feature = feature;
        best_code = __shfl_sync(0xffffffffu, cut, who);
      }
    }
    if (best_feature < 0) {
      continue;
    }
    if (lane == 0) {
      imp[best_feature] += fmaxf(best_gain - parent, 0.0f);
    }
    const uint16_t* code = v.codes + static_cast<int64_t>(best_feature) * n;
    int nl = 0, nr = 0;
    __syncthreads();
    for (int i = 0; i < size; i += 32) {  // left rows from the front, right rows from the back
      const bool here = i + lane < size;
      const uint16_t r = here ? rows[begin + i + lane] : 0;
      const bool goes_left = here && code[r] <= best_code;
      const uint32_t ml = __ballot_sync(0xffffffffu, goes_left), mr = __ballot_sync(0xffffffffu, here && !goes_left),
                     below = (1u << lane) - 1u;
      if (goes_left) {
        tmp[nl + __popc(ml & below)] = r;
      } else if (here) {
        tmp[size - 1 - nr - __popc(mr & below)] = r;
      }
      nl += __popc(ml);
      nr += __popc(mr);
    }
    __syncthreads();
    for (int i = lane; i < size; i += 32) {
      rows[begin + i] = tmp[i];
    }
    if (lane == 0) {  // the smaller child on top keeps the stack below log2(n) entries
      const uint32_t l = static_cast<uint32_t>(begin) | (static_cast<uint32_t>(begin + nl) << 16);
      const uint32_t r = static_cast<uint32_t>(begin + nl) | (static_cast<uint32_t>(begin + size) << 16);
      stack[depth] = nl > nr ? l : r;
      stack[depth + 1] = nl > nr ? r : l;
    }
    depth += 2;
    __syncthreads();
  }
  __syncthreads();
  float total = 0.0f;
  for (int i = lane; i < v.f; i += 32) {
    total += imp[i];
  }
  for (int s = 16; s > 0; s >>= 1) {
    total += __shfl_xor_sync(0xffffffffu, total, s);
  }
  if (total > 0.0f) {
    for (int i = lane; i < v.f; i += 32) {
      if (imp[i] > 0.0f) {
        AddFixed(v.importance + static_cast<int64_t>(target) * v.f + i, static_cast<double>(imp[i] / total));
      }
    }
  }
}

int HalfBits(int n) {
  int h = 1;
  while ((1LL << (2 * h)) < n) {
    ++h;
  }
  return h;
}

/*! \brief The presorted entries of the features with few distinct values, regrouped by tiles of rows. */
struct TiledEntries {
  int tiles = 0, bins = 0;
  bool all = true;  // no feature is left to the presorted scan
  std::vector<uint32_t> entries;
  std::vector<int64_t> begin;                    // [tile * (features + 1) + feature]
  std::vector<uint16_t> num_values, common_value;
  void Build(const RankedFeatures& x) {
    const int n = x.num_rows, f = x.num_features;
    num_values.resize(f);
    common_value.resize(f);
#pragma omp parallel for schedule(static) num_threads(OMP_NUM_THREADS())
    for (int j = 0; j < f; ++j) {
      const uint16_t* code = x.codes.data() + static_cast<size_t>(j) * n;
      num_values[j] = static_cast<uint16_t>(*std::max_element(code, code + n) + 1);
      // codes below the common one are in the ascending part, so the common one follows the last of them
      common_value[j] = static_cast<uint16_t>(
          x.lo_end[j] > x.lo_begin[j] ? code[x.entries[x.lo_end[j] - 1] & kRowMask] + 1 : 0);
    }
    for (int j = 0; j < f; ++j) {
      if (num_values[j] <= kMaxTiledBins) {
        bins = std::max<int>(bins, num_values[j]);
      } else {
        all = false;
      }
    }
    if (n < kTiledMinRows || bins == 0) {
      return;
    }
    tiles = (n + kTileRows - 1) / kTileRows;
    begin.assign(static_cast<size_t>(tiles) * (f + 1) + 1, 0);
    const auto cell = [&](int tile, int j) { return static_cast<size_t>(tile) * (f + 1) + j; };
#pragma omp parallel for schedule(dynamic, 8) num_threads(OMP_NUM_THREADS())
    for (int j = 0; j < f; ++j) {
      if (num_values[j] <= kMaxTiledBins) {
        for (int64_t e = x.lo_begin[j]; e < x.hi_end[j]; ++e) {
          ++begin[cell((x.entries[e] & kRowMask) / kTileRows, j) + 1];
        }
      }
    }
    for (size_t i = 1; i < begin.size(); ++i) {
      begin[i] += begin[i - 1];
    }
    entries.resize(begin.back());
#pragma omp parallel num_threads(OMP_NUM_THREADS())
    {
      std::vector<int64_t> at(tiles);
#pragma omp for schedule(dynamic, 8)
      for (int j = 0; j < f; ++j) {
        if (num_values[j] > kMaxTiledBins) {
          continue;
        }
        const uint16_t* code = x.codes.data() + static_cast<size_t>(j) * n;
        for (int t = 0; t < tiles; ++t) {
          at[t] = begin[cell(t, j)];
        }
        for (int64_t e = x.lo_begin[j]; e < x.hi_end[j]; ++e) {
          const uint32_t row = x.entries[e] & kRowMask;
          entries[at[row / kTileRows]++] = row;
        }
        for (int t = 0; t < tiles; ++t) {
          const int64_t end = begin[cell(t, j) + 1];
          for (int64_t e = begin[cell(t, j)]; e < end; ++e) {
            if (e + 1 == end || code[entries[e + 1]] != code[entries[e] & kRowMask]) {
              entries[e] |= RankedFeatures::kEndOfRun;
            }
          }
        }
      }
    }
  }
};

void Launch1D(int threads, int* blocks, int per_block = 256) { *blocks = (threads + per_block - 1) / per_block; }

}  // namespace

void BoostCUDA(const RankedFeatures& x, const TargetSource& y, const Params& p, float* out_importance, int* out_trees) {
  const int n = x.num_rows, f = x.num_features, base_targets = y.num_targets(),
            num_targets = base_targets * p.num_repeats;  // target t of repeat k is numbered t + k * base_targets
  SetCUDADevice(p.gpu_device_id, __FILE__, __LINE__);
  size_t free_bytes = 0, total_bytes = 0;
  CUDASUCCESS_OR_FATAL(cudaMemGetInfo(&free_bytes, &total_bytes));
  BoostView v{};
  v.n = n;
  v.f = f;
  v.half_bits = HalfBits(f);
  v.seed = p.seed;
  v.per_node = std::max(1, std::min(f, static_cast<int>(p.feature_fraction * f)));
  const int depth = p.max_depth, deepest = 1 << (depth - 1);
  TiledEntries tiled;
  tiled.Build(x);
  v.tiles = tiled.tiles;
  v.bins = tiled.bins;
  const size_t bins_per_slot = tiled.tiles > 0 ? static_cast<size_t>(deepest) * v.per_node * tiled.bins : 0;
  const size_t fixed = x.entries.size() * 4 + x.codes.size() * 2 + tiled.entries.size() * 4 + tiled.begin.size() * 8 +
                       (size_t{1} << 30);
  const size_t per_slot = static_cast<size_t>(n) * 4 + static_cast<size_t>(f) * 12 +
                          static_cast<size_t>(deepest) * v.per_node * sizeof(SplitOut) + bins_per_slot * 12 + 1024;
  if (free_bytes < fixed + 32 * per_slot) {
    Log::Fatal("Not enough GPU memory for %d rows x %d features", n, f);
  }
  const int wanted = p.max_concurrent_targets > 0 ? p.max_concurrent_targets
                     : tiled.tiles > 0            ? kSlotsTiled
                                                  : kSlotsFewRows;
  int slots = static_cast<int>(std::min<size_t>((free_bytes - fixed) / per_slot, static_cast<size_t>(wanted)));
  slots = std::max(32, std::min(slots, (num_targets + 31) / 32 * 32) / 32 * 32);
  v.b = slots;

  DeviceArray<uint32_t> entries;
  DeviceArray<uint16_t> codes;
  DeviceArray<int64_t> lo_begin, lo_end, hi_end, sum_grad, sum_oob;
  DeviceArray<float> words, node_grad, staged, oob_mean, finished, finished_scale;
  DeviceArray<int> node_count, self, root_count, cnt_bag, cnt_oob, trees_dev, slot_of_dev;
  DeviceArray<SplitOut> found;
  DeviceArray<NodeSplit> splits;
  DeviceArray<double> importance;
  DeviceArray<uint8_t> active;
  DeviceArray<uint64_t> slot_key;
  entries.Alloc(x.entries.size());
  entries.Upload(x.entries.data(), x.entries.size());
  codes.Alloc(x.codes.size());
  codes.Upload(x.codes.data(), x.codes.size());
  lo_begin.Alloc(f);
  lo_begin.Upload(x.lo_begin.data(), f);
  lo_end.Alloc(f);
  lo_end.Upload(x.lo_end.data(), f);
  hi_end.Alloc(f);
  hi_end.Upload(x.hi_end.data(), f);
  DeviceArray<uint32_t> tile_entries;
  DeviceArray<int64_t> tile_begin, bin_grad;
  DeviceArray<uint16_t> num_values, common_value;
  DeviceArray<int> bin_count;
  num_values.Alloc(f);
  num_values.Upload(tiled.num_values.data(), f);
  common_value.Alloc(f);
  common_value.Upload(tiled.common_value.data(), f);
  if (tiled.tiles > 0) {
    tile_entries.Alloc(tiled.entries.size());
    tile_entries.Upload(tiled.entries.data(), tiled.entries.size());
    tile_begin.Alloc(tiled.begin.size());
    tile_begin.Upload(tiled.begin.data(), tiled.begin.size());
    bin_grad.Alloc(bins_per_slot * slots);
    bin_grad.Zero();
    bin_count.Alloc(bins_per_slot * slots);
    bin_count.Zero();
  }
  v.tile_entries = tile_entries.p;
  v.tile_begin = tile_begin.p;
  v.num_values = num_values.p;
  v.common_value = common_value.p;
  v.bin_grad = bin_grad.p;
  v.bin_count = bin_count.p;
  words.Alloc(static_cast<size_t>(n) * slots);
  node_grad.Alloc(16 * static_cast<size_t>(slots));
  node_count.Alloc(16 * static_cast<size_t>(slots));
  found.Alloc(static_cast<size_t>(deepest) * v.per_node * slots);
  splits.Alloc(8 * static_cast<size_t>(depth) * slots);
  importance.Alloc(static_cast<size_t>(slots) * f);
  importance.Zero();
  self.Alloc(slots);
  active.Alloc(slots);
  active.Zero();
  root_count.Alloc(slots);
  slot_key.Alloc(slots);
  sum_grad.Alloc(slots);
  sum_oob.Alloc(slots);
  cnt_bag.Alloc(slots);
  cnt_oob.Alloc(slots);
  sum_grad.Zero();
  sum_oob.Zero();
  cnt_bag.Zero();
  cnt_oob.Zero();
  trees_dev.Alloc(slots);
  oob_mean.Alloc(slots);
  finished.Alloc(static_cast<size_t>(slots) * f);
  finished_scale.Alloc(slots);
  DeviceArray<int> finished_slot;
  finished_slot.Alloc(slots);
  std::vector<float> finished_host(static_cast<size_t>(slots) * f), scale_host(slots);
  std::fill_n(out_importance, static_cast<size_t>(base_targets) * f, 0.0f);
  if (out_trees != nullptr) {
    std::fill_n(out_trees, base_targets, 0);
  }
  const int stage_cap =
      std::max(1, std::min(slots, static_cast<int>((size_t{256} << 20) / (static_cast<size_t>(n) * 4))));
  staged.Alloc(static_cast<size_t>(stage_cap) * n);
  slot_of_dev.Alloc(stage_cap);
  float* stage_host = nullptr;
  CUDASUCCESS_OR_FATAL(cudaMallocHost(&stage_host, static_cast<size_t>(stage_cap) * n * 4));
  struct HostGuard {
    float* p;
    ~HostGuard() { cudaFreeHost(p); }
  } guard{stage_host};
  v.entries = entries.p;
  v.codes = codes.p;
  v.lo_begin = lo_begin.p;
  v.lo_end = lo_end.p;
  v.hi_end = hi_end.p;
  v.words = words.p;
  v.node_grad = node_grad.p;
  v.node_count = node_count.p;
  v.found = found.p;
  v.splits = splits.p;
  v.importance = importance.p;
  v.self_feature = self.p;
  v.active = active.p;
  v.root_count = root_count.p;
  v.slot_key = slot_key.p;
  v.sum_grad = sum_grad.p;
  v.sum_oob = sum_oob.p;
  v.cnt_bag = cnt_bag.p;
  v.cnt_oob = cnt_oob.p;

  const uint32_t keep = p.subsample >= 1.0 ? 0xffffffffu : static_cast<uint32_t>(p.subsample * 4294967296.0);
  const int window = p.early_stop_window;
  const bool stopping = window > 0 && p.subsample < 1.0;
  std::vector<int> target_of(slots, -1), trees(slots, 0), self_host(slots, -1);
  std::vector<uint8_t> active_host(slots, 0);
  std::vector<uint64_t> key_host(slots, 0);
  std::vector<float> oob_host(slots);
  std::vector<double> history(static_cast<size_t>(slots) * std::max(window, 1), 0.0);
  int next_target = 0, running = 0;
  const int groups = slots / 32, row_blocks = (n + kRowsPerBlock - 1) / kRowsPerBlock;
  int slot_blocks;
  Launch1D(slots, &slot_blocks);

  const auto refill = [&](const std::vector<int>& empty) {
    size_t done = 0;
    while (done < empty.size() && next_target < num_targets) {
      const int count = static_cast<int>(std::min<size_t>(
          {empty.size() - done, static_cast<size_t>(stage_cap), static_cast<size_t>(num_targets - next_target)}));
      for (int i = 0; i < count; ++i) {
        const int s = empty[done + i], t = next_target + i;
        target_of[s] = t;
        trees[s] = 0;
        self_host[s] = y.self_feature(t % base_targets);
        active_host[s] = 1;
        key_host[s] = Key(p.seed, 0x7a26e7ULL, t);
      }
#pragma omp parallel for schedule(static) num_threads(OMP_NUM_THREADS())
      for (int i = 0; i < count; ++i)
        y.Standardized((next_target + i) % base_targets, stage_host + static_cast<size_t>(i) * n);
      staged.Upload(stage_host, static_cast<size_t>(count) * n);
      slot_of_dev.Upload(empty.data() + done, count);
      slot_key.Upload(key_host.data(), slots);
      LoadKernel<<<count, 256>>>(v, staged.p, slot_of_dev.p, keep);
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
      CUDASUCCESS_OR_FATAL(cudaDeviceSynchronize());
      next_target += count;
      done += count;
      running += count;
    }
    self.Upload(self_host.data(), slots);
    active.Upload(active_host.data(), slots);
  };
  std::vector<int> empty(slots);
  for (int s = 0; s < slots; ++s) {
    empty[s] = s;
  }
  refill(empty);
  RootKernel<<<slot_blocks, 256>>>(v, oob_mean.p);
  for (uint64_t step = 0; running > 0; ++step) {
    trees_dev.Upload(trees.data(), slots);
    for (int level = 0; level < depth; ++level) {
      if (v.tiles > 0) {
        TileKernel<<<groups * v.tiles*(v.per_node << level), 32>>>(v, step, level);
        BinKernel<<<groups*(v.per_node << level), 32>>>(v, step, level);
      }
      if (v.tiles == 0 || !tiled.all) {
        ScanKernel<<<groups*(v.per_node << level), 32>>>(v, step, level);
      }
      PickKernel<<<slot_blocks, 256>>>(v, step, level);
      if (level + 1 < depth) {
        RouteKernel<<<dim3(groups, row_blocks), 32>>>(v, level);
      }
    }
    AdvanceKernel<<<dim3(groups, row_blocks), 32>>>(v, depth - 1, static_cast<float>(p.learning_rate), keep,
                                                    trees_dev.p);
    RootKernel<<<slot_blocks, 256>>>(v, oob_mean.p);
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    oob_mean.Download(oob_host.data(), slots);
    empty.clear();
    for (int s = 0; s < slots; ++s) {
      if (!active_host[s]) {
        continue;
      }
      if (stopping) {
        history[static_cast<size_t>(s) * window + trees[s] % window] = oob_host[s];
      }
      ++trees[s];
      bool stop = trees[s] >= p.num_trees;
      if (!stop && stopping && trees[s] >= window) {
        double sum = 0.0;
        for (int i = 0; i < window; ++i) {
          sum += history[static_cast<size_t>(s) * window + i];
        }
        stop = sum < 0.0;
      }
      if (stop) {
        empty.push_back(s);
      }
    }
    if (empty.empty()) {
      continue;
    }
    const int count = static_cast<int>(empty.size());
    for (int i = 0; i < count; ++i) {
      scale_host[i] = static_cast<float>(static_cast<double>(trees[empty[i]]) / p.num_repeats);
    }
    finished_slot.Upload(empty.data(), count);
    finished_scale.Upload(scale_host.data(), count);
    CollectKernel<<<count, 1>>>(v, finished_slot.p, finished_scale.p, finished.p);
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    finished.Download(finished_host.data(), static_cast<size_t>(count) * f);
    for (int j = 0; j < count; ++j) {
      const int s = empty[j], t = target_of[s] % base_targets;
      const float* in = finished_host.data() + static_cast<size_t>(j) * f;
      float* out = out_importance + static_cast<size_t>(t) * f;
      for (int i = 0; i < f; ++i) {
        out[i] += in[i];
      }
      if (out_trees != nullptr) {
        out_trees[t] += trees[s];
      }
      active_host[s] = 0;
      --running;
    }
    // the finished slots' advance pass already left sums behind only for active slots; new targets start from cleared
    // ones
    refill(empty);
    // a refilled slot needs its root now; for the others the sums are zero, so keep the roots they have
    if (next_target > 0) {
      std::vector<uint8_t> fresh(slots, 0);
      bool any = false;
      for (const int s : empty) {
        if (active_host[s]) {
          fresh[s] = 1;
          any = true;
        }
      }
      if (any) {
        active.Upload(fresh.data(), slots);
        RootKernel<<<slot_blocks, 256>>>(v, oob_mean.p);
        CUDASUCCESS_OR_FATAL(cudaDeviceSynchronize());
        active.Upload(active_host.data(), slots);
      }
    }
  }
}

void ForestCUDA(const RankedFeatures& x, const TargetSource& y, const Params& p, float* out_importance,
                int* out_trees) {
  const int n = x.num_rows, f = x.num_features, num_targets = y.num_targets();
  SetCUDADevice(p.gpu_device_id, __FILE__, __LINE__);
  ForestView v{};
  v.n = n;
  v.f = f;
  v.trees = p.num_trees;
  v.seed = p.seed;
  v.tries = std::max(1, std::min(f, static_cast<int>(p.feature_fraction * f)));
  const int smem_n = (n + 3) & ~3;
  const size_t smem = static_cast<size_t>(smem_n) * (12 + 4 + 1) + static_cast<size_t>(f) * 6 + 8 + 96 * 4 + 24 * 4;
  if (smem > 48 * 1024) {
    Log::Fatal(
        "The many-target forest keeps a tree in shared memory: %d rows x %d features need %zu bytes (limit 49152)", n,
        f, smem);
  }
  DeviceArray<uint16_t> codes;
  DeviceArray<float> targets, max_abs;
  DeviceArray<int> self;
  DeviceArray<int64_t> importance;
  codes.Alloc(x.codes.size());
  codes.Upload(x.codes.data(), x.codes.size());
  std::vector<float> host(static_cast<size_t>(num_targets) * n), top(num_targets);
  std::vector<int> self_host(num_targets);
#pragma omp parallel for schedule(static) num_threads(OMP_NUM_THREADS())
  for (int t = 0; t < num_targets; ++t) {
    float* col = host.data() + static_cast<size_t>(t) * n;
    y.Standardized(t, col);
    self_host[t] = y.self_feature(t);
    float m = 1e-30f;
    for (int i = 0; i < n; ++i) {
      m = std::max(m, std::fabs(col[i]));
    }
    top[t] = m;
  }
  targets.Alloc(host.size());
  targets.Upload(host.data(), host.size());
  max_abs.Alloc(num_targets);
  max_abs.Upload(top.data(), num_targets);
  self.Alloc(num_targets);
  self.Upload(self_host.data(), num_targets);
  importance.Alloc(static_cast<size_t>(num_targets) * f);
  v.codes = codes.p;
  v.targets = targets.p;
  v.max_abs = max_abs.p;
  v.self_feature = self.p;
  v.importance = importance.p;
  CUDASUCCESS_OR_FATAL(
      cudaFuncSetAttribute(ForestKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
  const int per_launch = std::max(1, 65536 / std::max(1, p.num_trees));  // short launches keep a display GPU responsive
  std::vector<int64_t> sums(static_cast<size_t>(num_targets) * f);
  std::fill_n(out_importance, sums.size(), 0.0f);
  for (int repeat = 0; repeat < p.num_repeats; ++repeat) {
    v.key_offset = static_cast<int64_t>(repeat) * num_targets;
    importance.Zero();
    for (int t = 0; t < num_targets; t += per_launch) {
      ForestKernel<<<dim3(p.num_trees, std::min(per_launch, num_targets - t)), 32, smem>>>(v, t, smem_n);
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
    }
    importance.Download(sums.data(), sums.size());
#pragma omp parallel for schedule(static) num_threads(OMP_NUM_THREADS())
    for (int t = 0; t < num_targets; ++t) {
      double sum = 0.0;
      const int64_t* in = sums.data() + static_cast<size_t>(t) * f;
      for (int i = 0; i < f; ++i) {
        sum += static_cast<double>(in[i]);
      }
      for (int i = 0; i < f && sum > 0.0; ++i) {
        out_importance[static_cast<size_t>(t) * f + i] += static_cast<float>(in[i] / sum / p.num_repeats);
      }
    }
  }
  if (out_trees != nullptr) {
    std::fill_n(out_trees, num_targets, p.num_trees * p.num_repeats);
  }
}

}  // namespace many_target
}  // namespace Falcata

#endif  // USE_CUDA
