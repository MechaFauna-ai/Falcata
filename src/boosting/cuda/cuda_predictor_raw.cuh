/*!
 * Copyright (c) 2026 Falcata contributors. Licensed under the MIT License.
 * See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_BOOSTING_CUDA_CUDA_PREDICTOR_RAW_CUH_
#define FALCATA_SRC_BOOSTING_CUDA_CUDA_PREDICTOR_RAW_CUH_

#include "cuda_predictor_common.cuh"

#ifdef USE_CUDA

#include <algorithm>

namespace Falcata {

namespace cuda_predictor_detail {

// ------------------------------------------------------------------ kRow: a thread per row, ILP trees in flight

template <typename TIn, typename TThr, bool HAS_CAT, bool HAS_LINEAR, bool COMPACT, int ILP>
__global__ void PredictRowKernel(const DeviceForestView<TThr> forest, const DeviceRows<TIn> rows, int tree_begin,
                                 int num_iteration, int num_tree_per_iteration, const ScalarOutputConversion conv,
                                 double* out) {
  const int64_t r = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= rows.num_row) {
    return;
  }
  const GlobalRow<TIn> row{rows.data + r * rows.row_stride, rows.num_col, rows.col_stride};
  const int k = blockIdx.y;  // output k sums tree k of every iteration, in iteration order
  const int stride = num_tree_per_iteration;
  double acc = 0.0;
  int it = 0;
  if constexpr (COMPACT) {
    for (; it + ILP <= num_iteration; it += ILP) {
      uint32_t pos[ILP];
      unsigned walking = 0;
      #pragma unroll
      for (int u = 0; u < ILP; ++u) {
        const int32_t start = __ldg(forest.slot_start + tree_begin + (it + u) * stride + k);
        pos[u] = static_cast<uint32_t>(start >= 0 ? start : ~start);
        walking |= (start >= 0 ? 1u : 0u) << u;
      }
      // the walks are independent: their loads are in flight together
      while (walking != 0u) {
        #pragma unroll
        for (int u = 0; u < ILP; ++u) {
          if (walking & (1u << u)) {
            bool leaf;
            pos[u] = SlotStep<TIn, TThr, HAS_CAT>(forest, row, pos[u], &leaf);
            if (leaf) {
              walking &= ~(1u << u);
            }
          }
        }
      }
      #pragma unroll
      for (int u = 0; u < ILP; ++u) {
        acc = __dadd_rn(acc, SlotValue(LoadSlot(forest.slots, pos[u])));
      }
    }
    for (; it < num_iteration; ++it) {
      const int32_t start = __ldg(forest.slot_start + tree_begin + it * stride + k);
      uint32_t pos = static_cast<uint32_t>(start >= 0 ? start : ~start);
      bool leaf = start < 0;
      while (!leaf) {
        pos = SlotStep<TIn, TThr, HAS_CAT>(forest, row, pos, &leaf);
      }
      acc = __dadd_rn(acc, SlotValue(LoadSlot(forest.slots, pos)));
    }
  } else {
    for (; it + ILP <= num_iteration; it += ILP) {
      int node[ILP];
      #pragma unroll
      for (int u = 0; u < ILP; ++u) {
        node[u] = forest.tree_root[tree_begin + (it + u) * stride + k];
      }
      // the walks are independent: their loads are in flight together
      bool active = true;
      while (active) {
        active = false;
        #pragma unroll
        for (int u = 0; u < ILP; ++u) {
          if (node[u] >= 0) {
            node[u] = Step<TIn, TThr, HAS_CAT>(forest, row, node[u]);
            active |= node[u] >= 0;
          }
        }
      }
      #pragma unroll
      for (int u = 0; u < ILP; ++u) {
        acc = __dadd_rn(acc, LeafValue<TIn, TThr, HAS_LINEAR>(forest, row, tree_begin + (it + u) * stride + k,
                                                              ~node[u]));
      }
    }
    for (; it < num_iteration; ++it) {
      const int tree = tree_begin + it * stride + k;
      acc = __dadd_rn(acc, LeafValue<TIn, TThr, HAS_LINEAR>(forest, row, tree,
                                                            FindLeaf<TIn, TThr, HAS_CAT>(forest, row, tree)));
    }
  }
  if (HasScalarConversion(conv)) {
    acc = ApplyScalarOutputConversion(acc, conv);
  }
  out[r * stride + k] = acc;
}

// ------------------------------------------------------------------ kTileWs: warp-specialized tiles
// Warp 0 keeps each row's running sums (lane r sums row r, tree by tree, so the order is the CPU's) while the other
// warps walk the next tile of trees: the tile's leaf values are double-buffered, one __syncthreads per tile. Rows sit in
// shared memory with an odd stride (lanes reading one feature of different rows hit different banks).

template <typename TIn, typename TThr, bool HAS_CAT, bool HAS_LINEAR, bool COMPACT, bool STAGE, int ILP>
__global__ void PredictTileWsKernel(const DeviceForestView<TThr> forest, const DeviceRows<TIn> rows, int tree_begin,
                                    int num_iteration, int num_tree_per_iteration, int tile_rows, int tile_trees,
                                    int stage_cols, const ScalarOutputConversion conv, double* out) {
  extern __shared__ __align__(16) unsigned char smem[];
  const int K = num_tree_per_iteration;
  const int vals_stride = tile_trees + 1;
  double* vals = reinterpret_cast<double*>(smem);                          // [2][tile_rows][tile_trees + 1]
  double* accs = vals + 2 * static_cast<size_t>(tile_rows) * vals_stride;  // [tile_rows][K]
  TIn* xs = reinterpret_cast<TIn*>(accs + static_cast<size_t>(tile_rows) * K);
  const int num_col = rows.num_col;
  const int staged_cols = max(num_col, stage_cols);
  const int x_stride = staged_cols | 1;
  const int64_t row0 = static_cast<int64_t>(blockIdx.x) * tile_rows;
  if constexpr (STAGE) {
    const int total = tile_rows * staged_cols;
    const bool column_major = rows.row_stride == 1 && rows.col_stride != 1;
    for (int i = threadIdx.x; i < total; i += blockDim.x) {
      const int rr = column_major ? i % tile_rows : i / staged_cols;
      const int f = column_major ? i / tile_rows : i - rr * staged_cols;
      const int64_t r = row0 + rr;
      xs[static_cast<size_t>(rr) * x_stride + f] = r < rows.num_row && f < num_col
          ? SnapZero(__ldg(rows.data + r * rows.row_stride + static_cast<int64_t>(f) * rows.col_stride)) : TIn(0);
    }
  }
  for (int i = threadIdx.x; i < tile_rows * K; i += blockDim.x) {
    accs[i] = 0.0;
  }
  __syncthreads();
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int num_tree = num_iteration * K;
  const int steps = (num_tree + tile_trees - 1) / tile_trees;
  const int workers = blockDim.x - 32;
  const int64_t valid_rows = min(static_cast<int64_t>(tile_rows), rows.num_row - row0);
  const int vr = static_cast<int>(valid_rows);
  const bool vr_pow2 = (vr & (vr - 1)) == 0;
  const int vr_shift = __ffs(vr) - 1;
  const int vr_mask = vr - 1;
  for (int step = 0; step <= steps; ++step) {
    if (warp == 0) {
      if (step > 0) {
        const int t0 = (step - 1) * tile_trees;
        const int count = min(tile_trees, num_tree - t0);
        const double* buf = vals + ((step - 1) & 1) * static_cast<size_t>(tile_rows) * vals_stride;
        for (int r = lane; r < valid_rows; r += 32) {
          const double* v = buf + r * vals_stride;
          double* acc = accs + r * K;
          if (K == 1) {
            double a = acc[0];
            for (int c = 0; c < count; ++c) {
              a = __dadd_rn(a, v[c]);
            }
            acc[0] = a;
          } else {
            int k = t0 % K;
            for (int c = 0; c < count; ++c) {
              acc[k] = __dadd_rn(acc[k], v[c]);
              k = k + 1 == K ? 0 : k + 1;
            }
          }
        }
      }
    } else if (step < steps) {
      const int t0 = step * tile_trees;
      const int count = min(tile_trees, num_tree - t0);
      double* buf = vals + (step & 1) * static_cast<size_t>(tile_rows) * vals_stride;
      const int pairs = static_cast<int>(valid_rows) * count;
      // pair p: row p % valid_rows of tree p / valid_rows (a warp's lanes share trees: node reads broadcast)
      for (int p0 = threadIdx.x - 32; p0 < pairs; p0 += workers * ILP) {
        int rr[ILP], cc[ILP];
        if constexpr (COMPACT) {
          uint32_t pos[ILP];
          unsigned walking = 0;
          #pragma unroll
          for (int u = 0; u < ILP; ++u) {
            const int p = p0 + u * workers;
            if (p < pairs) {
              rr[u] = vr_pow2 ? (p & vr_mask) : (p % vr);
              cc[u] = vr_pow2 ? (p >> vr_shift) : (p / vr);
              const int32_t start = __ldg(forest.slot_start + tree_begin + t0 + cc[u]);
              pos[u] = static_cast<uint32_t>(start >= 0 ? start : ~start);
              walking |= (start >= 0 ? 1u : 0u) << u;
            } else {
              rr[u] = -1;
              cc[u] = 0;
              pos[u] = 0;
            }
          }
          while (walking != 0u) {
            #pragma unroll
            for (int u = 0; u < ILP; ++u) {
              if (walking & (1u << u)) {
                bool leaf;
                if constexpr (STAGE) {
                  const StagedRow<TIn> row{xs + static_cast<int64_t>(rr[u]) * x_stride};
                  pos[u] = SlotStep<TIn, TThr, HAS_CAT>(forest, row, pos[u], &leaf);
                } else {
                  const GlobalRow<TIn> row{rows.data + (row0 + rr[u]) * rows.row_stride, num_col, rows.col_stride};
                  pos[u] = SlotStep<TIn, TThr, HAS_CAT>(forest, row, pos[u], &leaf);
                }
                if (leaf) {
                  walking &= ~(1u << u);
                }
              }
            }
          }
          #pragma unroll
          for (int u = 0; u < ILP; ++u) {
            if (rr[u] >= 0) {
              buf[rr[u] * vals_stride + cc[u]] = SlotValue(LoadSlot(forest.slots, pos[u]));
            }
          }
        } else {
          int node[ILP];
          #pragma unroll
          for (int u = 0; u < ILP; ++u) {
            const int p = p0 + u * workers;
            if (p < pairs) {
              rr[u] = vr_pow2 ? (p & vr_mask) : (p % vr);
              cc[u] = vr_pow2 ? (p >> vr_shift) : (p / vr);
              node[u] = forest.tree_root[tree_begin + t0 + cc[u]];
            } else {
              rr[u] = -1;
              cc[u] = 0;
              node[u] = -1;
            }
          }
          bool active = true;
          while (active) {
            active = false;
            #pragma unroll
            for (int u = 0; u < ILP; ++u) {
              if (node[u] >= 0) {
                if constexpr (STAGE) {
                  const StagedRow<TIn> row{xs + static_cast<int64_t>(rr[u]) * x_stride};
                  node[u] = Step<TIn, TThr, HAS_CAT>(forest, row, node[u]);
                } else {
                  const GlobalRow<TIn> row{rows.data + (row0 + rr[u]) * rows.row_stride, num_col, rows.col_stride};
                  node[u] = Step<TIn, TThr, HAS_CAT>(forest, row, node[u]);
                }
                active |= node[u] >= 0;
              }
            }
          }
          #pragma unroll
          for (int u = 0; u < ILP; ++u) {
            if (rr[u] >= 0) {
              const int tree = tree_begin + t0 + cc[u];
              double v;
              if constexpr (STAGE) {
                const StagedRow<TIn> row{xs + static_cast<int64_t>(rr[u]) * x_stride};
                v = LeafValue<TIn, TThr, HAS_LINEAR>(forest, row, tree, ~node[u]);
              } else {
                const GlobalRow<TIn> row{rows.data + (row0 + rr[u]) * rows.row_stride, num_col, rows.col_stride};
                v = LeafValue<TIn, TThr, HAS_LINEAR>(forest, row, tree, ~node[u]);
              }
              buf[rr[u] * vals_stride + cc[u]] = v;
            }
          }
        }
      }
    }
    __syncthreads();
  }
  // every warp sees the final sums (the last step ends with a barrier): rotate the epilogue warp across blocks
  const int num_warps = blockDim.x >> 5;
  const int epilogue_warp = ((num_warps & (num_warps - 1)) == 0)
                                ? static_cast<int>(blockIdx.x & static_cast<unsigned>(num_warps - 1))
                                : static_cast<int>(blockIdx.x % static_cast<unsigned>(num_warps));
  if (warp == epilogue_warp) {
    const bool convert = HasScalarConversion(conv);
    for (int r = lane; r < valid_rows; r += 32) {
      for (int k = 0; k < K; ++k) {
        double v = accs[r * K + k];
        if (convert) {
          v = ApplyScalarOutputConversion(v, conv);
        }
        out[(row0 + r) * K + k] = v;
      }
    }
  }
}

// ------------------------------------------------------------------ vector-leaf prediction
// Each tree adds leaf_dim values per row in exact ascending tree order (bit-identical to CPU GBDT::PredictRawInRange).
// Three complementary kernels cover every batch size and target count with high occupancy:
//  - PredictVectorSmallBatchKernel: 1 block per row for small batches (num_row <= 2 * sms, num_tree >= 16), walking
//    waves of 2 * blockDim.x trees in parallel into SMEM and accumulating all targets in parallel with 4-way prefetching.
//  - PredictVectorTile16Kernel (num_output <= 16): stages 16 rows in SMEM (only ~8-12 KiB for 64 features -> 100%
//    occupancy), walks 64-tree waves at ILP=4 with 16 lanes sharing every tree (L1 broadcast), then accumulates all
//    16 * num_output cells in registers with coalesced 4-way prefetched leaf loads and one coalesced store at exit.
//  - PredictVectorTile8Kernel (num_output > 16): stages 8 rows in SMEM, walks 128-tree waves at ILP=4 with 8 lanes
//    sharing every tree, then accumulates 1 warp per row in registers (num_output <= 256) or 32-lane coalesced chunks
//    (num_output > 256).

template <typename TIn>
__device__ __forceinline__ void StageVectorTileRows(const DeviceRows<TIn>& rows, int64_t row0, int valid_rows,
                                                    int stage_cols, int x_stride, TIn* xs) {
  const int load_cols = min(rows.num_col, stage_cols);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp_id = static_cast<int>(threadIdx.x) >> 5;
  const int num_warps = static_cast<int>(blockDim.x) >> 5;
  if (rows.col_stride == 1) {
    for (int tr = warp_id; tr < valid_rows; tr += num_warps) {
      const TIn* src = rows.data + (row0 + tr) * rows.row_stride;
      TIn* dst = xs + static_cast<size_t>(tr) * x_stride;
      for (int f = lane; f < load_cols; f += 32) {
        dst[f] = SnapZero(__ldg(src + f));
      }
      for (int f = load_cols + lane; f < stage_cols; f += 32) {
        dst[f] = TIn(0);
      }
    }
  } else if (rows.row_stride == 1) {
    for (int f = warp_id; f < load_cols; f += num_warps) {
      const TIn* col_ptr = rows.data + static_cast<int64_t>(f) * rows.col_stride + row0;
      for (int tr = lane; tr < valid_rows; tr += 32) {
        xs[static_cast<size_t>(tr) * x_stride + f] = SnapZero(__ldg(col_ptr + tr));
      }
    }
    for (int f = load_cols + warp_id; f < stage_cols; f += num_warps) {
      for (int tr = lane; tr < valid_rows; tr += 32) {
        xs[static_cast<size_t>(tr) * x_stride + f] = TIn(0);
      }
    }
  } else {
    for (int tr = warp_id; tr < valid_rows; tr += num_warps) {
      const TIn* src = rows.data + (row0 + tr) * rows.row_stride;
      TIn* dst = xs + static_cast<size_t>(tr) * x_stride;
      for (int f = lane; f < load_cols; f += 32) {
        dst[f] = SnapZero(__ldg(src + static_cast<int64_t>(f) * rows.col_stride));
      }
      for (int f = load_cols + lane; f < stage_cols; f += 32) {
        dst[f] = TIn(0);
      }
    }
  }
}

template <typename TIn, typename TThr, bool HAS_CAT, bool FAST_NAN, int ILP, int STRIDE_TREES, bool FULL_WAVE, typename Row>
__device__ __forceinline__ void WalkTileWave(const DeviceForestView<TThr>& forest, const Row& row, int tree_begin,
                                             int num_tree, int t0, int c0, bool row_valid, int32_t* row_leaves) {
  int node[ILP];
  bool active = false;
  #pragma unroll
  for (int u = 0; u < ILP; ++u) {
    const int c = c0 + u * STRIDE_TREES;
    if (row_valid && (FULL_WAVE || t0 + c < num_tree)) {
      node[u] = __ldg(forest.tree_root + tree_begin + t0 + c);
      active |= (node[u] >= 0);
    } else {
      node[u] = -1;
    }
  }
  while (active) {
    active = false;
    #pragma unroll
    for (int u = 0; u < ILP; ++u) {
      if (node[u] >= 0) {
        node[u] = Step<TIn, TThr, HAS_CAT, FAST_NAN>(forest, row, node[u]);
        active |= (node[u] >= 0);
      }
    }
  }
  if (row_valid) {
    #pragma unroll
    for (int u = 0; u < ILP; ++u) {
      const int c = c0 + u * STRIDE_TREES;
      if (FULL_WAVE || t0 + c < num_tree) {
        row_leaves[c] = ~node[u];
      }
    }
  }
}

__host__ __device__ constexpr size_t AlignUp16(size_t n) { return (n + 15u) & ~size_t(15u); }

// 4-way load-prefetched ascending-order __dadd_rn accumulation for one target k over `count` staged leaf indices
__device__ __forceinline__ double AccumulateLeaves1(const double* leaf_values, int64_t leaf_dim,
                                                    const int32_t* leaves, int count, int k, double acc) {
  int u = 0;
  for (; u + 4 <= count; u += 4) {
    const double v0 = __ldg(leaf_values + static_cast<int64_t>(leaves[u]) * leaf_dim + k);
    const double v1 = __ldg(leaf_values + static_cast<int64_t>(leaves[u + 1]) * leaf_dim + k);
    const double v2 = __ldg(leaf_values + static_cast<int64_t>(leaves[u + 2]) * leaf_dim + k);
    const double v3 = __ldg(leaf_values + static_cast<int64_t>(leaves[u + 3]) * leaf_dim + k);
    acc = __dadd_rn(acc, v0);
    acc = __dadd_rn(acc, v1);
    acc = __dadd_rn(acc, v2);
    acc = __dadd_rn(acc, v3);
  }
  for (; u < count; ++u) {
    acc = __dadd_rn(acc, __ldg(leaf_values + static_cast<int64_t>(leaves[u]) * leaf_dim + k));
  }
  return acc;
}

template <typename TIn, typename TThr, bool HAS_CAT, bool FAST_NAN, int ILP, typename Row>
__device__ __forceinline__ void WalkSmallBatchWave(const DeviceForestView<TThr>& forest, const Row& row,
                                                   int tree_begin, int num_tree, int t0, int bdim, int tid,
                                                   int32_t* s_leaves) {
  int node[ILP];
  bool active = false;
  #pragma unroll
  for (int u = 0; u < ILP; ++u) {
    const int idx = u * bdim + tid;
    if (t0 + idx < num_tree) {
      node[u] = __ldg(forest.tree_root + tree_begin + t0 + idx);
      active |= (node[u] >= 0);
    } else {
      node[u] = -1;
    }
  }
  while (active) {
    active = false;
    #pragma unroll
    for (int u = 0; u < ILP; ++u) {
      if (node[u] >= 0) {
        node[u] = Step<TIn, TThr, HAS_CAT, FAST_NAN>(forest, row, node[u]);
        active |= (node[u] >= 0);
      }
    }
  }
  #pragma unroll
  for (int u = 0; u < ILP; ++u) {
    const int idx = u * bdim + tid;
    if (t0 + idx < num_tree) {
      s_leaves[idx] = ~node[u];
    }
  }
}

template <typename TIn, typename TThr, bool HAS_CAT, bool FAST_NAN, bool STAGE>
__global__ void PredictVectorTile16Kernel(const DeviceForestView<TThr> forest, const DeviceRows<TIn> rows,
                                          int tree_begin, int num_tree, int num_output, int stage_cols, double* out) {
  constexpr int kTileRows = 16;
  constexpr int kTileTrees = 64;
  constexpr int kLeafStride = kTileTrees + 1;  // odd stride avoids 16-way same-column conflicts across rows
  constexpr int kIlp = 4;                      // 16 * 64 / 256 = 4 trees/thread
  constexpr size_t kLeavesBytes = AlignUp16(static_cast<size_t>(kTileRows) * kLeafStride * sizeof(int32_t));
  extern __shared__ __align__(16) unsigned char smem[];
  int32_t* s_leaves = reinterpret_cast<int32_t*>(smem);
  TIn* xs = reinterpret_cast<TIn*>(smem + kLeavesBytes);
  const int x_stride = stage_cols | 1;
  const int64_t row0 = static_cast<int64_t>(blockIdx.x) * kTileRows;
  const int valid_rows = static_cast<int>(min(static_cast<int64_t>(kTileRows), rows.num_row - row0));
  if constexpr (STAGE) {
    StageVectorTileRows<TIn>(rows, row0, valid_rows, stage_cols, x_stride, xs);
    __syncthreads();
  }
  const int tid = static_cast<int>(threadIdx.x);
  // Phase 1 mapping: rows vary fastest across lanes -> 16 lanes in each half-warp walk the exact same 4 trees
  const int walk_r = tid & (kTileRows - 1);
  const int walk_c0 = tid >> 4;
  const bool walk_valid = walk_r < valid_rows;
  auto make_row = [&]() {
    if constexpr (STAGE) {
      return StagedRow<TIn>{walk_valid ? (xs + static_cast<size_t>(walk_r) * x_stride) : xs};
    } else {
      return GlobalRow<TIn>{walk_valid ? (rows.data + (row0 + walk_r) * rows.row_stride) : nullptr, rows.num_col,
                            rows.col_stride};
    }
  };
  const auto row = make_row();
  int32_t* walk_leaves = s_leaves + walk_r * kLeafStride;

  // Phase 2 mapping: pack G in {4, 8, 16} consecutive lanes per row for 100% coalesced leaf_values & output access
  const int g_shift = num_output <= 4 ? 2 : (num_output <= 8 ? 3 : 4);
  const int acc_r = tid >> g_shift;
  const int acc_k = tid & ((1 << g_shift) - 1);
  const bool do_acc = (acc_r < valid_rows) && (acc_k < num_output);
  const int32_t* acc_leaves = do_acc ? (s_leaves + acc_r * kLeafStride) : nullptr;
  const int64_t leaf_dim = forest.leaf_dim;
  const double* const leaf_values = forest.leaf_values;
  double acc = 0.0;

  for (int t0 = 0; t0 < num_tree; t0 += kTileTrees) {
    if (t0 + kTileTrees <= num_tree) {
      WalkTileWave<TIn, TThr, HAS_CAT, FAST_NAN, kIlp, 16, true>(forest, row, tree_begin, num_tree, t0, walk_c0, walk_valid,
                                                       walk_leaves);
    } else {
      WalkTileWave<TIn, TThr, HAS_CAT, FAST_NAN, kIlp, 16, false>(forest, row, tree_begin, num_tree, t0, walk_c0, walk_valid,
                                                        walk_leaves);
    }
    __syncthreads();
    if (do_acc) {
      const int count = min(kTileTrees, num_tree - t0);
      acc = AccumulateLeaves1(leaf_values, leaf_dim, acc_leaves, count, acc_k, acc);
    }
    if (t0 + kTileTrees < num_tree) {
      __syncthreads();
    }
  }
  if (do_acc) {
    out[(row0 + acc_r) * num_output + acc_k] = acc;
  }
}

template <typename TIn, typename TThr, bool HAS_CAT, bool FAST_NAN, bool STAGE, int PER_LANE>
__global__ void PredictVectorTile8Kernel(const DeviceForestView<TThr> forest, const DeviceRows<TIn> rows,
                                         int tree_begin, int num_tree, int num_output, int stage_cols, double* out) {
  static_assert(PER_LANE >= 0, "PER_LANE must be non-negative");
  constexpr int kTileRows = 8;
  constexpr int kTileTrees = 128;
  constexpr int kLeafStride = kTileTrees + 1;  // odd stride avoids 8-way same-column conflicts across rows
  constexpr int kIlp = 4;                      // 8 * 128 / 256 = 4 trees/thread
  constexpr size_t kLeavesBytes = AlignUp16(static_cast<size_t>(kTileRows) * kLeafStride * sizeof(int32_t));
  extern __shared__ __align__(16) unsigned char smem[];
  int32_t* s_leaves = reinterpret_cast<int32_t*>(smem);
  TIn* xs = reinterpret_cast<TIn*>(smem + kLeavesBytes);
  const int x_stride = stage_cols | 1;
  const int64_t row0 = static_cast<int64_t>(blockIdx.x) * kTileRows;
  const int valid_rows = static_cast<int>(min(static_cast<int64_t>(kTileRows), rows.num_row - row0));
  if constexpr (STAGE) {
    StageVectorTileRows<TIn>(rows, row0, valid_rows, stage_cols, x_stride, xs);
    __syncthreads();
  }
  const int tid = static_cast<int>(threadIdx.x);
  // Phase 1 mapping: 8 lanes share each tree
  const int walk_r = tid & (kTileRows - 1);
  const int walk_c0 = tid >> 3;
  const bool walk_valid = walk_r < valid_rows;
  auto make_row = [&]() {
    if constexpr (STAGE) {
      return StagedRow<TIn>{walk_valid ? (xs + static_cast<size_t>(walk_r) * x_stride) : xs};
    } else {
      return GlobalRow<TIn>{walk_valid ? (rows.data + (row0 + walk_r) * rows.row_stride) : nullptr, rows.num_col,
                            rows.col_stride};
    }
  };
  const auto row = make_row();
  int32_t* walk_leaves = s_leaves + walk_r * kLeafStride;

  // Phase 2 mapping: 1 warp (32 lanes) per row for 256B coalesced leaf_values loads and output stores
  const int acc_r = tid >> 5;
  const int lane = tid & 31;
  const bool acc_row_valid = acc_r < valid_rows;
  const int32_t* acc_leaves = acc_row_valid ? (s_leaves + acc_r * kLeafStride) : nullptr;
  const int64_t leaf_dim = forest.leaf_dim;
  const double* const leaf_values = forest.leaf_values;

  if constexpr (PER_LANE == 0) {
    for (int t0 = 0; t0 < num_tree; t0 += kTileTrees) {
      if (t0 + kTileTrees <= num_tree) {
        WalkTileWave<TIn, TThr, HAS_CAT, FAST_NAN, kIlp, 32, true>(forest, row, tree_begin, num_tree, t0, walk_c0, walk_valid,
                                                         walk_leaves);
      } else {
        WalkTileWave<TIn, TThr, HAS_CAT, FAST_NAN, kIlp, 32, false>(forest, row, tree_begin, num_tree, t0, walk_c0, walk_valid,
                                                          walk_leaves);
      }
      __syncthreads();
      if (acc_row_valid) {
        const int count = min(kTileTrees, num_tree - t0);
        double* row_out = out + (row0 + acc_r) * num_output;
        for (int k = lane; k < num_output; k += 32) {
          const double init = (t0 == 0) ? 0.0 : row_out[k];
          row_out[k] = AccumulateLeaves1(leaf_values, leaf_dim, acc_leaves, count, k, init);
        }
      }
      if (t0 + kTileTrees < num_tree) {
        __syncthreads();
      }
    }
  } else {
    double acc[PER_LANE];
    #pragma unroll
    for (int i = 0; i < PER_LANE; ++i) {
      acc[i] = 0.0;
    }
    for (int t0 = 0; t0 < num_tree; t0 += kTileTrees) {
      if (t0 + kTileTrees <= num_tree) {
        WalkTileWave<TIn, TThr, HAS_CAT, FAST_NAN, kIlp, 32, true>(forest, row, tree_begin, num_tree, t0, walk_c0, walk_valid,
                                                         walk_leaves);
      } else {
        WalkTileWave<TIn, TThr, HAS_CAT, FAST_NAN, kIlp, 32, false>(forest, row, tree_begin, num_tree, t0, walk_c0, walk_valid,
                                                          walk_leaves);
      }
      __syncthreads();
      if (acc_row_valid) {
        const int count = min(kTileTrees, num_tree - t0);
        if constexpr (PER_LANE == 1) {
          if (lane < num_output) {
            acc[0] = AccumulateLeaves1(leaf_values, leaf_dim, acc_leaves, count, lane, acc[0]);
          }
        } else if constexpr (PER_LANE == 2) {
          const int k0 = lane;
          const int k1 = lane + 32;
          const bool k0_ok = k0 < num_output;
          const bool k1_ok = k1 < num_output;
          if (k0_ok) {
            if (k1_ok) {
              int u = 0;
              for (; u + 2 <= count; u += 2) {
                const double* p0 = leaf_values + static_cast<int64_t>(acc_leaves[u]) * leaf_dim;
                const double* p1 = leaf_values + static_cast<int64_t>(acc_leaves[u + 1]) * leaf_dim;
                const double a0 = __ldg(p0 + k0);
                const double a1 = __ldg(p0 + k1);
                const double b0 = __ldg(p1 + k0);
                const double b1 = __ldg(p1 + k1);
                acc[0] = __dadd_rn(acc[0], a0);
                acc[1] = __dadd_rn(acc[1], a1);
                acc[0] = __dadd_rn(acc[0], b0);
                acc[1] = __dadd_rn(acc[1], b1);
              }
              for (; u < count; ++u) {
                const double* p = leaf_values + static_cast<int64_t>(acc_leaves[u]) * leaf_dim;
                acc[0] = __dadd_rn(acc[0], __ldg(p + k0));
                acc[1] = __dadd_rn(acc[1], __ldg(p + k1));
              }
            } else {
              acc[0] = AccumulateLeaves1(leaf_values, leaf_dim, acc_leaves, count, k0, acc[0]);
            }
          }
        } else {
          for (int u = 0; u < count; ++u) {
            const double* vals = leaf_values + static_cast<int64_t>(acc_leaves[u]) * leaf_dim;
            #pragma unroll
            for (int i = 0; i < PER_LANE; ++i) {
              const int k = lane + i * 32;
              if (k < num_output) {
                acc[i] = __dadd_rn(acc[i], __ldg(vals + k));
              }
            }
          }
        }
      }
      if (t0 + kTileTrees < num_tree) {
        __syncthreads();
      }
    }
    if (acc_row_valid) {
      double* row_out = out + (row0 + acc_r) * num_output;
      #pragma unroll
      for (int i = 0; i < PER_LANE; ++i) {
        const int k = lane + i * 32;
        if (k < num_output) {
          row_out[k] = acc[i];
        }
      }
    }
  }
}

template <typename TIn, typename TThr, bool HAS_CAT, bool FAST_NAN, bool STAGE>
__global__ void PredictVectorSmallBatchKernel(const DeviceForestView<TThr> forest, const DeviceRows<TIn> rows,
                                              int tree_begin, int num_tree, int num_output, int stage_cols,
                                              double* out) {
  constexpr int kSmallIlp = 2;
  extern __shared__ __align__(16) unsigned char smem[];
  const int bdim = static_cast<int>(blockDim.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int wave_trees = bdim * kSmallIlp;
  int32_t* s_leaves = reinterpret_cast<int32_t*>(smem);
  TIn* s_x = reinterpret_cast<TIn*>(smem + static_cast<size_t>(wave_trees) * sizeof(int32_t));
  const int64_t r = static_cast<int64_t>(blockIdx.x);
  if constexpr (STAGE) {
    const int load_cols = min(rows.num_col, stage_cols);
    const TIn* src = rows.data + r * rows.row_stride;
    if (rows.col_stride == 1) {
      for (int f = tid; f < load_cols; f += bdim) {
        s_x[f] = SnapZero(__ldg(src + f));
      }
    } else {
      for (int f = tid; f < load_cols; f += bdim) {
        s_x[f] = SnapZero(__ldg(src + static_cast<int64_t>(f) * rows.col_stride));
      }
    }
    for (int f = load_cols + tid; f < stage_cols; f += bdim) {
      s_x[f] = TIn(0);
    }
    __syncthreads();
  }
  auto make_row = [&]() {
    if constexpr (STAGE) {
      return StagedRow<TIn>{s_x};
    } else {
      return GlobalRow<TIn>{rows.data + r * rows.row_stride, rows.num_col, rows.col_stride};
    }
  };
  const auto row = make_row();
  const int64_t leaf_dim = forest.leaf_dim;
  const double* const leaf_values = forest.leaf_values;

  if (num_output <= bdim) {
    double acc = 0.0;
    for (int t0 = 0; t0 < num_tree; t0 += wave_trees) {
      WalkSmallBatchWave<TIn, TThr, HAS_CAT, FAST_NAN, kSmallIlp>(forest, row, tree_begin, num_tree, t0, bdim, tid, s_leaves);
      __syncthreads();
      if (tid < num_output) {
        const int count = min(wave_trees, num_tree - t0);
        acc = AccumulateLeaves1(leaf_values, leaf_dim, s_leaves, count, tid, acc);
      }
      if (t0 + wave_trees < num_tree) {
        __syncthreads();
      }
    }
    if (tid < num_output) {
      out[r * num_output + tid] = acc;
    }
  } else {
    for (int t0 = 0; t0 < num_tree; t0 += wave_trees) {
      WalkSmallBatchWave<TIn, TThr, HAS_CAT, FAST_NAN, kSmallIlp>(forest, row, tree_begin, num_tree, t0, bdim, tid, s_leaves);
      __syncthreads();
      const int count = min(wave_trees, num_tree - t0);
      for (int k = tid; k < num_output; k += bdim) {
        const double init = (t0 == 0) ? 0.0 : out[r * num_output + k];
        out[r * num_output + k] = AccumulateLeaves1(leaf_values, leaf_dim, s_leaves, count, k, init);
      }
      if (t0 + wave_trees < num_tree) {
        __syncthreads();
      }
    }
  }
}

template <typename TIn, typename TThr, bool HAS_CAT, bool FAST_NAN, int PER_LANE>
static void LaunchVectorTile8(const DeviceForestView<TThr>& forest, const DeviceRows<TIn>& rows, int tree_begin,
                              int num_tree, int num_output, int stage_cols, size_t max_shared, double* out,
                              cudaStream_t stream) {
  constexpr int kTileRows = 8;
  constexpr size_t kLeavesBytes = AlignUp16(static_cast<size_t>(kTileRows) * (128 + 1) * sizeof(int32_t));
  const size_t row_smem = static_cast<size_t>(kTileRows) * (stage_cols | 1) * sizeof(TIn);
  const size_t stage_budget = std::min<size_t>(max_shared, size_t(32) << 10);
  const bool stage = stage_cols > 0 && static_cast<int64_t>(num_tree) * 6 >= stage_cols &&
                     kLeavesBytes + row_smem <= stage_budget;
  const size_t smem_bytes = kLeavesBytes + (stage ? row_smem : 0);
  const dim3 grid(Blocks(rows.num_row, kTileRows));
  if (stage) {
    PredictVectorTile8Kernel<TIn, TThr, HAS_CAT, FAST_NAN, true, PER_LANE><<<grid, 256, smem_bytes, stream>>>(
        forest, rows, tree_begin, num_tree, num_output, stage_cols, out);
  } else {
    PredictVectorTile8Kernel<TIn, TThr, HAS_CAT, FAST_NAN, false, PER_LANE><<<grid, 256, smem_bytes, stream>>>(
        forest, rows, tree_begin, num_tree, num_output, stage_cols, out);
  }
}

template <typename TIn, typename TThr, bool HAS_CAT, bool FAST_NAN>
static void LaunchPredictVector(const DeviceForestView<TThr>& forest, const DeviceRows<TIn>& rows, int tree_begin,
                                int num_tree, int num_output, int sms, size_t max_shared, double* out,
                                cudaStream_t stream) {
  if (num_tree == 0) {
    CUDASUCCESS_OR_FATAL(
        cudaMemsetAsync(out, 0, sizeof(double) * static_cast<size_t>(rows.num_row) * num_output, stream));
    return;
  }
  const int dev_sms = sms > 0 ? sms : 1;
  const size_t dev_shared = max_shared > 0 ? max_shared : (size_t(48) << 10);
  const int stage_cols = forest.num_split_features;
  if (rows.num_row <= static_cast<int64_t>(dev_sms) * 2 && num_tree >= 16) {
    const int block_threads = (num_tree <= 128 && num_output <= 128) ? 128 : 256;
    const size_t leaves_bytes = static_cast<size_t>(block_threads) * 2 * sizeof(int32_t);
    const size_t stage_budget = std::min<size_t>(dev_shared, size_t(48) << 10);
    const bool stage = stage_cols > 0 && static_cast<int64_t>(num_tree) * 6 >= stage_cols &&
                       leaves_bytes + static_cast<size_t>(stage_cols) * sizeof(TIn) <= stage_budget;
    const size_t smem_bytes = leaves_bytes + (stage ? static_cast<size_t>(stage_cols) * sizeof(TIn) : 0);
    const dim3 grid(static_cast<unsigned int>(rows.num_row));
    if (stage) {
      PredictVectorSmallBatchKernel<TIn, TThr, HAS_CAT, FAST_NAN, true><<<grid, block_threads, smem_bytes, stream>>>(
          forest, rows, tree_begin, num_tree, num_output, stage_cols, out);
    } else {
      PredictVectorSmallBatchKernel<TIn, TThr, HAS_CAT, FAST_NAN, false><<<grid, block_threads, smem_bytes, stream>>>(
          forest, rows, tree_begin, num_tree, num_output, stage_cols, out);
    }
    return;
  }
  if (num_output <= 16) {
    constexpr int kTileRows = 16;
    constexpr size_t kLeavesBytes = AlignUp16(static_cast<size_t>(kTileRows) * (64 + 1) * sizeof(int32_t));
    const size_t row_smem = static_cast<size_t>(kTileRows) * (stage_cols | 1) * sizeof(TIn);
    const size_t stage_budget = std::min<size_t>(dev_shared, size_t(32) << 10);
    const bool stage = stage_cols > 0 && static_cast<int64_t>(num_tree) * 6 >= stage_cols &&
                       kLeavesBytes + row_smem <= stage_budget;
    const size_t smem_bytes = kLeavesBytes + (stage ? row_smem : 0);
    const dim3 grid(Blocks(rows.num_row, kTileRows));
    if (stage) {
      PredictVectorTile16Kernel<TIn, TThr, HAS_CAT, FAST_NAN, true><<<grid, 256, smem_bytes, stream>>>(
          forest, rows, tree_begin, num_tree, num_output, stage_cols, out);
    } else {
      PredictVectorTile16Kernel<TIn, TThr, HAS_CAT, FAST_NAN, false><<<grid, 256, smem_bytes, stream>>>(
          forest, rows, tree_begin, num_tree, num_output, stage_cols, out);
    }
    return;
  }
  if (num_output <= 32) {
    LaunchVectorTile8<TIn, TThr, HAS_CAT, FAST_NAN, 1>(forest, rows, tree_begin, num_tree, num_output, stage_cols, dev_shared,
                                             out, stream);
  } else if (num_output <= 64) {
    LaunchVectorTile8<TIn, TThr, HAS_CAT, FAST_NAN, 2>(forest, rows, tree_begin, num_tree, num_output, stage_cols, dev_shared,
                                             out, stream);
  } else if (num_output <= 128) {
    LaunchVectorTile8<TIn, TThr, HAS_CAT, FAST_NAN, 4>(forest, rows, tree_begin, num_tree, num_output, stage_cols, dev_shared,
                                             out, stream);
  } else if (num_output <= 256) {
    LaunchVectorTile8<TIn, TThr, HAS_CAT, FAST_NAN, 8>(forest, rows, tree_begin, num_tree, num_output, stage_cols, dev_shared,
                                             out, stream);
  } else {
    LaunchVectorTile8<TIn, TThr, HAS_CAT, FAST_NAN, 0>(forest, rows, tree_begin, num_tree, num_output, stage_cols, dev_shared,
                                             out, stream);
  }
}

template <typename TIn, typename TThr, bool HAS_CAT, bool HAS_LINEAR, bool COMPACT>
static void LaunchRow(const DeviceForestView<TThr>& forest, const DeviceRows<TIn>& rows, int tree_begin, int num_iteration,
               int num_tree_per_iteration, int ilp, const ScalarOutputConversion& conv, double* out,
               cudaStream_t stream) {
  const dim3 grid(Blocks(rows.num_row, kRowBlockSize), num_tree_per_iteration);
#define FLC_ROW_KERNEL(U)                                                                                      \
  PredictRowKernel<TIn, TThr, HAS_CAT, HAS_LINEAR, COMPACT, U><<<grid, kRowBlockSize, 0, stream>>>(            \
      forest, rows, tree_begin, num_iteration, num_tree_per_iteration, conv, out)
#ifdef FALCATA_PREDICT_DEBUG_KERNELS
  if (ilp >= 8) {
    FLC_ROW_KERNEL(8);
  } else if (ilp >= 4) {
    FLC_ROW_KERNEL(4);
  } else if (ilp >= 2) {
    FLC_ROW_KERNEL(2);
  } else {
    FLC_ROW_KERNEL(1);
  }
#else
  (void)ilp;
  FLC_ROW_KERNEL(2);
#endif
#undef FLC_ROW_KERNEL
}

template <typename TIn, typename TThr, bool HAS_CAT, bool HAS_LINEAR, bool COMPACT, bool STAGE>
static void LaunchTileWsIlp(const DeviceForestView<TThr>& forest, const DeviceRows<TIn>& rows, int tree_begin,
                     int num_iteration, int num_tree_per_iteration, const PredictPlan& plan,
                     const ScalarOutputConversion& conv, double* out, cudaStream_t stream) {
  const dim3 grid(Blocks(rows.num_row, plan.tile_rows));
  const size_t shared = TileWsSharedBytes(plan, rows.num_col, sizeof(TIn), num_tree_per_iteration);
#define FLC_TWS_KERNEL(U)                                                                                      \
  {                                                                                                            \
    auto kernel = PredictTileWsKernel<TIn, TThr, HAS_CAT, HAS_LINEAR, COMPACT, STAGE, U>;                      \
    if (shared > (size_t(48) << 10)) {                                                                         \
      CUDASUCCESS_OR_FATAL(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,           \
                                                static_cast<int>(shared)));                                    \
    }                                                                                                          \
    kernel<<<grid, plan.block_threads, shared, stream>>>(forest, rows, tree_begin, num_iteration,              \
                                                         num_tree_per_iteration, plan.tile_rows,               \
                                                         plan.tile_trees, plan.stage_cols, conv, out);         \
  }
#ifdef FALCATA_PREDICT_DEBUG_KERNELS
  if (plan.ilp >= 4) {
    FLC_TWS_KERNEL(4)
  } else if (plan.ilp >= 2) {
    FLC_TWS_KERNEL(2)
  } else {
    FLC_TWS_KERNEL(1)
  }
#else
  FLC_TWS_KERNEL(2)
#endif
#undef FLC_TWS_KERNEL
}

template <typename TIn, typename TThr, bool HAS_CAT, bool HAS_LINEAR, bool COMPACT>
static void LaunchScalarLayout(const DeviceForestView<TThr>& forest, const DeviceRows<TIn>& rows, int tree_begin,
                  int num_iteration, int num_tree_per_iteration, const PredictPlan& plan,
                  const ScalarOutputConversion& conv, double* out, cudaStream_t stream) {
  if (plan.kernel == PredictPlan::kTileWs) {
    if (plan.stage_rows) {
      LaunchTileWsIlp<TIn, TThr, HAS_CAT, HAS_LINEAR, COMPACT, true>(forest, rows, tree_begin, num_iteration,
                                                                     num_tree_per_iteration, plan, conv, out, stream);
    } else {
      LaunchTileWsIlp<TIn, TThr, HAS_CAT, HAS_LINEAR, COMPACT, false>(forest, rows, tree_begin, num_iteration,
                                                                      num_tree_per_iteration, plan, conv, out, stream);
    }
  } else {
    LaunchRow<TIn, TThr, HAS_CAT, HAS_LINEAR, COMPACT>(forest, rows, tree_begin, num_iteration, num_tree_per_iteration,
                                                       plan.ilp, conv, out, stream);
  }
}

template <typename TIn, typename TThr, bool HAS_CAT, bool HAS_LINEAR>
static void LaunchScalar(const DeviceForestView<TThr>& forest, const DeviceRows<TIn>& rows, int tree_begin,
                  int num_iteration, int num_tree_per_iteration, const PredictPlan& plan,
                  const ScalarOutputConversion& conv, double* out, cudaStream_t stream) {
  if constexpr (!HAS_LINEAR) {
    if (plan.compact && forest.slots != nullptr) {
      LaunchScalarLayout<TIn, TThr, HAS_CAT, false, true>(forest, rows, tree_begin, num_iteration,
                                                          num_tree_per_iteration, plan, conv, out, stream);
      return;
    }
  }
  LaunchScalarLayout<TIn, TThr, HAS_CAT, HAS_LINEAR, false>(forest, rows, tree_begin, num_iteration,
                                                            num_tree_per_iteration, plan, conv, out, stream);
}

}  // namespace cuda_predictor_detail

template <typename TIn, typename TThr>
void LaunchPredictVectorKernel(const DeviceForestView<TThr>& forest, const DeviceRows<TIn>& rows, int tree_begin,
                               int num_tree, int num_output, int sms, size_t max_shared, double* out,
                               cudaStream_t stream) {
  using cuda_predictor_detail::LaunchPredictVector;
  if (rows.num_row == 0) {
    return;
  }
  if (forest.has_categorical) {
    if (forest.fast_nan_missing) {
      LaunchPredictVector<TIn, TThr, true, true>(forest, rows, tree_begin, num_tree, num_output, sms, max_shared, out,
                                                 stream);
    } else {
      LaunchPredictVector<TIn, TThr, true, false>(forest, rows, tree_begin, num_tree, num_output, sms, max_shared, out,
                                                  stream);
    }
  } else {
    if (forest.fast_nan_missing) {
      LaunchPredictVector<TIn, TThr, false, true>(forest, rows, tree_begin, num_tree, num_output, sms, max_shared,
                                                  out, stream);
    } else {
      LaunchPredictVector<TIn, TThr, false, false>(forest, rows, tree_begin, num_tree, num_output, sms, max_shared,
                                                   out, stream);
    }
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

template <typename TIn, typename TThr>
void LaunchPredictRawKernel(const DeviceForestView<TThr>& forest, const DeviceRows<TIn>& rows, int tree_begin,
                            int num_iteration, int num_tree_per_iteration, int num_output,
                            const PredictPlan& plan, const ScalarOutputConversion& conv, double* out,
                            cudaStream_t stream) {
  using cuda_predictor_detail::LaunchScalar;
  if (rows.num_row == 0) {
    return;
  }
  if (num_iteration == 0) {
    const int64_t n = rows.num_row * num_output;
    CUDASUCCESS_OR_FATAL(cudaMemsetAsync(out, 0, sizeof(double) * n, stream));
    LaunchScalarConvertKernel(out, n, conv, stream);
  } else if (forest.has_categorical) {
    if (forest.has_linear) {
      LaunchScalar<TIn, TThr, true, true>(forest, rows, tree_begin, num_iteration, num_tree_per_iteration, plan, conv,
                                          out, stream);
    } else {
      LaunchScalar<TIn, TThr, true, false>(forest, rows, tree_begin, num_iteration, num_tree_per_iteration, plan,
                                           conv, out, stream);
    }
  } else {
    if (forest.has_linear) {
      LaunchScalar<TIn, TThr, false, true>(forest, rows, tree_begin, num_iteration, num_tree_per_iteration, plan,
                                           conv, out, stream);
    } else {
      LaunchScalar<TIn, TThr, false, false>(forest, rows, tree_begin, num_iteration, num_tree_per_iteration, plan,
                                            conv, out, stream);
    }
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_SRC_BOOSTING_CUDA_CUDA_PREDICTOR_RAW_CUH_
