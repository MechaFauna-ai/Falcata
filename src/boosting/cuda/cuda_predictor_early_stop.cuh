/*!
 * Copyright (c) 2026 Falcata contributors. Licensed under the MIT License.
 * See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_BOOSTING_CUDA_CUDA_PREDICTOR_EARLY_STOP_CUH_
#define FALCATA_SRC_BOOSTING_CUDA_CUDA_PREDICTOR_EARLY_STOP_CUH_

#include "cuda_predictor_common.cuh"

#ifdef USE_CUDA

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace Falcata {

namespace cuda_predictor_detail {

__host__ __device__ constexpr size_t EarlyStopAlignUp16(size_t n) { return (n + 15u) & ~size_t(15u); }

template <typename TIn>
__device__ __forceinline__ void StageEarlyStopTileRows(const DeviceRows<TIn>& rows, int64_t row0, int valid_rows,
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

// ------------------------------------------------------------------ kTile: tiled early-stop kernel with active-row compaction
// Processes trees in round_period-aligned chunks (sub-chunked by sub_iters * K to bound SMEM).
// Maintains a compacted active_rows[0..num_active-1] list in SMEM so stopped rows do zero tree walks and
// warp lanes stay dense. Accumulates strictly in ascending tree order with __dadd_rn for exact CPU bit-parity.

template <typename TIn, typename TThr, bool HAS_CAT, bool HAS_LINEAR, bool COMPACT, bool STAGE, int ILP>
__global__ void PredictTileEarlyStopKernel(const DeviceForestView<TThr> forest, const DeviceRows<TIn> rows,
                                           int tree_begin, int num_iteration, int num_tree_per_iteration,
                                           int tile_rows, int sub_iters, int stage_cols,
                                           const EarlyStopConfig early_stop, const ScalarOutputConversion conv,
                                           double* out) {
  __shared__ int32_t s_active_rows[32];
  __shared__ int32_t s_num_active;
  __shared__ uint32_t s_div_mul;
  __shared__ uint8_t s_div_shift;

  extern __shared__ __align__(16) unsigned char smem[];
  const int K = num_tree_per_iteration;
  const int max_sub_trees = sub_iters * K;
  const int vals_stride = max_sub_trees + 1;
  double* vals = reinterpret_cast<double*>(smem);
  double* accs = vals + static_cast<size_t>(tile_rows) * vals_stride;
  const size_t xs_offset =
      EarlyStopAlignUp16(static_cast<size_t>(tile_rows) * (static_cast<size_t>(vals_stride) + K) * sizeof(double));
  TIn* xs = reinterpret_cast<TIn*>(smem + xs_offset);

  const int x_stride = stage_cols | 1;
  const int num_col = rows.num_col;
  const int64_t row0 = static_cast<int64_t>(blockIdx.x) * tile_rows;
  const int valid_rows = static_cast<int>(min(static_cast<int64_t>(tile_rows), rows.num_row - row0));
  const int tid = static_cast<int>(threadIdx.x);
  const int bdim = static_cast<int>(blockDim.x);

  if constexpr (STAGE) {
    StageEarlyStopTileRows<TIn>(rows, row0, valid_rows, stage_cols, x_stride, xs);
  }
  const int total_acc = valid_rows * K;
  for (int i = tid; i < total_acc; i += bdim) {
    accs[i] = 0.0;
  }
  if (tid < valid_rows) {
    s_active_rows[tid] = tid;
  }
  if (tid == 0) {
    s_num_active = valid_rows;
    ComputeFastDiv32(valid_rows, &s_div_mul, &s_div_shift);
  }
  __syncthreads();

  int num_active = s_num_active;
  const int round_period = early_stop.round_period;
  const double margin_threshold = early_stop.margin_threshold;

  for (int iter0 = 0; iter0 < num_iteration && num_active > 0; iter0 += round_period) {
    const int period_iters = min(round_period, num_iteration - iter0);
    const uint32_t div_mul = s_div_mul;
    const uint8_t div_shift = s_div_shift;

    for (int sub_it = 0; sub_it < period_iters; sub_it += sub_iters) {
      const int chunk_iters = min(sub_iters, period_iters - sub_it);
      const int sub_count = chunk_iters * K;
      const int t0 = tree_begin + (iter0 + sub_it) * K;
      const int pairs = num_active * sub_count;

      // Phase 1: walk all (active_row, tree) pairs with ILP walks in flight per thread
      for (int p0 = tid; p0 < pairs; p0 += bdim * ILP) {
        int aa[ILP];
        int rr[ILP];
        int cc[ILP];
        if constexpr (COMPACT) {
          uint32_t pos[ILP];
          unsigned walking = 0;
          #pragma unroll
          for (int u = 0; u < ILP; ++u) {
            const int p = p0 + u * bdim;
            if (p < pairs) {
              int c, a;
              if (num_active == 1) {
                c = p;
                a = 0;
              } else {
                c = static_cast<int>(__umulhi(static_cast<uint32_t>(p), div_mul) >> div_shift);
                a = p - c * num_active;
              }
              aa[u] = a;
              rr[u] = s_active_rows[a];
              cc[u] = c;
              const int32_t start = __ldg(forest.slot_start + t0 + c);
              pos[u] = static_cast<uint32_t>(start >= 0 ? start : ~start);
              walking |= (start >= 0 ? 1u : 0u) << u;
            } else {
              aa[u] = -1;
              rr[u] = 0;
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
                  const StagedRow<TIn> row{xs + static_cast<size_t>(rr[u]) * x_stride};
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
            if (aa[u] >= 0) {
              vals[aa[u] * vals_stride + cc[u]] = SlotValue(LoadSlot(forest.slots, pos[u]));
            }
          }
        } else {
          int node[ILP];
          bool active_walk = false;
          #pragma unroll
          for (int u = 0; u < ILP; ++u) {
            const int p = p0 + u * bdim;
            if (p < pairs) {
              int c, a;
              if (num_active == 1) {
                c = p;
                a = 0;
              } else {
                c = static_cast<int>(__umulhi(static_cast<uint32_t>(p), div_mul) >> div_shift);
                a = p - c * num_active;
              }
              aa[u] = a;
              rr[u] = s_active_rows[a];
              cc[u] = c;
              node[u] = __ldg(forest.tree_root + t0 + c);
              active_walk |= (node[u] >= 0);
            } else {
              aa[u] = -1;
              rr[u] = 0;
              cc[u] = 0;
              node[u] = -1;
            }
          }
          while (active_walk) {
            active_walk = false;
            #pragma unroll
            for (int u = 0; u < ILP; ++u) {
              if (node[u] >= 0) {
                if constexpr (STAGE) {
                  const StagedRow<TIn> row{xs + static_cast<size_t>(rr[u]) * x_stride};
                  node[u] = Step<TIn, TThr, HAS_CAT>(forest, row, node[u]);
                } else {
                  const GlobalRow<TIn> row{rows.data + (row0 + rr[u]) * rows.row_stride, num_col, rows.col_stride};
                  node[u] = Step<TIn, TThr, HAS_CAT>(forest, row, node[u]);
                }
                active_walk |= (node[u] >= 0);
              }
            }
          }
          #pragma unroll
          for (int u = 0; u < ILP; ++u) {
            if (aa[u] >= 0) {
              const int tree = t0 + cc[u];
              double v;
              if constexpr (STAGE) {
                const StagedRow<TIn> row{xs + static_cast<size_t>(rr[u]) * x_stride};
                v = LeafValue<TIn, TThr, HAS_LINEAR>(forest, row, tree, ~node[u]);
              } else {
                const GlobalRow<TIn> row{rows.data + (row0 + rr[u]) * rows.row_stride, num_col, rows.col_stride};
                v = LeafValue<TIn, TThr, HAS_LINEAR>(forest, row, tree, ~node[u]);
              }
              vals[aa[u] * vals_stride + cc[u]] = v;
            }
          }
        }
      }
      __syncthreads();

      // Phase 2: accumulate in exact ascending tree order and check margin at period boundaries
      const bool is_last_sub = (sub_it + sub_iters >= period_iters);
      const bool do_check = is_last_sub && (iter0 + period_iters < num_iteration);
      if (K == 1) {
        if (tid < 32) {
          bool keep = false;
          int r = -1;
          if (tid < num_active) {
            r = s_active_rows[tid];
            const double* v = vals + tid * vals_stride;
            double acc = accs[r];
            for (int c = 0; c < sub_count; ++c) {
              acc = __dadd_rn(acc, v[c]);
            }
            accs[r] = acc;
            if (do_check) {
              keep = !(__dmul_rn(2.0, fabs(acc)) > margin_threshold);
            }
          }
          if (do_check) {
            const unsigned keep_mask = __ballot_sync(0xffffffffu, keep);
            if (keep) {
              const int dst = __popc(keep_mask & ((1u << tid) - 1u));
              s_active_rows[dst] = r;
            }
            if (tid == 0) {
              const int next_n = __popc(keep_mask);
              s_num_active = next_n;
              ComputeFastDiv32(next_n, &s_div_mul, &s_div_shift);
            }
          }
        }
        __syncthreads();
      } else {
        const int total_cells = num_active * K;
        for (int idx = tid; idx < total_cells; idx += bdim) {
          const int a = idx / K;
          const int k = idx - a * K;
          const int r = s_active_rows[a];
          const double* v = vals + a * vals_stride;
          double acc = accs[r * K + k];
          for (int c = k; c < sub_count; c += K) {
            acc = __dadd_rn(acc, v[c]);
          }
          accs[r * K + k] = acc;
        }
        __syncthreads();

        if (do_check) {
          if (tid < 32) {
            bool keep = false;
            int r = -1;
            if (tid < num_active) {
              r = s_active_rows[tid];
              const double* row_acc = accs + r * K;
              double largest = row_acc[0];
              double second = row_acc[1];
              if (second > largest) {
                const double tmp = largest;
                largest = second;
                second = tmp;
              }
              for (int k = 2; k < K; ++k) {
                const double val = row_acc[k];
                if (val > largest) {
                  second = largest;
                  largest = val;
                } else if (val > second) {
                  second = val;
                }
              }
              keep = !(__dsub_rn(largest, second) > margin_threshold);
            }
            const unsigned keep_mask = __ballot_sync(0xffffffffu, keep);
            if (keep) {
              const int dst = __popc(keep_mask & ((1u << tid) - 1u));
              s_active_rows[dst] = r;
            }
            if (tid == 0) {
              const int next_n = __popc(keep_mask);
              s_num_active = next_n;
              ComputeFastDiv32(next_n, &s_div_mul, &s_div_shift);
            }
          }
          __syncthreads();
        }
      }
    }
    num_active = s_num_active;
  }

  // Epilogue: every row (stopped or full) writes its accumulated output, fusing scalar conversions
  const bool convert = HasScalarConversion(conv);
  for (int idx = tid; idx < total_acc; idx += bdim) {
    double v = accs[idx];
    if (convert) {
      v = ApplyScalarOutputConversion(v, conv);
    }
    out[row0 * K + idx] = v;
  }
}

// ------------------------------------------------------------------ kWarpRow: 1 warp per row for large K
// Warps run completely independently (no __syncthreads): each warp stages its own row into SMEM (when STAGE),
// accumulates its classes in registers (PER_LANE > 0) or global output (PER_LANE == 0) in exact ascending tree
// order with __dadd_rn, and performs a __shfl_down_sync top-2 reduction every round_period iterations.

template <typename TIn, typename TThr, bool HAS_CAT, bool HAS_LINEAR, bool COMPACT, int ILP, typename Row>
__device__ __forceinline__ double AccumulateClassPeriod(const DeviceForestView<TThr>& forest, const Row& row,
                                                        int tree_begin, int iter0, int period_iters, int K, int k,
                                                        double acc) {
  int j = 0;
  if constexpr (COMPACT) {
    for (; j + ILP <= period_iters; j += ILP) {
      uint32_t pos[ILP];
      unsigned walking = 0;
      #pragma unroll
      for (int u = 0; u < ILP; ++u) {
        const int32_t start = __ldg(forest.slot_start + tree_begin + (iter0 + j + u) * K + k);
        pos[u] = static_cast<uint32_t>(start >= 0 ? start : ~start);
        walking |= (start >= 0 ? 1u : 0u) << u;
      }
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
    for (; j < period_iters; ++j) {
      const int32_t start = __ldg(forest.slot_start + tree_begin + (iter0 + j) * K + k);
      uint32_t pos = static_cast<uint32_t>(start >= 0 ? start : ~start);
      bool leaf = start < 0;
      while (!leaf) {
        pos = SlotStep<TIn, TThr, HAS_CAT>(forest, row, pos, &leaf);
      }
      acc = __dadd_rn(acc, SlotValue(LoadSlot(forest.slots, pos)));
    }
  } else {
    for (; j + ILP <= period_iters; j += ILP) {
      int node[ILP];
      bool active = false;
      #pragma unroll
      for (int u = 0; u < ILP; ++u) {
        node[u] = __ldg(forest.tree_root + tree_begin + (iter0 + j + u) * K + k);
        active |= (node[u] >= 0);
      }
      while (active) {
        active = false;
        #pragma unroll
        for (int u = 0; u < ILP; ++u) {
          if (node[u] >= 0) {
            node[u] = Step<TIn, TThr, HAS_CAT>(forest, row, node[u]);
            active |= (node[u] >= 0);
          }
        }
      }
      #pragma unroll
      for (int u = 0; u < ILP; ++u) {
        acc = __dadd_rn(acc, LeafValue<TIn, TThr, HAS_LINEAR>(forest, row, tree_begin + (iter0 + j + u) * K + k,
                                                              ~node[u]));
      }
    }
    for (; j < period_iters; ++j) {
      const int tree = tree_begin + (iter0 + j) * K + k;
      acc = __dadd_rn(acc, LeafValue<TIn, TThr, HAS_LINEAR>(forest, row, tree,
                                                            FindLeaf<TIn, TThr, HAS_CAT>(forest, row, tree)));
    }
  }
  return acc;
}

template <typename TIn, typename TThr, bool HAS_CAT, bool HAS_LINEAR, bool COMPACT, bool STAGE, int PER_LANE>
__global__ void PredictWarpRowEarlyStopKernel(const DeviceForestView<TThr> forest, const DeviceRows<TIn> rows,
                                              int tree_begin, int num_iteration, int num_tree_per_iteration,
                                              int stage_cols, const EarlyStopConfig early_stop,
                                              const ScalarOutputConversion conv, double* out) {
  static_assert(PER_LANE >= 0, "PER_LANE must be non-negative");
  constexpr int kIlp = 4;
  extern __shared__ __align__(16) unsigned char smem[];
  const int warp_id = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warps_per_block = static_cast<int>(blockDim.x) >> 5;
  const int64_t r = static_cast<int64_t>(blockIdx.x) * warps_per_block + warp_id;
  if (r >= rows.num_row) {
    return;
  }

  const int x_stride = stage_cols | 1;
  TIn* my_x = reinterpret_cast<TIn*>(smem) + static_cast<size_t>(warp_id) * x_stride;
  if constexpr (STAGE) {
    const int load_cols = min(rows.num_col, stage_cols);
    const TIn* src = rows.data + r * rows.row_stride;
    if (rows.col_stride == 1) {
      for (int f = lane; f < load_cols; f += 32) {
        my_x[f] = SnapZero(__ldg(src + f));
      }
    } else {
      for (int f = lane; f < load_cols; f += 32) {
        my_x[f] = SnapZero(__ldg(src + static_cast<int64_t>(f) * rows.col_stride));
      }
    }
    for (int f = load_cols + lane; f < stage_cols; f += 32) {
      my_x[f] = TIn(0);
    }
    __syncwarp();
  }

  auto make_row = [&]() {
    if constexpr (STAGE) {
      return StagedRow<TIn>{my_x};
    } else {
      return GlobalRow<TIn>{rows.data + r * rows.row_stride, rows.num_col, rows.col_stride};
    }
  };
  const auto row = make_row();
  const int K = num_tree_per_iteration;
  const int round_period = early_stop.round_period;
  const double margin_threshold = early_stop.margin_threshold;
  double* row_out = out + r * K;

  if constexpr (PER_LANE == 0) {
    for (int k = lane; k < K; k += 32) {
      row_out[k] = 0.0;
    }
    for (int iter0 = 0; iter0 < num_iteration; iter0 += round_period) {
      const int period_iters = min(round_period, num_iteration - iter0);
      double top1 = -static_cast<double>(INFINITY);
      double top2 = -static_cast<double>(INFINITY);
      for (int k = lane; k < K; k += 32) {
        const double acc = AccumulateClassPeriod<TIn, TThr, HAS_CAT, HAS_LINEAR, COMPACT, kIlp>(
            forest, row, tree_begin, iter0, period_iters, K, k, row_out[k]);
        row_out[k] = acc;
        UpdateTop2(acc, &top1, &top2);
      }
      if (iter0 + period_iters < num_iteration) {
        __syncwarp();
        const double p0 = lane == 0 ? row_out[0] : 0.0;
        const double p1 = lane == 0 ? row_out[1] : 0.0;
        double g1, g2;
        WarpTop2Reduce(top1, top2, &g1, &g2);
        int stop = 0;
        if (lane == 0) {
          stop = MulticlassWarpShouldStop(g1, g2, p0, p1, margin_threshold);
        }
        if (__shfl_sync(0xffffffffu, stop, 0)) {
          break;
        }
      }
    }
    if (HasScalarConversion(conv)) {
      for (int k = lane; k < K; k += 32) {
        row_out[k] = ApplyScalarOutputConversion(row_out[k], conv);
      }
    }
  } else {
    double acc[PER_LANE];
    #pragma unroll
    for (int i = 0; i < PER_LANE; ++i) {
      acc[i] = 0.0;
    }
    for (int iter0 = 0; iter0 < num_iteration; iter0 += round_period) {
      const int period_iters = min(round_period, num_iteration - iter0);
      double top1 = -static_cast<double>(INFINITY);
      double top2 = -static_cast<double>(INFINITY);
      #pragma unroll
      for (int i = 0; i < PER_LANE; ++i) {
        const int k = lane + i * 32;
        if (k < K) {
          acc[i] = AccumulateClassPeriod<TIn, TThr, HAS_CAT, HAS_LINEAR, COMPACT, kIlp>(
              forest, row, tree_begin, iter0, period_iters, K, k, acc[i]);
          UpdateTop2(acc[i], &top1, &top2);
        }
      }
      if (iter0 + period_iters < num_iteration) {
        int stop = 0;
        if (early_stop.mode == EarlyStopConfig::kBinary) {
          if (lane == 0) {
            stop = (__dmul_rn(2.0, fabs(acc[0])) > margin_threshold) ? 1 : 0;
          }
        } else {
          const double p1 = __shfl_sync(0xffffffffu, acc[0], 1);
          double g1, g2;
          WarpTop2Reduce(top1, top2, &g1, &g2);
          if (lane == 0) {
            stop = MulticlassWarpShouldStop(g1, g2, acc[0], p1, margin_threshold);
          }
        }
        if (__shfl_sync(0xffffffffu, stop, 0)) {
          break;
        }
      }
    }
    const bool convert = HasScalarConversion(conv);
    #pragma unroll
    for (int i = 0; i < PER_LANE; ++i) {
      const int k = lane + i * 32;
      if (k < K) {
        double v = acc[i];
        if (convert) {
          v = ApplyScalarOutputConversion(v, conv);
        }
        row_out[k] = v;
      }
    }
  }
}

// ------------------------------------------------------------------ kWarpGroup: independent warps owning w_rows <= 8 rows
// Zero __syncthreads() (only __syncwarp()), SMEM-staged features, warp-local active-row compaction in registers,
// and independent warp exit so finished rows never wait for stragglers in other warps.
// Processes one class k at a time within each round_period so CompactSlot accesses stay physically contiguous
// per class and vals SMEM is O(w_rows * sub_iters) independent of K.

template <typename TIn, typename TThr, bool HAS_CAT, bool HAS_LINEAR, bool COMPACT, bool STAGE, int ILP>
__global__ void PredictWarpGroupEarlyStopKernel(const DeviceForestView<TThr> forest, const DeviceRows<TIn> rows,
                                                int tree_begin, int num_iteration, int num_tree_per_iteration,
                                                int w_rows, int sub_iters, int stage_cols, size_t warp_smem_bytes,
                                                const EarlyStopConfig early_stop, const ScalarOutputConversion conv,
                                                double* out) {
  extern __shared__ __align__(16) unsigned char smem[];
  const int warp_id = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warps_per_block = static_cast<int>(blockDim.x) >> 5;
  const int64_t row0 = (static_cast<int64_t>(blockIdx.x) * warps_per_block + warp_id) * w_rows;
  if (row0 >= rows.num_row) {
    return;
  }
  const int valid_rows = static_cast<int>(min(static_cast<int64_t>(w_rows), rows.num_row - row0));
  const int K = num_tree_per_iteration;
  const int vals_stride = sub_iters | 1;
  const int x_stride = stage_cols | 1;
  const int num_col = rows.num_col;

  unsigned char* wmem = smem + static_cast<size_t>(warp_id) * warp_smem_bytes;
  double* vals = reinterpret_cast<double*>(wmem);
  double* accs = vals + static_cast<size_t>(w_rows) * vals_stride;
  const size_t xs_offset =
      EarlyStopAlignUp16(static_cast<size_t>(w_rows) * (static_cast<size_t>(vals_stride) + K) * sizeof(double));
  TIn* xs = reinterpret_cast<TIn*>(wmem + xs_offset);

  if constexpr (STAGE) {
    const int load_cols = min(num_col, stage_cols);
    for (int tr = 0; tr < valid_rows; ++tr) {
      const TIn* src = rows.data + (row0 + tr) * rows.row_stride;
      TIn* dst = xs + static_cast<size_t>(tr) * x_stride;
      if (rows.col_stride == 1) {
        for (int f = lane; f < load_cols; f += 32) {
          dst[f] = SnapZero(__ldg(src + f));
        }
      } else {
        for (int f = lane; f < load_cols; f += 32) {
          dst[f] = SnapZero(__ldg(src + static_cast<int64_t>(f) * rows.col_stride));
        }
      }
      for (int f = load_cols + lane; f < stage_cols; f += 32) {
        dst[f] = TIn(0);
      }
    }
  }
  const int total_acc = valid_rows * K;
  for (int i = lane; i < total_acc; i += 32) {
    accs[i] = 0.0;
  }
  __syncwarp();

  constexpr int kMaxWarpRows = 8;
  int active_rows[kMaxWarpRows];
  for (int a = 0; a < valid_rows; ++a) {
    active_rows[a] = a;
  }
  int num_active = valid_rows;
  const int round_period = early_stop.round_period;
  const double margin_threshold = early_stop.margin_threshold;

  for (int iter0 = 0; iter0 < num_iteration && num_active > 0; iter0 += round_period) {
    const int period_iters = min(round_period, num_iteration - iter0);
    uint32_t div_mul = 0;
    uint8_t div_shift = 0;
    if (num_active >= 2) {
      ComputeFastDiv32(num_active, &div_mul, &div_shift);
    }

    // Class-outer loop keeps CompactSlot accesses physically contiguous per class
    for (int k = 0; k < K; ++k) {
      for (int sub_it = 0; sub_it < period_iters; sub_it += sub_iters) {
        const int chunk_iters = min(sub_iters, period_iters - sub_it);
        const int pairs = num_active * chunk_iters;
        const int base_iter = iter0 + sub_it;

        // Phase 1: all 32 lanes of this warp walk (active_row, iter) pairs for class k
        for (int p0 = lane; p0 < pairs; p0 += 32 * ILP) {
          int aa[ILP];
          int rr[ILP];
          int jj[ILP];
          if constexpr (COMPACT) {
            uint32_t pos[ILP];
            unsigned walking = 0;
            #pragma unroll
            for (int u = 0; u < ILP; ++u) {
              const int p = p0 + u * 32;
              if (p < pairs) {
                int j, a;
                if (num_active == 1) {
                  j = p;
                  a = 0;
                } else {
                  j = static_cast<int>(__umulhi(static_cast<uint32_t>(p), div_mul) >> div_shift);
                  a = p - j * num_active;
                }
                aa[u] = a;
                rr[u] = active_rows[a];
                jj[u] = j;
                const int32_t start = __ldg(forest.slot_start + tree_begin + (base_iter + j) * K + k);
                pos[u] = static_cast<uint32_t>(start >= 0 ? start : ~start);
                walking |= (start >= 0 ? 1u : 0u) << u;
              } else {
                aa[u] = -1;
                rr[u] = 0;
                jj[u] = 0;
                pos[u] = 0;
              }
            }
            while (walking != 0u) {
              #pragma unroll
              for (int u = 0; u < ILP; ++u) {
                if (walking & (1u << u)) {
                  bool leaf;
                  if constexpr (STAGE) {
                    const StagedRow<TIn> row{xs + static_cast<size_t>(rr[u]) * x_stride};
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
              if (aa[u] >= 0) {
                vals[aa[u] * vals_stride + jj[u]] = SlotValue(LoadSlot(forest.slots, pos[u]));
              }
            }
          } else {
            int node[ILP];
            bool active_walk = false;
            #pragma unroll
            for (int u = 0; u < ILP; ++u) {
              const int p = p0 + u * 32;
              if (p < pairs) {
                int j, a;
                if (num_active == 1) {
                  j = p;
                  a = 0;
                } else {
                  j = static_cast<int>(__umulhi(static_cast<uint32_t>(p), div_mul) >> div_shift);
                  a = p - j * num_active;
                }
                aa[u] = a;
                rr[u] = active_rows[a];
                jj[u] = j;
                node[u] = __ldg(forest.tree_root + tree_begin + (base_iter + j) * K + k);
                active_walk |= (node[u] >= 0);
              } else {
                aa[u] = -1;
                rr[u] = 0;
                jj[u] = 0;
                node[u] = -1;
              }
            }
            while (active_walk) {
              active_walk = false;
              #pragma unroll
              for (int u = 0; u < ILP; ++u) {
                if (node[u] >= 0) {
                  if constexpr (STAGE) {
                    const StagedRow<TIn> row{xs + static_cast<size_t>(rr[u]) * x_stride};
                    node[u] = Step<TIn, TThr, HAS_CAT>(forest, row, node[u]);
                  } else {
                    const GlobalRow<TIn> row{rows.data + (row0 + rr[u]) * rows.row_stride, num_col, rows.col_stride};
                    node[u] = Step<TIn, TThr, HAS_CAT>(forest, row, node[u]);
                  }
                  active_walk |= (node[u] >= 0);
                }
              }
            }
            #pragma unroll
            for (int u = 0; u < ILP; ++u) {
              if (aa[u] >= 0) {
                const int tree = tree_begin + (base_iter + jj[u]) * K + k;
                double v;
                if constexpr (STAGE) {
                  const StagedRow<TIn> row{xs + static_cast<size_t>(rr[u]) * x_stride};
                  v = LeafValue<TIn, TThr, HAS_LINEAR>(forest, row, tree, ~node[u]);
                } else {
                  const GlobalRow<TIn> row{rows.data + (row0 + rr[u]) * rows.row_stride, num_col, rows.col_stride};
                  v = LeafValue<TIn, TThr, HAS_LINEAR>(forest, row, tree, ~node[u]);
                }
                vals[aa[u] * vals_stride + jj[u]] = v;
              }
            }
          }
        }
        __syncwarp();

        // Phase 2: accumulate chunk_iters leaf values for class k in exact ascending tree order
        if (lane < num_active) {
          const int r = active_rows[lane];
          const double* v = vals + lane * vals_stride;
          double acc = accs[r * K + k];
          for (int j = 0; j < chunk_iters; ++j) {
            acc = __dadd_rn(acc, v[j]);
          }
          accs[r * K + k] = acc;
        }
        __syncwarp();
      }
    }

    // Period boundary: check margin and compact active_rows in registers (zero SMEM sync)
    if (iter0 + period_iters < num_iteration) {
      if (K == 1) {
        bool keep = false;
        if (lane < num_active) {
          const int r = active_rows[lane];
          keep = !(__dmul_rn(2.0, fabs(accs[r])) > margin_threshold);
        }
        const unsigned keep_mask = __ballot_sync(0xffffffffu, keep);
        int next_n = 0;
        for (int a = 0; a < num_active; ++a) {
          if ((keep_mask >> a) & 1u) {
            active_rows[next_n++] = active_rows[a];
          }
        }
        num_active = next_n;
      } else {
        bool keep = false;
        if (lane < num_active) {
          const double* row_acc = accs + active_rows[lane] * K;
          double largest = row_acc[0];
          double second = row_acc[1];
          if (second > largest) {
            const double tmp = largest;
            largest = second;
            second = tmp;
          }
          for (int k = 2; k < K; ++k) {
            const double val = row_acc[k];
            if (val > largest) {
              second = largest;
              largest = val;
            } else if (val > second) {
              second = val;
            }
          }
          keep = !(__dsub_rn(largest, second) > margin_threshold);
        }
        const unsigned keep_mask = __ballot_sync(0xffffffffu, keep);
        int next_n = 0;
        for (int a = 0; a < num_active; ++a) {
          if ((keep_mask >> a) & 1u) {
            active_rows[next_n++] = active_rows[a];
          }
        }
        num_active = next_n;
      }
    }
  }

  const bool convert = HasScalarConversion(conv);
  for (int idx = lane; idx < total_acc; idx += 32) {
    double v = accs[idx];
    if (convert) {
      v = ApplyScalarOutputConversion(v, conv);
    }
    out[row0 * K + idx] = v;
  }
}

template <typename TIn, typename TThr, bool HAS_CAT, bool HAS_LINEAR, bool COMPACT, bool STAGE>
static void LaunchWarpRowByK(const DeviceForestView<TThr>& forest, const DeviceRows<TIn>& rows, int tree_begin,
                             int num_iteration, int num_tree_per_iteration, const EarlyStopPlan& plan,
                             const EarlyStopConfig& early_stop, const ScalarOutputConversion& conv, double* out,
                             cudaStream_t stream) {
  const dim3 grid(Blocks(rows.num_row, plan.tile_rows));
  const size_t shared = plan.shared_bytes;
#define FLC_WR_ES_KERNEL(PL)                                                                                     \
  {                                                                                                              \
    auto kernel = PredictWarpRowEarlyStopKernel<TIn, TThr, HAS_CAT, HAS_LINEAR, COMPACT, STAGE, PL>;             \
    if (shared > (size_t(48) << 10)) {                                                                           \
      CUDASUCCESS_OR_FATAL(                                                                                      \
          cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(shared)));  \
    }                                                                                                            \
    kernel<<<grid, plan.block_threads, shared, stream>>>(forest, rows, tree_begin, num_iteration,                \
                                                         num_tree_per_iteration, plan.stage_cols, early_stop,    \
                                                         conv, out);                                             \
  }
  if (num_tree_per_iteration <= 32) {
    FLC_WR_ES_KERNEL(1)
  } else if (num_tree_per_iteration <= 64) {
    FLC_WR_ES_KERNEL(2)
  } else if (num_tree_per_iteration <= 128) {
    FLC_WR_ES_KERNEL(4)
  } else if (num_tree_per_iteration <= 256) {
    FLC_WR_ES_KERNEL(8)
  } else {
    FLC_WR_ES_KERNEL(0)
  }
#undef FLC_WR_ES_KERNEL
}

template <typename TIn, typename TThr, bool HAS_CAT, bool HAS_LINEAR, bool COMPACT, bool STAGE>
static void LaunchEarlyStopKernelStage(const DeviceForestView<TThr>& forest, const DeviceRows<TIn>& rows,
                                       int tree_begin, int num_iteration, int num_tree_per_iteration,
                                       const EarlyStopPlan& plan, const EarlyStopConfig& early_stop,
                                       const ScalarOutputConversion& conv, double* out, cudaStream_t stream) {
  if (plan.kernel == EarlyStopPlan::kWarpRow) {
    LaunchWarpRowByK<TIn, TThr, HAS_CAT, HAS_LINEAR, COMPACT, STAGE>(
        forest, rows, tree_begin, num_iteration, num_tree_per_iteration, plan, early_stop, conv, out, stream);
    return;
  }
  if (plan.kernel == EarlyStopPlan::kWarpGroup) {
    const int warps_per_block = plan.block_threads >> 5;
    const int rows_per_block = warps_per_block * plan.tile_rows;
    const dim3 grid(Blocks(rows.num_row, rows_per_block));
    const size_t shared = plan.shared_bytes;
    auto kernel = PredictWarpGroupEarlyStopKernel<TIn, TThr, HAS_CAT, HAS_LINEAR, COMPACT, STAGE, 2>;
    if (shared > (size_t(48) << 10)) {
      CUDASUCCESS_OR_FATAL(
          cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(shared)));
    }
    kernel<<<grid, plan.block_threads, shared, stream>>>(forest, rows, tree_begin, num_iteration,
                                                         num_tree_per_iteration, plan.tile_rows, plan.sub_iters,
                                                         plan.stage_cols, plan.warp_smem_bytes, early_stop, conv, out);
    return;
  }
  constexpr size_t kTileStaticSmemBytes = 256;
  const dim3 grid(Blocks(rows.num_row, plan.tile_rows));
  const size_t shared = plan.shared_bytes;
  auto kernel = PredictTileEarlyStopKernel<TIn, TThr, HAS_CAT, HAS_LINEAR, COMPACT, STAGE, 4>;
  if (shared + kTileStaticSmemBytes > (size_t(48) << 10)) {
    CUDASUCCESS_OR_FATAL(
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(shared)));
  }
  kernel<<<grid, plan.block_threads, shared, stream>>>(forest, rows, tree_begin, num_iteration, num_tree_per_iteration,
                                                       plan.tile_rows, plan.sub_iters, plan.stage_cols, early_stop,
                                                       conv, out);
}

template <typename TIn, typename TThr, bool HAS_CAT, bool HAS_LINEAR, bool COMPACT>
static void LaunchEarlyStopLayout(const DeviceForestView<TThr>& forest, const DeviceRows<TIn>& rows, int tree_begin,
                                  int num_iteration, int num_tree_per_iteration, const EarlyStopPlan& plan,
                                  const EarlyStopConfig& early_stop, const ScalarOutputConversion& conv, double* out,
                                  cudaStream_t stream) {
  if (plan.stage_rows) {
    LaunchEarlyStopKernelStage<TIn, TThr, HAS_CAT, HAS_LINEAR, COMPACT, true>(
        forest, rows, tree_begin, num_iteration, num_tree_per_iteration, plan, early_stop, conv, out, stream);
  } else {
    LaunchEarlyStopKernelStage<TIn, TThr, HAS_CAT, HAS_LINEAR, COMPACT, false>(
        forest, rows, tree_begin, num_iteration, num_tree_per_iteration, plan, early_stop, conv, out, stream);
  }
}

template <typename TIn, typename TThr, bool HAS_CAT, bool HAS_LINEAR>
static void LaunchEarlyStopScalar(const DeviceForestView<TThr>& forest, const DeviceRows<TIn>& rows, int tree_begin,
                                  int num_iteration, int num_tree_per_iteration, const EarlyStopPlan& plan,
                                  const EarlyStopConfig& early_stop, const ScalarOutputConversion& conv, double* out,
                                  cudaStream_t stream) {
  if constexpr (!HAS_LINEAR) {
    if (plan.compact && forest.slots != nullptr) {
      LaunchEarlyStopLayout<TIn, TThr, HAS_CAT, false, true>(
          forest, rows, tree_begin, num_iteration, num_tree_per_iteration, plan, early_stop, conv, out, stream);
      return;
    }
  }
  LaunchEarlyStopLayout<TIn, TThr, HAS_CAT, HAS_LINEAR, false>(
      forest, rows, tree_begin, num_iteration, num_tree_per_iteration, plan, early_stop, conv, out, stream);
}

}  // namespace cuda_predictor_detail

template <typename TIn, typename TThr>
void LaunchPredictEarlyStopKernel(const DeviceForestView<TThr>& forest, const DeviceRows<TIn>& rows, int tree_begin,
                                  int num_iteration, int num_tree_per_iteration, const EarlyStopPlan& plan,
                                  const EarlyStopConfig& early_stop, const ScalarOutputConversion& conv, double* out,
                                  cudaStream_t stream) {
  using cuda_predictor_detail::LaunchEarlyStopScalar;
  if (rows.num_row == 0) {
    return;
  }
  if (forest.has_categorical) {
    if (forest.has_linear) {
      LaunchEarlyStopScalar<TIn, TThr, true, true>(forest, rows, tree_begin, num_iteration, num_tree_per_iteration,
                                                   plan, early_stop, conv, out, stream);
    } else {
      LaunchEarlyStopScalar<TIn, TThr, true, false>(forest, rows, tree_begin, num_iteration, num_tree_per_iteration,
                                                    plan, early_stop, conv, out, stream);
    }
  } else {
    if (forest.has_linear) {
      LaunchEarlyStopScalar<TIn, TThr, false, true>(forest, rows, tree_begin, num_iteration, num_tree_per_iteration,
                                                    plan, early_stop, conv, out, stream);
    } else {
      LaunchEarlyStopScalar<TIn, TThr, false, false>(forest, rows, tree_begin, num_iteration, num_tree_per_iteration,
                                                     plan, early_stop, conv, out, stream);
    }
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_SRC_BOOSTING_CUDA_CUDA_PREDICTOR_EARLY_STOP_CUH_
