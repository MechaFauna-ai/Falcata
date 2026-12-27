/*!
 * Copyright (c) 2026 Falcata contributors. Licensed under the MIT License.
 * See LICENSE file in the project root for license information.
 */
#include "cuda_predictor_common.cuh"

#ifdef USE_CUDA

#include <algorithm>
#include <cstdint>

namespace Falcata {

namespace {

using cuda_predictor_detail::Blocks;
using cuda_predictor_detail::FastDiv;
using cuda_predictor_detail::GlobalRow;
using cuda_predictor_detail::MaybeSnapZero;
using cuda_predictor_detail::StagedRow;
using cuda_predictor_detail::Step;

constexpr int kLeafIlp = 4;

template <typename TIn, typename TThr, bool HAS_CAT, bool FAST_NAN, bool STAGE>
__global__ void PredictLeafKernel(const DeviceForestView<TThr> forest, const DeviceRows<TIn> rows, int tree_begin,
                                  int num_tree, const LeafPlan plan, int32_t* out) {
  extern __shared__ __align__(16) unsigned char smem[];
  const int tile_rows = plan.tile_rows;
  const int tile_rows_shift = plan.tile_rows_shift;
  const int tile_rows_mask = tile_rows - 1;
  const int tile_trees = plan.tile_trees;
  const int out_stride = tile_trees | 1;

  const int64_t row0 = static_cast<int64_t>(blockIdx.x) * tile_rows;
  if (row0 >= rows.num_row) {
    return;
  }
  const int64_t tree_span_begin64 = static_cast<int64_t>(blockIdx.y) * plan.span_trees;
  if (tree_span_begin64 >= num_tree) {
    return;
  }
  const int tree_span_begin = static_cast<int>(tree_span_begin64);
  const int tree_span_end = static_cast<int>(min(static_cast<int64_t>(num_tree), tree_span_begin64 + plan.span_trees));
  const int valid_rows = static_cast<int>(min(static_cast<int64_t>(tile_rows), rows.num_row - row0));

  int32_t* s_out = reinterpret_cast<int32_t*>(smem);
  const size_t s_out_bytes = static_cast<size_t>(tile_rows) * out_stride * sizeof(int32_t);
  TIn* xs = reinterpret_cast<TIn*>(smem + ((s_out_bytes + 15u) & ~size_t(15u)));

  const int num_col = rows.num_col;
  const int stage_cols = plan.stage_cols;
  const int x_stride = stage_cols | 1;

  if (STAGE && stage_cols > 0) {
    const int copy_cols = min(num_col, stage_cols);
    if (rows.col_stride == 1 && copy_cols >= static_cast<int>(blockDim.x)) {
      for (int rr = 0; rr < valid_rows; ++rr) {
        const int64_t r = row0 + rr;
        TIn* dst = xs + static_cast<size_t>(rr) * x_stride;
        const TIn* src = rows.data + r * rows.row_stride;
        int f0 = 0;
        if constexpr (sizeof(TIn) == 4) {
          const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
          if ((addr & 3u) == 0u) {
            const int lead = static_cast<int>((4u - ((addr >> 2) & 3u)) & 3u);
            const int pre = min(lead, copy_cols);
            if (static_cast<int>(threadIdx.x) < pre) {
              dst[threadIdx.x] = MaybeSnapZero(__ldg(src + threadIdx.x), rows.snap_zero);
            }
            const int vec_n = (copy_cols - pre) >> 2;
            const float4* src4 = reinterpret_cast<const float4*>(src + pre);
            for (int j = static_cast<int>(threadIdx.x); j < vec_n; j += static_cast<int>(blockDim.x)) {
              const float4 v = __ldg(src4 + j);
              const int base = pre + j * 4;
              dst[base] = MaybeSnapZero(v.x, rows.snap_zero);
              dst[base + 1] = MaybeSnapZero(v.y, rows.snap_zero);
              dst[base + 2] = MaybeSnapZero(v.z, rows.snap_zero);
              dst[base + 3] = MaybeSnapZero(v.w, rows.snap_zero);
            }
            f0 = pre + vec_n * 4;
          }
        } else if constexpr (sizeof(TIn) == 8) {
          const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
          if ((addr & 7u) == 0u) {
            const int lead = static_cast<int>((addr >> 3) & 1u);
            const int pre = min(lead, copy_cols);
            if (static_cast<int>(threadIdx.x) < pre) {
              dst[threadIdx.x] = MaybeSnapZero(__ldg(src + threadIdx.x), rows.snap_zero);
            }
            const int vec_n = (copy_cols - pre) >> 1;
            const double2* src2 = reinterpret_cast<const double2*>(src + pre);
            for (int j = static_cast<int>(threadIdx.x); j < vec_n; j += static_cast<int>(blockDim.x)) {
              const double2 v = __ldg(src2 + j);
              const int base = pre + j * 2;
              dst[base] = MaybeSnapZero(v.x, rows.snap_zero);
              dst[base + 1] = MaybeSnapZero(v.y, rows.snap_zero);
            }
            f0 = pre + vec_n * 2;
          }
        }
        for (int f = f0 + static_cast<int>(threadIdx.x); f < copy_cols; f += static_cast<int>(blockDim.x)) {
          dst[f] = MaybeSnapZero(__ldg(src + f), rows.snap_zero);
        }
        for (int f = copy_cols + static_cast<int>(threadIdx.x); f < stage_cols; f += static_cast<int>(blockDim.x)) {
          dst[f] = TIn(0);
        }
      }
    } else {
      const bool column_major = rows.row_stride == 1 && rows.col_stride != 1;
      if (column_major) {
        const int col_total = tile_rows * stage_cols;
        for (int i = static_cast<int>(threadIdx.x); i < col_total; i += static_cast<int>(blockDim.x)) {
          const int rr = i & tile_rows_mask;
          const int f = i >> tile_rows_shift;
          if (rr < valid_rows) {
            const int64_t r = row0 + rr;
            xs[static_cast<size_t>(rr) * x_stride + f] =
                f < num_col
                    ? MaybeSnapZero(__ldg(rows.data + r + static_cast<int64_t>(f) * rows.col_stride), rows.snap_zero)
                    : TIn(0);
          }
        }
      } else {
        const int total = valid_rows * stage_cols;
        for (int i = static_cast<int>(threadIdx.x); i < total; i += static_cast<int>(blockDim.x)) {
          const int rr = stage_cols == 1 ? i : FastDiv(i, plan.stage_cols_div);
          const int f = i - rr * stage_cols;
          const int64_t r = row0 + rr;
          xs[static_cast<size_t>(rr) * x_stride + f] =
              f < num_col
                  ? MaybeSnapZero(__ldg(rows.data + r * rows.row_stride + static_cast<int64_t>(f) * rows.col_stride),
                                  rows.snap_zero)
                  : TIn(0);
        }
      }
    }
    __syncthreads();
  }

  const int r = static_cast<int>(threadIdx.x) & tile_rows_mask;
  const int g = static_cast<int>(threadIdx.x) >> tile_rows_shift;
  const int G = static_cast<int>(blockDim.x) >> tile_rows_shift;
  const int step = G * kLeafIlp;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int num_warps = static_cast<int>(blockDim.x) >> 5;
  const int64_t out_row_stride = static_cast<int64_t>(num_tree);

  for (int t0 = tree_span_begin; t0 < tree_span_end; t0 += tile_trees) {
    const int count = min(tile_trees, tree_span_end - t0);
    if (r < valid_rows) {
      for (int tb = 0; tb < count; tb += step) {
        int node[kLeafIlp];
        int t_loc[kLeafIlp];
        #pragma unroll
        for (int u = 0; u < kLeafIlp; ++u) {
          const int tl = tb + g + u * G;
          t_loc[u] = tl;
          node[u] = tl < count ? __ldg(forest.tree_root + tree_begin + t0 + tl) : -1;
        }
        bool active = false;
        #pragma unroll
        for (int u = 0; u < kLeafIlp; ++u) {
          active |= (node[u] >= 0);
        }
        if (STAGE) {
          const StagedRow<TIn> row{xs + static_cast<size_t>(r) * x_stride};
          while (active) {
            active = false;
            #pragma unroll
            for (int u = 0; u < kLeafIlp; ++u) {
              if (node[u] >= 0) {
                node[u] = Step<TIn, TThr, HAS_CAT, FAST_NAN>(forest, row, node[u]);
                active |= (node[u] >= 0);
              }
            }
          }
        } else {
          const GlobalRow<TIn> row{rows.data + (row0 + r) * rows.row_stride, num_col, rows.col_stride,
                                   rows.snap_zero};
          while (active) {
            active = false;
            #pragma unroll
            for (int u = 0; u < kLeafIlp; ++u) {
              if (node[u] >= 0) {
                node[u] = Step<TIn, TThr, HAS_CAT, FAST_NAN>(forest, row, node[u]);
                active |= (node[u] >= 0);
              }
            }
          }
        }
        #pragma unroll
        for (int u = 0; u < kLeafIlp; ++u) {
          const int tl = t_loc[u];
          if (tl < count) {
            const int tree = tree_begin + t0 + tl;
            s_out[r * out_stride + tl] = (~node[u]) - __ldg(forest.tree_leaf_begin + tree);
          }
        }
      }
    }
    __syncthreads();

    // Flush s_out[0..valid_rows-1][0..count-1] to global memory with coalesced warp stores
    const int segs_per_row = (count + 31) >> 5;
    const int total_segs = valid_rows * segs_per_row;
    if (segs_per_row == 2) {
      for (int w = warp; w < total_segs; w += num_warps) {
        const int rr = w >> 1;
        const int tt = ((w & 1) << 5) + lane;
        if (tt < count) {
          out[(row0 + rr) * out_row_stride + (t0 + tt)] = s_out[rr * out_stride + tt];
        }
      }
    } else if (segs_per_row == 1) {
      for (int rr = warp; rr < valid_rows; rr += num_warps) {
        if (lane < count) {
          out[(row0 + rr) * out_row_stride + (t0 + lane)] = s_out[rr * out_stride + lane];
        }
      }
    } else {
      for (int w = warp; w < total_segs; w += num_warps) {
        const int rr = w / segs_per_row;
        const int seg = w - rr * segs_per_row;
        const int tt = (seg << 5) + lane;
        if (tt < count) {
          out[(row0 + rr) * out_row_stride + (t0 + tt)] = s_out[rr * out_stride + tt];
        }
      }
    }
    if (t0 + tile_trees < tree_span_end) {
      __syncthreads();
    }
  }
}

template <typename TIn, typename TThr, bool HAS_CAT, bool FAST_NAN, bool STAGE>
void LaunchPredictLeafImpl(const DeviceForestView<TThr>& forest, const DeviceRows<TIn>& rows, int tree_begin,
                           int num_tree, const LeafPlan& plan, int32_t* out, cudaStream_t stream) {
  const dim3 grid(Blocks(rows.num_row, plan.tile_rows), static_cast<unsigned int>(plan.num_tree_spans));
  const size_t shared = LeafSharedBytes(plan, sizeof(TIn));
  auto kernel = PredictLeafKernel<TIn, TThr, HAS_CAT, FAST_NAN, STAGE>;
  if (shared > (size_t(48) << 10)) {
    CUDASUCCESS_OR_FATAL(
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(shared)));
  }
  kernel<<<grid, plan.block_threads, shared, stream>>>(forest, rows, tree_begin, num_tree, plan, out);
}

template <typename TIn, typename TThr, bool HAS_CAT, bool FAST_NAN>
void LaunchPredictLeafStage(const DeviceForestView<TThr>& forest, const DeviceRows<TIn>& rows, int tree_begin,
                            int num_tree, const LeafPlan& plan, int32_t* out, cudaStream_t stream) {
  if (plan.stage_rows && plan.stage_cols > 0) {
    LaunchPredictLeafImpl<TIn, TThr, HAS_CAT, FAST_NAN, true>(forest, rows, tree_begin, num_tree, plan, out, stream);
  } else {
    LaunchPredictLeafImpl<TIn, TThr, HAS_CAT, FAST_NAN, false>(forest, rows, tree_begin, num_tree, plan, out, stream);
  }
}

}  // namespace

template <typename TIn, typename TThr>
void LaunchPredictLeafKernel(const DeviceForestView<TThr>& forest, const DeviceRows<TIn>& rows, int tree_begin,
                             int num_tree, const LeafPlan& plan, int32_t* out, cudaStream_t stream) {
  if (rows.num_row == 0 || num_tree == 0) {
    return;
  }
  if (forest.has_categorical) {
    if (forest.fast_nan_missing) {
      LaunchPredictLeafStage<TIn, TThr, true, true>(forest, rows, tree_begin, num_tree, plan, out, stream);
    } else {
      LaunchPredictLeafStage<TIn, TThr, true, false>(forest, rows, tree_begin, num_tree, plan, out, stream);
    }
  } else {
    if (forest.fast_nan_missing) {
      LaunchPredictLeafStage<TIn, TThr, false, true>(forest, rows, tree_begin, num_tree, plan, out, stream);
    } else {
      LaunchPredictLeafStage<TIn, TThr, false, false>(forest, rows, tree_begin, num_tree, plan, out, stream);
    }
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

template void LaunchPredictLeafKernel<float, float>(const DeviceForestView<float>&, const DeviceRows<float>&, int, int,
                                                    const LeafPlan&, int32_t*, cudaStream_t);
template void LaunchPredictLeafKernel<double, double>(const DeviceForestView<double>&, const DeviceRows<double>&, int,
                                                      int, const LeafPlan&, int32_t*, cudaStream_t);

}  // namespace Falcata

#endif  // USE_CUDA
