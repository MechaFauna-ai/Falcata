/*!
 * Copyright (c) 2026 Falcata contributors. Licensed under the MIT License.
 * See LICENSE file in the project root for license information.
 */
#include "cuda_predictor.hpp"
#include "cuda_predictor_common.cuh"

#ifdef USE_CUDA

#include <algorithm>

namespace Falcata {

namespace {

using cuda_predictor_detail::ApplyScalarOutputConversion;
using cuda_predictor_detail::Blocks;
using cuda_predictor_detail::CombineSharedBytes;
using cuda_predictor_detail::FastDiv;
using cuda_predictor_detail::FindLeaf;
using cuda_predictor_detail::GlobalRow;
using cuda_predictor_detail::HasScalarConversion;
using cuda_predictor_detail::kCombineBlockSize;
using cuda_predictor_detail::kRowBlockSize;
using cuda_predictor_detail::PairwiseFinish;
using cuda_predictor_detail::PairwisePush;
using cuda_predictor_detail::SnapZero;
using cuda_predictor_detail::StagedRow;
using cuda_predictor_detail::Step;

constexpr int kLeafIlp = 4;

inline size_t AlignUp16(size_t n) { return (n + 15u) & ~size_t(15u); }

// the spans' subtree sums of one (row, output), added by the same aligned tree
__global__ void PairwiseCombineKernel(const double* partials, int64_t cells, int num_spans,
                                      ScalarOutputConversion conv, double* out) {
  extern __shared__ __align__(8) double s_stack[];
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= cells) {
    return;
  }
  double* my_stack = s_stack + threadIdx.x;
  for (int s = 0; s < num_spans; ++s) {
    PairwisePush(my_stack, kCombineBlockSize, static_cast<unsigned>(s),
                 __ldg(partials + static_cast<int64_t>(s) * cells + i));
  }
  double v = PairwiseFinish(my_stack, kCombineBlockSize, static_cast<unsigned>(num_spans));
  if (HasScalarConversion(conv)) {
    v = ApplyScalarOutputConversion(v, conv);
  }
  out[i] = v;
}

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
              dst[threadIdx.x] = SnapZero(__ldg(src + threadIdx.x));
            }
            const int vec_n = (copy_cols - pre) >> 2;
            const float4* src4 = reinterpret_cast<const float4*>(src + pre);
            for (int j = static_cast<int>(threadIdx.x); j < vec_n; j += static_cast<int>(blockDim.x)) {
              const float4 v = __ldg(src4 + j);
              const int base = pre + j * 4;
              dst[base] = SnapZero(v.x);
              dst[base + 1] = SnapZero(v.y);
              dst[base + 2] = SnapZero(v.z);
              dst[base + 3] = SnapZero(v.w);
            }
            f0 = pre + vec_n * 4;
          }
        } else if constexpr (sizeof(TIn) == 8) {
          const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
          if ((addr & 7u) == 0u) {
            const int lead = static_cast<int>((addr >> 3) & 1u);
            const int pre = min(lead, copy_cols);
            if (static_cast<int>(threadIdx.x) < pre) {
              dst[threadIdx.x] = SnapZero(__ldg(src + threadIdx.x));
            }
            const int vec_n = (copy_cols - pre) >> 1;
            const double2* src2 = reinterpret_cast<const double2*>(src + pre);
            for (int j = static_cast<int>(threadIdx.x); j < vec_n; j += static_cast<int>(blockDim.x)) {
              const double2 v = __ldg(src2 + j);
              const int base = pre + j * 2;
              dst[base] = SnapZero(v.x);
              dst[base + 1] = SnapZero(v.y);
            }
            f0 = pre + vec_n * 2;
          }
        }
        for (int f = f0 + static_cast<int>(threadIdx.x); f < copy_cols; f += static_cast<int>(blockDim.x)) {
          dst[f] = SnapZero(__ldg(src + f));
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
                f < num_col ? SnapZero(__ldg(rows.data + r + static_cast<int64_t>(f) * rows.col_stride)) : TIn(0);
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
                  ? SnapZero(__ldg(rows.data + r * rows.row_stride + static_cast<int64_t>(f) * rows.col_stride))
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
          const GlobalRow<TIn> row{rows.data + (row0 + r) * rows.row_stride, num_col, rows.col_stride};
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

// ------------------------------------------------------------------ feature contributions (TreeSHAP)
// Tree::TreeSHAP with an explicit stack instead of recursion, operation for operation: every product, quotient and
// sum is rounded on its own (the CPU build does not contract), in the CPU's order of evaluation, so the
// contributions are bit-identical to Tree::PredictContrib.

struct ShapPathElement {
  int feature_index;
  double zero_fraction;
  double one_fraction;
  double pweight;
};

struct ShapFrame {
  int node;
  int unique_depth;
  int64_t parent;   // offset of the parent's unique path in the thread's path buffer
  double zero_fraction;
  double one_fraction;
  int feature_index;
};

__device__ __forceinline__ double IntD(int v) { return static_cast<double>(v); }

__device__ void ShapExtendPath(ShapPathElement* p, int d, double zero_fraction, double one_fraction,
                               int feature_index) {
  p[d].feature_index = feature_index;
  p[d].zero_fraction = zero_fraction;
  p[d].one_fraction = one_fraction;
  p[d].pweight = (d == 0 ? 1.0 : 0.0);
  for (int i = d - 1; i >= 0; i--) {
    // pweight[i + 1] += one_fraction * pweight[i] * (i + 1) / (d + 1)
    p[i + 1].pweight = __dadd_rn(p[i + 1].pweight,
                                 __ddiv_rn(__dmul_rn(__dmul_rn(one_fraction, p[i].pweight), IntD(i + 1)), IntD(d + 1)));
    // pweight[i] = zero_fraction * pweight[i] * (d - i) / (d + 1)
    p[i].pweight = __ddiv_rn(__dmul_rn(__dmul_rn(zero_fraction, p[i].pweight), IntD(d - i)), IntD(d + 1));
  }
}

__device__ void ShapUnwindPath(ShapPathElement* p, int d, int path_index) {
  const double one_fraction = p[path_index].one_fraction;
  const double zero_fraction = p[path_index].zero_fraction;
  double next_one_portion = p[d].pweight;
  for (int i = d - 1; i >= 0; --i) {
    if (one_fraction != 0) {
      const double tmp = p[i].pweight;
      // next_one_portion * (d + 1) / ((i + 1) * one_fraction)
      p[i].pweight = __ddiv_rn(__dmul_rn(next_one_portion, IntD(d + 1)), __dmul_rn(IntD(i + 1), one_fraction));
      // tmp - pweight[i] * zero_fraction * (d - i) / (d + 1)
      next_one_portion = __dsub_rn(tmp, __ddiv_rn(__dmul_rn(__dmul_rn(p[i].pweight, zero_fraction), IntD(d - i)),
                                                  IntD(d + 1)));
    } else {
      // (pweight[i] * (d + 1)) / (zero_fraction * (d - i))
      p[i].pweight = __ddiv_rn(__dmul_rn(p[i].pweight, IntD(d + 1)), __dmul_rn(zero_fraction, IntD(d - i)));
    }
  }
  for (int i = path_index; i < d; ++i) {
    p[i].feature_index = p[i + 1].feature_index;
    p[i].zero_fraction = p[i + 1].zero_fraction;
    p[i].one_fraction = p[i + 1].one_fraction;
  }
}

__device__ double ShapUnwoundPathSum(const ShapPathElement* p, int d, int path_index) {
  const double one_fraction = p[path_index].one_fraction;
  const double zero_fraction = p[path_index].zero_fraction;
  double next_one_portion = p[d].pweight;
  double total = 0;
  for (int i = d - 1; i >= 0; --i) {
    if (one_fraction != 0) {
      // tmp = next_one_portion * (d + 1) / ((i + 1) * one_fraction)
      const double tmp = __ddiv_rn(__dmul_rn(next_one_portion, IntD(d + 1)), __dmul_rn(IntD(i + 1), one_fraction));
      total = __dadd_rn(total, tmp);
      // pweight[i] - tmp * zero_fraction * ((d - i) / (d + 1))
      next_one_portion = __dsub_rn(p[i].pweight, __dmul_rn(__dmul_rn(tmp, zero_fraction),
                                                           __ddiv_rn(IntD(d - i), IntD(d + 1))));
    } else {
      // (pweight[i] / zero_fraction) / ((d - i) / (d + 1))
      total = __dadd_rn(total, __ddiv_rn(__ddiv_rn(p[i].pweight, zero_fraction), __ddiv_rn(IntD(d - i), IntD(d + 1))));
    }
  }
  return total;
}

template <typename TThr>
__device__ __forceinline__ int DataCount(const DeviceForestView<TThr>& forest, int node) {
  return node >= 0 ? forest.node_count[node] : forest.leaf_count[~node];
}

// one thread per (row, output): every tree of the output in iteration order, as GBDT::PredictContribInRange
template <typename TIn, typename TThr, bool HAS_CAT>
__global__ void PredictContribKernel(const DeviceForestView<TThr> forest, const DeviceRows<TIn> rows, int tree_begin,
                                     int num_iteration, int num_tree_per_iteration, int num_feature, double* out,
                                     ShapPathElement* paths, ShapFrame* frames, int64_t path_len, int stack_len) {
  const int64_t r = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= rows.num_row) {
    return;
  }
  const int k = blockIdx.y;
  const int K = num_tree_per_iteration;
  const int64_t slot = r * K + k;
  ShapPathElement* path = paths + slot * path_len;
  ShapFrame* stack = frames + slot * stack_len;
  double* phi = out + slot * (num_feature + 1);
  for (int f = 0; f <= num_feature; ++f) {
    phi[f] = 0.0;
  }
  const GlobalRow<TIn> row{rows.data + r * rows.row_stride, rows.num_col, rows.col_stride};
  for (int it = 0; it < num_iteration; ++it) {
    const int tree = tree_begin + it * K + k;
    phi[num_feature] = __dadd_rn(phi[num_feature], forest.tree_expected[tree]);
    const int root = forest.tree_root[tree];
    if (root < 0) {
      continue;  // a single leaf contributes its expected value only
    }
    int top = 0;
    stack[top++] = ShapFrame{root, 0, 0, 1.0, 1.0, -1};
    while (top > 0) {
      const ShapFrame fr = stack[--top];
      ShapPathElement* up = path + fr.parent + fr.unique_depth;
      int d = fr.unique_depth;
      if (d > 0) {
        for (int i = 0; i < d; ++i) {
          up[i] = path[fr.parent + i];
        }
      }
      ShapExtendPath(up, d, fr.zero_fraction, fr.one_fraction, fr.feature_index);
      if (fr.node < 0) {
        const double leaf_value = forest.leaf_values[~fr.node];
        for (int i = 1; i <= d; ++i) {
          const double w = ShapUnwoundPathSum(up, d, i);
          const ShapPathElement& el = up[i];
          // phi[feature] += w * (one_fraction - zero_fraction) * leaf_value
          phi[el.feature_index] = __dadd_rn(phi[el.feature_index],
              __dmul_rn(__dmul_rn(w, __dsub_rn(el.one_fraction, el.zero_fraction)), leaf_value));
        }
        continue;
      }
      const PackedNode<TThr> n = forest.nodes[fr.node];
      const int split_feature = static_cast<int>(n.feature_flags & kNodeFeatureMask);
      const int hot = Step<TIn, TThr, HAS_CAT>(forest, row, fr.node);
      const int cold = hot == n.left ? n.right : n.left;
      const double w = IntD(DataCount(forest, fr.node));
      const double hot_zero_fraction = __ddiv_rn(IntD(DataCount(forest, hot)), w);
      const double cold_zero_fraction = __ddiv_rn(IntD(DataCount(forest, cold)), w);
      double incoming_zero_fraction = 1;
      double incoming_one_fraction = 1;
      int path_index = 0;
      for (; path_index <= d; ++path_index) {
        if (up[path_index].feature_index == split_feature) break;
      }
      if (path_index != d + 1) {
        incoming_zero_fraction = up[path_index].zero_fraction;
        incoming_one_fraction = up[path_index].one_fraction;
        ShapUnwindPath(up, d, path_index);
        d -= 1;
      }
      const int64_t own = fr.parent + fr.unique_depth;
      // the hot child is walked first (pushed last), then the cold one, as the CPU recursion does
      stack[top++] = ShapFrame{cold, d + 1, own, __dmul_rn(cold_zero_fraction, incoming_zero_fraction), 0,
                               split_feature};
      stack[top++] = ShapFrame{hot, d + 1, own, __dmul_rn(hot_zero_fraction, incoming_zero_fraction),
                               incoming_one_fraction, split_feature};
    }
  }
}

// ------------------------------------------------------------------ device-side ConvertOutput kernels

__global__ void ConvertElementwiseKernel(double* out, int64_t n, ScalarOutputConversion conv) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  out[i] = ApplyScalarOutputConversion(out[i], conv);
}

// single-pass register-resident row-major softmax for num_output <= 32 (W lanes per row, W in {4, 8, 16, 32})
template <int W>
__global__ void ConvertSoftmaxSmallKernel(double* out, int64_t num_row, int num_output, double avg_div) {
  constexpr int kRowsPerBlock = kRowBlockSize / W;
  const int row_in_block = threadIdx.x / W;
  const int lane_in_row = threadIdx.x & (W - 1);
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kRowsPerBlock + row_in_block;
  double* p = row < num_row ? out + row * num_output : nullptr;
  double v = 0.0;
  if (p != nullptr) {
    v = p[lane_in_row < num_output ? lane_in_row : 0];
    if (avg_div > 1.0) {
      v = __ddiv_rn(v, avg_div);
    }
  }
  double m = v;
  #pragma unroll
  for (int off = W >> 1; off > 0; off >>= 1) {
    const double other = __shfl_xor_sync(0xffffffffu, m, off, W);
    if (other > m) {
      m = other;
    }
  }
  const double e = (p != nullptr && lane_in_row < num_output) ? exp(v - m) : 0.0;
  double sum = e;
  #pragma unroll
  for (int off = 1; off < W; off <<= 1) {
    sum += __shfl_xor_sync(0xffffffffu, sum, off, W);
  }
  if (p != nullptr && lane_in_row < num_output) {
    p[lane_in_row] = e / sum;
  }
}

// streaming warp-per-row row-major softmax for arbitrary num_output > 32 (zero scratch memory)
__global__ void ConvertSoftmaxLargeKernel(double* out, int64_t num_row, int num_output, double avg_div) {
  constexpr int kWarpsPerBlock = kRowBlockSize / 32;
  const int lane = threadIdx.x & 31;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + (threadIdx.x >> 5);
  if (row >= num_row) {
    return;
  }
  double* p = out + row * num_output;
  double m = p[lane];
  if (avg_div > 1.0) {
    m = __ddiv_rn(m, avg_div);
  }
  for (int c = lane + 32; c < num_output; c += 32) {
    double v = p[c];
    if (avg_div > 1.0) {
      v = __ddiv_rn(v, avg_div);
    }
    if (v > m) {
      m = v;
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const double other = __shfl_xor_sync(0xffffffffu, m, off);
    if (other > m) {
      m = other;
    }
  }
  double sum = 0.0;
  for (int c = lane; c < num_output; c += 32) {
    double v = p[c];
    if (avg_div > 1.0) {
      v = __ddiv_rn(v, avg_div);
    }
    const double e = exp(v - m);
    p[c] = e;
    sum += e;
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sum += __shfl_xor_sync(0xffffffffu, sum, off);
  }
  for (int c = lane; c < num_output; c += 32) {
    p[c] /= sum;
  }
}

}  // namespace

void LaunchPairwiseCombineKernel(const double* partials, int64_t cells, int num_spans,
                                 const ScalarOutputConversion& conv, double* out, cudaStream_t stream) {
  const size_t combine_smem = CombineSharedBytes(num_spans);
  PairwiseCombineKernel<<<Blocks(cells, kCombineBlockSize), kCombineBlockSize, combine_smem, stream>>>(
      partials, cells, num_spans, conv, out);
}

void LaunchScalarConvertKernel(double* out, int64_t n, const ScalarOutputConversion& conv, cudaStream_t stream) {
  if (n <= 0 || !HasScalarConversion(conv)) {
    return;
  }
  ConvertElementwiseKernel<<<Blocks(n, kRowBlockSize), kRowBlockSize, 0, stream>>>(out, n, conv);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void LaunchConvertOutputKernel(double* out, int64_t num_row, int num_output,
                               const Boosting::OutputConversion& conv, cudaStream_t stream) {
  if (num_row <= 0 || num_output <= 0 || conv.is_noop()) {
    return;
  }
  const double avg_div = conv.average_divisor > 1 ? static_cast<double>(conv.average_divisor) : 1.0;
  if (conv.kind == Boosting::OutputConversion::kSoftmax) {
    if (num_output <= 4) {
      constexpr int kW = 4;
      ConvertSoftmaxSmallKernel<kW><<<Blocks(num_row, kRowBlockSize / kW), kRowBlockSize, 0, stream>>>(
          out, num_row, num_output, avg_div);
    } else if (num_output <= 8) {
      constexpr int kW = 8;
      ConvertSoftmaxSmallKernel<kW><<<Blocks(num_row, kRowBlockSize / kW), kRowBlockSize, 0, stream>>>(
          out, num_row, num_output, avg_div);
    } else if (num_output <= 16) {
      constexpr int kW = 16;
      ConvertSoftmaxSmallKernel<kW><<<Blocks(num_row, kRowBlockSize / kW), kRowBlockSize, 0, stream>>>(
          out, num_row, num_output, avg_div);
    } else if (num_output <= 32) {
      constexpr int kW = 32;
      ConvertSoftmaxSmallKernel<kW><<<Blocks(num_row, kRowBlockSize / kW), kRowBlockSize, 0, stream>>>(
          out, num_row, num_output, avg_div);
    } else {
      constexpr int kWarpsPerBlock = kRowBlockSize / 32;
      ConvertSoftmaxLargeKernel<<<Blocks(num_row, kWarpsPerBlock), kRowBlockSize, 0, stream>>>(
          out, num_row, num_output, avg_div);
    }
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
  } else {
    ScalarOutputConversion scalar;
    scalar.kind = static_cast<int>(conv.kind);
    scalar.param = conv.param;
    scalar.avg_div = avg_div;
    LaunchScalarConvertKernel(out, num_row * num_output, scalar, stream);
  }
}

size_t TileWsSharedBytes(const PredictPlan& plan, int num_col, size_t input_elem, int num_tree_per_iteration) {
  size_t bytes = static_cast<size_t>(plan.tile_rows) * (2 * (plan.tile_trees + 1) + num_tree_per_iteration) *
                 sizeof(double);
  if (plan.stage_rows) {
    bytes += static_cast<size_t>(plan.tile_rows) * (std::max(num_col, plan.stage_cols) | 1) * input_elem;
  }
  return bytes;
}

size_t MaxSharedBytesPerBlock() {
  int device = 0;
  CUDASUCCESS_OR_FATAL(cudaGetDevice(&device));
  int bytes = 0;
  CUDASUCCESS_OR_FATAL(cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
  return static_cast<size_t>(bytes);
}

size_t PairwiseSharedBytes(const PairwisePlan& plan, int num_col, size_t input_elem) {
  const size_t pair_cap = static_cast<size_t>(plan.tile_rows) * plan.out_chunk;
  size_t bytes = (static_cast<size_t>(plan.wave_groups) * (pair_cap | 1) +
                  static_cast<size_t>(plan.wave_groups / plan.seg) * pair_cap +
                  static_cast<size_t>(plan.levels) * pair_cap) * sizeof(double);
  if (plan.stage_rows) {
    bytes += static_cast<size_t>(plan.tile_rows) * (std::max(num_col, plan.stage_cols) | 1) * input_elem;
  }
  return bytes;
}

size_t LeafSharedBytes(const LeafPlan& plan, size_t input_elem) {
  const size_t out_bytes = static_cast<size_t>(plan.tile_rows) * (plan.tile_trees | 1) * sizeof(int32_t);
  if (!plan.stage_rows || plan.stage_cols <= 0) {
    return out_bytes;
  }
  const size_t x_bytes = static_cast<size_t>(plan.tile_rows) * (plan.stage_cols | 1) * input_elem;
  return AlignUp16(out_bytes) + x_bytes;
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

size_t ContribScratchBytes(int max_depth) {
  const int64_t path_len = static_cast<int64_t>(max_depth + 1) * (max_depth + 2) / 2 + 1;
  const int stack_len = 2 * (max_depth + 2);
  return static_cast<size_t>(path_len) * sizeof(ShapPathElement) + static_cast<size_t>(stack_len) * sizeof(ShapFrame);
}

template <typename TIn, typename TThr>
void LaunchPredictContribKernel(const DeviceForestView<TThr>& forest, const DeviceRows<TIn>& rows, int tree_begin,
                                int num_iteration, int num_tree_per_iteration, int num_feature, double* out,
                                void* scratch, cudaStream_t stream) {
  if (rows.num_row == 0) {
    return;
  }
  const int64_t path_len = static_cast<int64_t>(forest.max_depth + 1) * (forest.max_depth + 2) / 2 + 1;
  const int stack_len = 2 * (forest.max_depth + 2);
  const int64_t slots = rows.num_row * num_tree_per_iteration;
  ShapPathElement* paths = reinterpret_cast<ShapPathElement*>(scratch);
  ShapFrame* frames = reinterpret_cast<ShapFrame*>(paths + slots * path_len);
  const dim3 grid(Blocks(rows.num_row, 128), num_tree_per_iteration);
  if (forest.has_categorical) {
    PredictContribKernel<TIn, TThr, true><<<grid, 128, 0, stream>>>(forest, rows, tree_begin, num_iteration,
        num_tree_per_iteration, num_feature, out, paths, frames, path_len, stack_len);
  } else {
    PredictContribKernel<TIn, TThr, false><<<grid, 128, 0, stream>>>(forest, rows, tree_begin, num_iteration,
        num_tree_per_iteration, num_feature, out, paths, frames, path_len, stack_len);
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

template <typename TIn, typename TThr>
void LaunchPredictPairwiseKernel(const DeviceForestView<TThr>& forest, const DeviceRows<TIn>& rows, int tree_begin,
                                 int num_iteration, int num_tree_per_iteration, const PairwisePlan& plan,
                                 const ScalarOutputConversion& conv, double* out, double* partials,
                                 cudaStream_t stream) {
  if (rows.num_row == 0) {
    return;
  }
  if (num_iteration == 0) {
    const int64_t n = rows.num_row * num_tree_per_iteration;
    CUDASUCCESS_OR_FATAL(cudaMemsetAsync(out, 0, sizeof(double) * n, stream));
    LaunchScalarConvertKernel(out, n, conv, stream);
  } else if (forest.has_categorical) {
    cuda_predictor_detail::LaunchPredictPairwiseByCat<TIn, TThr, true>(
        forest, rows, tree_begin, num_iteration, num_tree_per_iteration, plan, conv, out, partials, stream);
  } else {
    cuda_predictor_detail::LaunchPredictPairwiseByCat<TIn, TThr, false>(
        forest, rows, tree_begin, num_iteration, num_tree_per_iteration, plan, conv, out, partials, stream);
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

template void LaunchPredictPairwiseKernel<float, float>(const DeviceForestView<float>&, const DeviceRows<float>&, int,
                                                        int, int, const PairwisePlan&, const ScalarOutputConversion&,
                                                        double*, double*, cudaStream_t);
template void LaunchPredictPairwiseKernel<double, double>(const DeviceForestView<double>&, const DeviceRows<double>&,
                                                          int, int, int, const PairwisePlan&,
                                                          const ScalarOutputConversion&, double*, double*,
                                                          cudaStream_t);
template void LaunchPredictContribKernel<float, float>(const DeviceForestView<float>&, const DeviceRows<float>&, int,
                                                       int, int, int, double*, void*, cudaStream_t);
template void LaunchPredictContribKernel<double, double>(const DeviceForestView<double>&, const DeviceRows<double>&,
                                                         int, int, int, int, double*, void*, cudaStream_t);
template void LaunchPredictLeafKernel<float, float>(const DeviceForestView<float>&, const DeviceRows<float>&, int, int,
                                                    const LeafPlan&, int32_t*, cudaStream_t);
template void LaunchPredictLeafKernel<double, double>(const DeviceForestView<double>&, const DeviceRows<double>&, int,
                                                      int, const LeafPlan&, int32_t*, cudaStream_t);

}  // namespace Falcata

#endif  // USE_CUDA
