/*!
 * Copyright (c) 2026 Falcata contributors. Licensed under the MIT License.
 * See LICENSE file in the project root for license information.
 */
#include "cuda_predictor.hpp"
#include "cuda_predictor_common.cuh"

#ifdef USE_CUDA

#include <algorithm>
#include <atomic>
#include <mutex>
#include <set>

namespace Falcata {

namespace {

using cuda_predictor_detail::ApplyScalarOutputConversion;
using cuda_predictor_detail::Blocks;
using cuda_predictor_detail::CategoricalNext;
using cuda_predictor_detail::CombineSharedBytes;
using cuda_predictor_detail::FastDiv;
using cuda_predictor_detail::FindLeaf;
using cuda_predictor_detail::GlobalRow;
using cuda_predictor_detail::HasScalarConversion;
using cuda_predictor_detail::kCombineBlockSize;
using cuda_predictor_detail::kRowBlockSize;
using cuda_predictor_detail::NumericalNext;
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

// Exact IEEE-754 triangular lookup table for static_cast<double>(k) / static_cast<double>(d + 1),
// for 1 <= k <= d <= kMaxShapFracDepth (matching CPU Tree::UnwoundPathSum bit-for-bit).
constexpr int kMaxShapFracDepth = 64;
constexpr int kShapFracTableSize = kMaxShapFracDepth * (kMaxShapFracDepth + 1) / 2;

struct HostShapFracTable {
  double val[kShapFracTableSize];
  constexpr HostShapFracTable() : val{} {
    int idx = 0;
    for (int d = 1; d <= kMaxShapFracDepth; ++d) {
      const double denom = static_cast<double>(d + 1);
      for (int k = 1; k <= d; ++k) {
        val[idx++] = static_cast<double>(k) / denom;
      }
    }
  }
};

constexpr HostShapFracTable kHostShapFracTable{};
__constant__ double kShapFracTable[kShapFracTableSize];

// Uploads the table once per device. The copy goes on the caller's launch stream and is waited for before the
// device is marked ready: a plain cudaMemcpyToSymbol runs on the legacy default stream, which the predictor's
// non-blocking streams do not synchronize with, so a first contrib launch could read the table before it landed.
void EnsureShapFracTableOnDevice(cudaStream_t stream) {
  int device = 0;
  CUDASUCCESS_OR_FATAL(cudaGetDevice(&device));
  static std::atomic<uint64_t> ready_mask{0};
  if (device >= 0 && device < 64 &&
      (ready_mask.load(std::memory_order_acquire) & (uint64_t(1) << device)) != 0) {
    return;
  }
  static std::mutex mutex;
  static std::set<int> ready_devices;
  std::lock_guard<std::mutex> lock(mutex);
  if (ready_devices.count(device) != 0) {
    return;
  }
  CUDASUCCESS_OR_FATAL(cudaMemcpyToSymbolAsync(kShapFracTable, kHostShapFracTable.val,
                                               sizeof(kHostShapFracTable.val), 0, cudaMemcpyHostToDevice, stream));
  CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
  ready_devices.insert(device);
  if (device >= 0 && device < 64) {
    ready_mask.fetch_or(uint64_t(1) << device, std::memory_order_release);
  }
}

__device__ __forceinline__ double IntD(int v) { return static_cast<double>(v); }

// Exact IEEE-754 reciprocal 2^(-k) for a positive power-of-two integer n = 2^k (k <= 30).
__device__ __forceinline__ double InvPow2(int n) {
  const int k = 31 - __clz(n);
  return __longlong_as_double(static_cast<int64_t>(1023 - k) << 52);
}

// one_fraction in TreeSHAP is always exact 0.0 or 1.0; pack it with feature_index ([-1, kNodeFeatureMask]) in 4 bytes.
__device__ __forceinline__ uint32_t PackFeatOne(int feature_index, bool one_is_one) {
  return static_cast<uint32_t>(feature_index + 1) | (one_is_one ? 0x80000000u : 0u);
}
__device__ __forceinline__ int UnpackFeat(uint32_t packed) {
  return static_cast<int>(packed & 0x7fffffffu) - 1;
}
__device__ __forceinline__ bool UnpackOne(uint32_t packed) {
  return (packed & 0x80000000u) != 0u;
}

// Exact IEEE-754 division x / n for positive integer n: when n is a power of two (2^k, k <= 30),
// 2^(-k) is an exact double and __dmul_rn(x, 2^(-k)) is bit-identical to __ddiv_rn(x, n) for all IEEE-754 doubles.
__device__ __forceinline__ double DivByPosInt(double x, int n) {
  if ((n & (n - 1)) == 0) {
    return __dmul_rn(x, InvPow2(n));
  }
  return __ddiv_rn(x, IntD(n));
}

template <int STRIDE>
__device__ __forceinline__ void ShapExtendPath(double* p_zero, double* p_pweight, uint32_t* p_feat_one,
                                               int64_t off, int d, double zero_fraction, bool one_is_one,
                                               int feature_index, bool no_zero_cover) {
  const int64_t pd = (off + d) * STRIDE;
  p_feat_one[pd] = PackFeatOne(feature_index, one_is_one);
  p_zero[pd] = zero_fraction;
  p_pweight[pd] = (d == 0 ? 1.0 : 0.0);
  if (d == 0) {
    return;
  }
  int i = d - 1;
  if (no_zero_cover) {
    // Trailing exact +0.0 pweights (starting below p[d] == +0.0) stay +0.0 because zero_fraction is finite >= +0.0.
    while (i >= 0 && __double_as_longlong(p_pweight[(off + i) * STRIDE]) == 0) {
      --i;
    }
    if (i < 0) {
      return;
    }
  }
  const int d1 = d + 1;
  const bool d1_pow2 = (d1 & d) == 0;
  const double d_plus_1 = IntD(d1);
  const double inv_d1 = d1_pow2 ? InvPow2(d1) : 0.0;
  if (one_is_one) {
    if (d1_pow2) {
      for (; i >= 0; --i) {
        const int64_t pi = (off + i) * STRIDE;
        const int64_t pi1 = pi + STRIDE;
        const double pw = p_pweight[pi];
        p_pweight[pi1] = __dadd_rn(p_pweight[pi1], __dmul_rn(__dmul_rn(pw, IntD(i + 1)), inv_d1));
        p_pweight[pi] = __dmul_rn(__dmul_rn(__dmul_rn(zero_fraction, pw), IntD(d - i)), inv_d1);
      }
    } else {
      for (; i >= 0; --i) {
        const int64_t pi = (off + i) * STRIDE;
        const int64_t pi1 = pi + STRIDE;
        const double pw = p_pweight[pi];
        p_pweight[pi1] = __dadd_rn(p_pweight[pi1], __ddiv_rn(__dmul_rn(pw, IntD(i + 1)), d_plus_1));
        p_pweight[pi] = __ddiv_rn(__dmul_rn(__dmul_rn(zero_fraction, pw), IntD(d - i)), d_plus_1);
      }
    }
  } else if (no_zero_cover) {
    // Cold branch on positive-cover trees (matches CPU Tree::ExtendPathFast bit-for-bit).
    if (d1_pow2) {
      for (; i >= 0; --i) {
        const int64_t pi = (off + i) * STRIDE;
        const double pw = p_pweight[pi];
        p_pweight[pi] = __dmul_rn(__dmul_rn(__dmul_rn(zero_fraction, pw), IntD(d - i)), inv_d1);
      }
    } else {
      for (; i >= 0; --i) {
        const int64_t pi = (off + i) * STRIDE;
        const double pw = p_pweight[pi];
        p_pweight[pi] = __ddiv_rn(__dmul_rn(__dmul_rn(zero_fraction, pw), IntD(d - i)), d_plus_1);
      }
    }
  } else {
    for (; i >= 0; --i) {
      const int64_t pi = (off + i) * STRIDE;
      const int64_t pi1 = pi + STRIDE;
      const double pw = p_pweight[pi];
      p_pweight[pi1] = __dadd_rn(p_pweight[pi1],
                                 __ddiv_rn(__dmul_rn(__dmul_rn(0.0, pw), IntD(i + 1)), d_plus_1));
      p_pweight[pi] = __ddiv_rn(__dmul_rn(__dmul_rn(zero_fraction, pw), IntD(d - i)), d_plus_1);
    }
  }
}

template <int STRIDE>
__device__ __forceinline__ void ShapUnwindPath(double* p_zero, double* p_pweight, uint32_t* p_feat_one,
                                               int64_t off, int d, int path_index, bool no_zero_cover) {
  const int64_t p_idx = (off + path_index) * STRIDE;
  const bool one_is_one = UnpackOne(p_feat_one[p_idx]);
  const double zero_fraction = p_zero[p_idx];
  const int d1 = d + 1;
  const double d_plus_1 = IntD(d1);
  double next_one_portion = p_pweight[(off + d) * STRIDE];
  if (one_is_one) {
    int i = d - 1;
    if (no_zero_cover) {
      while (i >= 0 && __double_as_longlong(next_one_portion) == 0) {
        const int64_t pi = (off + i) * STRIDE;
        next_one_portion = p_pweight[pi];
        p_pweight[pi] = 0.0;
        --i;
      }
    }
    const bool d1_pow2 = (d1 & d) == 0;
    const double inv_d1 = d1_pow2 ? InvPow2(d1) : 0.0;
    for (; i >= 0; --i) {
      const int64_t pi = (off + i) * STRIDE;
      const double tmp = p_pweight[pi];
      // next_one_portion * (d + 1) / ((i + 1) * 1.0)
      const double new_pw = DivByPosInt(__dmul_rn(next_one_portion, d_plus_1), i + 1);
      p_pweight[pi] = new_pw;
      // tmp - new_pw * zero_fraction * (d - i) / (d + 1)
      const double prod = __dmul_rn(__dmul_rn(new_pw, zero_fraction), IntD(d - i));
      const double sub = d1_pow2 ? __dmul_rn(prod, inv_d1) : __ddiv_rn(prod, d_plus_1);
      next_one_portion = __dsub_rn(tmp, sub);
    }
  } else {
    int i = d - 1;
    if (no_zero_cover && zero_fraction > 0.0) {
      while (i >= 0 && __double_as_longlong(p_pweight[(off + i) * STRIDE]) == 0) {
        --i;
      }
    }
    for (; i >= 0; --i) {
      const int64_t pi = (off + i) * STRIDE;
      // (pweight[i] * (d + 1)) / (zero_fraction * (d - i))
      p_pweight[pi] = __ddiv_rn(__dmul_rn(p_pweight[pi], d_plus_1), __dmul_rn(zero_fraction, IntD(d - i)));
    }
  }
  for (int i = path_index; i < d; ++i) {
    const int64_t pi = (off + i) * STRIDE;
    const int64_t pi1 = pi + STRIDE;
    p_feat_one[pi] = p_feat_one[pi1];
    p_zero[pi] = p_zero[pi1];
  }
}

template <int STRIDE>
__device__ __forceinline__ double ShapUnwoundPathSum(const double* p_zero, const double* p_pweight,
                                                     const uint32_t* p_feat_one, int64_t off, int d,
                                                     int path_index, bool no_zero_cover) {
  const int64_t p_idx = (off + path_index) * STRIDE;
  const bool one_is_one = UnpackOne(p_feat_one[p_idx]);
  const double zero_fraction = p_zero[p_idx];
  const double d_plus_1 = IntD(d + 1);
  double next_one_portion = p_pweight[(off + d) * STRIDE];
  double total = 0.0;
  const bool use_table = (d <= kMaxShapFracDepth);
  const int frac_base = d * (d - 1) / 2;
  if (one_is_one) {
    int i = d - 1;
    if (no_zero_cover) {
      while (i >= 0 && __double_as_longlong(next_one_portion) == 0) {
        next_one_portion = p_pweight[(off + i) * STRIDE];
        --i;
      }
    }
    if (use_table) {
      for (; i >= 0; --i) {
        const double tmp = DivByPosInt(__dmul_rn(next_one_portion, d_plus_1), i + 1);
        total = __dadd_rn(total, tmp);
        const double frac = kShapFracTable[frac_base + (d - i - 1)];
        next_one_portion = __dsub_rn(p_pweight[(off + i) * STRIDE], __dmul_rn(__dmul_rn(tmp, zero_fraction), frac));
      }
    } else {
      for (; i >= 0; --i) {
        const double tmp = DivByPosInt(__dmul_rn(next_one_portion, d_plus_1), i + 1);
        total = __dadd_rn(total, tmp);
        const double frac = __ddiv_rn(IntD(d - i), d_plus_1);
        next_one_portion = __dsub_rn(p_pweight[(off + i) * STRIDE], __dmul_rn(__dmul_rn(tmp, zero_fraction), frac));
      }
    }
  } else {
    int i = d - 1;
    if (no_zero_cover && zero_fraction > 0.0) {
      while (i >= 0 && __double_as_longlong(p_pweight[(off + i) * STRIDE]) == 0) {
        --i;
      }
    }
    if (use_table) {
      for (; i >= 0; --i) {
        const double frac = kShapFracTable[frac_base + (d - i - 1)];
        total = __dadd_rn(total, __ddiv_rn(__ddiv_rn(p_pweight[(off + i) * STRIDE], zero_fraction), frac));
      }
    } else {
      for (; i >= 0; --i) {
        const double frac = __ddiv_rn(IntD(d - i), d_plus_1);
        total = __dadd_rn(total, __ddiv_rn(__ddiv_rn(p_pweight[(off + i) * STRIDE], zero_fraction), frac));
      }
    }
  }
  return total;
}

// Bank-conflict-free warp-strided staged row reader: element f of lane L is at base[f * 32] (base already + lane).
template <typename TIn>
struct WarpStagedRow {
  const TIn* base;
  __device__ __forceinline__ TIn operator()(uint32_t feature) const {
    return base[static_cast<size_t>(feature) * 32];
  }
};

// One warp (32 threads) per block, one thread per (row, output): warp-coalesced SoA paths & frames in SMEM
// (when USE_SMEM_PATH) or global memory, optional SMEM row & phi staging, exact ascending tree and DFS order.
template <typename TIn, typename TThr, bool HAS_CAT, bool USE_SMEM_PATH, bool STAGE_ROW, bool STAGE_PHI>
__global__ void PredictContribKernel(const DeviceForestView<TThr> forest, const DeviceRows<TIn> rows, int tree_begin,
                                     int num_iteration, int num_tree_per_iteration, int num_feature, double* out,
                                     void* scratch, int64_t path_len, int stack_len) {
  extern __shared__ __align__(16) unsigned char smem[];
  const int lane = threadIdx.x;
  const int64_t warp_row0 = static_cast<int64_t>(blockIdx.x) * 32;
  if (warp_row0 >= rows.num_row) {
    return;
  }
  const int warp_valid = static_cast<int>(min(static_cast<int64_t>(32), rows.num_row - warp_row0));
  const int64_t r = warp_row0 + lane;
  const int k = blockIdx.y;
  const int K = num_tree_per_iteration;

  // Layout SMEM: all 8-byte arrays first (256-byte aligned), then staged rows, then 4-byte SoA arrays.
  unsigned char* smem_ptr = smem;
  double* p_zero = nullptr;
  double* p_pweight = nullptr;
  double* f_zero = nullptr;
  uint32_t* p_feat_one = nullptr;
  int32_t* f_node = nullptr;
  uint32_t* f_feat_one = nullptr;
  uint32_t* f_parent_depth = nullptr;
  int64_t* f_parent = nullptr;
  int32_t* f_depth = nullptr;

  if (USE_SMEM_PATH) {
    p_zero = reinterpret_cast<double*>(smem_ptr) + lane;
    smem_ptr += static_cast<size_t>(path_len) * 32 * sizeof(double);
    p_pweight = reinterpret_cast<double*>(smem_ptr) + lane;
    smem_ptr += static_cast<size_t>(path_len) * 32 * sizeof(double);
    f_zero = reinterpret_cast<double*>(smem_ptr) + lane;
    smem_ptr += static_cast<size_t>(stack_len) * 32 * sizeof(double);
  }
  double* s_phi = nullptr;
  if (STAGE_PHI) {
    s_phi = reinterpret_cast<double*>(smem_ptr);
    smem_ptr += static_cast<size_t>(num_feature) * 32 * sizeof(double);
  }
  TIn* s_rows = nullptr;
  if (STAGE_ROW) {
    s_rows = reinterpret_cast<TIn*>(smem_ptr);
    smem_ptr += static_cast<size_t>(num_feature) * 32 * sizeof(TIn);
  }
  if (USE_SMEM_PATH) {
    p_feat_one = reinterpret_cast<uint32_t*>(smem_ptr) + lane;
    smem_ptr += static_cast<size_t>(path_len) * 32 * sizeof(uint32_t);
    f_node = reinterpret_cast<int32_t*>(smem_ptr) + lane;
    smem_ptr += static_cast<size_t>(stack_len) * 32 * sizeof(int32_t);
    f_feat_one = reinterpret_cast<uint32_t*>(smem_ptr) + lane;
    smem_ptr += static_cast<size_t>(stack_len) * 32 * sizeof(uint32_t);
    f_parent_depth = reinterpret_cast<uint32_t*>(smem_ptr) + lane;
  } else {
    const int64_t warp_id = static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x;
    const size_t warp_bytes = 32 * (20 * static_cast<size_t>(path_len) + 28 * static_cast<size_t>(stack_len));
    unsigned char* g = reinterpret_cast<unsigned char*>(scratch) + static_cast<size_t>(warp_id) * warp_bytes;
    p_zero = reinterpret_cast<double*>(g) + lane;
    g += static_cast<size_t>(path_len) * 32 * sizeof(double);
    p_pweight = reinterpret_cast<double*>(g) + lane;
    g += static_cast<size_t>(path_len) * 32 * sizeof(double);
    f_zero = reinterpret_cast<double*>(g) + lane;
    g += static_cast<size_t>(stack_len) * 32 * sizeof(double);
    f_parent = reinterpret_cast<int64_t*>(g) + lane;
    g += static_cast<size_t>(stack_len) * 32 * sizeof(int64_t);
    p_feat_one = reinterpret_cast<uint32_t*>(g) + lane;
    g += static_cast<size_t>(path_len) * 32 * sizeof(uint32_t);
    f_node = reinterpret_cast<int32_t*>(g) + lane;
    g += static_cast<size_t>(stack_len) * 32 * sizeof(int32_t);
    f_feat_one = reinterpret_cast<uint32_t*>(g) + lane;
    g += static_cast<size_t>(stack_len) * 32 * sizeof(uint32_t);
    f_depth = reinterpret_cast<int32_t*>(g) + lane;
  }

  // Cooperatively stage this warp's input rows into warp-strided SMEM.
  if (STAGE_ROW) {
    const int copy_cols = min(rows.num_col, num_feature);
    if (rows.col_stride == 1) {
      for (int rr = 0; rr < warp_valid; ++rr) {
        const TIn* src = rows.data + (warp_row0 + rr) * rows.row_stride;
        for (int f = lane; f < copy_cols; f += 32) {
          s_rows[static_cast<size_t>(f) * 32 + rr] = SnapZero(__ldg(src + f));
        }
      }
      for (int f = copy_cols; f < num_feature; ++f) {
        s_rows[static_cast<size_t>(f) * 32 + lane] = TIn(0);
      }
    } else {
      for (int f = 0; f < copy_cols; ++f) {
        s_rows[static_cast<size_t>(f) * 32 + lane] = lane < warp_valid
            ? SnapZero(__ldg(rows.data + (warp_row0 + lane) * rows.row_stride +
                             static_cast<int64_t>(f) * rows.col_stride))
            : TIn(0);
      }
      for (int f = copy_cols; f < num_feature; ++f) {
        s_rows[static_cast<size_t>(f) * 32 + lane] = TIn(0);
      }
    }
    __syncwarp();
  }

  double* warp_phi = STAGE_PHI ? (s_phi + lane) : nullptr;
  if (STAGE_PHI) {
    for (int f = 0; f < num_feature; ++f) {
      warp_phi[static_cast<size_t>(f) * 32] = 0.0;
    }
  }

  if (r < rows.num_row) {
    const int64_t slot = r * K + k;
    double* phi = out + slot * (num_feature + 1);
    if (!STAGE_PHI) {
      for (int f = 0; f < num_feature; ++f) {
        phi[f] = 0.0;
      }
    }
    const GlobalRow<TIn> g_row{rows.data + r * rows.row_stride, rows.num_col, rows.col_stride};
    const WarpStagedRow<TIn> s_row{STAGE_ROW ? (s_rows + lane) : nullptr};
    double bias = 0.0;

    for (int it = 0; it < num_iteration; ++it) {
      const int tree = tree_begin + it * K + k;
      bias = __dadd_rn(bias, __ldg(forest.tree_expected + tree));
      const int root = __ldg(forest.tree_root + tree);
      if (root < 0) {
        continue;  // a single leaf contributes its expected value only
      }
      const bool no_zero_cover = __ldg(forest.tree_has_zero_cover + tree) == 0;
      int top = 0;
      f_node[0] = root;
      f_zero[0] = 1.0;
      f_feat_one[0] = PackFeatOne(-1, true);
      if (USE_SMEM_PATH) {
        f_parent_depth[0] = 0u;
      } else {
        f_parent[0] = 0;
        f_depth[0] = 0;
      }
      top = 1;

      while (top > 0) {
        const int64_t t_idx = static_cast<int64_t>(--top) * 32;
        const int fr_node = f_node[t_idx];
        const double fr_zero = f_zero[t_idx];
        const uint32_t fr_packed = f_feat_one[t_idx];
        const int fr_feat = UnpackFeat(fr_packed);
        const bool fr_one = UnpackOne(fr_packed);
        int64_t fr_parent = 0;
        int d = 0;
        if (USE_SMEM_PATH) {
          const uint32_t pd = f_parent_depth[t_idx];
          fr_parent = static_cast<int64_t>(pd >> 16);
          d = static_cast<int>(pd & 0xffffu);
        } else {
          fr_parent = f_parent[t_idx];
          d = f_depth[t_idx];
        }
        const int64_t own = fr_parent + d;
        if (d > 0) {
          for (int i = 0; i < d; ++i) {
            const int64_t src_i = (fr_parent + i) * 32;
            const int64_t dst_i = (own + i) * 32;
            p_zero[dst_i] = p_zero[src_i];
            p_pweight[dst_i] = p_pweight[src_i];
            p_feat_one[dst_i] = p_feat_one[src_i];
          }
        }
        ShapExtendPath<32>(p_zero, p_pweight, p_feat_one, own, d, fr_zero, fr_one, fr_feat, no_zero_cover);
        if (fr_node < 0) {
          const double leaf_value = __ldg(forest.leaf_values + (~fr_node));
          for (int i = 1; i <= d; ++i) {
            const double w = ShapUnwoundPathSum<32>(p_zero, p_pweight, p_feat_one, own, d, i, no_zero_cover);
            const int64_t pi = (own + i) * 32;
            const uint32_t packed = p_feat_one[pi];
            const int feat = UnpackFeat(packed);
            const double one_frac = UnpackOne(packed) ? 1.0 : 0.0;
            const double z_frac = p_zero[pi];
            const double delta = __dmul_rn(__dmul_rn(w, __dsub_rn(one_frac, z_frac)), leaf_value);
            if (STAGE_PHI) {
              const size_t idx = static_cast<size_t>(feat) * 32;
              warp_phi[idx] = __dadd_rn(warp_phi[idx], delta);
            } else {
              phi[feat] = __dadd_rn(phi[feat], delta);
            }
          }
          continue;
        }
        const PackedNode<TThr> n = forest.nodes[fr_node];
        const uint32_t ff = n.feature_flags;
        const int split_feature = static_cast<int>(ff & kNodeFeatureMask);
        const TIn x = STAGE_ROW ? s_row(static_cast<uint32_t>(split_feature))
                                : g_row(static_cast<uint32_t>(split_feature));
        const int hot = (HAS_CAT && (ff & kNodeCategorical))
                            ? CategoricalNext(n, static_cast<double>(x), forest)
                            : NumericalNext<TIn, TThr>(n, x);
        const bool hot_is_left = (hot == n.left);
        const int cold = hot_is_left ? n.right : n.left;
        const double2 zf = __ldg(forest.node_zero_frac + fr_node);
        const double hot_zero_fraction = hot_is_left ? zf.x : zf.y;
        const double cold_zero_fraction = hot_is_left ? zf.y : zf.x;
        double incoming_zero_fraction = 1.0;
        bool incoming_one_is_one = true;
        int path_index = 0;
        for (; path_index <= d; ++path_index) {
          if (UnpackFeat(p_feat_one[(own + path_index) * 32]) == split_feature) break;
        }
        if (path_index != d + 1) {
          const int64_t pi = (own + path_index) * 32;
          incoming_zero_fraction = p_zero[pi];
          incoming_one_is_one = UnpackOne(p_feat_one[pi]);
          ShapUnwindPath<32>(p_zero, p_pweight, p_feat_one, own, d, path_index, no_zero_cover);
          d -= 1;
        }
        const int next_d = d + 1;
        // the hot child is walked first (pushed last), then the cold one, as the CPU recursion does
        const int64_t t_cold = static_cast<int64_t>(top++) * 32;
        f_node[t_cold] = cold;
        f_zero[t_cold] = __dmul_rn(cold_zero_fraction, incoming_zero_fraction);
        f_feat_one[t_cold] = PackFeatOne(split_feature, false);
        if (USE_SMEM_PATH) {
          f_parent_depth[t_cold] = (static_cast<uint32_t>(own) << 16) | static_cast<uint32_t>(next_d);
        } else {
          f_parent[t_cold] = own;
          f_depth[t_cold] = next_d;
        }
        const int64_t t_hot = static_cast<int64_t>(top++) * 32;
        f_node[t_hot] = hot;
        f_zero[t_hot] = __dmul_rn(hot_zero_fraction, incoming_zero_fraction);
        f_feat_one[t_hot] = PackFeatOne(split_feature, incoming_one_is_one);
        if (USE_SMEM_PATH) {
          f_parent_depth[t_hot] = (static_cast<uint32_t>(own) << 16) | static_cast<uint32_t>(next_d);
        } else {
          f_parent[t_hot] = own;
          f_depth[t_hot] = next_d;
        }
      }
    }
    phi[num_feature] = bias;
  }

  if (STAGE_PHI) {
    __syncwarp();
    for (int rr = 0; rr < warp_valid; ++rr) {
      double* dst = out + ((warp_row0 + rr) * K + k) * (num_feature + 1);
      for (int f = lane; f < num_feature; f += 32) {
        dst[f] = s_phi[static_cast<size_t>(f) * 32 + rr];
      }
    }
  }
}

// Warp-cooperative TreeSHAP (max_depth <= 31): one 32-lane warp cooperates on a single (row, output).
// All 32 lanes walk the exact same row in lockstep (zero inter-row divergence), hold the active unique path
// up[0..d] in warp registers (O(1) parallel ExtendPath/search/cold-Unwind via warp shuffles, 2D parallel
// UnwoundPathSum across cold features and path depths), and keep all path/frame/row/phi state in SMEM.
template <typename TIn, typename TThr, bool HAS_CAT, bool STAGE_ROW, bool STAGE_PHI>
__global__ void PredictContribWarpKernel(const DeviceForestView<TThr> forest, const DeviceRows<TIn> rows,
                                         int tree_begin, int num_iteration, int num_tree_per_iteration,
                                         int num_feature, double* out, int path_len, int stack_len) {
  extern __shared__ __align__(16) unsigned char smem[];
  const int lane = threadIdx.x;
  const int k = blockIdx.y;
  const int K = num_tree_per_iteration;

  // Layout SMEM: all 8-byte arrays first, then staged row (4 or 8 bytes), then 4-byte arrays.
  unsigned char* smem_ptr = smem;
  double* p_zero = reinterpret_cast<double*>(smem_ptr);
  smem_ptr += static_cast<size_t>(path_len) * sizeof(double);
  double* p_pweight = reinterpret_cast<double*>(smem_ptr);
  smem_ptr += static_cast<size_t>(path_len) * sizeof(double);
  double* f_zero = reinterpret_cast<double*>(smem_ptr);
  smem_ptr += static_cast<size_t>(stack_len) * sizeof(double);
  double* s_cold_zf = reinterpret_cast<double*>(smem_ptr);
  smem_ptr += 32 * sizeof(double);
  double* s_cold_terms = reinterpret_cast<double*>(smem_ptr);
  smem_ptr += 32 * sizeof(double);
  double* s_phi = nullptr;
  if (STAGE_PHI) {
    s_phi = reinterpret_cast<double*>(smem_ptr);
    smem_ptr += static_cast<size_t>(num_feature) * sizeof(double);
  }
  TIn* s_row_buf = nullptr;
  if (STAGE_ROW) {
    s_row_buf = reinterpret_cast<TIn*>(smem_ptr);
    smem_ptr += static_cast<size_t>(num_feature) * sizeof(TIn);
  }
  uint32_t* p_feat_one = reinterpret_cast<uint32_t*>(smem_ptr);
  smem_ptr += static_cast<size_t>(path_len) * sizeof(uint32_t);
  int32_t* f_node = reinterpret_cast<int32_t*>(smem_ptr);
  smem_ptr += static_cast<size_t>(stack_len) * sizeof(int32_t);
  uint32_t* f_feat_one = reinterpret_cast<uint32_t*>(smem_ptr);
  smem_ptr += static_cast<size_t>(stack_len) * sizeof(uint32_t);
  uint32_t* f_parent_depth = reinterpret_cast<uint32_t*>(smem_ptr);

  for (int64_t r = static_cast<int64_t>(blockIdx.x); r < rows.num_row; r += gridDim.x) {
    const int64_t slot = r * K + k;
    double* phi = out + slot * (num_feature + 1);

    if (STAGE_ROW) {
      const int copy_cols = min(rows.num_col, num_feature);
      const TIn* src = rows.data + r * rows.row_stride;
      for (int f = lane; f < copy_cols; f += 32) {
        s_row_buf[f] = SnapZero(rows.col_stride == 1 ? __ldg(src + f)
                                                     : __ldg(src + static_cast<int64_t>(f) * rows.col_stride));
      }
      for (int f = copy_cols + lane; f < num_feature; f += 32) {
        s_row_buf[f] = TIn(0);
      }
    }
    if (STAGE_PHI) {
      for (int f = lane; f < num_feature; f += 32) {
        s_phi[f] = 0.0;
      }
    } else {
      for (int f = lane; f < num_feature; f += 32) {
        phi[f] = 0.0;
      }
    }
    __syncwarp();

    const GlobalRow<TIn> g_row{rows.data + r * rows.row_stride, rows.num_col, rows.col_stride};
    const StagedRow<TIn> s_row{s_row_buf};
    double bias = 0.0;

    for (int it = 0; it < num_iteration; ++it) {
      const int tree = tree_begin + it * K + k;
      if (lane == 0) {
        bias = __dadd_rn(bias, __ldg(forest.tree_expected + tree));
      }
      const int root = __ldg(forest.tree_root + tree);
      if (root < 0) {
        continue;
      }
      const bool no_zero_cover = __ldg(forest.tree_has_zero_cover + tree) == 0;
      if (lane == 0) {
        f_node[0] = root;
        f_zero[0] = 1.0;
        f_feat_one[0] = PackFeatOne(-1, true);
        f_parent_depth[0] = 0u;
      }
      int top = 1;
      __syncwarp();

      while (top > 0) {
        const int t_idx = --top;
        const int fr_node = f_node[t_idx];
        const double fr_zero = f_zero[t_idx];
        const uint32_t fr_packed = f_feat_one[t_idx];
        const bool fr_one = UnpackOne(fr_packed);
        const uint32_t pd = f_parent_depth[t_idx];
        const int fr_parent = static_cast<int>(pd >> 16);
        int d = static_cast<int>(pd & 0xffffu);
        const int own = fr_parent + d;

        // Load parent path[0..d-1] + new element d into warp registers and extend in O(1) parallel step.
        double my_zf = (lane < d) ? p_zero[fr_parent + lane] : (lane == d ? fr_zero : 0.0);
        double my_pw = (lane < d) ? p_pweight[fr_parent + lane] : (lane == d ? (d == 0 ? 1.0 : 0.0) : 0.0);
        uint32_t my_packed = (lane < d) ? p_feat_one[fr_parent + lane] : (lane == d ? fr_packed : 0u);

        if (d > 0) {
          const double prev_pw = __shfl_up_sync(0xffffffffu, my_pw, 1);
          if (lane <= d) {
            const int d1 = d + 1;
            const bool d1_pow2 = (d1 & d) == 0;
            const double d_plus_1 = IntD(d1);
            const double inv_d1 = d1_pow2 ? InvPow2(d1) : 0.0;
            double new_pw = 0.0;
            if (lane < d) {
              if (no_zero_cover && __double_as_longlong(my_pw) == 0) {
                new_pw = 0.0;
              } else {
                const double prod = __dmul_rn(__dmul_rn(fr_zero, my_pw), IntD(d - lane));
                new_pw = d1_pow2 ? __dmul_rn(prod, inv_d1) : __ddiv_rn(prod, d_plus_1);
              }
            }
            if (lane >= 1) {
              if (fr_one) {
                if (!(no_zero_cover && __double_as_longlong(prev_pw) == 0 && __double_as_longlong(new_pw) == 0)) {
                  const double prod = __dmul_rn(prev_pw, IntD(lane));
                  const double term = d1_pow2 ? __dmul_rn(prod, inv_d1) : __ddiv_rn(prod, d_plus_1);
                  new_pw = __dadd_rn(new_pw, term);
                }
              } else if (!no_zero_cover) {
                const double prod = __dmul_rn(__dmul_rn(0.0, prev_pw), IntD(lane));
                const double term = __ddiv_rn(prod, d_plus_1);
                new_pw = __dadd_rn(new_pw, term);
              }
            }
            my_pw = new_pw;
          }
        }

        if (fr_node < 0) {
          const double leaf_value = __ldg(forest.leaf_values + (~fr_node));
          const double d_plus_1 = IntD(d + 1);
          const int frac_base = d * (d - 1) / 2;
          const unsigned nz_mask = __ballot_sync(0xffffffffu, lane <= d && __double_as_longlong(my_pw) != 0);
          const int nz = no_zero_cover ? (nz_mask == 0u ? -1 : (31 - __clz(nz_mask))) : d;

          const bool in_leaf = (lane >= 1 && lane <= d);
          const bool is_hot = in_leaf && UnpackOne(my_packed);
          const bool is_cold = in_leaf && !UnpackOne(my_packed);

          // 1. Hot features (one_fraction == 1.0): parallel across all hot lanes using register shuffles.
          const unsigned hot_mask = __ballot_sync(0xffffffffu, is_hot);
          double w_hot = 0.0;
          if (hot_mask != 0u) {
            const int start_i = no_zero_cover ? (nz >= d ? d - 1 : nz - 1) : (d - 1);
            double next_one = (start_i >= 0) ? __shfl_sync(0xffffffffu, my_pw, start_i + 1) : 0.0;
            for (int i = start_i; i >= 0; --i) {
              const double pw_i = __shfl_sync(0xffffffffu, my_pw, i);
              if (is_hot) {
                const double tmp = DivByPosInt(__dmul_rn(next_one, d_plus_1), i + 1);
                w_hot = __dadd_rn(w_hot, tmp);
                const double frac = kShapFracTable[frac_base + (d - i - 1)];
                next_one = __dsub_rn(pw_i, __dmul_rn(__dmul_rn(tmp, my_zf), frac));
              }
            }
          }

          // 2. Cold features (one_fraction == 0.0): 2D parallel across (cold_feature, depth_idx) using all 32 lanes,
          //    then accumulated in exact reverse depth order for 100% bit-identity.
          const unsigned cold_mask = __ballot_sync(0xffffffffu, is_cold);
          double w_cold = 0.0;
          if (cold_mask != 0u) {
            const int cold_count = __popc(cold_mask);
            const bool any_cold_zero_zf = __any_sync(0xffffffffu, is_cold && !(my_zf > 0.0));
            const int cold_start = (no_zero_cover && !any_cold_zero_zf) ? min(d - 1, nz) : (d - 1);
            const int cold_len = cold_start + 1;
            if (cold_len > 0) {
              const int my_cold_rank = __popc(cold_mask & ((1u << lane) - 1u));
              if (is_cold) {
                s_cold_zf[my_cold_rank] = my_zf;
              }
              __syncwarp();
              const int step = min(cold_len, 32 / cold_count);
              const int active = cold_count * step;
              const int c_idx = (lane < active) ? (lane / step) : 0;
              const int rev_off = (lane < active) ? (lane - c_idx * step) : 0;
              const double zf_c = (lane < active) ? s_cold_zf[c_idx] : 1.0;
              double total = 0.0;
              for (int rev0 = 0; rev0 < cold_len; rev0 += step) {
                const int cur_step = min(step, cold_len - rev0);
                const bool valid = (lane < active) && (rev_off < cur_step);
                const int i = valid ? (cold_start - (rev0 + rev_off)) : 0;
                const double pw_i = __shfl_sync(0xffffffffu, my_pw, i);
                double term = 0.0;
                if (valid) {
                  const double frac = kShapFracTable[frac_base + (d - i - 1)];
                  term = __ddiv_rn(__ddiv_rn(pw_i, zf_c), frac);
                }
                s_cold_terms[lane] = term;
                __syncwarp();
                if (is_cold) {
                  const int base = my_cold_rank * step;
                  for (int s = 0; s < cur_step; ++s) {
                    total = __dadd_rn(total, s_cold_terms[base + s]);
                  }
                }
                __syncwarp();
              }
              if (is_cold) {
                w_cold = total;
              }
            }
          }

          // All features up[1..d] in unique_path are strictly distinct, so all d updates are race-free & exact.
          if (in_leaf) {
            const double w = is_hot ? w_hot : w_cold;
            const int feat = UnpackFeat(my_packed);
            const double one_frac = is_hot ? 1.0 : 0.0;
            const double delta = __dmul_rn(__dmul_rn(w, __dsub_rn(one_frac, my_zf)), leaf_value);
            if (STAGE_PHI) {
              s_phi[feat] = __dadd_rn(s_phi[feat], delta);
            } else {
              phi[feat] = __dadd_rn(phi[feat], delta);
            }
          }
          __syncwarp();
          continue;
        }

        // Internal node: evaluate split once (uniform across all 32 lanes).
        const PackedNode<TThr> n = forest.nodes[fr_node];
        const uint32_t ff = n.feature_flags;
        const int split_feature = static_cast<int>(ff & kNodeFeatureMask);
        const TIn x = STAGE_ROW ? s_row(static_cast<uint32_t>(split_feature))
                                : g_row(static_cast<uint32_t>(split_feature));
        const int hot = (HAS_CAT && (ff & kNodeCategorical))
                            ? CategoricalNext(n, static_cast<double>(x), forest)
                            : NumericalNext<TIn, TThr>(n, x);
        const bool hot_is_left = (hot == n.left);
        const int cold = hot_is_left ? n.right : n.left;
        const double2 zf = __ldg(forest.node_zero_frac + fr_node);
        const double hot_zero_fraction = hot_is_left ? zf.x : zf.y;
        const double cold_zero_fraction = hot_is_left ? zf.y : zf.x;

        // O(1) parallel search for duplicate split_feature in unique_path[0..d].
        const unsigned match = __ballot_sync(0xffffffffu, lane <= d && UnpackFeat(my_packed) == split_feature);
        double incoming_zero_fraction = 1.0;
        bool incoming_one_is_one = true;
        if (match != 0u) {
          const int path_index = __ffs(match) - 1;
          incoming_zero_fraction = __shfl_sync(0xffffffffu, my_zf, path_index);
          incoming_one_is_one = UnpackOne(__shfl_sync(0xffffffffu, my_packed, path_index));
          const int d1 = d + 1;
          const double d_plus_1 = IntD(d1);
          if (incoming_one_is_one) {
            if (lane <= d) {
              p_pweight[own + lane] = my_pw;
            }
            __syncwarp();
            if (lane == 0) {
              double next_one = p_pweight[own + d];
              int i = d - 1;
              if (no_zero_cover) {
                while (i >= 0 && __double_as_longlong(next_one) == 0) {
                  next_one = p_pweight[own + i];
                  p_pweight[own + i] = 0.0;
                  --i;
                }
              }
              const bool d1_pow2 = (d1 & d) == 0;
              const double inv_d1 = d1_pow2 ? InvPow2(d1) : 0.0;
              for (; i >= 0; --i) {
                const double tmp = p_pweight[own + i];
                const double new_pw = DivByPosInt(__dmul_rn(next_one, d_plus_1), i + 1);
                p_pweight[own + i] = new_pw;
                const double prod = __dmul_rn(__dmul_rn(new_pw, incoming_zero_fraction), IntD(d - i));
                const double sub = d1_pow2 ? __dmul_rn(prod, inv_d1) : __ddiv_rn(prod, d_plus_1);
                next_one = __dsub_rn(tmp, sub);
              }
            }
            __syncwarp();
            if (lane < d) {
              my_pw = p_pweight[own + lane];
            }
          } else if (lane < d) {
            if (!(no_zero_cover && incoming_zero_fraction > 0.0 && __double_as_longlong(my_pw) == 0)) {
              my_pw = __ddiv_rn(__dmul_rn(my_pw, d_plus_1), __dmul_rn(incoming_zero_fraction, IntD(d - lane)));
            }
          }
          const double next_zf = __shfl_down_sync(0xffffffffu, my_zf, 1);
          const uint32_t next_packed = __shfl_down_sync(0xffffffffu, my_packed, 1);
          if (lane >= path_index && lane < d) {
            my_zf = next_zf;
            my_packed = next_packed;
          }
          d -= 1;
        }

        // Persist updated unique_path[0..d] for children and push cold then hot onto DFS stack.
        if (lane <= d) {
          p_zero[own + lane] = my_zf;
          p_pweight[own + lane] = my_pw;
          p_feat_one[own + lane] = my_packed;
        }
        const int next_d = d + 1;
        if (lane == 0) {
          const uint32_t child_pd = (static_cast<uint32_t>(own) << 16) | static_cast<uint32_t>(next_d);
          f_node[top] = cold;
          f_zero[top] = __dmul_rn(cold_zero_fraction, incoming_zero_fraction);
          f_feat_one[top] = PackFeatOne(split_feature, false);
          f_parent_depth[top] = child_pd;
          f_node[top + 1] = hot;
          f_zero[top + 1] = __dmul_rn(hot_zero_fraction, incoming_zero_fraction);
          f_feat_one[top + 1] = PackFeatOne(split_feature, incoming_one_is_one);
          f_parent_depth[top + 1] = child_pd;
        }
        top += 2;
        __syncwarp();
      }
    }

    if (STAGE_PHI) {
      for (int f = lane; f < num_feature; f += 32) {
        phi[f] = s_phi[f];
      }
    }
    if (lane == 0) {
      phi[num_feature] = bias;
    }
    __syncwarp();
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

// single-pass register-resident row-major positive normalization for num_output <= 32 (W lanes per row, W in {4, 8, 16, 32})
template <int W>
__global__ void ConvertNormalizeSmallKernel(double* out, int64_t num_row, int num_output, double avg_div) {
  constexpr int kRowsPerBlock = kRowBlockSize / W;
  const int row_in_block = threadIdx.x / W;
  const int lane_in_row = threadIdx.x & (W - 1);
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kRowsPerBlock + row_in_block;
  double* p = row < num_row ? out + row * num_output : nullptr;
  double c = 0.0;
  int has_nan = 0;
  if (p != nullptr && lane_in_row < num_output) {
    double v = p[lane_in_row];
    if (avg_div > 1.0) {
      v = __ddiv_rn(v, avg_div);
    }
    if (isnan(v)) {
      has_nan = 1;
    } else if (v > 0.0) {
      c = v;
    }
  }
  double sum = c;
  double max_val = c;
  #pragma unroll
  for (int off = 1; off < W; off <<= 1) {
    sum += __shfl_xor_sync(0xffffffffu, sum, off, W);
    const double other_max = __shfl_xor_sync(0xffffffffu, max_val, off, W);
    if (other_max > max_val) {
      max_val = other_max;
    }
    has_nan |= __shfl_xor_sync(0xffffffffu, has_nan, off, W);
  }
  const bool overflow = !has_nan && isinf(sum) && isfinite(max_val) && max_val > 0.0;
  if (__any_sync(0xffffffffu, overflow)) {
    if (overflow) {
      c /= max_val;
    }
    double scaled_sum = overflow ? c : 0.0;
    #pragma unroll
    for (int off = 1; off < W; off <<= 1) {
      scaled_sum += __shfl_xor_sync(0xffffffffu, scaled_sum, off, W);
    }
    if (overflow) {
      sum = scaled_sum;
    }
  }
  if (p != nullptr && lane_in_row < num_output) {
    if (has_nan) {
      p[lane_in_row] = static_cast<double>(NAN);
    } else if (sum > 0.0) {
      p[lane_in_row] = c / sum;
    } else {
      p[lane_in_row] = 1.0 / static_cast<double>(num_output);
    }
  }
}

// streaming warp-per-row row-major positive normalization for arbitrary num_output > 32 (zero scratch memory)
__global__ void ConvertNormalizeLargeKernel(double* out, int64_t num_row, int num_output, double avg_div) {
  constexpr int kWarpsPerBlock = kRowBlockSize / 32;
  const int lane = threadIdx.x & 31;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + (threadIdx.x >> 5);
  if (row >= num_row) {
    return;
  }
  double* p = out + row * num_output;
  double sum = 0.0;
  double max_val = 0.0;
  int has_nan = 0;
  for (int c = lane; c < num_output; c += 32) {
    double v = p[c];
    if (avg_div > 1.0) {
      v = __ddiv_rn(v, avg_div);
    }
    if (isnan(v)) {
      has_nan = 1;
    } else {
      const double clamped = v > 0.0 ? v : 0.0;
      p[c] = clamped;
      if (clamped > max_val) {
        max_val = clamped;
      }
      sum += clamped;
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sum += __shfl_xor_sync(0xffffffffu, sum, off);
    const double other_max = __shfl_xor_sync(0xffffffffu, max_val, off);
    if (other_max > max_val) {
      max_val = other_max;
    }
  }
  has_nan = __any_sync(0xffffffffu, has_nan != 0) ? 1 : 0;
  if (!has_nan && isinf(sum) && isfinite(max_val) && max_val > 0.0) {
    double scaled_sum = 0.0;
    for (int c = lane; c < num_output; c += 32) {
      const double scaled = p[c] / max_val;
      p[c] = scaled;
      scaled_sum += scaled;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      scaled_sum += __shfl_xor_sync(0xffffffffu, scaled_sum, off);
    }
    sum = scaled_sum;
  }
  const double uniform = 1.0 / static_cast<double>(num_output);
  for (int c = lane; c < num_output; c += 32) {
    if (has_nan) {
      p[c] = static_cast<double>(NAN);
    } else if (sum > 0.0) {
      p[c] /= sum;
    } else {
      p[c] = uniform;
    }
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
  } else if (conv.kind == Boosting::OutputConversion::kNormalize) {
    if (num_output <= 4) {
      constexpr int kW = 4;
      ConvertNormalizeSmallKernel<kW><<<Blocks(num_row, kRowBlockSize / kW), kRowBlockSize, 0, stream>>>(
          out, num_row, num_output, avg_div);
    } else if (num_output <= 8) {
      constexpr int kW = 8;
      ConvertNormalizeSmallKernel<kW><<<Blocks(num_row, kRowBlockSize / kW), kRowBlockSize, 0, stream>>>(
          out, num_row, num_output, avg_div);
    } else if (num_output <= 16) {
      constexpr int kW = 16;
      ConvertNormalizeSmallKernel<kW><<<Blocks(num_row, kRowBlockSize / kW), kRowBlockSize, 0, stream>>>(
          out, num_row, num_output, avg_div);
    } else if (num_output <= 32) {
      constexpr int kW = 32;
      ConvertNormalizeSmallKernel<kW><<<Blocks(num_row, kRowBlockSize / kW), kRowBlockSize, 0, stream>>>(
          out, num_row, num_output, avg_div);
    } else {
      constexpr int kWarpsPerBlock = kRowBlockSize / 32;
      ConvertNormalizeLargeKernel<<<Blocks(num_row, kWarpsPerBlock), kRowBlockSize, 0, stream>>>(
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

size_t ContribScratchWarpBytes(int max_depth) {
  const int64_t path_len = static_cast<int64_t>(max_depth + 1) * (max_depth + 2) / 2;
  const int64_t stack_len = static_cast<int64_t>(max_depth) + 1;
  return static_cast<size_t>(32) * (20 * static_cast<size_t>(path_len) + 28 * static_cast<size_t>(stack_len));
}

namespace {

template <typename TIn, typename TThr, bool HAS_CAT, bool USE_SMEM_PATH, bool STAGE_ROW, bool STAGE_PHI>
void LaunchContribTyped(const DeviceForestView<TThr>& forest, const DeviceRows<TIn>& rows, int tree_begin,
                        int num_iteration, int num_tree_per_iteration, int num_feature, const ContribPlan& plan,
                        double* out, void* scratch, int64_t path_len, int stack_len, cudaStream_t stream) {
  auto kernel = PredictContribKernel<TIn, TThr, HAS_CAT, USE_SMEM_PATH, STAGE_ROW, STAGE_PHI>;
  if (plan.shared_bytes > (size_t(48) << 10)) {
    CUDASUCCESS_OR_FATAL(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                              static_cast<int>(plan.shared_bytes)));
  }
  const dim3 grid(Blocks(rows.num_row, plan.block_threads), num_tree_per_iteration);
  kernel<<<grid, plan.block_threads, plan.shared_bytes, stream>>>(
      forest, rows, tree_begin, num_iteration, num_tree_per_iteration, num_feature, out, scratch, path_len, stack_len);
}

template <typename TIn, typename TThr, bool HAS_CAT, bool USE_SMEM_PATH>
void DispatchContribStage(const DeviceForestView<TThr>& forest, const DeviceRows<TIn>& rows, int tree_begin,
                          int num_iteration, int num_tree_per_iteration, int num_feature, const ContribPlan& plan,
                          double* out, void* scratch, int64_t path_len, int stack_len, cudaStream_t stream) {
  if (plan.stage_rows) {
    if (plan.stage_phi) {
      LaunchContribTyped<TIn, TThr, HAS_CAT, USE_SMEM_PATH, true, true>(
          forest, rows, tree_begin, num_iteration, num_tree_per_iteration, num_feature, plan, out, scratch, path_len,
          stack_len, stream);
    } else {
      LaunchContribTyped<TIn, TThr, HAS_CAT, USE_SMEM_PATH, true, false>(
          forest, rows, tree_begin, num_iteration, num_tree_per_iteration, num_feature, plan, out, scratch, path_len,
          stack_len, stream);
    }
  } else {
    if (plan.stage_phi) {
      LaunchContribTyped<TIn, TThr, HAS_CAT, USE_SMEM_PATH, false, true>(
          forest, rows, tree_begin, num_iteration, num_tree_per_iteration, num_feature, plan, out, scratch, path_len,
          stack_len, stream);
    } else {
      LaunchContribTyped<TIn, TThr, HAS_CAT, USE_SMEM_PATH, false, false>(
          forest, rows, tree_begin, num_iteration, num_tree_per_iteration, num_feature, plan, out, scratch, path_len,
          stack_len, stream);
    }
  }
}

template <typename TIn, typename TThr, bool HAS_CAT, bool STAGE_ROW, bool STAGE_PHI>
void LaunchContribWarpTyped(const DeviceForestView<TThr>& forest, const DeviceRows<TIn>& rows, int tree_begin,
                            int num_iteration, int num_tree_per_iteration, int num_feature, const ContribPlan& plan,
                            double* out, int path_len, int stack_len, cudaStream_t stream) {
  auto kernel = PredictContribWarpKernel<TIn, TThr, HAS_CAT, STAGE_ROW, STAGE_PHI>;
  if (plan.shared_bytes > (size_t(48) << 10)) {
    CUDASUCCESS_OR_FATAL(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                              static_cast<int>(plan.shared_bytes)));
  }
  const unsigned int grid_x = static_cast<unsigned int>(std::min<int64_t>(rows.num_row, int64_t(1) << 30));
  const dim3 grid(grid_x, num_tree_per_iteration);
  kernel<<<grid, 32, plan.shared_bytes, stream>>>(
      forest, rows, tree_begin, num_iteration, num_tree_per_iteration, num_feature, out, path_len, stack_len);
}

template <typename TIn, typename TThr, bool HAS_CAT>
void DispatchContribWarpStage(const DeviceForestView<TThr>& forest, const DeviceRows<TIn>& rows, int tree_begin,
                              int num_iteration, int num_tree_per_iteration, int num_feature, const ContribPlan& plan,
                              double* out, int path_len, int stack_len, cudaStream_t stream) {
  if (plan.stage_rows) {
    if (plan.stage_phi) {
      LaunchContribWarpTyped<TIn, TThr, HAS_CAT, true, true>(
          forest, rows, tree_begin, num_iteration, num_tree_per_iteration, num_feature, plan, out, path_len,
          stack_len, stream);
    } else {
      LaunchContribWarpTyped<TIn, TThr, HAS_CAT, true, false>(
          forest, rows, tree_begin, num_iteration, num_tree_per_iteration, num_feature, plan, out, path_len,
          stack_len, stream);
    }
  } else {
    if (plan.stage_phi) {
      LaunchContribWarpTyped<TIn, TThr, HAS_CAT, false, true>(
          forest, rows, tree_begin, num_iteration, num_tree_per_iteration, num_feature, plan, out, path_len,
          stack_len, stream);
    } else {
      LaunchContribWarpTyped<TIn, TThr, HAS_CAT, false, false>(
          forest, rows, tree_begin, num_iteration, num_tree_per_iteration, num_feature, plan, out, path_len,
          stack_len, stream);
    }
  }
}

}  // namespace

template <typename TIn, typename TThr>
void LaunchPredictContribKernel(const DeviceForestView<TThr>& forest, const DeviceRows<TIn>& rows, int tree_begin,
                                int num_iteration, int num_tree_per_iteration, int num_feature,
                                const ContribPlan& plan, double* out, void* scratch, cudaStream_t stream) {
  if (rows.num_row == 0) {
    return;
  }
  EnsureShapFracTableOnDevice(stream);
  const int64_t path_len = static_cast<int64_t>(forest.max_depth + 1) * (forest.max_depth + 2) / 2;
  const int stack_len = forest.max_depth + 1;
  if (plan.warp_coop) {
    if (forest.has_categorical) {
      DispatchContribWarpStage<TIn, TThr, true>(forest, rows, tree_begin, num_iteration, num_tree_per_iteration,
                                                num_feature, plan, out, static_cast<int>(path_len), stack_len, stream);
    } else {
      DispatchContribWarpStage<TIn, TThr, false>(forest, rows, tree_begin, num_iteration, num_tree_per_iteration,
                                                 num_feature, plan, out, static_cast<int>(path_len), stack_len, stream);
    }
  } else if (forest.has_categorical) {
    if (plan.smem_path) {
      DispatchContribStage<TIn, TThr, true, true>(forest, rows, tree_begin, num_iteration, num_tree_per_iteration,
                                                  num_feature, plan, out, scratch, path_len, stack_len, stream);
    } else {
      DispatchContribStage<TIn, TThr, true, false>(forest, rows, tree_begin, num_iteration, num_tree_per_iteration,
                                                   num_feature, plan, out, scratch, path_len, stack_len, stream);
    }
  } else {
    if (plan.smem_path) {
      DispatchContribStage<TIn, TThr, false, true>(forest, rows, tree_begin, num_iteration, num_tree_per_iteration,
                                                   num_feature, plan, out, scratch, path_len, stack_len, stream);
    } else {
      DispatchContribStage<TIn, TThr, false, false>(forest, rows, tree_begin, num_iteration, num_tree_per_iteration,
                                                    num_feature, plan, out, scratch, path_len, stack_len, stream);
    }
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
                                                       int, int, int, const ContribPlan&, double*, void*, cudaStream_t);
template void LaunchPredictContribKernel<double, double>(const DeviceForestView<double>&, const DeviceRows<double>&,
                                                         int, int, int, int, const ContribPlan&, double*, void*,
                                                         cudaStream_t);
template void LaunchPredictLeafKernel<float, float>(const DeviceForestView<float>&, const DeviceRows<float>&, int, int,
                                                    const LeafPlan&, int32_t*, cudaStream_t);
template void LaunchPredictLeafKernel<double, double>(const DeviceForestView<double>&, const DeviceRows<double>&, int,
                                                      int, const LeafPlan&, int32_t*, cudaStream_t);

}  // namespace Falcata

#endif  // USE_CUDA
