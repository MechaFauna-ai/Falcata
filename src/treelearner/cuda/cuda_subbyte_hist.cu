/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifdef USE_CUDA

#include "cuda_subbyte_hist.hpp"

#include <Falcata/cuda/cuda_column_data.hpp>
#include <Falcata/cuda/cuda_utils.hu>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "cuda_histogram_constructor.hpp"
#include "cuda_nonquant_fixed.cuh"

namespace Falcata {

namespace {

constexpr int kSBThreads = 256;
constexpr int kSBWarps = kSBThreads / 32;

inline bool UseGPUBit1Popcount() {
  static const bool enabled = []() {
    const char* env = std::getenv("FALCATA_BIT1_POPCOUNT");
    return env != nullptr && std::strcmp(env, "1") == 0;
  }();
  return enabled;
}

template <typename T>
__device__ __forceinline__ T WarpReduceSum(T v) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ __forceinline__ int64_t WarpReduceSumI64(int64_t v) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ __forceinline__ void WriteQuantBin(
    hist_t* hist_in_leaf, uint32_t bin_pos, bool use_16bit, int64_t sg, int64_t sh) {
  if (sg == 0 && sh == 0) {
    return;
  }
  if (use_16bit) {
    int32_t* h16 = reinterpret_cast<int32_t*>(hist_in_leaf);
    const int32_t packed = static_cast<int32_t>((static_cast<uint32_t>(static_cast<int16_t>(sg)) << 16) |
                                                (static_cast<uint32_t>(sh) & 0xffffu));
    atomicAdd(h16 + bin_pos, packed);
  } else {
    atomic_add_long_t* h64 = reinterpret_cast<atomic_add_long_t*>(hist_in_leaf);
    const uint64_t packed = (static_cast<uint64_t>(static_cast<uint32_t>(static_cast<int32_t>(sg))) << 32) |
                            static_cast<uint64_t>(static_cast<uint32_t>(static_cast<int32_t>(sh)));
    atomicAdd(h64 + bin_pos, static_cast<atomic_add_long_t>(packed));
  }
}

__device__ __forceinline__ void WriteNQFixedBin(
    hist_t* hist_in_leaf, uint32_t bin_pos, int64_t sg, int64_t sh) {
  if (sg == 0 && sh == 0) {
    return;
  }
  atomic_add_long_t* out = reinterpret_cast<atomic_add_long_t*>(hist_in_leaf);
  atomicAdd(out + static_cast<size_t>(bin_pos) * 2, static_cast<atomic_add_long_t>(sg));
  atomicAdd(out + static_cast<size_t>(bin_pos) * 2 + 1, static_cast<atomic_add_long_t>(sh));
}

__device__ __forceinline__ void WriteFloatBin(
    hist_t* hist_in_leaf, uint32_t bin_pos, bool fp32, double sg, double sh) {
  if (sg == 0.0 && sh == 0.0) {
    return;
  }
  if (fp32) {
    float* out = reinterpret_cast<float*>(hist_in_leaf);
    atomicAdd(out + static_cast<size_t>(bin_pos) * 2, static_cast<float>(sg));
    atomicAdd(out + static_cast<size_t>(bin_pos) * 2 + 1, static_cast<float>(sh));
  } else {
    double* out = reinterpret_cast<double*>(hist_in_leaf);
    atomicAdd(out + static_cast<size_t>(bin_pos) * 2, sg);
    atomicAdd(out + static_cast<size_t>(bin_pos) * 2 + 1, sh);
  }
}

// Unified device worker for one (leaf, column, row_block) tile.
// Supports 1-bit (bitmask/popcount + register-only), 2-bit (4-bin register-only),
// 4-bit, and 8-bit/16-bit/32-bit columns in mixed-width datasets with zero row-major copy.
template <int MODE>
// MODE: 0 = quantized int32(g<<16|h), 1 = nq_fixed int64, 2 = fp32/fp64 double accum
__device__ void SubByteConstructColumnInner(
    const CUDALeafSplitsStruct* leaf,
    bool use_16bit_hist,
    const uint8_t* col_ptr,
    uint8_t bit_type,
    uint32_t hist_base,
    uint32_t num_bin,
    data_size_t num_data,
    int block_row_idx,
    int num_row_blocks,
    bool use_bit1_popcount,
    bool hist_fp32,
    const score_t* cuda_gradients,
    const score_t* cuda_hessians,
    const int32_t* cuda_quant_gh,
    const longlong2* cuda_nq_fixed_gh,
    const int* cuda_nq_scale) {
  const data_size_t n_leaf = leaf->num_data_in_leaf;
  if (n_leaf <= 0 || col_ptr == nullptr) {
    return;
  }
  const data_size_t* indices = leaf->data_indices_in_leaf;
  const int32_t* leaf_gh = leaf->leaf_gh_in_leaf;
  const bool contiguous_root = (leaf->leaf_index == 0 && n_leaf == num_data);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;

  const data_size_t chunk = (n_leaf + num_row_blocks - 1) / num_row_blocks;
  const data_size_t r_start = static_cast<data_size_t>(block_row_idx) * chunk;
  const data_size_t r_end = min(n_leaf, r_start + chunk);
  if (r_start >= r_end) {
    return;
  }

  int nq_exp_g = 0;
  int nq_exp_h = 0;
  if constexpr (MODE == 1) {
    if (cuda_nq_fixed_gh == nullptr && cuda_nq_scale != nullptr) {
      nq_exp_g = cuda_nq_scale[0];
      nq_exp_h = cuda_nq_scale[1];
    }
  }

  auto load_gh_i64 = [&](data_size_t pos, data_size_t row, int64_t* og, int64_t* oh) {
    if constexpr (MODE == 0) {
      const int32_t gh = (leaf_gh != nullptr) ? __ldg(leaf_gh + pos) : __ldg(cuda_quant_gh + row);
      *og = static_cast<int64_t>(static_cast<int16_t>(gh >> 16));
      *oh = static_cast<int64_t>(gh & 0xffff);
    } else if constexpr (MODE == 1) {
      if (cuda_nq_fixed_gh != nullptr) {
        const longlong2 v = __ldg(cuda_nq_fixed_gh + row);
        *og = v.x;
        *oh = v.y;
      } else {
        *og = NonquantFixedAddend(static_cast<float>(__ldg(cuda_gradients + row)), nq_exp_g);
        *oh = NonquantFixedAddend(static_cast<float>(__ldg(cuda_hessians + row)), nq_exp_h);
      }
    }
  };

  auto load_gh_f64 = [&](data_size_t row, double* og, double* oh) {
    *og = static_cast<double>(__ldg(cuda_gradients + row));
    *oh = static_cast<double>(__ldg(cuda_hessians + row));
  };

  // =========================================================================
  // Fast Path 1: 1-bit column (kBit1ColumnBitType) — ZERO SMEM atomics!
  // =========================================================================
  if (bit_type == kBit1ColumnBitType) {
    if constexpr (MODE == 0 || MODE == 1) {
      int64_t g0 = 0, h0 = 0, g1 = 0, h1 = 0;
      if (contiguous_root && use_bit1_popcount) {
        // Align to 32-row (4-byte) words for coalesced uint32_t loads (32 rows/load!).
        const data_size_t w_start = (r_start + 31) >> 5;
        const data_size_t w_end = r_end >> 5;
        const data_size_t pre_end = min(r_end, w_start << 5);
        for (data_size_t r = r_start + tid; r < pre_end; r += kSBThreads) {
          int64_t gv, hv;
          load_gh_i64(r, r, &gv, &hv);
          const uint32_t b = (col_ptr[r >> 3] >> (r & 7)) & 1u;
          if (b == 0u) {
            g0 += gv;
            h0 += hv;
          } else {
            g1 += gv;
            h1 += hv;
          }
        }
        const uint32_t* words = reinterpret_cast<const uint32_t*>(col_ptr);
        for (data_size_t widx = w_start + tid; widx < w_end; widx += kSBThreads) {
          const uint32_t w = __ldg(words + widx);
          const data_size_t base = widx << 5;
          if (w == 0u) {
            #pragma unroll 4
            for (int bit = 0; bit < 32; ++bit) {
              int64_t gv, hv;
              load_gh_i64(base + bit, base + bit, &gv, &hv);
              g0 += gv;
              h0 += hv;
            }
          } else if (w == 0xffffffffu) {
            #pragma unroll 4
            for (int bit = 0; bit < 32; ++bit) {
              int64_t gv, hv;
              load_gh_i64(base + bit, base + bit, &gv, &hv);
              g1 += gv;
              h1 += hv;
            }
          } else {
            const int pop = __popc(w);
            if (pop <= 8) {
              // Sparse 1s (k-mers, Morgan fingerprints): sum all 32 into g0, subtract sparse 1s!
              // Exact integer arithmetic: (sum_all - sum_1) == sum_0 bit-for-bit!
              int64_t ta = 0, ha = 0;
              #pragma unroll 4
              for (int bit = 0; bit < 32; ++bit) {
                int64_t gv, hv;
                load_gh_i64(base + bit, base + bit, &gv, &hv);
                ta += gv;
                ha += hv;
              }
              int64_t t1 = 0, h_1 = 0;
              uint32_t m = w;
              while (m != 0u) {
                const int bit = __ffs(static_cast<int>(m)) - 1;
                int64_t gv, hv;
                load_gh_i64(base + bit, base + bit, &gv, &hv);
                t1 += gv;
                h_1 += hv;
                m &= m - 1u;
              }
              g1 += t1;
              h1 += h_1;
              g0 += (ta - t1);
              h0 += (ha - h_1);
            } else {
              #pragma unroll 4
              for (int bit = 0; bit < 32; ++bit) {
                int64_t gv, hv;
                load_gh_i64(base + bit, base + bit, &gv, &hv);
                const int64_t m1 = -static_cast<int64_t>((w >> bit) & 1u);
                const int64_t m0 = ~m1;
                g1 += gv & m1;
                h1 += hv & m1;
                g0 += gv & m0;
                h0 += hv & m0;
              }
            }
          }
        }
        const data_size_t post_start = max(pre_end, w_end << 5);
        for (data_size_t r = post_start + tid; r < r_end; r += kSBThreads) {
          int64_t gv, hv;
          load_gh_i64(r, r, &gv, &hv);
          const uint32_t b = (col_ptr[r >> 3] >> (r & 7)) & 1u;
          if (b == 0u) {
            g0 += gv;
            h0 += hv;
          } else {
            g1 += gv;
            h1 += hv;
          }
        }
      } else {
        for (data_size_t pos = r_start + tid; pos < r_end; pos += kSBThreads) {
          const data_size_t r = contiguous_root ? pos : __ldg(indices + pos);
          int64_t gv, hv;
          load_gh_i64(pos, r, &gv, &hv);
          const uint32_t b = (__ldg(col_ptr + (r >> 3)) >> (r & 7)) & 1u;
          const int64_t m1 = -static_cast<int64_t>(b);
          const int64_t m0 = ~m1;
          g1 += gv & m1;
          h1 += hv & m1;
          g0 += gv & m0;
          h0 += hv & m0;
        }
      }
      g0 = WarpReduceSumI64(g0);
      h0 = WarpReduceSumI64(h0);
      g1 = WarpReduceSumI64(g1);
      h1 = WarpReduceSumI64(h1);
      __shared__ int64_t s_red[4][kSBWarps];
      if (lane == 0) {
        s_red[0][warp] = g0;
        s_red[1][warp] = h0;
        s_red[2][warp] = g1;
        s_red[3][warp] = h1;
      }
      __syncthreads();
      if (tid < 2 && static_cast<uint32_t>(tid) < num_bin) {
        int64_t sg = 0, sh = 0;
        #pragma unroll
        for (int w = 0; w < kSBWarps; ++w) {
          sg += s_red[tid * 2][w];
          sh += s_red[tid * 2 + 1][w];
        }
        if constexpr (MODE == 0) {
          WriteQuantBin(leaf->hist_in_leaf, hist_base + static_cast<uint32_t>(tid), use_16bit_hist, sg, sh);
        } else {
          WriteNQFixedBin(leaf->hist_in_leaf, hist_base + static_cast<uint32_t>(tid), sg, sh);
        }
      }
    } else {
      double g0 = 0.0, h0 = 0.0, g1 = 0.0, h1 = 0.0;
      if (contiguous_root && use_bit1_popcount) {
        const data_size_t w_start = (r_start + 31) >> 5;
        const data_size_t w_end = r_end >> 5;
        const data_size_t pre_end = min(r_end, w_start << 5);
        for (data_size_t r = r_start + tid; r < pre_end; r += kSBThreads) {
          double gv, hv;
          load_gh_f64(r, &gv, &hv);
          if (((col_ptr[r >> 3] >> (r & 7)) & 1u) == 0u) {
            g0 += gv;
            h0 += hv;
          } else {
            g1 += gv;
            h1 += hv;
          }
        }
        const uint32_t* words = reinterpret_cast<const uint32_t*>(col_ptr);
        for (data_size_t widx = w_start + tid; widx < w_end; widx += kSBThreads) {
          const uint32_t w = __ldg(words + widx);
          const data_size_t base = widx << 5;
          if (w == 0u) {
            for (int bit = 0; bit < 32; ++bit) {
              double gv, hv;
              load_gh_f64(base + bit, &gv, &hv);
              g0 += gv;
              h0 += hv;
            }
          } else if (w == 0xffffffffu) {
            for (int bit = 0; bit < 32; ++bit) {
              double gv, hv;
              load_gh_f64(base + bit, &gv, &hv);
              g1 += gv;
              h1 += hv;
            }
          } else {
            for (int bit = 0; bit < 32; ++bit) {
              double gv, hv;
              load_gh_f64(base + bit, &gv, &hv);
              if (((w >> bit) & 1u) == 0u) {
                g0 += gv;
                h0 += hv;
              } else {
                g1 += gv;
                h1 += hv;
              }
            }
          }
        }
        const data_size_t post_start = max(pre_end, w_end << 5);
        for (data_size_t r = post_start + tid; r < r_end; r += kSBThreads) {
          double gv, hv;
          load_gh_f64(r, &gv, &hv);
          if (((col_ptr[r >> 3] >> (r & 7)) & 1u) == 0u) {
            g0 += gv;
            h0 += hv;
          } else {
            g1 += gv;
            h1 += hv;
          }
        }
      } else {
        for (data_size_t pos = r_start + tid; pos < r_end; pos += kSBThreads) {
          const data_size_t r = contiguous_root ? pos : __ldg(indices + pos);
          double gv, hv;
          load_gh_f64(r, &gv, &hv);
          if (((__ldg(col_ptr + (r >> 3)) >> (r & 7)) & 1u) == 0u) {
            g0 += gv;
            h0 += hv;
          } else {
            g1 += gv;
            h1 += hv;
          }
        }
      }
      g0 = WarpReduceSum(g0);
      h0 = WarpReduceSum(h0);
      g1 = WarpReduceSum(g1);
      h1 = WarpReduceSum(h1);
      __shared__ double s_red[4][kSBWarps];
      if (lane == 0) {
        s_red[0][warp] = g0;
        s_red[1][warp] = h0;
        s_red[2][warp] = g1;
        s_red[3][warp] = h1;
      }
      __syncthreads();
      if (tid < 2 && static_cast<uint32_t>(tid) < num_bin) {
        double sg = 0.0, sh = 0.0;
        #pragma unroll
        for (int w = 0; w < kSBWarps; ++w) {
          sg += s_red[tid * 2][w];
          sh += s_red[tid * 2 + 1][w];
        }
        WriteFloatBin(leaf->hist_in_leaf, hist_base + static_cast<uint32_t>(tid), hist_fp32, sg, sh);
      }
    }
    return;
  }

  // =========================================================================
  // Fast Path 2: 2-bit column (kBit2ColumnBitType) — 4 register bins, ZERO SMEM atomics!
  // =========================================================================
  if (bit_type == kBit2ColumnBitType) {
    if constexpr (MODE == 0 || MODE == 1) {
      int64_t g[4] = {0, 0, 0, 0};
      int64_t h[4] = {0, 0, 0, 0};
      if (contiguous_root) {
        // 16 rows per uint32_t load (4x less DRAM traffic than 8-bit!).
        const data_size_t w_start = (r_start + 15) >> 4;
        const data_size_t w_end = r_end >> 4;
        const data_size_t pre_end = min(r_end, w_start << 4);
        for (data_size_t r = r_start + tid; r < pre_end; r += kSBThreads) {
          int64_t gv, hv;
          load_gh_i64(r, r, &gv, &hv);
          const uint32_t b = (col_ptr[r >> 2] >> ((r & 3) << 1)) & 3u;
          g[b] += gv;
          h[b] += hv;
        }
        const uint32_t* words = reinterpret_cast<const uint32_t*>(col_ptr);
        for (data_size_t widx = w_start + tid; widx < w_end; widx += kSBThreads) {
          const uint32_t w = __ldg(words + widx);
          const data_size_t base = widx << 4;
          #pragma unroll 4
          for (int k = 0; k < 16; ++k) {
            int64_t gv, hv;
            load_gh_i64(base + k, base + k, &gv, &hv);
            const uint32_t b = (w >> (k << 1)) & 3u;
            g[b] += gv;
            h[b] += hv;
          }
        }
        const data_size_t post_start = max(pre_end, w_end << 4);
        for (data_size_t r = post_start + tid; r < r_end; r += kSBThreads) {
          int64_t gv, hv;
          load_gh_i64(r, r, &gv, &hv);
          const uint32_t b = (col_ptr[r >> 2] >> ((r & 3) << 1)) & 3u;
          g[b] += gv;
          h[b] += hv;
        }
      } else {
        for (data_size_t pos = r_start + tid; pos < r_end; pos += kSBThreads) {
          const data_size_t r = __ldg(indices + pos);
          int64_t gv, hv;
          load_gh_i64(pos, r, &gv, &hv);
          const uint32_t b = (__ldg(col_ptr + (r >> 2)) >> ((r & 3) << 1)) & 3u;
          g[b] += gv;
          h[b] += hv;
        }
      }
      __shared__ int64_t s_red[8][kSBWarps];
      #pragma unroll
      for (int b = 0; b < 4; ++b) {
        const int64_t rg = WarpReduceSumI64(g[b]);
        const int64_t rh = WarpReduceSumI64(h[b]);
        if (lane == 0) {
          s_red[b * 2][warp] = rg;
          s_red[b * 2 + 1][warp] = rh;
        }
      }
      __syncthreads();
      if (tid < 4 && static_cast<uint32_t>(tid) < num_bin) {
        int64_t sg = 0, sh = 0;
        #pragma unroll
        for (int w = 0; w < kSBWarps; ++w) {
          sg += s_red[tid * 2][w];
          sh += s_red[tid * 2 + 1][w];
        }
        if constexpr (MODE == 0) {
          WriteQuantBin(leaf->hist_in_leaf, hist_base + static_cast<uint32_t>(tid), use_16bit_hist, sg, sh);
        } else {
          WriteNQFixedBin(leaf->hist_in_leaf, hist_base + static_cast<uint32_t>(tid), sg, sh);
        }
      }
    } else {
      double g[4] = {0.0, 0.0, 0.0, 0.0};
      double h[4] = {0.0, 0.0, 0.0, 0.0};
      for (data_size_t pos = r_start + tid; pos < r_end; pos += kSBThreads) {
        const data_size_t r = contiguous_root ? pos : __ldg(indices + pos);
        double gv, hv;
        load_gh_f64(r, &gv, &hv);
        const uint32_t b = (__ldg(col_ptr + (r >> 2)) >> ((r & 3) << 1)) & 3u;
        g[b] += gv;
        h[b] += hv;
      }
      __shared__ double s_red[8][kSBWarps];
      #pragma unroll
      for (int b = 0; b < 4; ++b) {
        const double rg = WarpReduceSum(g[b]);
        const double rh = WarpReduceSum(h[b]);
        if (lane == 0) {
          s_red[b * 2][warp] = rg;
          s_red[b * 2 + 1][warp] = rh;
        }
      }
      __syncthreads();
      if (tid < 4 && static_cast<uint32_t>(tid) < num_bin) {
        double sg = 0.0, sh = 0.0;
        #pragma unroll
        for (int w = 0; w < kSBWarps; ++w) {
          sg += s_red[tid * 2][w];
          sh += s_red[tid * 2 + 1][w];
        }
        WriteFloatBin(leaf->hist_in_leaf, hist_base + static_cast<uint32_t>(tid), hist_fp32, sg, sh);
      }
    }
    return;
  }

  // =========================================================================
  // General Path: 4-bit (kNibbleColumnBitType) and 8/16/32-bit columns in mixed datasets.
  // Uses 256-bin shared histogram when num_bin <= 256, else direct global atomics.
  // =========================================================================
  if (num_bin <= 256u) {
    if constexpr (MODE == 0 || MODE == 1) {
      using cuda_ull_t = unsigned long long;  // NOLINT(runtime/int)
      __shared__ cuda_ull_t s_g[256];
      __shared__ cuda_ull_t s_h[256];
      s_g[tid] = 0ULL;
      s_h[tid] = 0ULL;
      __syncthreads();
      for (data_size_t pos = r_start + tid; pos < r_end; pos += kSBThreads) {
        const data_size_t r = contiguous_root ? pos : __ldg(indices + pos);
        uint32_t b = 0u;
        if (bit_type == kNibbleColumnBitType) {
          b = (__ldg(col_ptr + (r >> 1)) >> ((r & 1) << 2)) & 0xfu;
        } else if (bit_type == 8u) {
          b = static_cast<uint32_t>(__ldg(col_ptr + r));
        } else if (bit_type == 16u) {
          b = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(col_ptr) + r));
        } else {
          b = __ldg(reinterpret_cast<const uint32_t*>(col_ptr) + r);
        }
        int64_t gv, hv;
        load_gh_i64(pos, r, &gv, &hv);
        atomicAdd(&s_g[b], static_cast<cuda_ull_t>(gv));
        atomicAdd(&s_h[b], static_cast<cuda_ull_t>(hv));
      }
      __syncthreads();
      if (static_cast<uint32_t>(tid) < num_bin) {
        const int64_t sg = static_cast<int64_t>(s_g[tid]);
        const int64_t sh = static_cast<int64_t>(s_h[tid]);
        if constexpr (MODE == 0) {
          WriteQuantBin(leaf->hist_in_leaf, hist_base + static_cast<uint32_t>(tid), use_16bit_hist, sg, sh);
        } else {
          WriteNQFixedBin(leaf->hist_in_leaf, hist_base + static_cast<uint32_t>(tid), sg, sh);
        }
      }
    } else {
      __shared__ double s_g[256];
      __shared__ double s_h[256];
      s_g[tid] = 0.0;
      s_h[tid] = 0.0;
      __syncthreads();
      for (data_size_t pos = r_start + tid; pos < r_end; pos += kSBThreads) {
        const data_size_t r = contiguous_root ? pos : __ldg(indices + pos);
        uint32_t b = 0u;
        if (bit_type == kNibbleColumnBitType) {
          b = (__ldg(col_ptr + (r >> 1)) >> ((r & 1) << 2)) & 0xfu;
        } else if (bit_type == 8u) {
          b = static_cast<uint32_t>(__ldg(col_ptr + r));
        } else if (bit_type == 16u) {
          b = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(col_ptr) + r));
        } else {
          b = __ldg(reinterpret_cast<const uint32_t*>(col_ptr) + r);
        }
        double gv, hv;
        load_gh_f64(r, &gv, &hv);
        atomicAdd(&s_g[b], gv);
        atomicAdd(&s_h[b], hv);
      }
      __syncthreads();
      if (static_cast<uint32_t>(tid) < num_bin) {
        WriteFloatBin(leaf->hist_in_leaf, hist_base + static_cast<uint32_t>(tid), hist_fp32, s_g[tid], s_h[tid]);
      }
    }
  } else {
    // High-cardinality (>256 bin) column inside a mixed dataset: direct global atomics.
    for (data_size_t pos = r_start + tid; pos < r_end; pos += kSBThreads) {
      const data_size_t r = contiguous_root ? pos : __ldg(indices + pos);
      uint32_t b = 0u;
      if (bit_type == 16u) {
        b = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(col_ptr) + r));
      } else {
        b = __ldg(reinterpret_cast<const uint32_t*>(col_ptr) + r);
      }
      if constexpr (MODE == 0 || MODE == 1) {
        int64_t gv, hv;
        load_gh_i64(pos, r, &gv, &hv);
        if constexpr (MODE == 0) {
          WriteQuantBin(leaf->hist_in_leaf, hist_base + b, use_16bit_hist, gv, hv);
        } else {
          WriteNQFixedBin(leaf->hist_in_leaf, hist_base + b, gv, hv);
        }
      } else {
        double gv, hv;
        load_gh_f64(r, &gv, &hv);
        WriteFloatBin(leaf->hist_in_leaf, hist_base + b, hist_fp32, gv, hv);
      }
    }
  }
}

template <int MODE>
__global__ void SubByteConstructLeafKernel(
    const CUDALeafSplitsStruct* leaf,
    bool use_16bit_hist,
    const uint8_t* const* col_ptrs,
    const uint8_t* col_bit_types,
    const uint32_t* col_hist_offsets,
    const uint32_t* col_num_bins,
    const int8_t* col_used_bytree,
    int num_columns,
    data_size_t num_data,
    bool use_bit1_popcount,
    bool hist_fp32,
    const score_t* cuda_gradients,
    const score_t* cuda_hessians,
    const int32_t* cuda_quant_gh,
    const longlong2* cuda_nq_fixed_gh,
    const int* cuda_nq_scale) {
  const int col = static_cast<int>(blockIdx.x);
  if (col >= num_columns) return;
  if (col_used_bytree != nullptr && col_used_bytree[col] == 0) return;
  SubByteConstructColumnInner<MODE>(
      leaf, use_16bit_hist, col_ptrs[col], col_bit_types[col],
      col_hist_offsets[col], col_num_bins[col], num_data,
      static_cast<int>(blockIdx.y), static_cast<int>(gridDim.y),
      use_bit1_popcount, hist_fp32, cuda_gradients, cuda_hessians,
      cuda_quant_gh, cuda_nq_fixed_gh, cuda_nq_scale);
}

template <int MODE>
__global__ void SubByteConstructBatchedKernel(
    const CUDAHybridPairDescriptor* pair_descs,
    int num_pairs,
    const uint8_t* const* col_ptrs,
    const uint8_t* col_bit_types,
    const uint32_t* col_hist_offsets,
    const uint32_t* col_num_bins,
    const int8_t* col_used_bytree,
    int num_columns,
    data_size_t num_data,
    data_size_t min_data_in_leaf,
    double min_sum_hessian_in_leaf,
    bool use_bit1_popcount,
    bool hist_fp32,
    const score_t* cuda_gradients,
    const score_t* cuda_hessians,
    const int32_t* cuda_quant_gh,
    const longlong2* cuda_nq_fixed_gh,
    const int* cuda_nq_scale) {
  const int col = static_cast<int>(blockIdx.x);
  const int pair_idx = static_cast<int>(blockIdx.z);
  if (col >= num_columns || pair_idx >= num_pairs) return;
  if (col_used_bytree != nullptr && col_used_bytree[col] == 0) return;
  const CUDAHybridPairDescriptor* desc = pair_descs + pair_idx;
  if (!desc->construct_valid) return;
  const CUDALeafSplitsStruct* smaller = desc->smaller_struct;
  const data_size_t n_small = desc->num_data_in_smaller_leaf > 0
      ? desc->num_data_in_smaller_leaf : smaller->num_data_in_leaf;
  const double h_small = smaller->sum_of_hessians;
  const CUDALeafSplitsStruct* larger = desc->larger_struct;
  const bool has_larger = larger->leaf_index >= 0;
  const data_size_t n_large = has_larger
      ? (desc->num_data_in_larger_leaf > 0 ? desc->num_data_in_larger_leaf : larger->num_data_in_leaf) : 0;
  const double h_large = has_larger ? larger->sum_of_hessians : 0.0;
  if ((n_small <= min_data_in_leaf || h_small <= min_sum_hessian_in_leaf) &&
      (n_large <= min_data_in_leaf || h_large <= min_sum_hessian_in_leaf)) {
    return;
  }
  const bool use_16bit = (desc->smaller_num_bits <= 16);
  SubByteConstructColumnInner<MODE>(
      smaller, use_16bit, col_ptrs[col], col_bit_types[col],
      col_hist_offsets[col], col_num_bins[col], num_data,
      static_cast<int>(blockIdx.y), static_cast<int>(gridDim.y),
      use_bit1_popcount, hist_fp32, cuda_gradients, cuda_hessians,
      cuda_quant_gh, cuda_nq_fixed_gh, cuda_nq_scale);
}

int ComputeRowBlocks(data_size_t n_rows, int num_columns, int num_pairs) {
  if (n_rows <= 0) return 1;
  // Target ~512+ active blocks to saturate wide GPUs while keeping work per block >= 4096 rows.
  const int base_blocks = std::max(1, num_columns * std::max(1, num_pairs));
  const int target_per_col = std::max(1, (1024 + base_blocks - 1) / base_blocks);
  const int max_by_rows = std::max(1, static_cast<int>((n_rows + 4095) / 4096));
  return std::min(64, std::min(target_per_col, max_by_rows));
}

}  // namespace

void LaunchSubByteConstructLeaf(
    const SubByteHistLaunchArgs& args,
    const CUDALeafSplitsStruct* leaf_splits,
    data_size_t num_data_in_leaf,
    uint8_t num_bits_in_hist) {
  if (args.num_columns <= 0 || num_data_in_leaf <= 0) return;
  const int row_blocks = ComputeRowBlocks(num_data_in_leaf, args.num_columns, 1);
  const dim3 grid(static_cast<uint32_t>(args.num_columns), static_cast<uint32_t>(row_blocks), 1u);
  const bool use_16 = (num_bits_in_hist <= 16);
  const bool use_pop = UseGPUBit1Popcount();
  if (args.use_quantized_grad) {
    SubByteConstructLeafKernel<0><<<grid, kSBThreads, 0, args.stream>>>(
        leaf_splits, use_16, args.col_ptrs, args.col_bit_types,
        args.col_hist_offsets, args.col_num_bins, args.col_used_bytree,
        args.num_columns, args.num_data, use_pop, args.hist_fp32,
        args.cuda_gradients, args.cuda_hessians, args.cuda_quant_gh,
        args.cuda_nq_fixed_gh, args.cuda_nq_scale);
  } else if (args.nq_fixed) {
    SubByteConstructLeafKernel<1><<<grid, kSBThreads, 0, args.stream>>>(
        leaf_splits, false, args.col_ptrs, args.col_bit_types,
        args.col_hist_offsets, args.col_num_bins, args.col_used_bytree,
        args.num_columns, args.num_data, use_pop, args.hist_fp32,
        args.cuda_gradients, args.cuda_hessians, args.cuda_quant_gh,
        args.cuda_nq_fixed_gh, args.cuda_nq_scale);
  } else {
    SubByteConstructLeafKernel<2><<<grid, kSBThreads, 0, args.stream>>>(
        leaf_splits, false, args.col_ptrs, args.col_bit_types,
        args.col_hist_offsets, args.col_num_bins, args.col_used_bytree,
        args.num_columns, args.num_data, use_pop, args.hist_fp32,
        args.cuda_gradients, args.cuda_hessians, args.cuda_quant_gh,
        args.cuda_nq_fixed_gh, args.cuda_nq_scale);
  }
  CUDASUCCESS_OR_FATAL(cudaPeekAtLastError());
}

void LaunchSubByteConstructBatched(
    const SubByteHistLaunchArgs& args,
    const CUDAHybridPairDescriptor* pair_descs,
    int num_pairs,
    data_size_t max_num_data_in_smaller_leaf) {
  if (args.num_columns <= 0 || num_pairs <= 0) return;
  const data_size_t est_rows = max_num_data_in_smaller_leaf > 0 ? max_num_data_in_smaller_leaf : args.num_data;
  const int row_blocks = ComputeRowBlocks(est_rows, args.num_columns, num_pairs);
  const dim3 grid(static_cast<uint32_t>(args.num_columns),
                  static_cast<uint32_t>(row_blocks),
                  static_cast<uint32_t>(num_pairs));
  const bool use_pop = UseGPUBit1Popcount();
  if (args.use_quantized_grad) {
    SubByteConstructBatchedKernel<0><<<grid, kSBThreads, 0, args.stream>>>(
        pair_descs, num_pairs, args.col_ptrs, args.col_bit_types,
        args.col_hist_offsets, args.col_num_bins, args.col_used_bytree,
        args.num_columns, args.num_data, args.min_data_in_leaf, args.min_sum_hessian_in_leaf,
        use_pop, args.hist_fp32, args.cuda_gradients, args.cuda_hessians,
        args.cuda_quant_gh, args.cuda_nq_fixed_gh, args.cuda_nq_scale);
  } else if (args.nq_fixed) {
    SubByteConstructBatchedKernel<1><<<grid, kSBThreads, 0, args.stream>>>(
        pair_descs, num_pairs, args.col_ptrs, args.col_bit_types,
        args.col_hist_offsets, args.col_num_bins, args.col_used_bytree,
        args.num_columns, args.num_data, args.min_data_in_leaf, args.min_sum_hessian_in_leaf,
        use_pop, args.hist_fp32, args.cuda_gradients, args.cuda_hessians,
        args.cuda_quant_gh, args.cuda_nq_fixed_gh, args.cuda_nq_scale);
  } else {
    SubByteConstructBatchedKernel<2><<<grid, kSBThreads, 0, args.stream>>>(
        pair_descs, num_pairs, args.col_ptrs, args.col_bit_types,
        args.col_hist_offsets, args.col_num_bins, args.col_used_bytree,
        args.num_columns, args.num_data, args.min_data_in_leaf, args.min_sum_hessian_in_leaf,
        use_pop, args.hist_fp32, args.cuda_gradients, args.cuda_hessians,
        args.cuda_quant_gh, args.cuda_nq_fixed_gh, args.cuda_nq_scale);
  }
  CUDASUCCESS_OR_FATAL(cudaPeekAtLastError());
}

}  // namespace Falcata

#endif  // USE_CUDA
