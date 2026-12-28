/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 *
 * Apple Silicon Metal GPU backend for NeuralTabularModel (TabM-mini + PLR Periodic-Embedding
 * BatchEnsemble MLP training and inference).
 * Uses hardware Apple Silicon simdgroup_float8x8 tiled SGEMM, batched single-CB uploads,
 * GPU-Private parameters/activations, GPU-side validation loss reduction (zero per-epoch
 * row-sized host copies), in-place shared permutation shuffling, and dual-sigmoid binary
 * probability evaluation for exact high-confidence log-odds.
 */
#ifdef USE_METAL

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal_neural_tabular.hpp"

#include <Falcata/utils/log.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include "../../metal/metal_context.hpp"

namespace Falcata {

namespace {

constexpr int32_t kNTTileM = 32;
constexpr int32_t kNTTileN = 32;
constexpr size_t kNTMaxActivationBytes = 64ULL << 20;

struct alignas(16) NTGemmParams {
  int32_t M;
  int32_t N;
  int32_t K;
  int32_t pad0;
};
static_assert(sizeof(NTGemmParams) == 16, "NTGemmParams must be 16 bytes");

struct alignas(16) NTInputParams {
  int32_t B;
  int32_t row_offset;
  int32_t n_num;
  int32_t m_freq;
  int32_t n_na;
  int32_t n_cat;
  int32_t d_in;
  int32_t has_idx_map;
  float scale_num;
  int32_t pad0;
  int32_t pad1;
  int32_t pad2;
};
static_assert(sizeof(NTInputParams) == 48, "NTInputParams must be 48 bytes");

struct alignas(16) NTScaleParams {
  int32_t K;
  int32_t B;
  int32_t D;
  int32_t pad0;
};
static_assert(sizeof(NTScaleParams) == 16, "NTScaleParams must be 16 bytes");

struct alignas(16) NTRmsParams {
  uint64_t drop_seed;
  int32_t B;
  int32_t H;
  float drop_p;
  float keep_scale;
  uint32_t has_res;
  uint32_t save_train;
};
static_assert(sizeof(NTRmsParams) == 32, "NTRmsParams must be 32 bytes");

struct alignas(16) NTHeadParams {
  int32_t K;
  int32_t B;
  int32_t H;
  int32_t C;
  int32_t row_offset;
  int32_t task;
  int32_t pad0;
  int32_t pad1;
};
static_assert(sizeof(NTHeadParams) == 32, "NTHeadParams must be 32 bytes");

struct alignas(16) NTEvalLossParams {
  int32_t B;
  int32_t C;
  int32_t row_offset;
  int32_t task;
};
static_assert(sizeof(NTEvalLossParams) == 16, "NTEvalLossParams must be 16 bytes");

struct alignas(16) NTAdamParams {
  uint64_t n;
  float lr;
  float wd;
  float bc1;
  float bc2;
};
static_assert(sizeof(NTAdamParams) == 32, "NTAdamParams must be 32 bytes");

struct alignas(16) NTCountParams {
  uint64_t n;
  uint64_t pad0;
};
static_assert(sizeof(NTCountParams) == 16, "NTCountParams must be 16 bytes");

inline uint64_t SplitMix64HostNT(uint64_t* state) {
  uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

void CheckNTCmd(id<MTLCommandBuffer> cmd, const char* where) {
  if (cmd.status != MTLCommandBufferStatusCompleted) {
    const char* err = (cmd.error != nil && cmd.error.localizedDescription != nil)
                          ? [cmd.error.localizedDescription UTF8String]
                          : "unknown Metal execution error";
    Log::Fatal("Metal NeuralTabular (%s): command buffer failed: %s", where, err);
  }
}

static const char* const kNTMetalShaderSource = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant float kTwoPiNT = 6.28318530717958647692f;
constant float kRmsEpsNT = 1e-5f;
constant float kGradClipNormNT = 1.0f;

struct NTGemmParams {
  int M;
  int N;
  int K;
  int pad0;
};

struct NTInputParams {
  int B;
  int row_offset;
  int n_num;
  int m_freq;
  int n_na;
  int n_cat;
  int d_in;
  int has_idx_map;
  float scale_num;
  int pad0;
  int pad1;
  int pad2;
};

struct NTScaleParams {
  int K;
  int B;
  int D;
  int pad0;
};

struct NTRmsParams {
  ulong drop_seed;
  int B;
  int H;
  float drop_p;
  float keep_scale;
  uint has_res;
  uint save_train;
};

struct NTHeadParams {
  int K;
  int B;
  int H;
  int C;
  int row_offset;
  int task;
  int pad0;
  int pad1;
};

struct NTEvalLossParams {
  int B;
  int C;
  int row_offset;
  int task;
};

struct NTAdamParams {
  ulong n;
  float lr;
  float wd;
  float bc1;
  float bc2;
};

struct NTCountParams {
  ulong n;
  ulong pad0;
};

inline float nt_hash_dropout(ulong seed, ulong idx, float drop_p, float keep_scale) {
  if (drop_p <= 0.0f) return 1.0f;
  ulong z = (seed ^ (idx * 0x9e3779b97f4a7c15UL)) + 0x9e3779b97f4a7c15UL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9UL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebUL;
  z ^= (z >> 31);
  float u = float(z >> 40) * (1.0f / 16777216.0f);
  return (u < drop_p) ? 0.0f : keep_scale;
}

// Hardware Apple Silicon simdgroup_float8x8 tiled FP32 SGEMM (32x32 output tile, 128 threads = 4 simdgroups).
// Mode: 0 = NN (A[M,K] @ B[K,N]), 1 = TN (A^T[M,K] @ B[K,N], A stored [K,M]), 2 = NT (A[M,K] @ B^T[K,N], B stored [N,K]).
template <int kMode>
inline void nt_gemm_impl(device const float* A,
                         device const float* B,
                         device float* C,
                         constant NTGemmParams& p,
                         uint2 tg_id,
                         uint tid,
                         uint sg_id,
                         threadgroup float As[32][16],
                         threadgroup float Bs[16][32],
                         threadgroup float Cs[32][32]) {
  const int tile_m = int(tg_id.y) * 32;
  const int tile_n = int(tg_id.x) * 32;
  const int M = p.M;
  const int N = p.N;
  const int K = p.K;

  simdgroup_float8x8 acc[2][2];
  for (int mi = 0; mi < 2; ++mi) {
    for (int ni = 0; ni < 2; ++ni) {
      acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  const int sg_row = int(sg_id >> 1) * 16;
  const int sg_col = int(sg_id & 1u) * 16;

  for (int t = 0; t < K; t += 16) {
    for (int idx = int(tid); idx < 512; idx += 128) {
      int r = idx >> 4;
      int k = idx & 15;
      int gm = tile_m + r;
      int gk = t + k;
      float v = 0.0f;
      if (gm < M && gk < K) {
        if (kMode == 1) {
          v = A[ulong(gk) * ulong(M) + ulong(gm)];
        } else {
          v = A[ulong(gm) * ulong(K) + ulong(gk)];
        }
      }
      As[r][k] = v;
    }
    for (int idx = int(tid); idx < 512; idx += 128) {
      int k = idx >> 5;
      int c = idx & 31;
      int gk = t + k;
      int gn = tile_n + c;
      float v = 0.0f;
      if (gk < K && gn < N) {
        if (kMode == 2) {
          v = B[ulong(gn) * ulong(K) + ulong(gk)];
        } else {
          v = B[ulong(gk) * ulong(N) + ulong(gn)];
        }
      }
      Bs[k][c] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int ki = 0; ki < 2; ++ki) {
      simdgroup_float8x8 mA0, mA1, mB0, mB1;
      simdgroup_load(mA0, &As[sg_row][ki * 8], 16);
      simdgroup_load(mA1, &As[sg_row + 8][ki * 8], 16);
      simdgroup_load(mB0, &Bs[ki * 8][sg_col], 32);
      simdgroup_load(mB1, &Bs[ki * 8][sg_col + 8], 32);
      simdgroup_multiply_accumulate(acc[0][0], mA0, mB0, acc[0][0]);
      simdgroup_multiply_accumulate(acc[0][1], mA0, mB1, acc[0][1]);
      simdgroup_multiply_accumulate(acc[1][0], mA1, mB0, acc[1][0]);
      simdgroup_multiply_accumulate(acc[1][1], mA1, mB1, acc[1][1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (int mi = 0; mi < 2; ++mi) {
    for (int ni = 0; ni < 2; ++ni) {
      simdgroup_store(acc[mi][ni], &Cs[sg_row + mi * 8][sg_col + ni * 8], 32);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int idx = int(tid); idx < 1024; idx += 128) {
    int r = idx >> 5;
    int c = idx & 31;
    int gm = tile_m + r;
    int gn = tile_n + c;
    if (gm < M && gn < N) {
      C[ulong(gm) * ulong(N) + ulong(gn)] = Cs[r][c];
    }
  }
}

kernel void nt_gemm_nn(device const float* A [[buffer(0)]],
                       device const float* B [[buffer(1)]],
                       device float* C [[buffer(2)]],
                       constant NTGemmParams& p [[buffer(3)]],
                       uint2 tg_id [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint sg_id [[simdgroup_index_in_threadgroup]]) {
  threadgroup float As[32][16];
  threadgroup float Bs[16][32];
  threadgroup float Cs[32][32];
  nt_gemm_impl<0>(A, B, C, p, tg_id, tid, sg_id, As, Bs, Cs);
}

kernel void nt_gemm_tn(device const float* A [[buffer(0)]],
                       device const float* B [[buffer(1)]],
                       device float* C [[buffer(2)]],
                       constant NTGemmParams& p [[buffer(3)]],
                       uint2 tg_id [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint sg_id [[simdgroup_index_in_threadgroup]]) {
  threadgroup float As[32][16];
  threadgroup float Bs[16][32];
  threadgroup float Cs[32][32];
  nt_gemm_impl<1>(A, B, C, p, tg_id, tid, sg_id, As, Bs, Cs);
}

kernel void nt_gemm_nt(device const float* A [[buffer(0)]],
                       device const float* B [[buffer(1)]],
                       device float* C [[buffer(2)]],
                       constant NTGemmParams& p [[buffer(3)]],
                       uint2 tg_id [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint sg_id [[simdgroup_index_in_threadgroup]]) {
  threadgroup float As[32][16];
  threadgroup float Bs[16][32];
  threadgroup float Cs[32][32];
  nt_gemm_impl<2>(A, B, C, p, tg_id, tid, sg_id, As, Bs, Cs);
}

kernel void nt_zero_f32(device float* buf [[buffer(0)]],
                        constant NTCountParams& p [[buffer(1)]],
                        uint gid [[thread_position_in_grid]]) {
  if (ulong(gid) < p.n) buf[gid] = 0.0f;
}

kernel void nt_zero_i32(device int* buf [[buffer(0)]],
                        constant NTCountParams& p [[buffer(1)]],
                        uint gid [[thread_position_in_grid]]) {
  if (ulong(gid) < p.n) buf[gid] = 0;
}

kernel void nt_assemble_input(device const float* x_rg [[buffer(0)]],
                              device const float* x_na [[buffer(1)]],
                              device const int* x_cat [[buffer(2)]],
                              device const int* idx_map [[buffer(3)]],
                              device const float* plr_freq [[buffer(4)]],
                              device const float* cat_emb_weights [[buffer(5)]],
                              device const int* cat_emb_dims [[buffer(6)]],
                              device const int* cat_emb_offsets [[buffer(7)]],
                              device const int* cat_in_off [[buffer(8)]],
                              device float* x_in [[buffer(9)]],
                              constant NTInputParams& p [[buffer(10)]],
                              uint gid [[thread_position_in_grid]]) {
  int b = int(gid);
  if (b >= p.B) return;
  int r = (p.has_idx_map != 0) ? idx_map[p.row_offset + b] : (p.row_offset + b);
  device float* xi = x_in + ulong(b) * ulong(p.d_in);
  if (p.n_num > 0) {
    device const float* rg = x_rg + ulong(r) * ulong(p.n_num);
    for (int j = 0; j < p.n_num; ++j) {
      float xv = rg[j];
      xi[j] = xv * p.scale_num;
      for (int f = 0; f < p.m_freq; ++f) {
        float th = kTwoPiNT * plr_freq[j * p.m_freq + f] * xv;
        int col = p.n_num + (j * p.m_freq + f) * 2;
        xi[col] = sin(th) * p.scale_num;
        xi[col + 1] = cos(th) * p.scale_num;
      }
    }
  }
  int na_off = p.n_num + p.n_num * 2 * p.m_freq;
  if (p.n_na > 0) {
    device const float* na = x_na + ulong(r) * ulong(p.n_na);
    for (int q = 0; q < p.n_na; ++q) xi[na_off + q] = na[q];
  }
  for (int c = 0; c < p.n_cat; ++c) {
    int dc = cat_emb_dims[c];
    if (dc <= 0) continue;
    int cid = x_cat[ulong(r) * ulong(p.n_cat) + ulong(c)];
    device const float* e = cat_emb_weights + cat_emb_offsets[c] + cid * dc;
    device float* dst = xi + cat_in_off[c];
    for (int d = 0; d < dc; ++d) dst[d] = e[d];
  }
}

kernel void nt_input_backward(device const float* dx_in [[buffer(0)]],
                              device const float* x_rg [[buffer(1)]],
                              device const int* x_cat [[buffer(2)]],
                              device const int* idx_map [[buffer(3)]],
                              device const float* plr_freq [[buffer(4)]],
                              device const int* cat_emb_dims [[buffer(5)]],
                              device const int* cat_emb_offsets [[buffer(6)]],
                              device const int* cat_in_off [[buffer(7)]],
                              device atomic_float* g_plr [[buffer(8)]],
                              device atomic_float* g_emb [[buffer(9)]],
                              constant NTInputParams& p [[buffer(10)]],
                              uint gid [[thread_position_in_grid]]) {
  int b = int(gid);
  if (b >= p.B) return;
  int r = idx_map[p.row_offset + b];
  device const float* dxi = dx_in + ulong(b) * ulong(p.d_in);
  if (p.n_num > 0 && p.m_freq > 0) {
    device const float* rg = x_rg + ulong(r) * ulong(p.n_num);
    for (int j = 0; j < p.n_num; ++j) {
      float xv = rg[j];
      float coeff = kTwoPiNT * xv * p.scale_num;
      for (int f = 0; f < p.m_freq; ++f) {
        int pf = j * p.m_freq + f;
        float th = kTwoPiNT * plr_freq[pf] * xv;
        int col = p.n_num + pf * 2;
        float g = (dxi[col] * cos(th) - dxi[col + 1] * sin(th)) * coeff;
        atomic_fetch_add_explicit(&g_plr[pf], g, memory_order_relaxed);
      }
    }
  }
  for (int c = 0; c < p.n_cat; ++c) {
    int dc = cat_emb_dims[c];
    if (dc <= 0) continue;
    int cid = x_cat[ulong(r) * ulong(p.n_cat) + ulong(c)];
    int emb_base = cat_emb_offsets[c] + cid * dc;
    device const float* dsrc = dxi + cat_in_off[c];
    for (int d = 0; d < dc; ++d) {
      atomic_fetch_add_explicit(&g_emb[emb_base + d], dsrc[d], memory_order_relaxed);
    }
  }
}

kernel void nt_broadcast_scale(device const float* x_in [[buffer(0)]],
                               device const float* R [[buffer(1)]],
                               device float* xs [[buffer(2)]],
                               constant NTScaleParams& p [[buffer(3)]],
                               uint gid [[thread_position_in_grid]],
                               uint grid_sz [[threads_per_grid]]) {
  ulong total = ulong(p.K) * ulong(p.B) * ulong(p.D);
  for (ulong idx = ulong(gid); idx < total; idx += ulong(grid_sz)) {
    ulong j = idx % ulong(p.D);
    ulong kb = idx / ulong(p.D);
    ulong b = kb % ulong(p.B);
    ulong k = kb / ulong(p.B);
    xs[idx] = x_in[b * ulong(p.D) + j] * R[k * ulong(p.D) + j];
  }
}

kernel void nt_member_scale(device const float* x [[buffer(0)]],
                            device const float* R [[buffer(1)]],
                            device float* xs [[buffer(2)]],
                            constant NTScaleParams& p [[buffer(3)]],
                            uint gid [[thread_position_in_grid]],
                            uint grid_sz [[threads_per_grid]]) {
  ulong total = ulong(p.K) * ulong(p.B) * ulong(p.D);
  for (ulong idx = ulong(gid); idx < total; idx += ulong(grid_sz)) {
    ulong h = idx % ulong(p.D);
    ulong k = (idx / ulong(p.D)) / ulong(p.B);
    xs[idx] = x[idx] * R[k * ulong(p.D) + h];
  }
}

kernel void nt_fused_rms_silu_drop(device float* pre [[buffer(0)]],
                                   device const float* bias [[buffer(1)]],
                                   device const float* gamma [[buffer(2)]],
                                   device const float* res [[buffer(3)]],
                                   device float* irms_out [[buffer(4)]],
                                   device float* norm_out [[buffer(5)]],
                                   device float* mask_out [[buffer(6)]],
                                   device float* out [[buffer(7)]],
                                   constant NTRmsParams& p [[buffer(8)]],
                                   uint kb_u [[threadgroup_position_in_grid]],
                                   uint tid [[thread_position_in_threadgroup]],
                                   uint tg_sz [[threads_per_threadgroup]]) {
  int kb = int(kb_u);
  int k = kb / p.B;
  int H = p.H;
  device float* pr = pre + ulong(kb) * ulong(H);
  device const float* bk = bias + ulong(k) * ulong(H);

  threadgroup float s_sum[256];
  float local_sq = 0.0f;
  for (int h = int(tid); h < H; h += int(tg_sz)) {
    float v = pr[h] + bk[h];
    pr[h] = v;
    local_sq += v * v;
  }
  s_sum[tid] = local_sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = tg_sz >> 1; s > 0u; s >>= 1) {
    if (tid < s) s_sum[tid] += s_sum[tid + s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  float ir = rsqrt(s_sum[0] / float(H) + kRmsEpsNT);
  if (tid == 0u && p.save_train != 0u) irms_out[kb] = ir;

  device float* o = out + ulong(kb) * ulong(H);
  for (int h = int(tid); h < H; h += int(tg_sz)) {
    float z = pr[h] * ir * gamma[h];
    if (p.save_train != 0u) norm_out[ulong(kb) * ulong(H) + ulong(h)] = z;
    float sg = 1.0f / (1.0f + exp(-z));
    float act = z * sg;
    float m = (p.drop_p > 0.0f) ? nt_hash_dropout(p.drop_seed, ulong(kb) * ulong(H) + ulong(h), p.drop_p, p.keep_scale) : 1.0f;
    if (p.save_train != 0u) mask_out[ulong(kb) * ulong(H) + ulong(h)] = m;
    float rval = (p.has_res != 0u) ? res[ulong(kb) * ulong(H) + ulong(h)] : 0.0f;
    o[h] = (p.has_res != 0u) ? (rval + act * m) : (act * m);
  }
}

kernel void nt_fused_rms_silu_drop_bwd(device const float* dh [[buffer(0)]],
                                       device const float* mask [[buffer(1)]],
                                       device const float* norm [[buffer(2)]],
                                       device const float* pre [[buffer(3)]],
                                       device const float* irms [[buffer(4)]],
                                       device const float* gamma [[buffer(5)]],
                                       device atomic_float* g_gamma [[buffer(6)]],
                                       device atomic_float* g_bias [[buffer(7)]],
                                       device float* dpre [[buffer(8)]],
                                       constant NTRmsParams& p [[buffer(9)]],
                                       uint kb_u [[threadgroup_position_in_grid]],
                                       uint tid [[thread_position_in_threadgroup]],
                                       uint tg_sz [[threads_per_threadgroup]]) {
  int kb = int(kb_u);
  int k = kb / p.B;
  int H = p.H;
  device const float* dhi = dh + ulong(kb) * ulong(H);
  device const float* mki = mask + ulong(kb) * ulong(H);
  device const float* nmi = norm + ulong(kb) * ulong(H);
  device const float* pri = pre + ulong(kb) * ulong(H);
  device float* dpri = dpre + ulong(kb) * ulong(H);
  ulong gb_off = ulong(k) * ulong(H);
  float ir = irms[kb];

  threadgroup float s_dot[256];
  float local_dot = 0.0f;
  for (int h = int(tid); h < H; h += int(tg_sz)) {
    float z = nmi[h];
    float sg = 1.0f / (1.0f + exp(-z));
    float dact = sg * (1.0f + z * (1.0f - sg));
    float dnm = dhi[h] * mki[h] * dact;
    atomic_fetch_add_explicit(&g_gamma[h], dnm * pri[h] * ir, memory_order_relaxed);
    float ag = dnm * gamma[h];
    dpri[h] = ag;
    local_dot += ag * pri[h];
  }
  s_dot[tid] = local_dot;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = tg_sz >> 1; s > 0u; s >>= 1) {
    if (tid < s) s_dot[tid] += s_dot[tid + s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  float coeff = (s_dot[0] / float(H)) * ir * ir;
  for (int h = int(tid); h < H; h += int(tg_sz)) {
    float dp = (dpri[h] - pri[h] * coeff) * ir;
    dpri[h] = dp;
    atomic_fetch_add_explicit(&g_bias[gb_off + ulong(h)], dp, memory_order_relaxed);
  }
}

kernel void nt_member_scale_res_bwd(device const float* dxs [[buffer(0)]],
                                    device const float* x_prev [[buffer(1)]],
                                    device const float* R [[buffer(2)]],
                                    device const float* dh_out [[buffer(3)]],
                                    device atomic_float* g_R [[buffer(4)]],
                                    device float* dh_prev [[buffer(5)]],
                                    constant NTScaleParams& p [[buffer(6)]],
                                    uint gid [[thread_position_in_grid]],
                                    uint grid_sz [[threads_per_grid]]) {
  ulong total = ulong(p.K) * ulong(p.B) * ulong(p.D);
  for (ulong idx = ulong(gid); idx < total; idx += ulong(grid_sz)) {
    ulong h = idx % ulong(p.D);
    ulong k = (idx / ulong(p.D)) / ulong(p.B);
    float dx = dxs[idx];
    atomic_fetch_add_explicit(&g_R[k * ulong(p.D) + h], dx * x_prev[idx], memory_order_relaxed);
    dh_prev[idx] = dh_out[idx] + dx * R[k * ulong(p.D) + h];
  }
}

kernel void nt_broadcast_scale_bwd(device const float* dxs [[buffer(0)]],
                                   device const float* x_in [[buffer(1)]],
                                   device const float* R [[buffer(2)]],
                                   device atomic_float* g_R [[buffer(3)]],
                                   device atomic_float* dx_in [[buffer(4)]],
                                   constant NTScaleParams& p [[buffer(5)]],
                                   uint gid [[thread_position_in_grid]],
                                   uint grid_sz [[threads_per_grid]]) {
  ulong total = ulong(p.K) * ulong(p.B) * ulong(p.D);
  for (ulong idx = ulong(gid); idx < total; idx += ulong(grid_sz)) {
    ulong j = idx % ulong(p.D);
    ulong kb = idx / ulong(p.D);
    ulong b = kb % ulong(p.B);
    ulong k = kb / ulong(p.B);
    float dx = dxs[idx];
    atomic_fetch_add_explicit(&g_R[k * ulong(p.D) + j], dx * x_in[b * ulong(p.D) + j], memory_order_relaxed);
    atomic_fetch_add_explicit(&dx_in[b * ulong(p.D) + j], dx * R[k * ulong(p.D) + j], memory_order_relaxed);
  }
}

kernel void nt_head_forward_loss(device const float* h2 [[buffer(0)]],
                                 device const float* W_out [[buffer(1)]],
                                 device const float* b_out [[buffer(2)]],
                                 device const float* y_all [[buffer(3)]],
                                 device const int* idx_map [[buffer(4)]],
                                 device float* dlogits [[buffer(5)]],
                                 constant NTHeadParams& p [[buffer(6)]],
                                 uint gid [[thread_position_in_grid]]) {
  int kb = int(gid);
  if (kb >= p.K * p.B) return;
  int k = kb / p.B;
  int b = kb % p.B;
  int r = idx_map[p.row_offset + b];
  device const float* hk = h2 + ulong(kb) * ulong(p.H);
  device const float* Wk = W_out + ulong(k) * ulong(p.H) * ulong(p.C);
  device const float* bk = b_out + ulong(k) * ulong(p.C);
  device float* dl = dlogits + ulong(kb) * ulong(p.C);
  float inv_KB = 1.0f / float(p.K * p.B);

  if (p.task == 0) {
    float z = bk[0];
    for (int h = 0; h < p.H; ++h) z += hk[h] * Wk[h];
    dl[0] = (z - y_all[r]) * inv_KB;
  } else if (p.task == 1) {
    float z = bk[0];
    for (int h = 0; h < p.H; ++h) z += hk[h] * Wk[h];
    float pr = (z >= 0.0f) ? (1.0f / (1.0f + exp(-z))) : (exp(z) / (1.0f + exp(z)));
    float yv = (y_all[r] > 0.5f) ? 1.0f : 0.0f;
    dl[0] = (pr - yv) * inv_KB;
  } else {
    float logits[64];
    float mx = -1e30f;
    for (int c = 0; c < p.C; ++c) {
      float z = bk[c];
      for (int h = 0; h < p.H; ++h) z += hk[h] * Wk[h * p.C + c];
      logits[c] = z;
      if (z > mx) mx = z;
    }
    float esum = 0.0f;
    for (int c = 0; c < p.C; ++c) {
      logits[c] = exp(logits[c] - mx);
      esum += logits[c];
    }
    float inv_e = 1.0f / esum;
    int cls = int(y_all[r]);
    for (int c = 0; c < p.C; ++c) {
      dl[c] = (logits[c] * inv_e - ((c == cls) ? 1.0f : 0.0f)) * inv_KB;
    }
  }
}

kernel void nt_head_backward_w(device const float* h2 [[buffer(0)]],
                               device const float* dlogits [[buffer(1)]],
                               device float* g_Wo [[buffer(2)]],
                               device float* g_bo [[buffer(3)]],
                               constant NTHeadParams& p [[buffer(4)]],
                               uint gid [[thread_position_in_grid]],
                               uint grid_sz [[threads_per_grid]]) {
  ulong total = ulong(p.K) * ulong(p.H) * ulong(p.C);
  for (ulong idx = ulong(gid); idx < total; idx += ulong(grid_sz)) {
    int c = int(idx % ulong(p.C));
    ulong kh = idx / ulong(p.C);
    int h = int(kh % ulong(p.H));
    int k = int(kh / ulong(p.H));
    float gw = 0.0f;
    float gb = 0.0f;
    for (int b = 0; b < p.B; ++b) {
      float dl = dlogits[ulong(k * p.B + b) * ulong(p.C) + ulong(c)];
      gw += h2[ulong(k * p.B + b) * ulong(p.H) + ulong(h)] * dl;
      if (h == 0) gb += dl;
    }
    g_Wo[idx] = gw;
    if (h == 0) g_bo[ulong(k) * ulong(p.C) + ulong(c)] = gb;
  }
}

kernel void nt_head_backward_h2(device const float* dlogits [[buffer(0)]],
                                device const float* W_out [[buffer(1)]],
                                device float* dh2 [[buffer(2)]],
                                constant NTHeadParams& p [[buffer(3)]],
                                uint gid [[thread_position_in_grid]],
                                uint grid_sz [[threads_per_grid]]) {
  ulong total = ulong(p.K) * ulong(p.B) * ulong(p.H);
  for (ulong idx = ulong(gid); idx < total; idx += ulong(grid_sz)) {
    int h = int(idx % ulong(p.H));
    int kb = int(idx / ulong(p.H));
    int k = kb / p.B;
    device const float* dl = dlogits + ulong(kb) * ulong(p.C);
    device const float* wk = W_out + ulong(k) * ulong(p.H) * ulong(p.C) + ulong(h) * ulong(p.C);
    float s = 0.0f;
    for (int c = 0; c < p.C; ++c) s += dl[c] * wk[c];
    dh2[idx] = s;
  }
}

// Eval head forward + average across K members.
// - task == 0 (regression): writes 1 float/row (standardized mean z_avg; host scales in FP64).
// - task == 1 (binary):     writes 2 floats/row: [mean_k sigmoid(z_k), mean_k sigmoid(-z_k)],
//                           eliminating FP32 cancellation near p = 1 so high-confidence log-odds stay exact.
// - task == 2 (multiclass): writes C floats/row (averaged softmax probabilities).
kernel void nt_head_eval_avg(device const float* h2 [[buffer(0)]],
                             device const float* W_out [[buffer(1)]],
                             device const float* b_out [[buffer(2)]],
                             device float* out_avg [[buffer(3)]],
                             constant NTHeadParams& p [[buffer(4)]],
                             uint gid [[thread_position_in_grid]]) {
  int b = int(gid);
  if (b >= p.B) return;
  float inv_K = 1.0f / float(p.K);
  if (p.task == 0) {
    float sum = 0.0f;
    for (int k = 0; k < p.K; ++k) {
      device const float* hk = h2 + ulong(k * p.B + b) * ulong(p.H);
      device const float* wk = W_out + ulong(k) * ulong(p.H);
      float z = b_out[k];
      for (int h = 0; h < p.H; ++h) z += hk[h] * wk[h];
      sum += z;
    }
    out_avg[b] = sum * inv_K;
  } else if (p.task == 1) {
    float psum = 0.0f;
    float qsum = 0.0f;
    for (int k = 0; k < p.K; ++k) {
      device const float* hk = h2 + ulong(k * p.B + b) * ulong(p.H);
      device const float* wk = W_out + ulong(k) * ulong(p.H);
      float z = b_out[k];
      for (int h = 0; h < p.H; ++h) z += hk[h] * wk[h];
      float pr = (z >= 0.0f) ? (1.0f / (1.0f + exp(-z))) : (exp(z) / (1.0f + exp(z)));
      float qr = (z >= 0.0f) ? (exp(-z) / (1.0f + exp(-z))) : (1.0f / (1.0f + exp(z)));
      psum += pr;
      qsum += qr;
    }
    out_avg[ulong(b) * 2UL] = psum * inv_K;
    out_avg[ulong(b) * 2UL + 1UL] = qsum * inv_K;
  } else {
    float acc[64];
    for (int c = 0; c < p.C; ++c) acc[c] = 0.0f;
    float tmp[64];
    for (int k = 0; k < p.K; ++k) {
      device const float* hk = h2 + ulong(k * p.B + b) * ulong(p.H);
      device const float* wk = W_out + ulong(k) * ulong(p.H) * ulong(p.C);
      device const float* bk = b_out + ulong(k) * ulong(p.C);
      float mx = -1e30f;
      for (int c = 0; c < p.C; ++c) {
        float z = bk[c];
        for (int h = 0; h < p.H; ++h) z += hk[h] * wk[h * p.C + c];
        tmp[c] = z;
        if (z > mx) mx = z;
      }
      float esum = 0.0f;
      for (int c = 0; c < p.C; ++c) {
        tmp[c] = exp(tmp[c] - mx);
        esum += tmp[c];
      }
      float inv_e = inv_K / esum;
      for (int c = 0; c < p.C; ++c) acc[c] += tmp[c] * inv_e;
    }
    device float* dst = out_avg + ulong(b) * ulong(p.C);
    for (int c = 0; c < p.C; ++c) dst[c] = acc[c];
  }
}

// Device-side validation loss accumulation (eliminates per-epoch row-sized host reads).
kernel void nt_eval_loss_chunk(device const float* preds [[buffer(0)]],
                               device const float* y_va [[buffer(1)]],
                               device atomic_float* out_loss_sum [[buffer(2)]],
                               device atomic_int* out_nonfinite [[buffer(3)]],
                               constant NTEvalLossParams& p [[buffer(4)]],
                               uint gid [[thread_position_in_grid]],
                               uint grid_sz [[threads_per_grid]],
                               uint tid [[thread_position_in_threadgroup]],
                               uint tg_sz [[threads_per_threadgroup]]) {
  threadgroup float s[256];
  threadgroup int bad[256];
  float local = 0.0f;
  int local_bad = 0;

  for (int i = int(gid); i < p.B; i += int(grid_sz)) {
    int r = p.row_offset + i;
    if (p.task == 0) {
      float pv = preds[i];
      if (!isfinite(pv)) {
        local_bad = 1;
      } else {
        float d = pv - y_va[r];
        if (!isfinite(d)) {
          local_bad = 1;
        } else {
          local += d * d;
        }
      }
    } else if (p.task == 1) {
      float pv = preds[ulong(i) * 2UL];
      float qv = preds[ulong(i) * 2UL + 1UL];
      if (!isfinite(pv) || !isfinite(qv)) {
        local_bad = 1;
      } else {
        float yv = (y_va[r] > 0.0f) ? 1.0f : 0.0f;
        // Use exact complementary tail for log(p) or log(1 - p) to prevent FP32 cancellation.
        float p_pos = clamp((pv > 0.5f) ? (1.0f - qv) : pv, 1e-7f, 1.0f - 1e-7f);
        float p_neg = clamp((pv > 0.5f) ? qv : (1.0f - pv), 1e-7f, 1.0f - 1e-7f);
        local += (yv > 0.5f) ? -log(p_pos) : -log(p_neg);
      }
    } else {
      device const float* pr = preds + ulong(i) * ulong(p.C);
      float row_sum = 0.0f;
      bool row_ok = true;
      for (int c = 0; c < p.C; ++c) {
        if (!isfinite(pr[c]) || pr[c] < 0.0f) {
          row_ok = false;
          break;
        }
        row_sum += pr[c];
      }
      if (!row_ok || !isfinite(row_sum) || !(row_sum > 0.0f)) {
        local_bad = 1;
      } else {
        int cls = int(y_va[r]);
        float pc = clamp(pr[cls], 1e-7f, 1.0f - 1e-7f);
        local += -log(pc);
      }
    }
  }

  s[tid] = local;
  bad[tid] = local_bad;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = tg_sz >> 1; stride > 0u; stride >>= 1) {
    if (tid < stride) {
      s[tid] += s[tid + stride];
      bad[tid] |= bad[tid + stride];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) {
    if (bad[0] != 0 || !isfinite(s[0])) {
      atomic_store_explicit(out_nonfinite, 1, memory_order_relaxed);
    } else if (s[0] > 0.0f) {
      atomic_fetch_add_explicit(out_loss_sum, s[0], memory_order_relaxed);
    }
  }
}

kernel void nt_accum_grad_norm_sq(device const float* g [[buffer(0)]],
                                  device atomic_float* out_sq [[buffer(1)]],
                                  device atomic_int* out_nonfinite [[buffer(2)]],
                                  constant NTCountParams& p [[buffer(3)]],
                                  uint gid [[thread_position_in_grid]],
                                  uint grid_sz [[threads_per_grid]],
                                  uint tid [[thread_position_in_threadgroup]],
                                  uint tg_sz [[threads_per_threadgroup]]) {
  threadgroup float s[256];
  threadgroup int bad[256];
  float local = 0.0f;
  int local_bad = 0;
  for (ulong i = ulong(gid); i < p.n; i += ulong(grid_sz)) {
    float v = g[i];
    if (!isfinite(v)) {
      local_bad = 1;
    } else {
      local += v * v;
    }
  }
  s[tid] = local;
  bad[tid] = local_bad;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = tg_sz >> 1; stride > 0u; stride >>= 1) {
    if (tid < stride) {
      s[tid] += s[tid + stride];
      bad[tid] |= bad[tid + stride];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) {
    if (bad[0] != 0 || !isfinite(s[0])) {
      atomic_store_explicit(out_nonfinite, 1, memory_order_relaxed);
    } else if (s[0] > 0.0f) {
      atomic_fetch_add_explicit(out_sq, s[0], memory_order_relaxed);
    }
  }
}

kernel void nt_adamw(device float* w [[buffer(0)]],
                     device const float* g [[buffer(1)]],
                     device float* m [[buffer(2)]],
                     device float* v [[buffer(3)]],
                     device const float* g_norm_sq [[buffer(4)]],
                     device const int* has_nonfinite [[buffer(5)]],
                     constant NTAdamParams& p [[buffer(6)]],
                     uint gid [[thread_position_in_grid]]) {
  if (*has_nonfinite != 0) return;
  float gsq = *g_norm_sq;
  if (!isfinite(gsq)) return;
  ulong i = ulong(gid);
  if (i >= p.n) return;
  float gnorm = sqrt(gsq);
  float gscale = (gnorm > kGradClipNormNT) ? (kGradClipNormNT / gnorm) : 1.0f;
  float gi = g[i] * gscale;
  if (!isfinite(gi)) return;
  float mi = 0.9f * m[i] + 0.1f * gi;
  float vi = 0.999f * v[i] + 0.001f * gi * gi;
  m[i] = mi;
  v[i] = vi;
  float mh = mi / p.bc1;
  float vh = vi / p.bc2;
  w[i] = w[i] * (1.0f - p.lr * p.wd) - p.lr * mh / (sqrt(vh) + 1e-8f);
}
)MSL";

struct MetalNTBuf {
  id<MTLBuffer> buf = nil;
  size_t count = 0;

  bool TryAllocPrivate(id<MTLDevice> dev, size_t n, size_t elem_bytes, size_t max_buf_len) {
    count = n;
    const size_t bytes = std::max<size_t>(16, n * elem_bytes);
    if (bytes > max_buf_len) return false;
    buf = [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
    return buf != nil;
  }

  bool TryAllocShared(id<MTLDevice> dev, size_t n, size_t elem_bytes, size_t max_buf_len) {
    count = n;
    const size_t bytes = std::max<size_t>(16, n * elem_bytes);
    if (bytes > max_buf_len) return false;
    buf = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    return buf != nil;
  }
};

// Batched upload collector: stages all host arrays and commits ONE blit command buffer.
struct MetalNTBatchUploader {
  struct CopyOp {
    id<MTLBuffer> stage;
    id<MTLBuffer> dst;
    size_t bytes;
  };
  struct ZeroOp {
    id<MTLBuffer> dst;
    size_t bytes;
  };
  std::vector<CopyOp> copies;
  std::vector<ZeroOp> zeros;

  bool StagePrivate(id<MTLDevice> dev, const void* host, size_t count, size_t elem_bytes,
                    size_t max_buf_len, MetalNTBuf* out) {
    if (!out->TryAllocPrivate(dev, count, elem_bytes, max_buf_len)) return false;
    if (count == 0 || host == nullptr) return true;
    const size_t bytes = count * elem_bytes;
    id<MTLBuffer> stage = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (stage == nil) return false;
    std::memcpy([stage contents], host, bytes);
    copies.push_back({stage, out->buf, bytes});
    return true;
  }

  bool Commit(id<MTLCommandQueue> queue, const char* where) {
    if (copies.empty() && zeros.empty()) return true;
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
      for (const auto& op : copies) {
        [blit copyFromBuffer:op.stage sourceOffset:0 toBuffer:op.dst destinationOffset:0 size:op.bytes];
      }
      for (const auto& z : zeros) {
        [blit fillBuffer:z.dst range:NSMakeRange(0, z.bytes) value:0];
      }
      [blit endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      CheckNTCmd(cb, where);
    }
    copies.clear();
    zeros.clear();
    return true;
  }
};

struct MetalNTParam {
  MetalNTBuf w, g, m, v, best;
  float wd = 0.0f;

  bool TryStageInit(id<MTLDevice> dev, MetalNTBatchUploader* uploader, const std::vector<float>& host,
                    float weight_decay, size_t max_buf_len) {
    wd = weight_decay;
    const size_t n = host.size();
    if (!w.TryAllocPrivate(dev, n, sizeof(float), max_buf_len) ||
        !g.TryAllocPrivate(dev, n, sizeof(float), max_buf_len) ||
        !m.TryAllocPrivate(dev, n, sizeof(float), max_buf_len) ||
        !v.TryAllocPrivate(dev, n, sizeof(float), max_buf_len) ||
        !best.TryAllocPrivate(dev, n, sizeof(float), max_buf_len)) {
      return false;
    }
    const size_t bytes = std::max<size_t>(16, n * sizeof(float));
    if (n > 0) {
      id<MTLBuffer> stage = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
      if (stage == nil) return false;
      std::memcpy([stage contents], host.data(), n * sizeof(float));
      uploader->copies.push_back({stage, w.buf, bytes});
      uploader->copies.push_back({stage, best.buf, bytes});
    } else {
      uploader->zeros.push_back({w.buf, bytes});
      uploader->zeros.push_back({best.buf, bytes});
    }
    uploader->zeros.push_back({m.buf, bytes});
    uploader->zeros.push_back({v.buf, bytes});
    return true;
  }
};

struct MetalNTPipelines {
  id<MTLComputePipelineState> gemm_nn = nil;
  id<MTLComputePipelineState> gemm_tn = nil;
  id<MTLComputePipelineState> gemm_nt = nil;
  id<MTLComputePipelineState> zero_f32 = nil;
  id<MTLComputePipelineState> zero_i32 = nil;
  id<MTLComputePipelineState> assemble_input = nil;
  id<MTLComputePipelineState> input_bwd = nil;
  id<MTLComputePipelineState> bcast_scale = nil;
  id<MTLComputePipelineState> member_scale = nil;
  id<MTLComputePipelineState> rms_fwd = nil;
  id<MTLComputePipelineState> rms_bwd = nil;
  id<MTLComputePipelineState> member_bwd = nil;
  id<MTLComputePipelineState> bcast_bwd = nil;
  id<MTLComputePipelineState> head_fwd_loss = nil;
  id<MTLComputePipelineState> head_bwd_w = nil;
  id<MTLComputePipelineState> head_bwd_h2 = nil;
  id<MTLComputePipelineState> head_eval_avg = nil;
  id<MTLComputePipelineState> eval_loss_chunk = nil;
  id<MTLComputePipelineState> grad_norm_sq = nil;
  id<MTLComputePipelineState> adamw = nil;

  static MetalNTPipelines Get(metal::MetalContext& ctx) {
    auto p = [&](const char* fn) {
      return (__bridge id<MTLComputePipelineState>)ctx.GetOrCreatePipeline("neural_tabular_metal", kNTMetalShaderSource, fn);
    };
    MetalNTPipelines s;
    s.gemm_nn = p("nt_gemm_nn");
    s.gemm_tn = p("nt_gemm_tn");
    s.gemm_nt = p("nt_gemm_nt");
    s.zero_f32 = p("nt_zero_f32");
    s.zero_i32 = p("nt_zero_i32");
    s.assemble_input = p("nt_assemble_input");
    s.input_bwd = p("nt_input_backward");
    s.bcast_scale = p("nt_broadcast_scale");
    s.member_scale = p("nt_member_scale");
    s.rms_fwd = p("nt_fused_rms_silu_drop");
    s.rms_bwd = p("nt_fused_rms_silu_drop_bwd");
    s.member_bwd = p("nt_member_scale_res_bwd");
    s.bcast_bwd = p("nt_broadcast_scale_bwd");
    s.head_fwd_loss = p("nt_head_forward_loss");
    s.head_bwd_w = p("nt_head_backward_w");
    s.head_bwd_h2 = p("nt_head_backward_h2");
    s.head_eval_avg = p("nt_head_eval_avg");
    s.eval_loss_chunk = p("nt_eval_loss_chunk");
    s.grad_norm_sq = p("nt_accum_grad_norm_sq");
    s.adamw = p("nt_adamw");
    return s;
  }
};

inline void EncodeGemm(id<MTLComputeCommandEncoder> enc,
                       id<MTLComputePipelineState> pso,
                       id<MTLBuffer> A,
                       id<MTLBuffer> B,
                       id<MTLBuffer> C,
                       int32_t M,
                       int32_t N,
                       int32_t K) {
  NTGemmParams gp{M, N, K, 0};
  [enc setComputePipelineState:pso];
  [enc setBuffer:A offset:0 atIndex:0];
  [enc setBuffer:B offset:0 atIndex:1];
  [enc setBuffer:C offset:0 atIndex:2];
  [enc setBytes:&gp length:sizeof(gp) atIndex:3];
  const NSUInteger gx = static_cast<NSUInteger>((N + kNTTileN - 1) / kNTTileN);
  const NSUInteger gy = static_cast<NSUInteger>((M + kNTTileM - 1) / kNTTileM);
  [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

inline void EncodeZeroF32(id<MTLComputeCommandEncoder> enc,
                          id<MTLComputePipelineState> pso,
                          const MetalNTBuf& b) {
  if (b.count == 0) return;
  NTCountParams cp{static_cast<uint64_t>(b.count), 0ULL};
  [enc setComputePipelineState:pso];
  [enc setBuffer:b.buf offset:0 atIndex:0];
  [enc setBytes:&cp length:sizeof(cp) atIndex:1];
  const NSUInteger tg = 256;
  const NSUInteger ng = (static_cast<NSUInteger>(b.count) + tg - 1) / tg;
  [enc dispatchThreadgroups:MTLSizeMake(ng, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}

inline void EncodeZeroI32(id<MTLComputeCommandEncoder> enc,
                          id<MTLComputePipelineState> pso,
                          const MetalNTBuf& b) {
  if (b.count == 0) return;
  NTCountParams cp{static_cast<uint64_t>(b.count), 0ULL};
  [enc setComputePipelineState:pso];
  [enc setBuffer:b.buf offset:0 atIndex:0];
  [enc setBytes:&cp length:sizeof(cp) atIndex:1];
  const NSUInteger tg = 256;
  const NSUInteger ng = (static_cast<NSUInteger>(b.count) + tg - 1) / tg;
  [enc dispatchThreadgroups:MTLSizeMake(ng, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}

inline NSUInteger SafeGrid1D(int64_t total, NSUInteger tg) {
  if (total <= 0) return 1;
  const int64_t ng = (total + static_cast<int64_t>(tg) - 1) / static_cast<int64_t>(tg);
  return static_cast<NSUInteger>(std::min<int64_t>(65535, ng));
}

inline int32_t CapChunkRowsNT(int64_t max_rows, int32_t K, int32_t d_in, int32_t H, int32_t cap) {
  const size_t row_bytes = static_cast<size_t>(K) * static_cast<size_t>(std::max(d_in, H)) * sizeof(float);
  const int64_t mem_cap = std::max<int64_t>(1, static_cast<int64_t>(kNTMaxActivationBytes / std::max<size_t>(1, row_bytes)));
  return static_cast<int32_t>(std::max<int64_t>(1, std::min<int64_t>(max_rows, std::min<int64_t>(cap, mem_cap))));
}

inline void UnpackEvalOutHostNT(const float* src, int32_t B, int32_t C, int32_t task,
                                double y_mean, double y_std, double* dst) {
  if (task == 0) {
    for (int32_t i = 0; i < B; ++i) {
      dst[i] = static_cast<double>(src[i]) * y_std + y_mean;
    }
  } else if (task == 1) {
    for (int32_t i = 0; i < B; ++i) {
      const float pv = src[static_cast<size_t>(i) * 2u];
      const float qv = src[static_cast<size_t>(i) * 2u + 1u];
      // Preserve exact complementary tail near p = 1 so high-confidence raw log-odds match FP64.
      dst[i] = (pv > 0.5f) ? (1.0 - static_cast<double>(qv)) : static_cast<double>(pv);
    }
  } else {
    const size_t cnt = static_cast<size_t>(B) * static_cast<size_t>(C);
    for (size_t i = 0; i < cnt; ++i) {
      dst[i] = static_cast<double>(src[i]);
    }
  }
}

}  // namespace

bool HasMetalNeuralTabularDevice() {
  return metal::MetalContext::Instance().IsAvailable();
}

bool FitNeuralTabularFoldMetal(const float* x_rg_tr,
                               const float* x_na_tr,
                               const int32_t* x_cat_tr,
                               const float* y_tr_scaled,
                               int64_t n_tr,
                               const float* x_rg_va,
                               const float* x_na_va,
                               const int32_t* x_cat_va,
                               const double* y_va_raw,
                               int64_t n_va,
                               int32_t task,
                               int32_t c_out,
                               const NeuralTabularTrainConfig& cfg,
                               uint64_t fold_seed,
                               NeuralTabularFoldModel* fold,
                               std::vector<double>* out_va_raw,
                               bool* out_time_limit_reached) {
  auto& ctx = metal::MetalContext::Instance();
  if (!ctx.IsAvailable()) return false;
  if (n_tr <= 0 || n_va <= 0 ||
      n_tr > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
      n_va > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
      fold->d_in < 1 || fold->d_in > NeuralTabularModelData::kMaxDIn) {
    return false;
  }

  const bool has_deadline = (cfg.time_limit_sec > 0.0);
  const auto fold_deadline =
      std::chrono::steady_clock::now() +
      std::chrono::duration_cast<std::chrono::steady_clock::duration>(
          std::chrono::duration<double>(std::min(std::max(0.0, cfg.time_limit_sec), 1e9)));

  @autoreleasepool {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();
    const size_t max_buf = ctx.MaxBufferLength();
    MetalNTPipelines pso = MetalNTPipelines::Get(ctx);

    const int32_t n_num = fold->n_num;
    const int32_t n_na = static_cast<int32_t>(fold->na_cols.size());
    const int32_t n_cat = fold->n_cat;
    const int32_t m_freq = fold->m_freq;
    const int32_t d_in = fold->d_in;
    const int32_t H = fold->hidden_dim;
    const int32_t K = fold->k_members;
    const int32_t C = c_out;
    const int32_t eval_out_stride = (task == 1) ? 2 : C;
    const float scale_num = 1.0f / std::sqrt(1.0f + 2.0f * static_cast<float>(m_freq));
    const int32_t na_off = n_num + n_num * 2 * m_freq;
    std::vector<int32_t> cat_in_off_h(static_cast<size_t>(n_cat), 0);
    {
      int32_t cur = na_off + n_na;
      for (int32_t c = 0; c < n_cat; ++c) {
        cat_in_off_h[static_cast<size_t>(c)] = cur;
        cur += fold->cat_emb_dims[static_cast<size_t>(c)];
      }
    }

    // Prepare standardized FP32 validation targets for on-device validation loss reduction.
    const double y_mean = fold->y_mean;
    const double y_std = fold->y_std;
    const double inv_y_std = (y_std > 0.0) ? (1.0 / y_std) : 1.0;
    std::vector<float> y_va_dev_h(static_cast<size_t>(n_va));
    if (task == 0) {
      for (int64_t i = 0; i < n_va; ++i) {
        y_va_dev_h[static_cast<size_t>(i)] = static_cast<float>((y_va_raw[i] - y_mean) * inv_y_std);
      }
    } else {
      for (int64_t i = 0; i < n_va; ++i) {
        y_va_dev_h[static_cast<size_t>(i)] = static_cast<float>(y_va_raw[i]);
      }
    }

    // Size scratch buffers to actual fold sizes (and cap to bounded activation footprint).
    const int32_t raw_batch = (n_tr < 1000) ? 64 : ((n_tr < 8000) ? 128 : ((n_tr < 40000) ? 256 : 512));
    const int32_t batch_size = static_cast<int32_t>(std::min<int64_t>(raw_batch, n_tr));
    const int32_t eval_chunk = CapChunkRowsNT(n_va, K, d_in, H, 512);
    const int32_t max_B = std::max(batch_size, eval_chunk);
    const size_t max_KB = static_cast<size_t>(K) * static_cast<size_t>(max_B);

    // Stage ALL dataset and parameter uploads into ONE batched blit command buffer.
    MetalNTBatchUploader uploader;
    MetalNTBuf d_xrg_tr, d_xna_tr, d_xcat_tr, d_y_tr, d_xrg_va, d_xna_va, d_xcat_va, d_y_va;
    MetalNTBuf d_cat_dims, d_cat_offs, d_cat_inoff;
    if (!uploader.StagePrivate(dev, x_rg_tr, static_cast<size_t>(n_tr) * n_num, sizeof(float), max_buf, &d_xrg_tr) ||
        !uploader.StagePrivate(dev, x_na_tr, static_cast<size_t>(n_tr) * n_na, sizeof(float), max_buf, &d_xna_tr) ||
        !uploader.StagePrivate(dev, x_cat_tr, static_cast<size_t>(n_tr) * n_cat, sizeof(int32_t), max_buf, &d_xcat_tr) ||
        !uploader.StagePrivate(dev, y_tr_scaled, static_cast<size_t>(n_tr), sizeof(float), max_buf, &d_y_tr) ||
        !uploader.StagePrivate(dev, x_rg_va, static_cast<size_t>(n_va) * n_num, sizeof(float), max_buf, &d_xrg_va) ||
        !uploader.StagePrivate(dev, x_na_va, static_cast<size_t>(n_va) * n_na, sizeof(float), max_buf, &d_xna_va) ||
        !uploader.StagePrivate(dev, x_cat_va, static_cast<size_t>(n_va) * n_cat, sizeof(int32_t), max_buf, &d_xcat_va) ||
        !uploader.StagePrivate(dev, y_va_dev_h.data(), static_cast<size_t>(n_va), sizeof(float), max_buf, &d_y_va) ||
        !uploader.StagePrivate(dev, fold->cat_emb_dims.data(), static_cast<size_t>(n_cat), sizeof(int32_t), max_buf, &d_cat_dims) ||
        !uploader.StagePrivate(dev, fold->cat_emb_offsets.data(), static_cast<size_t>(n_cat + 1), sizeof(int32_t), max_buf, &d_cat_offs) ||
        !uploader.StagePrivate(dev, cat_in_off_h.data(), static_cast<size_t>(n_cat), sizeof(int32_t), max_buf, &d_cat_inoff)) {
      return false;
    }

    MetalNTParam p_plr, p_emb, p_R0, p_W0, p_b0, p_g0, p_R1, p_W1, p_b1, p_g1, p_R2, p_W2, p_b2, p_g2, p_Wo, p_bo;
    if (!p_plr.TryStageInit(dev, &uploader, fold->plr_freq, 0.0f, max_buf) ||
        !p_emb.TryStageInit(dev, &uploader, fold->cat_emb_weights, cfg.weight_decay, max_buf) ||
        !p_R0.TryStageInit(dev, &uploader, fold->R0, 0.0f, max_buf) || !p_W0.TryStageInit(dev, &uploader, fold->W0, cfg.weight_decay, max_buf) ||
        !p_b0.TryStageInit(dev, &uploader, fold->b0, 0.0f, max_buf) || !p_g0.TryStageInit(dev, &uploader, fold->gamma0, 0.0f, max_buf) ||
        !p_R1.TryStageInit(dev, &uploader, fold->R1, 0.0f, max_buf) || !p_W1.TryStageInit(dev, &uploader, fold->W1, cfg.weight_decay, max_buf) ||
        !p_b1.TryStageInit(dev, &uploader, fold->b1, 0.0f, max_buf) || !p_g1.TryStageInit(dev, &uploader, fold->gamma1, 0.0f, max_buf) ||
        !p_R2.TryStageInit(dev, &uploader, fold->R2, 0.0f, max_buf) || !p_W2.TryStageInit(dev, &uploader, fold->W2, cfg.weight_decay, max_buf) ||
        !p_b2.TryStageInit(dev, &uploader, fold->b2, 0.0f, max_buf) || !p_g2.TryStageInit(dev, &uploader, fold->gamma2, 0.0f, max_buf) ||
        !p_Wo.TryStageInit(dev, &uploader, fold->W_out, cfg.weight_decay, max_buf) || !p_bo.TryStageInit(dev, &uploader, fold->b_out, 0.0f, max_buf)) {
      return false;
    }
    MetalNTParam* all_params[16] = {
        &p_plr, &p_emb, &p_R0, &p_W0, &p_b0, &p_g0, &p_R1, &p_W1,
        &p_b1,  &p_g1,  &p_R2, &p_W2, &p_b2, &p_g2, &p_Wo, &p_bo};

    MetalNTBuf d_xin, d_xs0, d_pre0, d_irms0, d_norm0, d_mask0, d_h0;
    MetalNTBuf d_xs1, d_pre1, d_irms1, d_norm1, d_mask1, d_h1;
    MetalNTBuf d_xs2, d_pre2, d_irms2, d_norm2, d_mask2, d_h2;
    MetalNTBuf d_dlogits, d_dh2, d_dpre2, d_dxs2, d_dh1, d_dpre1, d_dxs1, d_dh0, d_dpre0, d_dxs0, d_dxin;
    MetalNTBuf d_gnorm_sq, d_has_nonfinite, d_perm, d_va_out, d_loss_sum, d_loss_nf;
    if (!d_xin.TryAllocPrivate(dev, static_cast<size_t>(max_B) * d_in, sizeof(float), max_buf) ||
        !d_xs0.TryAllocPrivate(dev, max_KB * d_in, sizeof(float), max_buf) ||
        !d_pre0.TryAllocPrivate(dev, max_KB * H, sizeof(float), max_buf) ||
        !d_irms0.TryAllocPrivate(dev, max_KB, sizeof(float), max_buf) ||
        !d_norm0.TryAllocPrivate(dev, max_KB * H, sizeof(float), max_buf) ||
        !d_mask0.TryAllocPrivate(dev, max_KB * H, sizeof(float), max_buf) ||
        !d_h0.TryAllocPrivate(dev, max_KB * H, sizeof(float), max_buf) ||
        !d_xs1.TryAllocPrivate(dev, max_KB * H, sizeof(float), max_buf) ||
        !d_pre1.TryAllocPrivate(dev, max_KB * H, sizeof(float), max_buf) ||
        !d_irms1.TryAllocPrivate(dev, max_KB, sizeof(float), max_buf) ||
        !d_norm1.TryAllocPrivate(dev, max_KB * H, sizeof(float), max_buf) ||
        !d_mask1.TryAllocPrivate(dev, max_KB * H, sizeof(float), max_buf) ||
        !d_h1.TryAllocPrivate(dev, max_KB * H, sizeof(float), max_buf) ||
        !d_xs2.TryAllocPrivate(dev, max_KB * H, sizeof(float), max_buf) ||
        !d_pre2.TryAllocPrivate(dev, max_KB * H, sizeof(float), max_buf) ||
        !d_irms2.TryAllocPrivate(dev, max_KB, sizeof(float), max_buf) ||
        !d_norm2.TryAllocPrivate(dev, max_KB * H, sizeof(float), max_buf) ||
        !d_mask2.TryAllocPrivate(dev, max_KB * H, sizeof(float), max_buf) ||
        !d_h2.TryAllocPrivate(dev, max_KB * H, sizeof(float), max_buf) ||
        !d_dlogits.TryAllocPrivate(dev, max_KB * C, sizeof(float), max_buf) ||
        !d_dh2.TryAllocPrivate(dev, max_KB * H, sizeof(float), max_buf) ||
        !d_dpre2.TryAllocPrivate(dev, max_KB * H, sizeof(float), max_buf) ||
        !d_dxs2.TryAllocPrivate(dev, max_KB * H, sizeof(float), max_buf) ||
        !d_dh1.TryAllocPrivate(dev, max_KB * H, sizeof(float), max_buf) ||
        !d_dpre1.TryAllocPrivate(dev, max_KB * H, sizeof(float), max_buf) ||
        !d_dxs1.TryAllocPrivate(dev, max_KB * H, sizeof(float), max_buf) ||
        !d_dh0.TryAllocPrivate(dev, max_KB * H, sizeof(float), max_buf) ||
        !d_dpre0.TryAllocPrivate(dev, max_KB * H, sizeof(float), max_buf) ||
        !d_dxs0.TryAllocPrivate(dev, max_KB * d_in, sizeof(float), max_buf) ||
        !d_dxin.TryAllocPrivate(dev, static_cast<size_t>(max_B) * d_in, sizeof(float), max_buf) ||
        !d_gnorm_sq.TryAllocPrivate(dev, 1, sizeof(float), max_buf) ||
        !d_has_nonfinite.TryAllocPrivate(dev, 1, sizeof(int32_t), max_buf) ||
        !d_perm.TryAllocShared(dev, static_cast<size_t>(n_tr), sizeof(int32_t), max_buf) ||
        !d_va_out.TryAllocShared(dev, static_cast<size_t>(eval_chunk) * static_cast<size_t>(eval_out_stride), sizeof(float), max_buf) ||
        !d_loss_sum.TryAllocShared(dev, 1, sizeof(float), max_buf) ||
        !d_loss_nf.TryAllocShared(dev, 1, sizeof(int32_t), max_buf)) {
      return false;
    }

    // Commit all initial dataset & parameter uploads in ONE single GPU blit submission.
    uploader.Commit(queue, "FitInitUpload");

    const float drop_p = std::max(0.0f, std::min(0.5f, cfg.dropout));
    const float keep_scale = (drop_p > 0.0f) ? (1.0f / (1.0f - drop_p)) : 1.0f;
    const NSUInteger rms_tg = (H >= 256) ? 256 : ((H >= 128) ? 128 : 64);

    // Encode forward pass of one validation chunk into an existing compute encoder.
    auto encode_val_chunk = [&](id<MTLComputeCommandEncoder> enc, int64_t r0, int32_t B, bool use_best) {
      const int32_t KB = K * B;
      const int64_t kbd_in = static_cast<int64_t>(KB) * d_in;
      const int64_t kbh = static_cast<int64_t>(KB) * H;
      auto W = [&](const MetalNTParam& p) { return use_best ? p.best.buf : p.w.buf; };

      NTInputParams ip{B, static_cast<int32_t>(r0), n_num, m_freq, n_na, n_cat, d_in, 0, scale_num, 0, 0, 0};
      [enc setComputePipelineState:pso.assemble_input];
      [enc setBuffer:d_xrg_va.buf offset:0 atIndex:0];
      [enc setBuffer:d_xna_va.buf offset:0 atIndex:1];
      [enc setBuffer:d_xcat_va.buf offset:0 atIndex:2];
      [enc setBuffer:d_perm.buf offset:0 atIndex:3];
      [enc setBuffer:W(p_plr) offset:0 atIndex:4];
      [enc setBuffer:W(p_emb) offset:0 atIndex:5];
      [enc setBuffer:d_cat_dims.buf offset:0 atIndex:6];
      [enc setBuffer:d_cat_offs.buf offset:0 atIndex:7];
      [enc setBuffer:d_cat_inoff.buf offset:0 atIndex:8];
      [enc setBuffer:d_xin.buf offset:0 atIndex:9];
      [enc setBytes:&ip length:sizeof(ip) atIndex:10];
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((B + 127) / 128), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

      NTScaleParams sp0{K, B, d_in, 0};
      [enc setComputePipelineState:pso.bcast_scale];
      [enc setBuffer:d_xin.buf offset:0 atIndex:0];
      [enc setBuffer:W(p_R0) offset:0 atIndex:1];
      [enc setBuffer:d_xs0.buf offset:0 atIndex:2];
      [enc setBytes:&sp0 length:sizeof(sp0) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(SafeGrid1D(kbd_in, 256), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      EncodeGemm(enc, pso.gemm_nn, d_xs0.buf, W(p_W0), d_pre0.buf, KB, H, d_in);
      NTRmsParams rp0{0ULL, B, H, 0.0f, 1.0f, 0u, 0u};
      [enc setComputePipelineState:pso.rms_fwd];
      [enc setBuffer:d_pre0.buf offset:0 atIndex:0];
      [enc setBuffer:W(p_b0) offset:0 atIndex:1];
      [enc setBuffer:W(p_g0) offset:0 atIndex:2];
      [enc setBuffer:d_h0.buf offset:0 atIndex:3];
      [enc setBuffer:d_irms0.buf offset:0 atIndex:4];
      [enc setBuffer:d_norm0.buf offset:0 atIndex:5];
      [enc setBuffer:d_mask0.buf offset:0 atIndex:6];
      [enc setBuffer:d_h0.buf offset:0 atIndex:7];
      [enc setBytes:&rp0 length:sizeof(rp0) atIndex:8];
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(KB), 1, 1) threadsPerThreadgroup:MTLSizeMake(rms_tg, 1, 1)];

      NTScaleParams sph{K, B, H, 0};
      [enc setComputePipelineState:pso.member_scale];
      [enc setBuffer:d_h0.buf offset:0 atIndex:0];
      [enc setBuffer:W(p_R1) offset:0 atIndex:1];
      [enc setBuffer:d_xs1.buf offset:0 atIndex:2];
      [enc setBytes:&sph length:sizeof(sph) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(SafeGrid1D(kbh, 256), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      EncodeGemm(enc, pso.gemm_nn, d_xs1.buf, W(p_W1), d_pre1.buf, KB, H, H);
      NTRmsParams rp1{0ULL, B, H, 0.0f, 1.0f, 1u, 0u};
      [enc setComputePipelineState:pso.rms_fwd];
      [enc setBuffer:d_pre1.buf offset:0 atIndex:0];
      [enc setBuffer:W(p_b1) offset:0 atIndex:1];
      [enc setBuffer:W(p_g1) offset:0 atIndex:2];
      [enc setBuffer:d_h0.buf offset:0 atIndex:3];
      [enc setBuffer:d_irms1.buf offset:0 atIndex:4];
      [enc setBuffer:d_norm1.buf offset:0 atIndex:5];
      [enc setBuffer:d_mask1.buf offset:0 atIndex:6];
      [enc setBuffer:d_h1.buf offset:0 atIndex:7];
      [enc setBytes:&rp1 length:sizeof(rp1) atIndex:8];
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(KB), 1, 1) threadsPerThreadgroup:MTLSizeMake(rms_tg, 1, 1)];

      [enc setComputePipelineState:pso.member_scale];
      [enc setBuffer:d_h1.buf offset:0 atIndex:0];
      [enc setBuffer:W(p_R2) offset:0 atIndex:1];
      [enc setBuffer:d_xs2.buf offset:0 atIndex:2];
      [enc setBytes:&sph length:sizeof(sph) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(SafeGrid1D(kbh, 256), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      EncodeGemm(enc, pso.gemm_nn, d_xs2.buf, W(p_W2), d_pre2.buf, KB, H, H);
      [enc setComputePipelineState:pso.rms_fwd];
      [enc setBuffer:d_pre2.buf offset:0 atIndex:0];
      [enc setBuffer:W(p_b2) offset:0 atIndex:1];
      [enc setBuffer:W(p_g2) offset:0 atIndex:2];
      [enc setBuffer:d_h1.buf offset:0 atIndex:3];
      [enc setBuffer:d_irms2.buf offset:0 atIndex:4];
      [enc setBuffer:d_norm2.buf offset:0 atIndex:5];
      [enc setBuffer:d_mask2.buf offset:0 atIndex:6];
      [enc setBuffer:d_h2.buf offset:0 atIndex:7];
      [enc setBytes:&rp1 length:sizeof(rp1) atIndex:8];
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(KB), 1, 1) threadsPerThreadgroup:MTLSizeMake(rms_tg, 1, 1)];

      NTHeadParams hp{K, B, H, C, 0, task, 0, 0};
      [enc setComputePipelineState:pso.head_eval_avg];
      [enc setBuffer:d_h2.buf offset:0 atIndex:0];
      [enc setBuffer:W(p_Wo) offset:0 atIndex:1];
      [enc setBuffer:W(p_bo) offset:0 atIndex:2];
      [enc setBuffer:d_va_out.buf offset:0 atIndex:3];
      [enc setBytes:&hp length:sizeof(hp) atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((B + 127) / 128), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    };

    // Compute scalar validation loss purely on GPU (reads back ONLY 8 bytes per epoch).
    auto eval_val_loss_gpu = [&]() -> double {
      *reinterpret_cast<float*>([d_loss_sum.buf contents]) = 0.0f;
      *reinterpret_cast<int32_t*>([d_loss_nf.buf contents]) = 0;
      @autoreleasepool {
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        for (int64_t r0 = 0; r0 < n_va; r0 += eval_chunk) {
          const int32_t B = static_cast<int32_t>(std::min<int64_t>(eval_chunk, n_va - r0));
          encode_val_chunk(enc, r0, B, /*use_best=*/false);
          NTEvalLossParams lp{B, C, static_cast<int32_t>(r0), task};
          const NSUInteger nb = static_cast<NSUInteger>(std::min<int32_t>(64, (B + 255) / 256));
          [enc setComputePipelineState:pso.eval_loss_chunk];
          [enc setBuffer:d_va_out.buf offset:0 atIndex:0];
          [enc setBuffer:d_y_va.buf offset:0 atIndex:1];
          [enc setBuffer:d_loss_sum.buf offset:0 atIndex:2];
          [enc setBuffer:d_loss_nf.buf offset:0 atIndex:3];
          [enc setBytes:&lp length:sizeof(lp) atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake(nb, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        CheckNTCmd(cmd, "EvalValLoss");
      }
      if (*reinterpret_cast<const int32_t*>([d_loss_nf.buf contents]) != 0) {
        return std::numeric_limits<double>::quiet_NaN();
      }
      const double sum = static_cast<double>(*reinterpret_cast<const float*>([d_loss_sum.buf contents]));
      if (!std::isfinite(sum)) return std::numeric_limits<double>::quiet_NaN();
      if (task == 0) {
        const double rmse = y_std * std::sqrt(sum / static_cast<double>(n_va));
        return std::isfinite(rmse) ? rmse : std::numeric_limits<double>::quiet_NaN();
      }
      return sum / static_cast<double>(n_va);
    };

    // Materialize final OOF validation predictions ONCE at the end of training using `best` weights.
    auto materialize_best_val = [&](std::vector<double>* va_pred) {
      va_pred->assign(static_cast<size_t>(n_va) * static_cast<size_t>(C), 0.0);
      for (int64_t r0 = 0; r0 < n_va; r0 += eval_chunk) {
        const int32_t B = static_cast<int32_t>(std::min<int64_t>(eval_chunk, n_va - r0));
        @autoreleasepool {
          id<MTLCommandBuffer> cmd = [queue commandBuffer];
          id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
          encode_val_chunk(enc, r0, B, /*use_best=*/true);
          [enc endEncoding];
          [cmd commit];
          [cmd waitUntilCompleted];
          CheckNTCmd(cmd, "MaterializeBestVal");
        }
        UnpackEvalOutHostNT(reinterpret_cast<const float*>([d_va_out.buf contents]), B, C, task, y_mean, y_std,
                            va_pred->data() + static_cast<size_t>(r0) * static_cast<size_t>(C));
      }
    };

    double best_loss = eval_val_loss_gpu();
    if (!std::isfinite(best_loss)) {
      Log::Fatal("FLC_NeuralTabularFitCV: initial Metal validation evaluation produced non-finite loss");
    }
    int32_t best_ep = 0;
    int32_t no_improve = 0;

    // Shuffle directly in-place inside shared d_perm buffer (zero duplicate host vector / zero memcpy).
    auto* perm_ptr = reinterpret_cast<int32_t*>([d_perm.buf contents]);
    std::iota(perm_ptr, perm_ptr + n_tr, 0);
    uint64_t shuffle_rng = fold_seed ^ 0x517cc1b727220a95ULL;
    uint64_t drop_rng = fold_seed ^ 0x243f6a8885a308d3ULL;
    int64_t adam_step = 0;
    const int32_t warmup = std::min<int32_t>(5, std::max<int32_t>(1, cfg.max_epochs / 10));
    bool tl_hit_mid_epoch = false;

    for (int32_t ep = 0; ep < cfg.max_epochs; ++ep) {
      if (has_deadline && std::chrono::steady_clock::now() >= fold_deadline) {
        if (out_time_limit_reached != nullptr) *out_time_limit_reached = true;
        break;
      }
      for (int64_t i = n_tr - 1; i > 0; --i) {
        const int64_t j = static_cast<int64_t>(SplitMix64HostNT(&shuffle_rng) % static_cast<uint64_t>(i + 1));
        std::swap(perm_ptr[i], perm_ptr[j]);
      }

      float lr = cfg.learning_rate;
      if (ep < warmup) {
        lr *= static_cast<float>(ep + 1) / static_cast<float>(warmup);
      } else {
        const float prog = static_cast<float>(ep - warmup) / static_cast<float>(std::max<int32_t>(1, cfg.max_epochs - warmup));
        lr *= 0.05f + 0.95f * 0.5f * (1.0f + std::cos(3.14159265358979323846f * prog));
      }

      constexpr int64_t kBatchesPerCB = 16;
      for (int64_t b_chunk = 0; b_chunk < n_tr; b_chunk += kBatchesPerCB * batch_size) {
        if (has_deadline && std::chrono::steady_clock::now() >= fold_deadline) {
          if (out_time_limit_reached != nullptr) *out_time_limit_reached = true;
          tl_hit_mid_epoch = true;
          break;
        }
        @autoreleasepool {
          id<MTLCommandBuffer> cmd = [queue commandBuffer];
          id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
          bool any_encoded = false;
          for (int64_t bi = 0; bi < kBatchesPerCB; ++bi) {
            const int64_t b0_idx = b_chunk + bi * batch_size;
            if (b0_idx >= n_tr) break;
            const int32_t B = static_cast<int32_t>(std::min<int64_t>(batch_size, n_tr - b0_idx));
            if (B < 2 && b0_idx > 0) break;
            any_encoded = true;

            const int32_t KB = K * B;
            const int64_t kbd_in = static_cast<int64_t>(KB) * d_in;
            const int64_t kbh = static_cast<int64_t>(KB) * H;
            ++adam_step;
            const uint64_t dseed0 = SplitMix64HostNT(&drop_rng);
            const uint64_t dseed1 = SplitMix64HostNT(&drop_rng);
            const uint64_t dseed2 = SplitMix64HostNT(&drop_rng);

            // Forward
            NTInputParams ip{B, static_cast<int32_t>(b0_idx), n_num, m_freq, n_na, n_cat, d_in, 1, scale_num, 0, 0, 0};
            [enc setComputePipelineState:pso.assemble_input];
            [enc setBuffer:d_xrg_tr.buf offset:0 atIndex:0];
            [enc setBuffer:d_xna_tr.buf offset:0 atIndex:1];
            [enc setBuffer:d_xcat_tr.buf offset:0 atIndex:2];
            [enc setBuffer:d_perm.buf offset:0 atIndex:3];
            [enc setBuffer:p_plr.w.buf offset:0 atIndex:4];
            [enc setBuffer:p_emb.w.buf offset:0 atIndex:5];
            [enc setBuffer:d_cat_dims.buf offset:0 atIndex:6];
            [enc setBuffer:d_cat_offs.buf offset:0 atIndex:7];
            [enc setBuffer:d_cat_inoff.buf offset:0 atIndex:8];
            [enc setBuffer:d_xin.buf offset:0 atIndex:9];
            [enc setBytes:&ip length:sizeof(ip) atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((B + 127) / 128), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            NTScaleParams sp0{K, B, d_in, 0};
            [enc setComputePipelineState:pso.bcast_scale];
            [enc setBuffer:d_xin.buf offset:0 atIndex:0];
            [enc setBuffer:p_R0.w.buf offset:0 atIndex:1];
            [enc setBuffer:d_xs0.buf offset:0 atIndex:2];
            [enc setBytes:&sp0 length:sizeof(sp0) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(SafeGrid1D(kbd_in, 256), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            EncodeGemm(enc, pso.gemm_nn, d_xs0.buf, p_W0.w.buf, d_pre0.buf, KB, H, d_in);
            NTRmsParams rp0{dseed0, B, H, drop_p, keep_scale, 0u, 1u};
            [enc setComputePipelineState:pso.rms_fwd];
            [enc setBuffer:d_pre0.buf offset:0 atIndex:0];
            [enc setBuffer:p_b0.w.buf offset:0 atIndex:1];
            [enc setBuffer:p_g0.w.buf offset:0 atIndex:2];
            [enc setBuffer:d_h0.buf offset:0 atIndex:3];
            [enc setBuffer:d_irms0.buf offset:0 atIndex:4];
            [enc setBuffer:d_norm0.buf offset:0 atIndex:5];
            [enc setBuffer:d_mask0.buf offset:0 atIndex:6];
            [enc setBuffer:d_h0.buf offset:0 atIndex:7];
            [enc setBytes:&rp0 length:sizeof(rp0) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(KB), 1, 1) threadsPerThreadgroup:MTLSizeMake(rms_tg, 1, 1)];

            NTScaleParams sph{K, B, H, 0};
            [enc setComputePipelineState:pso.member_scale];
            [enc setBuffer:d_h0.buf offset:0 atIndex:0];
            [enc setBuffer:p_R1.w.buf offset:0 atIndex:1];
            [enc setBuffer:d_xs1.buf offset:0 atIndex:2];
            [enc setBytes:&sph length:sizeof(sph) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(SafeGrid1D(kbh, 256), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            EncodeGemm(enc, pso.gemm_nn, d_xs1.buf, p_W1.w.buf, d_pre1.buf, KB, H, H);
            NTRmsParams rp1{dseed1, B, H, drop_p, keep_scale, 1u, 1u};
            [enc setComputePipelineState:pso.rms_fwd];
            [enc setBuffer:d_pre1.buf offset:0 atIndex:0];
            [enc setBuffer:p_b1.w.buf offset:0 atIndex:1];
            [enc setBuffer:p_g1.w.buf offset:0 atIndex:2];
            [enc setBuffer:d_h0.buf offset:0 atIndex:3];
            [enc setBuffer:d_irms1.buf offset:0 atIndex:4];
            [enc setBuffer:d_norm1.buf offset:0 atIndex:5];
            [enc setBuffer:d_mask1.buf offset:0 atIndex:6];
            [enc setBuffer:d_h1.buf offset:0 atIndex:7];
            [enc setBytes:&rp1 length:sizeof(rp1) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(KB), 1, 1) threadsPerThreadgroup:MTLSizeMake(rms_tg, 1, 1)];

            [enc setComputePipelineState:pso.member_scale];
            [enc setBuffer:d_h1.buf offset:0 atIndex:0];
            [enc setBuffer:p_R2.w.buf offset:0 atIndex:1];
            [enc setBuffer:d_xs2.buf offset:0 atIndex:2];
            [enc setBytes:&sph length:sizeof(sph) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(SafeGrid1D(kbh, 256), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            EncodeGemm(enc, pso.gemm_nn, d_xs2.buf, p_W2.w.buf, d_pre2.buf, KB, H, H);
            NTRmsParams rp2{dseed2, B, H, drop_p, keep_scale, 1u, 1u};
            [enc setComputePipelineState:pso.rms_fwd];
            [enc setBuffer:d_pre2.buf offset:0 atIndex:0];
            [enc setBuffer:p_b2.w.buf offset:0 atIndex:1];
            [enc setBuffer:p_g2.w.buf offset:0 atIndex:2];
            [enc setBuffer:d_h1.buf offset:0 atIndex:3];
            [enc setBuffer:d_irms2.buf offset:0 atIndex:4];
            [enc setBuffer:d_norm2.buf offset:0 atIndex:5];
            [enc setBuffer:d_mask2.buf offset:0 atIndex:6];
            [enc setBuffer:d_h2.buf offset:0 atIndex:7];
            [enc setBytes:&rp2 length:sizeof(rp2) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(KB), 1, 1) threadsPerThreadgroup:MTLSizeMake(rms_tg, 1, 1)];

            // Head forward + backward
            NTHeadParams hp{K, B, H, C, static_cast<int32_t>(b0_idx), task, 0, 0};
            [enc setComputePipelineState:pso.head_fwd_loss];
            [enc setBuffer:d_h2.buf offset:0 atIndex:0];
            [enc setBuffer:p_Wo.w.buf offset:0 atIndex:1];
            [enc setBuffer:p_bo.w.buf offset:0 atIndex:2];
            [enc setBuffer:d_y_tr.buf offset:0 atIndex:3];
            [enc setBuffer:d_perm.buf offset:0 atIndex:4];
            [enc setBuffer:d_dlogits.buf offset:0 atIndex:5];
            [enc setBytes:&hp length:sizeof(hp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((KB + 127) / 128), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso.head_bwd_w];
            [enc setBuffer:d_h2.buf offset:0 atIndex:0];
            [enc setBuffer:d_dlogits.buf offset:0 atIndex:1];
            [enc setBuffer:p_Wo.g.buf offset:0 atIndex:2];
            [enc setBuffer:p_bo.g.buf offset:0 atIndex:3];
            [enc setBytes:&hp length:sizeof(hp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(SafeGrid1D(static_cast<int64_t>(K) * H * C, 256), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:pso.head_bwd_h2];
            [enc setBuffer:d_dlogits.buf offset:0 atIndex:0];
            [enc setBuffer:p_Wo.w.buf offset:0 atIndex:1];
            [enc setBuffer:d_dh2.buf offset:0 atIndex:2];
            [enc setBytes:&hp length:sizeof(hp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(SafeGrid1D(kbh, 256), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // Layer 2 Backward
            EncodeZeroF32(enc, pso.zero_f32, p_g2.g);
            EncodeZeroF32(enc, pso.zero_f32, p_b2.g);
            EncodeZeroF32(enc, pso.zero_f32, p_R2.g);
            [enc setComputePipelineState:pso.rms_bwd];
            [enc setBuffer:d_dh2.buf offset:0 atIndex:0];
            [enc setBuffer:d_mask2.buf offset:0 atIndex:1];
            [enc setBuffer:d_norm2.buf offset:0 atIndex:2];
            [enc setBuffer:d_pre2.buf offset:0 atIndex:3];
            [enc setBuffer:d_irms2.buf offset:0 atIndex:4];
            [enc setBuffer:p_g2.w.buf offset:0 atIndex:5];
            [enc setBuffer:p_g2.g.buf offset:0 atIndex:6];
            [enc setBuffer:p_b2.g.buf offset:0 atIndex:7];
            [enc setBuffer:d_dpre2.buf offset:0 atIndex:8];
            [enc setBytes:&rp2 length:sizeof(rp2) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(KB), 1, 1) threadsPerThreadgroup:MTLSizeMake(rms_tg, 1, 1)];
            EncodeGemm(enc, pso.gemm_tn, d_xs2.buf, d_dpre2.buf, p_W2.g.buf, H, H, KB);
            EncodeGemm(enc, pso.gemm_nt, d_dpre2.buf, p_W2.w.buf, d_dxs2.buf, KB, H, H);
            [enc setComputePipelineState:pso.member_bwd];
            [enc setBuffer:d_dxs2.buf offset:0 atIndex:0];
            [enc setBuffer:d_h1.buf offset:0 atIndex:1];
            [enc setBuffer:p_R2.w.buf offset:0 atIndex:2];
            [enc setBuffer:d_dh2.buf offset:0 atIndex:3];
            [enc setBuffer:p_R2.g.buf offset:0 atIndex:4];
            [enc setBuffer:d_dh1.buf offset:0 atIndex:5];
            [enc setBytes:&sph length:sizeof(sph) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(SafeGrid1D(kbh, 256), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // Layer 1 Backward
            EncodeZeroF32(enc, pso.zero_f32, p_g1.g);
            EncodeZeroF32(enc, pso.zero_f32, p_b1.g);
            EncodeZeroF32(enc, pso.zero_f32, p_R1.g);
            [enc setComputePipelineState:pso.rms_bwd];
            [enc setBuffer:d_dh1.buf offset:0 atIndex:0];
            [enc setBuffer:d_mask1.buf offset:0 atIndex:1];
            [enc setBuffer:d_norm1.buf offset:0 atIndex:2];
            [enc setBuffer:d_pre1.buf offset:0 atIndex:3];
            [enc setBuffer:d_irms1.buf offset:0 atIndex:4];
            [enc setBuffer:p_g1.w.buf offset:0 atIndex:5];
            [enc setBuffer:p_g1.g.buf offset:0 atIndex:6];
            [enc setBuffer:p_b1.g.buf offset:0 atIndex:7];
            [enc setBuffer:d_dpre1.buf offset:0 atIndex:8];
            [enc setBytes:&rp1 length:sizeof(rp1) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(KB), 1, 1) threadsPerThreadgroup:MTLSizeMake(rms_tg, 1, 1)];
            EncodeGemm(enc, pso.gemm_tn, d_xs1.buf, d_dpre1.buf, p_W1.g.buf, H, H, KB);
            EncodeGemm(enc, pso.gemm_nt, d_dpre1.buf, p_W1.w.buf, d_dxs1.buf, KB, H, H);
            [enc setComputePipelineState:pso.member_bwd];
            [enc setBuffer:d_dxs1.buf offset:0 atIndex:0];
            [enc setBuffer:d_h0.buf offset:0 atIndex:1];
            [enc setBuffer:p_R1.w.buf offset:0 atIndex:2];
            [enc setBuffer:d_dh1.buf offset:0 atIndex:3];
            [enc setBuffer:p_R1.g.buf offset:0 atIndex:4];
            [enc setBuffer:d_dh0.buf offset:0 atIndex:5];
            [enc setBytes:&sph length:sizeof(sph) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(SafeGrid1D(kbh, 256), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // Layer 0 Backward
            EncodeZeroF32(enc, pso.zero_f32, p_g0.g);
            EncodeZeroF32(enc, pso.zero_f32, p_b0.g);
            EncodeZeroF32(enc, pso.zero_f32, p_R0.g);
            EncodeZeroF32(enc, pso.zero_f32, d_dxin);
            [enc setComputePipelineState:pso.rms_bwd];
            [enc setBuffer:d_dh0.buf offset:0 atIndex:0];
            [enc setBuffer:d_mask0.buf offset:0 atIndex:1];
            [enc setBuffer:d_norm0.buf offset:0 atIndex:2];
            [enc setBuffer:d_pre0.buf offset:0 atIndex:3];
            [enc setBuffer:d_irms0.buf offset:0 atIndex:4];
            [enc setBuffer:p_g0.w.buf offset:0 atIndex:5];
            [enc setBuffer:p_g0.g.buf offset:0 atIndex:6];
            [enc setBuffer:p_b0.g.buf offset:0 atIndex:7];
            [enc setBuffer:d_dpre0.buf offset:0 atIndex:8];
            [enc setBytes:&rp0 length:sizeof(rp0) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(KB), 1, 1) threadsPerThreadgroup:MTLSizeMake(rms_tg, 1, 1)];
            EncodeGemm(enc, pso.gemm_tn, d_xs0.buf, d_dpre0.buf, p_W0.g.buf, d_in, H, KB);
            EncodeGemm(enc, pso.gemm_nt, d_dpre0.buf, p_W0.w.buf, d_dxs0.buf, KB, d_in, H);
            [enc setComputePipelineState:pso.bcast_bwd];
            [enc setBuffer:d_dxs0.buf offset:0 atIndex:0];
            [enc setBuffer:d_xin.buf offset:0 atIndex:1];
            [enc setBuffer:p_R0.w.buf offset:0 atIndex:2];
            [enc setBuffer:p_R0.g.buf offset:0 atIndex:3];
            [enc setBuffer:d_dxin.buf offset:0 atIndex:4];
            [enc setBytes:&sp0 length:sizeof(sp0) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(SafeGrid1D(kbd_in, 256), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // PLR + CatEmb Backward
            EncodeZeroF32(enc, pso.zero_f32, p_plr.g);
            EncodeZeroF32(enc, pso.zero_f32, p_emb.g);
            if ((n_num > 0 && m_freq > 0) || fold->total_cat_emb_dim > 0) {
              [enc setComputePipelineState:pso.input_bwd];
              [enc setBuffer:d_dxin.buf offset:0 atIndex:0];
              [enc setBuffer:d_xrg_tr.buf offset:0 atIndex:1];
              [enc setBuffer:d_xcat_tr.buf offset:0 atIndex:2];
              [enc setBuffer:d_perm.buf offset:0 atIndex:3];
              [enc setBuffer:p_plr.w.buf offset:0 atIndex:4];
              [enc setBuffer:d_cat_dims.buf offset:0 atIndex:5];
              [enc setBuffer:d_cat_offs.buf offset:0 atIndex:6];
              [enc setBuffer:d_cat_inoff.buf offset:0 atIndex:7];
              [enc setBuffer:p_plr.g.buf offset:0 atIndex:8];
              [enc setBuffer:p_emb.g.buf offset:0 atIndex:9];
              [enc setBytes:&ip length:sizeof(ip) atIndex:10];
              [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((B + 127) / 128), 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            // Global gradient norm + AdamW
            EncodeZeroF32(enc, pso.zero_f32, d_gnorm_sq);
            EncodeZeroI32(enc, pso.zero_i32, d_has_nonfinite);
            for (MetalNTParam* pp : all_params) {
              if (pp->g.count > 0) {
                NTCountParams cp{static_cast<uint64_t>(pp->g.count), 0ULL};
                const NSUInteger nb = static_cast<NSUInteger>(std::min<size_t>(64, (pp->g.count + 255) / 256));
                [enc setComputePipelineState:pso.grad_norm_sq];
                [enc setBuffer:pp->g.buf offset:0 atIndex:0];
                [enc setBuffer:d_gnorm_sq.buf offset:0 atIndex:1];
                [enc setBuffer:d_has_nonfinite.buf offset:0 atIndex:2];
                [enc setBytes:&cp length:sizeof(cp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(nb, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
              }
            }
            const float bc1 = 1.0f - std::pow(0.9f, static_cast<float>(adam_step));
            const float bc2 = 1.0f - std::pow(0.999f, static_cast<float>(adam_step));
            for (MetalNTParam* pp : all_params) {
              if (pp->w.count > 0) {
                NTAdamParams ap{static_cast<uint64_t>(pp->w.count), lr, pp->wd, bc1, bc2};
                const NSUInteger nb = static_cast<NSUInteger>((pp->w.count + 255) / 256);
                [enc setComputePipelineState:pso.adamw];
                [enc setBuffer:pp->w.buf offset:0 atIndex:0];
                [enc setBuffer:pp->g.buf offset:0 atIndex:1];
                [enc setBuffer:pp->m.buf offset:0 atIndex:2];
                [enc setBuffer:pp->v.buf offset:0 atIndex:3];
                [enc setBuffer:d_gnorm_sq.buf offset:0 atIndex:4];
                [enc setBuffer:d_has_nonfinite.buf offset:0 atIndex:5];
                [enc setBytes:&ap length:sizeof(ap) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(nb, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
              }
            }
          }
          [enc endEncoding];
          if (any_encoded) {
            [cmd commit];
            [cmd waitUntilCompleted];
            CheckNTCmd(cmd, "TrainBatchChunk");
          }
        }
      }
      if (tl_hit_mid_epoch) break;

      const double va_loss = eval_val_loss_gpu();
      if (std::isfinite(va_loss) && va_loss + 1e-7 < best_loss) {
        best_loss = va_loss;
        best_ep = ep + 1;
        @autoreleasepool {
          id<MTLCommandBuffer> cb = [queue commandBuffer];
          id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
          for (MetalNTParam* pp : all_params) {
            if (pp->w.count > 0) {
              [blit copyFromBuffer:pp->w.buf sourceOffset:0 toBuffer:pp->best.buf destinationOffset:0
                              size:pp->w.count * sizeof(float)];
            }
          }
          [blit endEncoding];
          [cb commit];
          [cb waitUntilCompleted];
          CheckNTCmd(cb, "SaveBest");
        }
        no_improve = 0;
      } else {
        ++no_improve;
        if (no_improve >= cfg.patience) break;
      }
    }

    // Materialize winning epoch's OOF validation predictions ONCE after training completes.
    materialize_best_val(out_va_raw);

    // Allocate all download staging buffers BEFORE opening the blit encoder (safe under exceptions).
    std::vector<float>* host_vecs[16] = {
        &fold->plr_freq, &fold->cat_emb_weights, &fold->R0, &fold->W0, &fold->b0, &fold->gamma0,
        &fold->R1,       &fold->W1,              &fold->b1, &fold->gamma1, &fold->R2, &fold->W2,
        &fold->b2,       &fold->gamma2,          &fold->W_out, &fold->b_out};
    std::vector<id<MTLBuffer>> stages(16, nil);
    for (int i = 0; i < 16; ++i) {
      const size_t n = all_params[i]->best.count;
      if (n > 0) {
        stages[i] = [dev newBufferWithLength:n * sizeof(float) options:MTLResourceStorageModeShared];
        if (stages[i] == nil) {
          Log::Fatal("Metal NeuralTabular: failed to allocate download staging buffer.");
        }
      }
    }
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
      for (int i = 0; i < 16; ++i) {
        if (stages[i] != nil) {
          [blit copyFromBuffer:all_params[i]->best.buf sourceOffset:0 toBuffer:stages[i] destinationOffset:0
                          size:all_params[i]->best.count * sizeof(float)];
        }
      }
      [blit endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      CheckNTCmd(cb, "DownloadBest");
      for (int i = 0; i < 16; ++i) {
        if (stages[i] != nil) {
          std::memcpy(host_vecs[i]->data(), [stages[i] contents], all_params[i]->best.count * sizeof(float));
        }
      }
    }

    fold->best_epoch = best_ep;
    fold->best_val_loss = best_loss;
    return true;
  }
}

bool PredictNeuralTabularFoldMetal(const NeuralTabularFoldModel& fold,
                                   const float* x_rg,
                                   const float* x_na,
                                   const int32_t* x_cat,
                                   int64_t n_rows,
                                   int32_t task,
                                   std::vector<double>* out_fold_pred) {
  auto& ctx = metal::MetalContext::Instance();
  if (!ctx.IsAvailable()) return false;
  if (n_rows > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
      fold.d_in < 1 || fold.d_in > NeuralTabularModelData::kMaxDIn) {
    return false;
  }
  out_fold_pred->assign(static_cast<size_t>(n_rows) * static_cast<size_t>(fold.c_out), 0.0);
  if (n_rows == 0) return true;

  @autoreleasepool {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();
    const size_t max_buf = ctx.MaxBufferLength();
    MetalNTPipelines pso = MetalNTPipelines::Get(ctx);

    const int32_t n_num = fold.n_num;
    const int32_t n_na = static_cast<int32_t>(fold.na_cols.size());
    const int32_t n_cat = fold.n_cat;
    const int32_t m_freq = fold.m_freq;
    const int32_t d_in = fold.d_in;
    const int32_t H = fold.hidden_dim;
    const int32_t K = fold.k_members;
    const int32_t C = fold.c_out;
    const int32_t eval_out_stride = (task == 1) ? 2 : C;
    const float scale_num = 1.0f / std::sqrt(1.0f + 2.0f * static_cast<float>(m_freq));
    const int32_t na_off = n_num + n_num * 2 * m_freq;
    std::vector<int32_t> cat_in_off_h(static_cast<size_t>(n_cat), 0);
    {
      int32_t cur = na_off + n_na;
      for (int32_t c = 0; c < n_cat; ++c) {
        cat_in_off_h[static_cast<size_t>(c)] = cur;
        cur += fold.cat_emb_dims[static_cast<size_t>(c)];
      }
    }

    // Cap chunk size by actual row count and bounded activation memory.
    const int32_t chunk = CapChunkRowsNT(n_rows, K, d_in, H, 1024);
    const size_t max_KB = static_cast<size_t>(K) * static_cast<size_t>(chunk);

    // Stage ALL 22 input & weight uploads into ONE batched blit command buffer (instead of 22 waits).
    MetalNTBatchUploader uploader;
    MetalNTBuf d_xrg, d_xna, d_xcat, d_cat_dims, d_cat_offs, d_cat_inoff;
    MetalNTBuf d_plr, d_emb, d_R0, d_W0, d_b0, d_g0, d_R1, d_W1, d_b1, d_g1, d_R2, d_W2, d_b2, d_g2, d_Wo, d_bo;
    MetalNTBuf d_xin, d_xs0, d_pre0, d_h0, d_xs1, d_pre1, d_h1, d_xs2, d_pre2, d_h2, d_dummy, d_out;

    if (!uploader.StagePrivate(dev, x_rg, static_cast<size_t>(n_rows) * n_num, sizeof(float), max_buf, &d_xrg) ||
        !uploader.StagePrivate(dev, x_na, static_cast<size_t>(n_rows) * n_na, sizeof(float), max_buf, &d_xna) ||
        !uploader.StagePrivate(dev, x_cat, static_cast<size_t>(n_rows) * n_cat, sizeof(int32_t), max_buf, &d_xcat) ||
        !uploader.StagePrivate(dev, fold.cat_emb_dims.data(), static_cast<size_t>(n_cat), sizeof(int32_t), max_buf, &d_cat_dims) ||
        !uploader.StagePrivate(dev, fold.cat_emb_offsets.data(), static_cast<size_t>(n_cat + 1), sizeof(int32_t), max_buf, &d_cat_offs) ||
        !uploader.StagePrivate(dev, cat_in_off_h.data(), static_cast<size_t>(n_cat), sizeof(int32_t), max_buf, &d_cat_inoff) ||
        !uploader.StagePrivate(dev, fold.plr_freq.data(), fold.plr_freq.size(), sizeof(float), max_buf, &d_plr) ||
        !uploader.StagePrivate(dev, fold.cat_emb_weights.data(), fold.cat_emb_weights.size(), sizeof(float), max_buf, &d_emb) ||
        !uploader.StagePrivate(dev, fold.R0.data(), fold.R0.size(), sizeof(float), max_buf, &d_R0) ||
        !uploader.StagePrivate(dev, fold.W0.data(), fold.W0.size(), sizeof(float), max_buf, &d_W0) ||
        !uploader.StagePrivate(dev, fold.b0.data(), fold.b0.size(), sizeof(float), max_buf, &d_b0) ||
        !uploader.StagePrivate(dev, fold.gamma0.data(), fold.gamma0.size(), sizeof(float), max_buf, &d_g0) ||
        !uploader.StagePrivate(dev, fold.R1.data(), fold.R1.size(), sizeof(float), max_buf, &d_R1) ||
        !uploader.StagePrivate(dev, fold.W1.data(), fold.W1.size(), sizeof(float), max_buf, &d_W1) ||
        !uploader.StagePrivate(dev, fold.b1.data(), fold.b1.size(), sizeof(float), max_buf, &d_b1) ||
        !uploader.StagePrivate(dev, fold.gamma1.data(), fold.gamma1.size(), sizeof(float), max_buf, &d_g1) ||
        !uploader.StagePrivate(dev, fold.R2.data(), fold.R2.size(), sizeof(float), max_buf, &d_R2) ||
        !uploader.StagePrivate(dev, fold.W2.data(), fold.W2.size(), sizeof(float), max_buf, &d_W2) ||
        !uploader.StagePrivate(dev, fold.b2.data(), fold.b2.size(), sizeof(float), max_buf, &d_b2) ||
        !uploader.StagePrivate(dev, fold.gamma2.data(), fold.gamma2.size(), sizeof(float), max_buf, &d_g2) ||
        !uploader.StagePrivate(dev, fold.W_out.data(), fold.W_out.size(), sizeof(float), max_buf, &d_Wo) ||
        !uploader.StagePrivate(dev, fold.b_out.data(), fold.b_out.size(), sizeof(float), max_buf, &d_bo) ||
        !d_xin.TryAllocPrivate(dev, static_cast<size_t>(chunk) * d_in, sizeof(float), max_buf) ||
        !d_xs0.TryAllocPrivate(dev, max_KB * d_in, sizeof(float), max_buf) ||
        !d_pre0.TryAllocPrivate(dev, max_KB * H, sizeof(float), max_buf) ||
        !d_h0.TryAllocPrivate(dev, max_KB * H, sizeof(float), max_buf) ||
        !d_xs1.TryAllocPrivate(dev, max_KB * H, sizeof(float), max_buf) ||
        !d_pre1.TryAllocPrivate(dev, max_KB * H, sizeof(float), max_buf) ||
        !d_h1.TryAllocPrivate(dev, max_KB * H, sizeof(float), max_buf) ||
        !d_xs2.TryAllocPrivate(dev, max_KB * H, sizeof(float), max_buf) ||
        !d_pre2.TryAllocPrivate(dev, max_KB * H, sizeof(float), max_buf) ||
        !d_h2.TryAllocPrivate(dev, max_KB * H, sizeof(float), max_buf) ||
        !d_dummy.TryAllocPrivate(dev, 4, sizeof(float), max_buf) ||
        !d_out.TryAllocShared(dev, static_cast<size_t>(chunk) * static_cast<size_t>(eval_out_stride), sizeof(float), max_buf)) {
      return false;
    }

    uploader.Commit(queue, "PredictUpload");
    const NSUInteger rms_tg = (H >= 256) ? 256 : ((H >= 128) ? 128 : 64);

    for (int64_t r0 = 0; r0 < n_rows; r0 += chunk) {
      const int32_t B = static_cast<int32_t>(std::min<int64_t>(chunk, n_rows - r0));
      const int32_t KB = K * B;
      const int64_t kbd_in = static_cast<int64_t>(KB) * d_in;
      const int64_t kbh = static_cast<int64_t>(KB) * H;
      @autoreleasepool {
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        NTInputParams ip{B, static_cast<int32_t>(r0), n_num, m_freq, n_na, n_cat, d_in, 0, scale_num, 0, 0, 0};
        [enc setComputePipelineState:pso.assemble_input];
        [enc setBuffer:d_xrg.buf offset:0 atIndex:0];
        [enc setBuffer:d_xna.buf offset:0 atIndex:1];
        [enc setBuffer:d_xcat.buf offset:0 atIndex:2];
        [enc setBuffer:d_dummy.buf offset:0 atIndex:3];
        [enc setBuffer:d_plr.buf offset:0 atIndex:4];
        [enc setBuffer:d_emb.buf offset:0 atIndex:5];
        [enc setBuffer:d_cat_dims.buf offset:0 atIndex:6];
        [enc setBuffer:d_cat_offs.buf offset:0 atIndex:7];
        [enc setBuffer:d_cat_inoff.buf offset:0 atIndex:8];
        [enc setBuffer:d_xin.buf offset:0 atIndex:9];
        [enc setBytes:&ip length:sizeof(ip) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((B + 127) / 128), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        NTScaleParams sp0{K, B, d_in, 0};
        [enc setComputePipelineState:pso.bcast_scale];
        [enc setBuffer:d_xin.buf offset:0 atIndex:0];
        [enc setBuffer:d_R0.buf offset:0 atIndex:1];
        [enc setBuffer:d_xs0.buf offset:0 atIndex:2];
        [enc setBytes:&sp0 length:sizeof(sp0) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(SafeGrid1D(kbd_in, 256), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        EncodeGemm(enc, pso.gemm_nn, d_xs0.buf, d_W0.buf, d_pre0.buf, KB, H, d_in);
        NTRmsParams rp0{0ULL, B, H, 0.0f, 1.0f, 0u, 0u};
        [enc setComputePipelineState:pso.rms_fwd];
        [enc setBuffer:d_pre0.buf offset:0 atIndex:0];
        [enc setBuffer:d_b0.buf offset:0 atIndex:1];
        [enc setBuffer:d_g0.buf offset:0 atIndex:2];
        [enc setBuffer:d_dummy.buf offset:0 atIndex:3];
        [enc setBuffer:d_dummy.buf offset:0 atIndex:4];
        [enc setBuffer:d_dummy.buf offset:0 atIndex:5];
        [enc setBuffer:d_dummy.buf offset:0 atIndex:6];
        [enc setBuffer:d_h0.buf offset:0 atIndex:7];
        [enc setBytes:&rp0 length:sizeof(rp0) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(KB), 1, 1) threadsPerThreadgroup:MTLSizeMake(rms_tg, 1, 1)];

        NTScaleParams sph{K, B, H, 0};
        [enc setComputePipelineState:pso.member_scale];
        [enc setBuffer:d_h0.buf offset:0 atIndex:0];
        [enc setBuffer:d_R1.buf offset:0 atIndex:1];
        [enc setBuffer:d_xs1.buf offset:0 atIndex:2];
        [enc setBytes:&sph length:sizeof(sph) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(SafeGrid1D(kbh, 256), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        EncodeGemm(enc, pso.gemm_nn, d_xs1.buf, d_W1.buf, d_pre1.buf, KB, H, H);
        NTRmsParams rp1{0ULL, B, H, 0.0f, 1.0f, 1u, 0u};
        [enc setComputePipelineState:pso.rms_fwd];
        [enc setBuffer:d_pre1.buf offset:0 atIndex:0];
        [enc setBuffer:d_b1.buf offset:0 atIndex:1];
        [enc setBuffer:d_g1.buf offset:0 atIndex:2];
        [enc setBuffer:d_h0.buf offset:0 atIndex:3];
        [enc setBuffer:d_dummy.buf offset:0 atIndex:4];
        [enc setBuffer:d_dummy.buf offset:0 atIndex:5];
        [enc setBuffer:d_dummy.buf offset:0 atIndex:6];
        [enc setBuffer:d_h1.buf offset:0 atIndex:7];
        [enc setBytes:&rp1 length:sizeof(rp1) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(KB), 1, 1) threadsPerThreadgroup:MTLSizeMake(rms_tg, 1, 1)];

        [enc setComputePipelineState:pso.member_scale];
        [enc setBuffer:d_h1.buf offset:0 atIndex:0];
        [enc setBuffer:d_R2.buf offset:0 atIndex:1];
        [enc setBuffer:d_xs2.buf offset:0 atIndex:2];
        [enc setBytes:&sph length:sizeof(sph) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(SafeGrid1D(kbh, 256), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        EncodeGemm(enc, pso.gemm_nn, d_xs2.buf, d_W2.buf, d_pre2.buf, KB, H, H);
        [enc setComputePipelineState:pso.rms_fwd];
        [enc setBuffer:d_pre2.buf offset:0 atIndex:0];
        [enc setBuffer:d_b2.buf offset:0 atIndex:1];
        [enc setBuffer:d_g2.buf offset:0 atIndex:2];
        [enc setBuffer:d_h1.buf offset:0 atIndex:3];
        [enc setBuffer:d_dummy.buf offset:0 atIndex:4];
        [enc setBuffer:d_dummy.buf offset:0 atIndex:5];
        [enc setBuffer:d_dummy.buf offset:0 atIndex:6];
        [enc setBuffer:d_h2.buf offset:0 atIndex:7];
        [enc setBytes:&rp1 length:sizeof(rp1) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(KB), 1, 1) threadsPerThreadgroup:MTLSizeMake(rms_tg, 1, 1)];

        NTHeadParams hp{K, B, H, C, 0, task, 0, 0};
        [enc setComputePipelineState:pso.head_eval_avg];
        [enc setBuffer:d_h2.buf offset:0 atIndex:0];
        [enc setBuffer:d_Wo.buf offset:0 atIndex:1];
        [enc setBuffer:d_bo.buf offset:0 atIndex:2];
        [enc setBuffer:d_out.buf offset:0 atIndex:3];
        [enc setBytes:&hp length:sizeof(hp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((B + 127) / 128), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        CheckNTCmd(cmd, "Predict");
      }

      UnpackEvalOutHostNT(reinterpret_cast<const float*>([d_out.buf contents]), B, C, task, fold.y_mean, fold.y_std,
                          out_fold_pred->data() + static_cast<size_t>(r0) * static_cast<size_t>(C));
    }
    return true;
  }
}

}  // namespace Falcata

#endif  // USE_METAL
