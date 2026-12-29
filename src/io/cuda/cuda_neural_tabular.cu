/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include "cuda_neural_tabular.hpp"

#include <Falcata/cuda/cuda_driver_shim.hpp>
#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/utils/deadline_clock.h>
#include <Falcata/utils/log.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include "../../boosting/predict_device_router.hpp"

namespace Falcata {

namespace {

constexpr float kTwoPiCuda = 6.28318530717958647692f;
constexpr float kRmsEpsCuda = 1e-5f;
constexpr float kGradClipNormCuda = 1.0f;
constexpr int kTile = 16;

// RAII wrapper for device buffer + stream cleanup on any exit path.
template <typename T>
struct DevBuf {
  T* ptr = nullptr;
  size_t count = 0;
  DevBuf() = default;
  explicit DevBuf(size_t n) { Alloc(n); }
  ~DevBuf() { Free(); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  bool TryAlloc(size_t n) {
    Free();
    if (n == 0) return true;
    const cudaError_t err = cudaMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(T));
    if (err != cudaSuccess) {
      ptr = nullptr;
      count = 0;
      cudaGetLastError();  // clear sticky OOM status before CPU fallback
      return false;
    }
    count = n;
    return true;
  }
  void Alloc(size_t n) {
    if (!TryAlloc(n)) {
      Log::Fatal("CUDA NeuralTabular: cudaMalloc failed for %zu bytes", n * sizeof(T));
    }
  }
  void Free() {
    if (ptr != nullptr) {
      cudaFree(ptr);
      ptr = nullptr;
    }
    count = 0;
  }
  void UploadAsync(const T* host, size_t n, cudaStream_t stream) {
    if (n > 0) {
      CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(ptr, host, n * sizeof(T), cudaMemcpyHostToDevice, stream));
    }
  }
  void DownloadAsync(T* host, size_t n, cudaStream_t stream) const {
    if (n > 0) {
      CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(host, ptr, n * sizeof(T), cudaMemcpyDeviceToHost, stream));
    }
  }
  void ZeroAsync(cudaStream_t stream) {
    if (count > 0) {
      CUDASUCCESS_OR_FATAL(cudaMemsetAsync(ptr, 0, count * sizeof(T), stream));
    }
  }
};

struct StreamGuard {
  cudaStream_t stream = nullptr;
  StreamGuard() {
    CUDASUCCESS_OR_FATAL(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  }
  ~StreamGuard() {
    if (stream != nullptr) {
      cudaStreamSynchronize(stream);
      cudaStreamDestroy(stream);
    }
  }
};

inline uint64_t SplitMix64Host(uint64_t* state) {
  uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

__device__ __forceinline__ float HashDropoutMask(uint64_t seed, uint64_t idx, float drop_p, float keep_scale) {
  if (drop_p <= 0.0f) return 1.0f;
  uint64_t z = (seed ^ (idx * 0x9e3779b97f4a7c15ULL)) + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  z ^= (z >> 31);
  const float u = static_cast<float>(z >> 40) * (1.0f / 16777216.0f);
  return (u < drop_p) ? 0.0f : keep_scale;
}

// 16x16 shared-memory tiled FP32 SGEMM: C[M, N] = A[M, K] @ B[K, N]
__global__ void GemmNNKernel(const float* __restrict__ A,
                             const float* __restrict__ B,
                             float* __restrict__ C,
                             int M,
                             int N,
                             int K) {
  __shared__ float As[kTile][kTile];
  __shared__ float Bs[kTile][kTile];
  const int row = blockIdx.y * kTile + threadIdx.y;
  const int col = blockIdx.x * kTile + threadIdx.x;
  float acc = 0.0f;
  for (int t = 0; t < K; t += kTile) {
    const int ak = t + threadIdx.x;
    const int bk = t + threadIdx.y;
    As[threadIdx.y][threadIdx.x] = (row < M && ak < K) ? A[static_cast<size_t>(row) * K + ak] : 0.0f;
    Bs[threadIdx.y][threadIdx.x] = (bk < K && col < N) ? B[static_cast<size_t>(bk) * N + col] : 0.0f;
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < kTile; ++i) {
      acc += As[threadIdx.y][i] * Bs[i][threadIdx.x];
    }
    __syncthreads();
  }
  if (row < M && col < N) {
    C[static_cast<size_t>(row) * N + col] = acc;
  }
}

// 16x16 shared-memory tiled FP32 SGEMM: C[M, N] = A^T[M, K] @ B[K, N] (A stored [K, M])
__global__ void GemmTNKernel(const float* __restrict__ A,
                             const float* __restrict__ B,
                             float* __restrict__ C,
                             int M,
                             int N,
                             int K) {
  __shared__ float As[kTile][kTile];
  __shared__ float Bs[kTile][kTile];
  const int row = blockIdx.y * kTile + threadIdx.y;
  const int col = blockIdx.x * kTile + threadIdx.x;
  float acc = 0.0f;
  for (int t = 0; t < K; t += kTile) {
    const int k_a = t + threadIdx.x;
    const int k_b = t + threadIdx.y;
    As[threadIdx.y][threadIdx.x] = (row < M && k_a < K) ? A[static_cast<size_t>(k_a) * M + row] : 0.0f;
    Bs[threadIdx.y][threadIdx.x] = (k_b < K && col < N) ? B[static_cast<size_t>(k_b) * N + col] : 0.0f;
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < kTile; ++i) {
      acc += As[threadIdx.y][i] * Bs[i][threadIdx.x];
    }
    __syncthreads();
  }
  if (row < M && col < N) {
    C[static_cast<size_t>(row) * N + col] = acc;
  }
}

// 16x16 shared-memory tiled FP32 SGEMM: C[M, N] = A[M, K] @ B^T[K, N] (B stored [N, K])
__global__ void GemmNTKernel(const float* __restrict__ A,
                             const float* __restrict__ B,
                             float* __restrict__ C,
                             int M,
                             int N,
                             int K) {
  __shared__ float As[kTile][kTile];
  __shared__ float Bs[kTile][kTile];
  const int row = blockIdx.y * kTile + threadIdx.y;
  const int col = blockIdx.x * kTile + threadIdx.x;
  float acc = 0.0f;
  for (int t = 0; t < K; t += kTile) {
    const int ak = t + threadIdx.x;
    const int bk = t + threadIdx.y;
    As[threadIdx.y][threadIdx.x] = (row < M && ak < K) ? A[static_cast<size_t>(row) * K + ak] : 0.0f;
    Bs[threadIdx.y][threadIdx.x] = (col < N && bk < K) ? B[static_cast<size_t>(col) * K + bk] : 0.0f;
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < kTile; ++i) {
      acc += As[threadIdx.y][i] * Bs[i][threadIdx.x];
    }
    __syncthreads();
  }
  if (row < M && col < N) {
    C[static_cast<size_t>(row) * N + col] = acc;
  }
}

inline void LaunchGemmNN(const float* A, const float* B, float* C, int M, int N, int K, cudaStream_t stream) {
  dim3 block(kTile, kTile);
  dim3 grid((N + kTile - 1) / kTile, (M + kTile - 1) / kTile);
  GemmNNKernel<<<grid, block, 0, stream>>>(A, B, C, M, N, K);
}

inline void LaunchGemmTN(const float* A, const float* B, float* C, int M, int N, int K, cudaStream_t stream) {
  dim3 block(kTile, kTile);
  dim3 grid((N + kTile - 1) / kTile, (M + kTile - 1) / kTile);
  GemmTNKernel<<<grid, block, 0, stream>>>(A, B, C, M, N, K);
}

inline void LaunchGemmNT(const float* A, const float* B, float* C, int M, int N, int K, cudaStream_t stream) {
  dim3 block(kTile, kTile);
  dim3 grid((N + kTile - 1) / kTile, (M + kTile - 1) / kTile);
  GemmNTKernel<<<grid, block, 0, stream>>>(A, B, C, M, N, K);
}

// Assemble input [B, d_in] from [x_rg, x_na, x_cat] using optional batch index indirection `idx_map`.
__global__ void AssembleInputKernel(const float* __restrict__ x_rg,
                                    const float* __restrict__ x_na,
                                    const int32_t* __restrict__ x_cat,
                                    const int32_t* __restrict__ idx_map,
                                    const float* __restrict__ plr_freq,
                                    const float* __restrict__ cat_emb_weights,
                                    const int32_t* __restrict__ cat_emb_dims,
                                    const int32_t* __restrict__ cat_emb_offsets,
                                    const int32_t* __restrict__ cat_in_off,
                                    int B,
                                    int row_offset,
                                    int n_num,
                                    int m_freq,
                                    int n_na,
                                    int n_cat,
                                    int d_in,
                                    float scale_num,
                                    float* __restrict__ x_in) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= B) return;
  const int r = (idx_map != nullptr) ? idx_map[row_offset + b] : (row_offset + b);
  float* xi = x_in + static_cast<size_t>(b) * d_in;
  if (n_num > 0) {
    const float* rg = x_rg + static_cast<size_t>(r) * n_num;
    for (int j = 0; j < n_num; ++j) {
      const float xv = rg[j];
      xi[j] = xv * scale_num;
      for (int f = 0; f < m_freq; ++f) {
        const float th = kTwoPiCuda * plr_freq[j * m_freq + f] * xv;
        const int col = n_num + (j * m_freq + f) * 2;
        xi[col] = sinf(th) * scale_num;
        xi[col + 1] = cosf(th) * scale_num;
      }
    }
  }
  const int na_off = n_num + n_num * 2 * m_freq;
  if (n_na > 0) {
    const float* na = x_na + static_cast<size_t>(r) * n_na;
    for (int q = 0; q < n_na; ++q) xi[na_off + q] = na[q];
  }
  for (int c = 0; c < n_cat; ++c) {
    const int dc = cat_emb_dims[c];
    if (dc <= 0) continue;
    const int cid = x_cat[static_cast<size_t>(r) * n_cat + c];
    const float* e = cat_emb_weights + cat_emb_offsets[c] + cid * dc;
    float* dst = xi + cat_in_off[c];
    for (int d = 0; d < dc; ++d) dst[d] = e[d];
  }
}

// Backward from dx_in [B, d_in] into g_plr and g_emb
__global__ void InputBackwardKernel(const float* __restrict__ dx_in,
                                    const float* __restrict__ x_rg,
                                    const int32_t* __restrict__ x_cat,
                                    const int32_t* __restrict__ idx_map,
                                    const float* __restrict__ plr_freq,
                                    const int32_t* __restrict__ cat_emb_dims,
                                    const int32_t* __restrict__ cat_emb_offsets,
                                    const int32_t* __restrict__ cat_in_off,
                                    int B,
                                    int row_offset,
                                    int n_num,
                                    int m_freq,
                                    int n_cat,
                                    int d_in,
                                    float scale_num,
                                    float* __restrict__ g_plr,
                                    float* __restrict__ g_emb) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= B) return;
  const int r = idx_map[row_offset + b];
  const float* dxi = dx_in + static_cast<size_t>(b) * d_in;
  if (n_num > 0 && m_freq > 0) {
    const float* rg = x_rg + static_cast<size_t>(r) * n_num;
    for (int j = 0; j < n_num; ++j) {
      const float xv = rg[j];
      const float coeff = kTwoPiCuda * xv * scale_num;
      for (int f = 0; f < m_freq; ++f) {
        const int pf = j * m_freq + f;
        const float th = kTwoPiCuda * plr_freq[pf] * xv;
        const int col = n_num + pf * 2;
        const float g = (dxi[col] * cosf(th) - dxi[col + 1] * sinf(th)) * coeff;
        atomicAdd(g_plr + pf, g);
      }
    }
  }
  for (int c = 0; c < n_cat; ++c) {
    const int dc = cat_emb_dims[c];
    if (dc <= 0) continue;
    const int cid = x_cat[static_cast<size_t>(r) * n_cat + c];
    float* ge = g_emb + cat_emb_offsets[c] + cid * dc;
    const float* dsrc = dxi + cat_in_off[c];
    for (int d = 0; d < dc; ++d) atomicAdd(ge + d, dsrc[d]);
  }
}

// Broadcast scale for Layer 0: xs[k, b, j] = x_in[b, j] * R[k, j] (64-bit grid-stride safe)
__global__ void BroadcastScaleKernel(const float* __restrict__ x_in,
                                     const float* __restrict__ R,
                                     float* __restrict__ xs,
                                     int K,
                                     int B,
                                     int D) {
  const int64_t total = static_cast<int64_t>(K) * static_cast<int64_t>(B) * static_cast<int64_t>(D);
  const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
    const int64_t j = idx % D;
    const int64_t kb = idx / D;
    const int64_t b = kb % B;
    const int64_t k = kb / B;
    xs[idx] = x_in[b * D + j] * R[k * D + j];
  }
}

// Per-member scale for Layers 1 & 2: xs[k, b, h] = x[k, b, h] * R[k, h]
__global__ void MemberScaleKernel(const float* __restrict__ x,
                                  const float* __restrict__ R,
                                  float* __restrict__ xs,
                                  int K,
                                  int B,
                                  int H) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = K * B * H;
  if (idx >= total) return;
  const int h = idx % H;
  const int k = (idx / H) / B;
  xs[idx] = x[idx] * R[static_cast<size_t>(k) * H + h];
}

// Fused Bias + RMSNorm + SiLU + Dropout + optional Residual (1 block per (k, b) row)
__global__ void FusedRmsSiluDropKernel(float* __restrict__ pre,
                                       const float* __restrict__ bias,
                                       const float* __restrict__ gamma,
                                       const float* __restrict__ res,
                                       float* __restrict__ irms_out,
                                       float* __restrict__ norm_out,
                                       float* __restrict__ mask_out,
                                       float* __restrict__ out,
                                       int B,
                                       int H,
                                       float drop_p,
                                       float keep_scale,
                                       uint64_t drop_seed) {
  const int kb = blockIdx.x;
  const int k = kb / B;
  float* p = pre + static_cast<size_t>(kb) * H;
  const float* bk = bias + static_cast<size_t>(k) * H;

  __shared__ float s_sum[256];
  float local_sq = 0.0f;
  for (int h = threadIdx.x; h < H; h += blockDim.x) {
    const float v = p[h] + bk[h];
    p[h] = v;
    local_sq += v * v;
  }
  s_sum[threadIdx.x] = local_sq;
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (threadIdx.x < s) s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
    __syncthreads();
  }
  const float ir = rsqrtf(s_sum[0] / static_cast<float>(H) + kRmsEpsCuda);
  if (threadIdx.x == 0 && irms_out != nullptr) irms_out[kb] = ir;

  const float* rs = (res != nullptr) ? (res + static_cast<size_t>(kb) * H) : nullptr;
  float* nm = (norm_out != nullptr) ? (norm_out + static_cast<size_t>(kb) * H) : nullptr;
  float* mk = (mask_out != nullptr) ? (mask_out + static_cast<size_t>(kb) * H) : nullptr;
  float* o = out + static_cast<size_t>(kb) * H;

  for (int h = threadIdx.x; h < H; h += blockDim.x) {
    const float z = p[h] * ir * gamma[h];
    if (nm != nullptr) nm[h] = z;
    const float sg = 1.0f / (1.0f + expf(-z));
    const float act = z * sg;
    const float m = (drop_p > 0.0f) ? HashDropoutMask(drop_seed, static_cast<uint64_t>(kb) * H + h, drop_p, keep_scale) : 1.0f;
    if (mk != nullptr) mk[h] = m;
    o[h] = (rs != nullptr) ? (rs[h] + act * m) : (act * m);
  }
}

// Backward through Dropout + SiLU + RMSNorm + Bias (1 block per (k, b) row)
__global__ void FusedRmsSiluDropBwdKernel(const float* __restrict__ dh,
                                          const float* __restrict__ mask,
                                          const float* __restrict__ norm,
                                          const float* __restrict__ pre,
                                          const float* __restrict__ irms,
                                          const float* __restrict__ gamma,
                                          float* __restrict__ g_gamma,
                                          float* __restrict__ g_bias,
                                          float* __restrict__ dpre,
                                          int B,
                                          int H) {
  const int kb = blockIdx.x;
  const int k = kb / B;
  const float* dhi = dh + static_cast<size_t>(kb) * H;
  const float* mki = mask + static_cast<size_t>(kb) * H;
  const float* nmi = norm + static_cast<size_t>(kb) * H;
  const float* pri = pre + static_cast<size_t>(kb) * H;
  float* dpri = dpre + static_cast<size_t>(kb) * H;
  float* gbk = g_bias + static_cast<size_t>(k) * H;
  const float ir = irms[kb];

  __shared__ float s_dot[256];
  float local_dot = 0.0f;
  for (int h = threadIdx.x; h < H; h += blockDim.x) {
    const float z = nmi[h];
    const float sg = 1.0f / (1.0f + expf(-z));
    const float dact = sg * (1.0f + z * (1.0f - sg));
    const float dnm = dhi[h] * mki[h] * dact;
    atomicAdd(g_gamma + h, dnm * pri[h] * ir);
    const float ag = dnm * gamma[h];
    dpri[h] = ag;
    local_dot += ag * pri[h];
  }
  s_dot[threadIdx.x] = local_dot;
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (threadIdx.x < s) s_dot[threadIdx.x] += s_dot[threadIdx.x + s];
    __syncthreads();
  }
  const float coeff = (s_dot[0] / static_cast<float>(H)) * ir * ir;
  for (int h = threadIdx.x; h < H; h += blockDim.x) {
    const float dp = (dpri[h] - pri[h] * coeff) * ir;
    dpri[h] = dp;
    atomicAdd(gbk + h, dp);
  }
}

// Backward through MemberScale + Residual for Layers 1 & 2
__global__ void MemberScaleResBwdKernel(const float* __restrict__ dxs,
                                        const float* __restrict__ x_prev,
                                        const float* __restrict__ R,
                                        const float* __restrict__ dh_out,
                                        float* __restrict__ g_R,
                                        float* __restrict__ dh_prev,
                                        int K,
                                        int B,
                                        int H) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = K * B * H;
  if (idx >= total) return;
  const int h = idx % H;
  const int k = (idx / H) / B;
  const float dx = dxs[idx];
  atomicAdd(g_R + static_cast<size_t>(k) * H + h, dx * x_prev[idx]);
  dh_prev[idx] = dh_out[idx] + dx * R[static_cast<size_t>(k) * H + h];
}

// Backward through BroadcastScale for Layer 0
__global__ void BroadcastScaleBwdKernel(const float* __restrict__ dxs,
                                        const float* __restrict__ x_in,
                                        const float* __restrict__ R,
                                        float* __restrict__ g_R,
                                        float* __restrict__ dx_in,
                                        int K,
                                        int B,
                                        int D) {
  const int64_t total = static_cast<int64_t>(K) * static_cast<int64_t>(B) * static_cast<int64_t>(D);
  const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
    const int64_t j = idx % D;
    const int64_t kb = idx / D;
    const int64_t b = kb % B;
    const int64_t k = kb / B;
    const float dx = dxs[idx];
    atomicAdd(g_R + k * D + j, dx * x_in[b * D + j]);
    atomicAdd(dx_in + b * D + j, dx * R[k * D + j]);
  }
}

// Output head forward + per-member TabM loss gradient (1 thread per (k, b); regression y_all is pre-standardized)
__global__ void HeadForwardLossKernel(const float* __restrict__ h2,
                                      const float* __restrict__ W_out,
                                      const float* __restrict__ b_out,
                                      const float* __restrict__ y_all,
                                      const int32_t* __restrict__ idx_map,
                                      int K,
                                      int B,
                                      int H,
                                      int C,
                                      int row_offset,
                                      int task,
                                      float* __restrict__ dlogits) {
  const int kb = blockIdx.x * blockDim.x + threadIdx.x;
  if (kb >= K * B) return;
  const int k = kb / B;
  const int b = kb % B;
  const int r = idx_map[row_offset + b];
  const float* hk = h2 + static_cast<size_t>(kb) * H;
  const float* Wk = W_out + static_cast<size_t>(k) * H * C;
  const float* bk = b_out + static_cast<size_t>(k) * C;
  float* dl = dlogits + static_cast<size_t>(kb) * C;
  const float inv_KB = 1.0f / static_cast<float>(K * B);

  if (task == 0) {
    float z = bk[0];
    for (int h = 0; h < H; ++h) z += hk[h] * Wk[h];
    const float y_s = y_all[r];
    dl[0] = (z - y_s) * inv_KB;
  } else if (task == 1) {
    float z = bk[0];
    for (int h = 0; h < H; ++h) z += hk[h] * Wk[h];
    const float p = (z >= 0.0f) ? (1.0f / (1.0f + expf(-z))) : (expf(z) / (1.0f + expf(z)));
    const float yv = (y_all[r] > 0.5f) ? 1.0f : 0.0f;
    dl[0] = (p - yv) * inv_KB;
  } else {
    float logits[64];
    float mx = -1e30f;
    for (int c = 0; c < C; ++c) {
      float z = bk[c];
      for (int h = 0; h < H; ++h) z += hk[h] * Wk[h * C + c];
      logits[c] = z;
      if (z > mx) mx = z;
    }
    float esum = 0.0f;
    for (int c = 0; c < C; ++c) {
      logits[c] = expf(logits[c] - mx);
      esum += logits[c];
    }
    const float inv_e = 1.0f / esum;
    const int cls = static_cast<int>(y_all[r]);
    for (int c = 0; c < C; ++c) {
      dl[c] = (logits[c] * inv_e - ((c == cls) ? 1.0f : 0.0f)) * inv_KB;
    }
  }
}

// Output head backward: g_Wo, g_bo, dh2
__global__ void HeadBackwardWKernel(const float* __restrict__ h2,
                                    const float* __restrict__ dlogits,
                                    float* __restrict__ g_Wo,
                                    float* __restrict__ g_bo,
                                    int K,
                                    int B,
                                    int H,
                                    int C) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = K * H * C;
  if (idx >= total) return;
  const int c = idx % C;
  const int kh = idx / C;
  const int h = kh % H;
  const int k = kh / H;
  float gw = 0.0f;
  float gb = 0.0f;
  for (int b = 0; b < B; ++b) {
    const float dl = dlogits[static_cast<size_t>(k * B + b) * C + c];
    gw += h2[static_cast<size_t>(k * B + b) * H + h] * dl;
    if (h == 0) gb += dl;
  }
  g_Wo[idx] = gw;
  if (h == 0) g_bo[static_cast<size_t>(k) * C + c] = gb;
}

__global__ void HeadBackwardH2Kernel(const float* __restrict__ dlogits,
                                     const float* __restrict__ W_out,
                                     float* __restrict__ dh2,
                                     int K,
                                     int B,
                                     int H,
                                     int C) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = K * B * H;
  if (idx >= total) return;
  const int h = idx % H;
  const int kb = idx / H;
  const int k = kb / B;
  const float* dl = dlogits + static_cast<size_t>(kb) * C;
  const float* wk = W_out + static_cast<size_t>(k) * H * C + static_cast<size_t>(h) * C;
  float s = 0.0f;
  for (int c = 0; c < C; ++c) s += dl[c] * wk[c];
  dh2[idx] = s;
}

// Eval head forward + average across K members (1 thread per batch row b)
__global__ void HeadEvalAvgKernel(const float* __restrict__ h2,
                                  const float* __restrict__ W_out,
                                  const float* __restrict__ b_out,
                                  int K,
                                  int B,
                                  int H,
                                  int C,
                                  int task,
                                  double y_mean,
                                  double y_std,
                                  double* __restrict__ out_avg) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= B) return;
  const double inv_K = 1.0 / static_cast<double>(K);
  double* dst = out_avg + static_cast<size_t>(b) * C;
  if (task == 0) {
    double sum = 0.0;
    for (int k = 0; k < K; ++k) {
      const float* hk = h2 + static_cast<size_t>(k * B + b) * H;
      const float* wk = W_out + static_cast<size_t>(k) * H;
      double z = static_cast<double>(b_out[k]);
      for (int h = 0; h < H; ++h) z += static_cast<double>(hk[h]) * static_cast<double>(wk[h]);
      sum += z * y_std + y_mean;
    }
    dst[0] = sum * inv_K;
  } else if (task == 1) {
    double psum = 0.0;
    for (int k = 0; k < K; ++k) {
      const float* hk = h2 + static_cast<size_t>(k * B + b) * H;
      const float* wk = W_out + static_cast<size_t>(k) * H;
      double z = static_cast<double>(b_out[k]);
      for (int h = 0; h < H; ++h) z += static_cast<double>(hk[h]) * static_cast<double>(wk[h]);
      const double p = (z >= 0.0) ? (1.0 / (1.0 + exp(-z))) : (exp(z) / (1.0 + exp(z)));
      psum += p;
    }
    dst[0] = psum * inv_K;
  } else {
    double acc[64];
    for (int c = 0; c < C; ++c) acc[c] = 0.0;
    double tmp[64];
    for (int k = 0; k < K; ++k) {
      const float* hk = h2 + static_cast<size_t>(k * B + b) * H;
      const float* wk = W_out + static_cast<size_t>(k) * H * C;
      const float* bk = b_out + static_cast<size_t>(k) * C;
      double mx = -1e30;
      for (int c = 0; c < C; ++c) {
        double z = static_cast<double>(bk[c]);
        for (int h = 0; h < H; ++h) z += static_cast<double>(hk[h]) * static_cast<double>(wk[h * C + c]);
        tmp[c] = z;
        if (z > mx) mx = z;
      }
      double esum = 0.0;
      for (int c = 0; c < C; ++c) {
        tmp[c] = exp(tmp[c] - mx);
        esum += tmp[c];
      }
      const double inv_e = inv_K / esum;
      for (int c = 0; c < C; ++c) acc[c] += tmp[c] * inv_e;
    }
    for (int c = 0; c < C; ++c) dst[c] = acc[c];
  }
}

__global__ void AccumGradNormSqKernel(const float* __restrict__ g,
                                      size_t n,
                                      float* __restrict__ out_sq,
                                      int32_t* __restrict__ out_nonfinite) {
  __shared__ float s[256];
  __shared__ int32_t bad[256];
  float local = 0.0f;
  int32_t local_bad = 0;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const float v = g[i];
    if (!isfinite(v)) {
      local_bad = 1;
    } else {
      local += v * v;
    }
  }
  s[threadIdx.x] = local;
  bad[threadIdx.x] = local_bad;
  __syncthreads();
  for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      s[threadIdx.x] += s[threadIdx.x + stride];
      bad[threadIdx.x] |= bad[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    if (bad[0] != 0 || !isfinite(s[0])) {
      atomicExch(out_nonfinite, 1);
    } else if (s[0] > 0.0f) {
      atomicAdd(out_sq, s[0]);
    }
  }
}

__global__ void AdamWKernel(float* __restrict__ w,
                            const float* __restrict__ g,
                            float* __restrict__ m,
                            float* __restrict__ v,
                            size_t n,
                            float lr,
                            float wd,
                            float bc1,
                            float bc2,
                            const float* __restrict__ g_norm_sq,
                            const int32_t* __restrict__ has_nonfinite) {
  if (*has_nonfinite != 0) return;
  const float gsq = *g_norm_sq;
  if (!isfinite(gsq)) return;
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float gnorm = sqrtf(gsq);
  const float gscale = (gnorm > kGradClipNormCuda) ? (kGradClipNormCuda / gnorm) : 1.0f;
  const float gi = g[i] * gscale;
  if (!isfinite(gi)) return;
  const float mi = 0.9f * m[i] + 0.1f * gi;
  const float vi = 0.999f * v[i] + 0.001f * gi * gi;
  m[i] = mi;
  v[i] = vi;
  const float mh = mi / bc1;
  const float vh = vi / bc2;
  w[i] = w[i] * (1.0f - lr * wd) - lr * mh / (sqrtf(vh) + 1e-8f);
}

inline int SafeBlocks1D(int64_t total, int threads) {
  if (total <= 0) return 1;
  const int64_t nb = (total + threads - 1) / threads;
  return static_cast<int>(std::min<int64_t>(65535, nb));
}

inline bool HasUsableCUDADevice() {
  return HasCUDANeuralTabularDevice();
}

}  // namespace

const char* CUDANeuralTabularUnavailableReason() {
  if (const char* missing = CudaDriverShim::MissingDriverMessage()) {
    return missing;
  }
  int dev_cnt = 0;
  if (cudaGetDeviceCount(&dev_cnt) != cudaSuccess || dev_cnt <= 0) {
    (void)cudaGetLastError();
    return "no CUDA-capable device is detected";
  }
  return nullptr;
}

bool HasCUDANeuralTabularDevice() {
  return CUDANeuralTabularUnavailableReason() == nullptr;
}

namespace {

double ComputeEvalLossHost(const std::vector<double>& preds,
                           const double* y_va,
                           int64_t n_va,
                           int32_t task,
                           int32_t C) {
  if (n_va <= 0) return 0.0;
  double loss = 0.0;
  if (task == 0) {
    for (int64_t i = 0; i < n_va; ++i) {
      const double pv = preds[static_cast<size_t>(i)];
      if (!std::isfinite(pv)) return std::numeric_limits<double>::quiet_NaN();
      const double d = pv - y_va[i];
      if (!std::isfinite(d)) return std::numeric_limits<double>::quiet_NaN();
      loss += d * d;
    }
    const double rmse = std::sqrt(loss / static_cast<double>(n_va));
    return std::isfinite(rmse) ? rmse : std::numeric_limits<double>::quiet_NaN();
  } else if (task == 1) {
    for (int64_t i = 0; i < n_va; ++i) {
      const double raw_p = preds[static_cast<size_t>(i)];
      if (!std::isfinite(raw_p)) return std::numeric_limits<double>::quiet_NaN();
      const double p = std::max(1e-7, std::min(1.0 - 1e-7, raw_p));
      const double yv = (y_va[i] > 0.0) ? 1.0 : 0.0;
      loss += -(yv * std::log(p) + (1.0 - yv) * std::log(1.0 - p));
    }
    return std::isfinite(loss) ? (loss / static_cast<double>(n_va)) : std::numeric_limits<double>::quiet_NaN();
  } else {
    for (int64_t i = 0; i < n_va; ++i) {
      const double* pr = preds.data() + static_cast<size_t>(i) * static_cast<size_t>(C);
      double row_sum = 0.0;
      for (int32_t c = 0; c < C; ++c) {
        if (!std::isfinite(pr[c]) || pr[c] < 0.0) return std::numeric_limits<double>::quiet_NaN();
        row_sum += pr[c];
      }
      if (!std::isfinite(row_sum) || !(row_sum > 0.0)) return std::numeric_limits<double>::quiet_NaN();
      const int32_t cls = static_cast<int32_t>(y_va[i]);
      const double p = std::max(1e-7, std::min(1.0 - 1e-7, pr[cls]));
      loss += -std::log(p);
    }
    return std::isfinite(loss) ? (loss / static_cast<double>(n_va)) : std::numeric_limits<double>::quiet_NaN();
  }
}

}  // namespace

bool FitNeuralTabularFoldCUDA(const float* x_rg_tr,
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
  if (!HasUsableCUDADevice()) return false;
  const bool has_deadline = (cfg.time_limit_sec > 0.0);
  const auto fold_deadline =
      DeadlineNow() +
      std::chrono::duration_cast<std::chrono::steady_clock::duration>(
          std::chrono::duration<double>(std::min(std::max(0.0, cfg.time_limit_sec), 1e9)));
  if (n_tr <= 0 || n_va <= 0 ||
      n_tr > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
      n_va > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
      fold->d_in < 1 || fold->d_in > NeuralTabularModelData::kMaxDIn) {
    return false;
  }
  StreamGuard sg;
  cudaStream_t stream = sg.stream;
  {
    int dev = -1;
    if (cudaGetDevice(&dev) == cudaSuccess) {
      CudaPredictorLoadedTracker::Instance().MarkLoadedIfTegra(dev);
    }
  }

  const int32_t n_num = fold->n_num;
  const int32_t n_na = static_cast<int32_t>(fold->na_cols.size());
  const int32_t n_cat = fold->n_cat;
  const int32_t m_freq = fold->m_freq;
  const int32_t d_in = fold->d_in;
  const int32_t H = fold->hidden_dim;
  const int32_t K = fold->k_members;
  const int32_t C = c_out;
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

  // Upload train/val data once (return false to trigger CPU fallback on GPU OOM)
  DevBuf<float> d_xrg_tr, d_xna_tr, d_y_tr, d_xrg_va, d_xna_va;
  DevBuf<int32_t> d_xcat_tr, d_xcat_va, d_cat_dims, d_cat_offs, d_cat_inoff;
  if (!d_xrg_tr.TryAlloc(static_cast<size_t>(n_tr) * static_cast<size_t>(n_num)) ||
      !d_xna_tr.TryAlloc(static_cast<size_t>(n_tr) * static_cast<size_t>(n_na)) ||
      !d_xcat_tr.TryAlloc(static_cast<size_t>(n_tr) * static_cast<size_t>(n_cat)) ||
      !d_y_tr.TryAlloc(static_cast<size_t>(n_tr)) ||
      !d_xrg_va.TryAlloc(static_cast<size_t>(n_va) * static_cast<size_t>(n_num)) ||
      !d_xna_va.TryAlloc(static_cast<size_t>(n_va) * static_cast<size_t>(n_na)) ||
      !d_xcat_va.TryAlloc(static_cast<size_t>(n_va) * static_cast<size_t>(n_cat)) ||
      !d_cat_dims.TryAlloc(static_cast<size_t>(n_cat)) ||
      !d_cat_offs.TryAlloc(static_cast<size_t>(n_cat + 1)) ||
      !d_cat_inoff.TryAlloc(static_cast<size_t>(n_cat))) {
    return false;
  }
  d_xrg_tr.UploadAsync(x_rg_tr, d_xrg_tr.count, stream);
  d_xna_tr.UploadAsync(x_na_tr, d_xna_tr.count, stream);
  d_xcat_tr.UploadAsync(x_cat_tr, d_xcat_tr.count, stream);
  d_y_tr.UploadAsync(y_tr_scaled, d_y_tr.count, stream);
  d_xrg_va.UploadAsync(x_rg_va, d_xrg_va.count, stream);
  d_xna_va.UploadAsync(x_na_va, d_xna_va.count, stream);
  d_xcat_va.UploadAsync(x_cat_va, d_xcat_va.count, stream);
  d_cat_dims.UploadAsync(fold->cat_emb_dims.data(), d_cat_dims.count, stream);
  d_cat_offs.UploadAsync(fold->cat_emb_offsets.data(), d_cat_offs.count, stream);
  d_cat_inoff.UploadAsync(cat_in_off_h.data(), d_cat_inoff.count, stream);

  // Parameters, gradients, AdamW moments, and best snapshot on device
  struct ParamDev {
    DevBuf<float> w, g, m, v, best;
    float wd = 0.0f;
    bool TryInit(const std::vector<float>& host, float weight_decay, cudaStream_t st) {
      wd = weight_decay;
      if (!w.TryAlloc(host.size()) || !g.TryAlloc(host.size()) || !m.TryAlloc(host.size()) ||
          !v.TryAlloc(host.size()) || !best.TryAlloc(host.size())) {
        return false;
      }
      w.UploadAsync(host.data(), host.size(), st);
      best.UploadAsync(host.data(), host.size(), st);
      m.ZeroAsync(st);
      v.ZeroAsync(st);
      return true;
    }
    void SaveBest(cudaStream_t st) {
      if (w.count > 0) {
        CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(best.ptr, w.ptr, w.count * sizeof(float), cudaMemcpyDeviceToDevice, st));
      }
    }
    void DownloadBest(std::vector<float>* host, cudaStream_t st) const {
      best.DownloadAsync(host->data(), best.count, st);
    }
  };

  ParamDev p_plr, p_emb, p_R0, p_W0, p_b0, p_g0, p_R1, p_W1, p_b1, p_g1, p_R2, p_W2, p_b2, p_g2, p_Wo, p_bo;
  if (!p_plr.TryInit(fold->plr_freq, 0.0f, stream) ||
      !p_emb.TryInit(fold->cat_emb_weights, cfg.weight_decay, stream) ||
      !p_R0.TryInit(fold->R0, 0.0f, stream) || !p_W0.TryInit(fold->W0, cfg.weight_decay, stream) ||
      !p_b0.TryInit(fold->b0, 0.0f, stream) || !p_g0.TryInit(fold->gamma0, 0.0f, stream) ||
      !p_R1.TryInit(fold->R1, 0.0f, stream) || !p_W1.TryInit(fold->W1, cfg.weight_decay, stream) ||
      !p_b1.TryInit(fold->b1, 0.0f, stream) || !p_g1.TryInit(fold->gamma1, 0.0f, stream) ||
      !p_R2.TryInit(fold->R2, 0.0f, stream) || !p_W2.TryInit(fold->W2, cfg.weight_decay, stream) ||
      !p_b2.TryInit(fold->b2, 0.0f, stream) || !p_g2.TryInit(fold->gamma2, 0.0f, stream) ||
      !p_Wo.TryInit(fold->W_out, cfg.weight_decay, stream) || !p_bo.TryInit(fold->b_out, 0.0f, stream)) {
    return false;
  }
  ParamDev* all_params[16] = {
      &p_plr, &p_emb, &p_R0, &p_W0, &p_b0, &p_g0, &p_R1, &p_W1,
      &p_b1,  &p_g1,  &p_R2, &p_W2, &p_b2, &p_g2, &p_Wo, &p_bo};

  const int32_t batch_size = (n_tr < 1000) ? 64 : ((n_tr < 8000) ? 128 : ((n_tr < 40000) ? 256 : 512));
  const int32_t eval_chunk = 512;
  const int32_t max_B = std::max(batch_size, eval_chunk);
  const size_t max_KB = static_cast<size_t>(K) * static_cast<size_t>(max_B);

  DevBuf<float> d_xin, d_xs0, d_pre0, d_irms0, d_norm0, d_mask0, d_h0;
  DevBuf<float> d_xs1, d_pre1, d_irms1, d_norm1, d_mask1, d_h1;
  DevBuf<float> d_xs2, d_pre2, d_irms2, d_norm2, d_mask2, d_h2;
  DevBuf<float> d_dlogits, d_dh2, d_dpre2, d_dxs2, d_dh1, d_dpre1, d_dxs1, d_dh0, d_dpre0, d_dxs0, d_dxin;
  DevBuf<float> d_gnorm_sq;
  DevBuf<int32_t> d_has_nonfinite, d_perm;
  DevBuf<double> d_va_out;
  if (!d_xin.TryAlloc(static_cast<size_t>(max_B) * d_in) ||
      !d_xs0.TryAlloc(max_KB * d_in) || !d_pre0.TryAlloc(max_KB * H) || !d_irms0.TryAlloc(max_KB) ||
      !d_norm0.TryAlloc(max_KB * H) || !d_mask0.TryAlloc(max_KB * H) || !d_h0.TryAlloc(max_KB * H) ||
      !d_xs1.TryAlloc(max_KB * H) || !d_pre1.TryAlloc(max_KB * H) || !d_irms1.TryAlloc(max_KB) ||
      !d_norm1.TryAlloc(max_KB * H) || !d_mask1.TryAlloc(max_KB * H) || !d_h1.TryAlloc(max_KB * H) ||
      !d_xs2.TryAlloc(max_KB * H) || !d_pre2.TryAlloc(max_KB * H) || !d_irms2.TryAlloc(max_KB) ||
      !d_norm2.TryAlloc(max_KB * H) || !d_mask2.TryAlloc(max_KB * H) || !d_h2.TryAlloc(max_KB * H) ||
      !d_dlogits.TryAlloc(max_KB * C) || !d_dh2.TryAlloc(max_KB * H) || !d_dpre2.TryAlloc(max_KB * H) ||
      !d_dxs2.TryAlloc(max_KB * H) || !d_dh1.TryAlloc(max_KB * H) || !d_dpre1.TryAlloc(max_KB * H) ||
      !d_dxs1.TryAlloc(max_KB * H) || !d_dh0.TryAlloc(max_KB * H) || !d_dpre0.TryAlloc(max_KB * H) ||
      !d_dxs0.TryAlloc(max_KB * d_in) || !d_dxin.TryAlloc(static_cast<size_t>(max_B) * d_in) ||
      !d_gnorm_sq.TryAlloc(1) || !d_has_nonfinite.TryAlloc(1) ||
      !d_va_out.TryAlloc(static_cast<size_t>(eval_chunk) * C) || !d_perm.TryAlloc(static_cast<size_t>(n_tr))) {
    return false;
  }

  const float drop_p = std::max(0.0f, std::min(0.5f, cfg.dropout));
  const float keep_scale = (drop_p > 0.0f) ? (1.0f / (1.0f - drop_p)) : 1.0f;
  const double y_mean = fold->y_mean;
  const double y_std = fold->y_std;
  const int rms_threads = (H >= 256) ? 256 : ((H >= 128) ? 128 : 64);

  auto eval_val = [&](std::vector<double>* va_pred) {
    va_pred->assign(static_cast<size_t>(n_va) * C, 0.0);
    for (int64_t r0 = 0; r0 < n_va; r0 += eval_chunk) {
      const int B = static_cast<int>(std::min<int64_t>(eval_chunk, n_va - r0));
      const int KB = K * B;
      const int64_t kbd_in = static_cast<int64_t>(KB) * static_cast<int64_t>(d_in);
      const int64_t kbh = static_cast<int64_t>(KB) * static_cast<int64_t>(H);
      AssembleInputKernel<<<(B + 127) / 128, 128, 0, stream>>>(
          d_xrg_va.ptr, d_xna_va.ptr, d_xcat_va.ptr, nullptr, p_plr.w.ptr, p_emb.w.ptr,
          d_cat_dims.ptr, d_cat_offs.ptr, d_cat_inoff.ptr,
          B, static_cast<int>(r0), n_num, m_freq, n_na, n_cat, d_in, scale_num, d_xin.ptr);
      BroadcastScaleKernel<<<SafeBlocks1D(kbd_in, 256), 256, 0, stream>>>(d_xin.ptr, p_R0.w.ptr, d_xs0.ptr, K, B, d_in);
      LaunchGemmNN(d_xs0.ptr, p_W0.w.ptr, d_pre0.ptr, KB, H, d_in, stream);
      FusedRmsSiluDropKernel<<<KB, rms_threads, 0, stream>>>(
          d_pre0.ptr, p_b0.w.ptr, p_g0.w.ptr, nullptr, nullptr, nullptr, nullptr, d_h0.ptr, B, H, 0.0f, 1.0f, 0ULL);

      MemberScaleKernel<<<SafeBlocks1D(kbh, 256), 256, 0, stream>>>(d_h0.ptr, p_R1.w.ptr, d_xs1.ptr, K, B, H);
      LaunchGemmNN(d_xs1.ptr, p_W1.w.ptr, d_pre1.ptr, KB, H, H, stream);
      FusedRmsSiluDropKernel<<<KB, rms_threads, 0, stream>>>(
          d_pre1.ptr, p_b1.w.ptr, p_g1.w.ptr, d_h0.ptr, nullptr, nullptr, nullptr, d_h1.ptr, B, H, 0.0f, 1.0f, 0ULL);

      MemberScaleKernel<<<SafeBlocks1D(kbh, 256), 256, 0, stream>>>(d_h1.ptr, p_R2.w.ptr, d_xs2.ptr, K, B, H);
      LaunchGemmNN(d_xs2.ptr, p_W2.w.ptr, d_pre2.ptr, KB, H, H, stream);
      FusedRmsSiluDropKernel<<<KB, rms_threads, 0, stream>>>(
          d_pre2.ptr, p_b2.w.ptr, p_g2.w.ptr, d_h1.ptr, nullptr, nullptr, nullptr, d_h2.ptr, B, H, 0.0f, 1.0f, 0ULL);

      HeadEvalAvgKernel<<<(B + 127) / 128, 128, 0, stream>>>(
          d_h2.ptr, p_Wo.w.ptr, p_bo.w.ptr, K, B, H, C, task, y_mean, y_std, d_va_out.ptr);
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
      d_va_out.DownloadAsync(va_pred->data() + static_cast<size_t>(r0) * C, static_cast<size_t>(B) * C, stream);
    }
    CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
  };

  std::vector<double> cur_va;
  eval_val(&cur_va);
  double best_loss = ComputeEvalLossHost(cur_va, y_va_raw, n_va, task, C);
  if (!std::isfinite(best_loss)) {
    Log::Fatal("FLC_NeuralTabularFitCV: initial CUDA validation evaluation produced non-finite loss");
  }
  *out_va_raw = cur_va;
  int32_t best_ep = 0;
  int32_t no_improve = 0;

  std::vector<int32_t> perm_h(static_cast<size_t>(n_tr));
  std::iota(perm_h.begin(), perm_h.end(), 0);
  // Separate RNG streams for epoch shuffling and dropout masks (aligned with CPU backend).
  uint64_t shuffle_rng = fold_seed ^ 0x517cc1b727220a95ULL;
  uint64_t drop_rng = fold_seed ^ 0x243f6a8885a308d3ULL;
  int64_t adam_step = 0;
  const int32_t warmup = std::min<int32_t>(5, std::max<int32_t>(1, cfg.max_epochs / 10));
  bool tl_hit_mid_epoch = false;

  for (int32_t ep = 0; ep < cfg.max_epochs; ++ep) {
    if (has_deadline && DeadlineNow() >= fold_deadline) {
      if (out_time_limit_reached != nullptr) *out_time_limit_reached = true;
      break;
    }
    for (int64_t i = n_tr - 1; i > 0; --i) {
      const int64_t j = static_cast<int64_t>(SplitMix64Host(&shuffle_rng) % static_cast<uint64_t>(i + 1));
      std::swap(perm_h[static_cast<size_t>(i)], perm_h[static_cast<size_t>(j)]);
    }
    d_perm.UploadAsync(perm_h.data(), static_cast<size_t>(n_tr), stream);

    float lr = cfg.learning_rate;
    if (ep < warmup) {
      lr *= static_cast<float>(ep + 1) / static_cast<float>(warmup);
    } else {
      const float prog = static_cast<float>(ep - warmup) / static_cast<float>(std::max<int32_t>(1, cfg.max_epochs - warmup));
      lr *= 0.05f + 0.95f * 0.5f * (1.0f + std::cos(3.14159265358979323846f * prog));
    }

    int64_t batch_idx = 0;
    for (int64_t b0_idx = 0; b0_idx < n_tr; b0_idx += batch_size, ++batch_idx) {
      if (has_deadline && (batch_idx & 15) == 0 && DeadlineNow() >= fold_deadline) {
        if (out_time_limit_reached != nullptr) *out_time_limit_reached = true;
        tl_hit_mid_epoch = true;
        break;
      }
      const int B = static_cast<int>(std::min<int64_t>(batch_size, n_tr - b0_idx));
      if (B < 2 && b0_idx > 0) break;
      const int KB = K * B;
      const int64_t kbd_in = static_cast<int64_t>(KB) * static_cast<int64_t>(d_in);
      const int64_t kbh = static_cast<int64_t>(KB) * static_cast<int64_t>(H);
      ++adam_step;
      const uint64_t dseed0 = SplitMix64Host(&drop_rng);
      const uint64_t dseed1 = SplitMix64Host(&drop_rng);
      const uint64_t dseed2 = SplitMix64Host(&drop_rng);

      // Forward
      AssembleInputKernel<<<(B + 127) / 128, 128, 0, stream>>>(
          d_xrg_tr.ptr, d_xna_tr.ptr, d_xcat_tr.ptr, d_perm.ptr, p_plr.w.ptr, p_emb.w.ptr,
          d_cat_dims.ptr, d_cat_offs.ptr, d_cat_inoff.ptr,
          B, static_cast<int>(b0_idx), n_num, m_freq, n_na, n_cat, d_in, scale_num, d_xin.ptr);

      BroadcastScaleKernel<<<SafeBlocks1D(kbd_in, 256), 256, 0, stream>>>(d_xin.ptr, p_R0.w.ptr, d_xs0.ptr, K, B, d_in);
      LaunchGemmNN(d_xs0.ptr, p_W0.w.ptr, d_pre0.ptr, KB, H, d_in, stream);
      FusedRmsSiluDropKernel<<<KB, rms_threads, 0, stream>>>(
          d_pre0.ptr, p_b0.w.ptr, p_g0.w.ptr, nullptr, d_irms0.ptr, d_norm0.ptr, d_mask0.ptr, d_h0.ptr,
          B, H, drop_p, keep_scale, dseed0);

      MemberScaleKernel<<<SafeBlocks1D(kbh, 256), 256, 0, stream>>>(d_h0.ptr, p_R1.w.ptr, d_xs1.ptr, K, B, H);
      LaunchGemmNN(d_xs1.ptr, p_W1.w.ptr, d_pre1.ptr, KB, H, H, stream);
      FusedRmsSiluDropKernel<<<KB, rms_threads, 0, stream>>>(
          d_pre1.ptr, p_b1.w.ptr, p_g1.w.ptr, d_h0.ptr, d_irms1.ptr, d_norm1.ptr, d_mask1.ptr, d_h1.ptr,
          B, H, drop_p, keep_scale, dseed1);

      MemberScaleKernel<<<SafeBlocks1D(kbh, 256), 256, 0, stream>>>(d_h1.ptr, p_R2.w.ptr, d_xs2.ptr, K, B, H);
      LaunchGemmNN(d_xs2.ptr, p_W2.w.ptr, d_pre2.ptr, KB, H, H, stream);
      FusedRmsSiluDropKernel<<<KB, rms_threads, 0, stream>>>(
          d_pre2.ptr, p_b2.w.ptr, p_g2.w.ptr, d_h1.ptr, d_irms2.ptr, d_norm2.ptr, d_mask2.ptr, d_h2.ptr,
          B, H, drop_p, keep_scale, dseed2);

      // Loss + Output Head Backward
      HeadForwardLossKernel<<<(KB + 127) / 128, 128, 0, stream>>>(
          d_h2.ptr, p_Wo.w.ptr, p_bo.w.ptr, d_y_tr.ptr, d_perm.ptr,
          K, B, H, C, static_cast<int>(b0_idx), task, d_dlogits.ptr);
      HeadBackwardWKernel<<<SafeBlocks1D(static_cast<int64_t>(K) * H * C, 256), 256, 0, stream>>>(
          d_h2.ptr, d_dlogits.ptr, p_Wo.g.ptr, p_bo.g.ptr, K, B, H, C);
      HeadBackwardH2Kernel<<<SafeBlocks1D(kbh, 256), 256, 0, stream>>>(
          d_dlogits.ptr, p_Wo.w.ptr, d_dh2.ptr, K, B, H, C);

      // Layer 2 Backward
      p_g2.g.ZeroAsync(stream);
      p_b2.g.ZeroAsync(stream);
      p_R2.g.ZeroAsync(stream);
      FusedRmsSiluDropBwdKernel<<<KB, rms_threads, 0, stream>>>(
          d_dh2.ptr, d_mask2.ptr, d_norm2.ptr, d_pre2.ptr, d_irms2.ptr, p_g2.w.ptr,
          p_g2.g.ptr, p_b2.g.ptr, d_dpre2.ptr, B, H);
      LaunchGemmTN(d_xs2.ptr, d_dpre2.ptr, p_W2.g.ptr, H, H, KB, stream);
      LaunchGemmNT(d_dpre2.ptr, p_W2.w.ptr, d_dxs2.ptr, KB, H, H, stream);
      MemberScaleResBwdKernel<<<SafeBlocks1D(kbh, 256), 256, 0, stream>>>(
          d_dxs2.ptr, d_h1.ptr, p_R2.w.ptr, d_dh2.ptr, p_R2.g.ptr, d_dh1.ptr, K, B, H);

      // Layer 1 Backward
      p_g1.g.ZeroAsync(stream);
      p_b1.g.ZeroAsync(stream);
      p_R1.g.ZeroAsync(stream);
      FusedRmsSiluDropBwdKernel<<<KB, rms_threads, 0, stream>>>(
          d_dh1.ptr, d_mask1.ptr, d_norm1.ptr, d_pre1.ptr, d_irms1.ptr, p_g1.w.ptr,
          p_g1.g.ptr, p_b1.g.ptr, d_dpre1.ptr, B, H);
      LaunchGemmTN(d_xs1.ptr, d_dpre1.ptr, p_W1.g.ptr, H, H, KB, stream);
      LaunchGemmNT(d_dpre1.ptr, p_W1.w.ptr, d_dxs1.ptr, KB, H, H, stream);
      MemberScaleResBwdKernel<<<SafeBlocks1D(kbh, 256), 256, 0, stream>>>(
          d_dxs1.ptr, d_h0.ptr, p_R1.w.ptr, d_dh1.ptr, p_R1.g.ptr, d_dh0.ptr, K, B, H);

      // Layer 0 Backward
      p_g0.g.ZeroAsync(stream);
      p_b0.g.ZeroAsync(stream);
      p_R0.g.ZeroAsync(stream);
      d_dxin.ZeroAsync(stream);
      FusedRmsSiluDropBwdKernel<<<KB, rms_threads, 0, stream>>>(
          d_dh0.ptr, d_mask0.ptr, d_norm0.ptr, d_pre0.ptr, d_irms0.ptr, p_g0.w.ptr,
          p_g0.g.ptr, p_b0.g.ptr, d_dpre0.ptr, B, H);
      LaunchGemmTN(d_xs0.ptr, d_dpre0.ptr, p_W0.g.ptr, d_in, H, KB, stream);
      LaunchGemmNT(d_dpre0.ptr, p_W0.w.ptr, d_dxs0.ptr, KB, d_in, H, stream);
      BroadcastScaleBwdKernel<<<SafeBlocks1D(kbd_in, 256), 256, 0, stream>>>(
          d_dxs0.ptr, d_xin.ptr, p_R0.w.ptr, p_R0.g.ptr, d_dxin.ptr, K, B, d_in);

      // PLR + CatEmb Backward
      p_plr.g.ZeroAsync(stream);
      p_emb.g.ZeroAsync(stream);
      if ((n_num > 0 && m_freq > 0) || fold->total_cat_emb_dim > 0) {
        InputBackwardKernel<<<(B + 127) / 128, 128, 0, stream>>>(
            d_dxin.ptr, d_xrg_tr.ptr, d_xcat_tr.ptr, d_perm.ptr, p_plr.w.ptr,
            d_cat_dims.ptr, d_cat_offs.ptr, d_cat_inoff.ptr,
            B, static_cast<int>(b0_idx), n_num, m_freq, n_cat, d_in, scale_num,
            p_plr.g.ptr, p_emb.g.ptr);
      }

      // Global gradient norm + AdamW (skip entire step if any gradient is non-finite)
      d_gnorm_sq.ZeroAsync(stream);
      d_has_nonfinite.ZeroAsync(stream);
      for (ParamDev* pp : all_params) {
        if (pp->g.count > 0) {
          const int nb = static_cast<int>(std::min<size_t>(64, (pp->g.count + 255) / 256));
          AccumGradNormSqKernel<<<nb, 256, 0, stream>>>(pp->g.ptr, pp->g.count, d_gnorm_sq.ptr, d_has_nonfinite.ptr);
        }
      }
      const float bc1 = 1.0f - std::pow(0.9f, static_cast<float>(adam_step));
      const float bc2 = 1.0f - std::pow(0.999f, static_cast<float>(adam_step));
      for (ParamDev* pp : all_params) {
        if (pp->w.count > 0) {
          const int nb = static_cast<int>((pp->w.count + 255) / 256);
          AdamWKernel<<<nb, 256, 0, stream>>>(
              pp->w.ptr, pp->g.ptr, pp->m.ptr, pp->v.ptr, pp->w.count, lr, pp->wd, bc1, bc2,
              d_gnorm_sq.ptr, d_has_nonfinite.ptr);
        }
      }
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
    }
    if (tl_hit_mid_epoch) break;

    eval_val(&cur_va);
    const double va_loss = ComputeEvalLossHost(cur_va, y_va_raw, n_va, task, C);
    if (std::isfinite(va_loss) && va_loss + 1e-7 < best_loss) {
      best_loss = va_loss;
      best_ep = ep + 1;
      for (ParamDev* pp : all_params) pp->SaveBest(stream);
      *out_va_raw = cur_va;
      no_improve = 0;
    } else {
      ++no_improve;
      if (no_improve >= cfg.patience) break;
    }
  }

  // Download best weights back to host fold model
  p_plr.DownloadBest(&fold->plr_freq, stream);
  p_emb.DownloadBest(&fold->cat_emb_weights, stream);
  p_R0.DownloadBest(&fold->R0, stream);
  p_W0.DownloadBest(&fold->W0, stream);
  p_b0.DownloadBest(&fold->b0, stream);
  p_g0.DownloadBest(&fold->gamma0, stream);
  p_R1.DownloadBest(&fold->R1, stream);
  p_W1.DownloadBest(&fold->W1, stream);
  p_b1.DownloadBest(&fold->b1, stream);
  p_g1.DownloadBest(&fold->gamma1, stream);
  p_R2.DownloadBest(&fold->R2, stream);
  p_W2.DownloadBest(&fold->W2, stream);
  p_b2.DownloadBest(&fold->b2, stream);
  p_g2.DownloadBest(&fold->gamma2, stream);
  p_Wo.DownloadBest(&fold->W_out, stream);
  p_bo.DownloadBest(&fold->b_out, stream);
  CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));

  fold->best_epoch = best_ep;
  fold->best_val_loss = best_loss;
  return true;
}

bool PredictNeuralTabularFoldCUDA(const NeuralTabularFoldModel& fold,
                                  const float* x_rg,
                                  const float* x_na,
                                  const int32_t* x_cat,
                                  int64_t n_rows,
                                  int32_t task,
                                  std::vector<double>* out_fold_pred) {
  if (!HasUsableCUDADevice()) return false;
  if (n_rows > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
      fold.d_in < 1 || fold.d_in > NeuralTabularModelData::kMaxDIn) {
    return false;
  }
  out_fold_pred->assign(static_cast<size_t>(n_rows) * static_cast<size_t>(fold.c_out), 0.0);
  if (n_rows == 0) return true;

  StreamGuard sg;
  cudaStream_t stream = sg.stream;
  {
    int dev = -1;
    if (cudaGetDevice(&dev) == cudaSuccess) {
      CudaPredictorLoadedTracker::Instance().MarkLoadedIfTegra(dev);
    }
  }

  const int32_t n_num = fold.n_num;
  const int32_t n_na = static_cast<int32_t>(fold.na_cols.size());
  const int32_t n_cat = fold.n_cat;
  const int32_t m_freq = fold.m_freq;
  const int32_t d_in = fold.d_in;
  const int32_t H = fold.hidden_dim;
  const int32_t K = fold.k_members;
  const int32_t C = fold.c_out;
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

  DevBuf<float> d_xrg, d_xna;
  DevBuf<int32_t> d_xcat, d_cat_dims, d_cat_offs, d_cat_inoff;
  DevBuf<float> d_plr, d_emb, d_R0, d_W0, d_b0, d_g0, d_R1, d_W1, d_b1, d_g1, d_R2, d_W2, d_b2, d_g2, d_Wo, d_bo;
  const int32_t chunk = 512;
  const size_t max_KB = static_cast<size_t>(K) * chunk;
  DevBuf<float> d_xin, d_xs0, d_pre0, d_h0, d_xs1, d_pre1, d_h1, d_xs2, d_pre2, d_h2;
  DevBuf<double> d_out;
  if (!d_xrg.TryAlloc(static_cast<size_t>(n_rows) * n_num) ||
      !d_xna.TryAlloc(static_cast<size_t>(n_rows) * n_na) ||
      !d_xcat.TryAlloc(static_cast<size_t>(n_rows) * n_cat) ||
      !d_cat_dims.TryAlloc(static_cast<size_t>(n_cat)) ||
      !d_cat_offs.TryAlloc(static_cast<size_t>(n_cat + 1)) ||
      !d_cat_inoff.TryAlloc(static_cast<size_t>(n_cat)) ||
      !d_plr.TryAlloc(fold.plr_freq.size()) || !d_emb.TryAlloc(fold.cat_emb_weights.size()) ||
      !d_R0.TryAlloc(fold.R0.size()) || !d_W0.TryAlloc(fold.W0.size()) || !d_b0.TryAlloc(fold.b0.size()) || !d_g0.TryAlloc(fold.gamma0.size()) ||
      !d_R1.TryAlloc(fold.R1.size()) || !d_W1.TryAlloc(fold.W1.size()) || !d_b1.TryAlloc(fold.b1.size()) || !d_g1.TryAlloc(fold.gamma1.size()) ||
      !d_R2.TryAlloc(fold.R2.size()) || !d_W2.TryAlloc(fold.W2.size()) || !d_b2.TryAlloc(fold.b2.size()) || !d_g2.TryAlloc(fold.gamma2.size()) ||
      !d_Wo.TryAlloc(fold.W_out.size()) || !d_bo.TryAlloc(fold.b_out.size()) ||
      !d_xin.TryAlloc(static_cast<size_t>(chunk) * d_in) ||
      !d_xs0.TryAlloc(max_KB * d_in) || !d_pre0.TryAlloc(max_KB * H) || !d_h0.TryAlloc(max_KB * H) ||
      !d_xs1.TryAlloc(max_KB * H) || !d_pre1.TryAlloc(max_KB * H) || !d_h1.TryAlloc(max_KB * H) ||
      !d_xs2.TryAlloc(max_KB * H) || !d_pre2.TryAlloc(max_KB * H) || !d_h2.TryAlloc(max_KB * H) ||
      !d_out.TryAlloc(static_cast<size_t>(chunk) * C)) {
    return false;
  }
  d_xrg.UploadAsync(x_rg, d_xrg.count, stream);
  d_xna.UploadAsync(x_na, d_xna.count, stream);
  d_xcat.UploadAsync(x_cat, d_xcat.count, stream);
  d_cat_dims.UploadAsync(fold.cat_emb_dims.data(), d_cat_dims.count, stream);
  d_cat_offs.UploadAsync(fold.cat_emb_offsets.data(), d_cat_offs.count, stream);
  d_cat_inoff.UploadAsync(cat_in_off_h.data(), d_cat_inoff.count, stream);
  d_plr.UploadAsync(fold.plr_freq.data(), d_plr.count, stream);
  d_emb.UploadAsync(fold.cat_emb_weights.data(), d_emb.count, stream);
  d_R0.UploadAsync(fold.R0.data(), d_R0.count, stream);
  d_W0.UploadAsync(fold.W0.data(), d_W0.count, stream);
  d_b0.UploadAsync(fold.b0.data(), d_b0.count, stream);
  d_g0.UploadAsync(fold.gamma0.data(), d_g0.count, stream);
  d_R1.UploadAsync(fold.R1.data(), d_R1.count, stream);
  d_W1.UploadAsync(fold.W1.data(), d_W1.count, stream);
  d_b1.UploadAsync(fold.b1.data(), d_b1.count, stream);
  d_g1.UploadAsync(fold.gamma1.data(), d_g1.count, stream);
  d_R2.UploadAsync(fold.R2.data(), d_R2.count, stream);
  d_W2.UploadAsync(fold.W2.data(), d_W2.count, stream);
  d_b2.UploadAsync(fold.b2.data(), d_b2.count, stream);
  d_g2.UploadAsync(fold.gamma2.data(), d_g2.count, stream);
  d_Wo.UploadAsync(fold.W_out.data(), d_Wo.count, stream);
  d_bo.UploadAsync(fold.b_out.data(), d_bo.count, stream);

  const int rms_threads = (H >= 256) ? 256 : ((H >= 128) ? 128 : 64);

  for (int64_t r0 = 0; r0 < n_rows; r0 += chunk) {
    const int B = static_cast<int>(std::min<int64_t>(chunk, n_rows - r0));
    const int KB = K * B;
    const int64_t kbd_in = static_cast<int64_t>(KB) * static_cast<int64_t>(d_in);
    const int64_t kbh = static_cast<int64_t>(KB) * static_cast<int64_t>(H);
    AssembleInputKernel<<<(B + 127) / 128, 128, 0, stream>>>(
        d_xrg.ptr, d_xna.ptr, d_xcat.ptr, nullptr, d_plr.ptr, d_emb.ptr,
        d_cat_dims.ptr, d_cat_offs.ptr, d_cat_inoff.ptr,
        B, static_cast<int>(r0), n_num, m_freq, n_na, n_cat, d_in, scale_num, d_xin.ptr);
    BroadcastScaleKernel<<<SafeBlocks1D(kbd_in, 256), 256, 0, stream>>>(d_xin.ptr, d_R0.ptr, d_xs0.ptr, K, B, d_in);
    LaunchGemmNN(d_xs0.ptr, d_W0.ptr, d_pre0.ptr, KB, H, d_in, stream);
    FusedRmsSiluDropKernel<<<KB, rms_threads, 0, stream>>>(
        d_pre0.ptr, d_b0.ptr, d_g0.ptr, nullptr, nullptr, nullptr, nullptr, d_h0.ptr, B, H, 0.0f, 1.0f, 0ULL);

    MemberScaleKernel<<<SafeBlocks1D(kbh, 256), 256, 0, stream>>>(d_h0.ptr, d_R1.ptr, d_xs1.ptr, K, B, H);
    LaunchGemmNN(d_xs1.ptr, d_W1.ptr, d_pre1.ptr, KB, H, H, stream);
    FusedRmsSiluDropKernel<<<KB, rms_threads, 0, stream>>>(
        d_pre1.ptr, d_b1.ptr, d_g1.ptr, d_h0.ptr, nullptr, nullptr, nullptr, d_h1.ptr, B, H, 0.0f, 1.0f, 0ULL);

    MemberScaleKernel<<<SafeBlocks1D(kbh, 256), 256, 0, stream>>>(d_h1.ptr, d_R2.ptr, d_xs2.ptr, K, B, H);
    LaunchGemmNN(d_xs2.ptr, d_W2.ptr, d_pre2.ptr, KB, H, H, stream);
    FusedRmsSiluDropKernel<<<KB, rms_threads, 0, stream>>>(
        d_pre2.ptr, d_b2.ptr, d_g2.ptr, d_h1.ptr, nullptr, nullptr, nullptr, d_h2.ptr, B, H, 0.0f, 1.0f, 0ULL);

    HeadEvalAvgKernel<<<(B + 127) / 128, 128, 0, stream>>>(
        d_h2.ptr, d_Wo.ptr, d_bo.ptr, K, B, H, C, task, fold.y_mean, fold.y_std, d_out.ptr);
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    d_out.DownloadAsync(out_fold_pred->data() + static_cast<size_t>(r0) * C, static_cast<size_t>(B) * C, stream);
  }
  CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
  return true;
}

}  // namespace Falcata

#endif  // USE_CUDA
