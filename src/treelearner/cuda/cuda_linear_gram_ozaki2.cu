/*!
 * Copyright (c) 2026 MechaFauna-ai. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifdef USE_CUDA

#include "cuda_linear_gram_ozaki2.hpp"

#include <Falcata/cuda/cuda_algorithms.hpp>
#include <Falcata/cuda/cuda_rocm_interop.h>
#include <Falcata/cuda/cuda_utils.hu>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace Falcata {

namespace {

// Optimal pairwise-coprime INT8 moduli <= 239 (arXiv:2609.37693 Section IV-C).
// Max balanced residue radius = 119 -> exact INT32 accumulation cap K_acc = floor((2^31 - 1) / 119^2) = 151,647.
//   s = 16: log2(P) = 124.286 -> K_rec(53x53) =     159,819 (exact up to N <= 151,647)
//   s = 17: log2(P) = 131.786 -> K_rec(53x53) =  28,927,306 (exact up to N <= 28,927,306 with slabs <= 65,536)
//   s = 18: log2(P) = 139.270 -> K_rec(53x53) = 5.17e9      (exact over the entire int32 data_size_t range)
constexpr int kMaxModuli = 18;
constexpr int kMinModuli = 16;
constexpr int kNumCrtConfigs = 3;  // s = 16, 17, 18
constexpr uint32_t kModuli[kMaxModuli] = {
  239, 237, 236, 235, 233, 229, 227, 223,
  221, 217, 211, 209, 199, 197, 193, 191,
  181, 179
};

constexpr int kExpMaxUnset = INT_MIN;
constexpr int kExpMinUnset = INT_MAX;
// Intra-column dynamic range limits (arXiv:2609.37693 Section VIII-E guard):
//   Keeping span <= 29 bits (~5.4e8 dynamic range within a single active column) preserves 100% of all
//   24 float32 mantissa bits in A (53 - 24 = 29, lossless) and >= 24 bits (full float32 precision) on
//   every active nonzero entry in B = x * h. Any column exceeding 29 bits cleanly falls back to FP64.
constexpr int kMaxExpSpanA = 29;
constexpr int kMaxExpSpanB = 29;

constexpr int kPtxTileM = 64;
constexpr int kPtxTileN = 64;
constexpr int kPtxTileK = 64;
constexpr int kPtxSmemStride = 68;  // 17 uint32_t -> bank-conflict-free shared memory loads

// Portable 192-bit unsigned integer (no __uint128_t, compiles on MSVC + GCC + Clang + NVCC).
struct U192 {
  uint64_t w[3];
};

__host__ __device__ __forceinline__ U192 U192Zero() {
  return {{0ULL, 0ULL, 0ULL}};
}

__host__ __device__ __forceinline__ U192 U192Add(const U192 a, const U192 b) {
  U192 r;
  r.w[0] = a.w[0] + b.w[0];
  const uint64_t c0 = (r.w[0] < a.w[0]) ? 1ULL : 0ULL;
  const uint64_t t1 = a.w[1] + b.w[1];
  const uint64_t c1a = (t1 < a.w[1]) ? 1ULL : 0ULL;
  r.w[1] = t1 + c0;
  const uint64_t c1b = (r.w[1] < t1) ? 1ULL : 0ULL;
  r.w[2] = a.w[2] + b.w[2] + c1a + c1b;
  return r;
}

__host__ __device__ __forceinline__ U192 U192Sub(const U192 a, const U192 b) {
  U192 r;
  r.w[0] = a.w[0] - b.w[0];
  const uint64_t b0 = (a.w[0] < b.w[0]) ? 1ULL : 0ULL;
  const uint64_t t1 = a.w[1] - b.w[1];
  const uint64_t b1a = (a.w[1] < b.w[1]) ? 1ULL : 0ULL;
  r.w[1] = t1 - b0;
  const uint64_t b1b = (t1 < b0) ? 1ULL : 0ULL;
  r.w[2] = a.w[2] - b.w[2] - b1a - b1b;
  return r;
}

__host__ __device__ __forceinline__ bool U192Ge(const U192 a, const U192 b) {
  if (a.w[2] != b.w[2]) return a.w[2] > b.w[2];
  if (a.w[1] != b.w[1]) return a.w[1] > b.w[1];
  return a.w[0] >= b.w[0];
}

// Multiply 64-bit word by small uint32_t k (< 2^32) + carry (< 2^32), portable across host & device.
__host__ __device__ __forceinline__ uint64_t Mul64ByU32(
    const uint64_t w, const uint32_t k, const uint64_t carry_in, uint64_t* carry_out) {
  const uint64_t lo = (w & 0xFFFFFFFFULL) * k + (carry_in & 0xFFFFFFFFULL);
  const uint64_t hi = (w >> 32) * k + (carry_in >> 32) + (lo >> 32);
  *carry_out = hi >> 32;
  return (hi << 32) | (lo & 0xFFFFFFFFULL);
}

__host__ __device__ __forceinline__ U192 U192MulU32(const U192 a, const uint32_t k) {
  U192 r;
  uint64_t c0 = 0, c1 = 0, c2 = 0;
  r.w[0] = Mul64ByU32(a.w[0], k, 0ULL, &c0);
  r.w[1] = Mul64ByU32(a.w[1], k, c0, &c1);
  r.w[2] = Mul64ByU32(a.w[2], k, c1, &c2);
  return r;
}

U192 U192DivU32Host(const U192 a, const uint32_t d, uint32_t* rem_out = nullptr) {
  U192 q = U192Zero();
  uint64_t rem = 0;
  for (int i = 2; i >= 0; --i) {
    const uint64_t hi_cur = (rem << 32) | (a.w[i] >> 32);
    const uint64_t q_hi = hi_cur / d;
    rem = hi_cur % d;
    const uint64_t lo_cur = (rem << 32) | (a.w[i] & 0xFFFFFFFFULL);
    const uint64_t q_lo = lo_cur / d;
    rem = lo_cur % d;
    q.w[i] = (q_hi << 32) | q_lo;
  }
  if (rem_out != nullptr) {
    *rem_out = static_cast<uint32_t>(rem);
  }
  return q;
}

uint32_t ModInvU32Host(const uint32_t a, const uint32_t m) {
  int64_t t = 0;
  int64_t newt = 1;
  int64_t r = static_cast<int64_t>(m);
  int64_t newr = static_cast<int64_t>(a % m);
  while (newr != 0) {
    const int64_t q = r / newr;
    const int64_t tmp_t = t - q * newt;
    t = newt;
    newt = tmp_t;
    const int64_t tmp_r = r - q * newr;
    r = newr;
    newr = tmp_r;
  }
  if (t < 0) {
    t += static_cast<int64_t>(m);
  }
  return static_cast<uint32_t>(t);
}

__device__ __forceinline__ double U192ToDoubleExact(const U192 v) {
  if (v.w[2] == 0ULL && v.w[1] == 0ULL) {
    return static_cast<double>(v.w[0]);
  }
  const int top_word = (v.w[2] != 0ULL) ? 2 : 1;
  const int lz = __clzll(static_cast<long long>(v.w[top_word]));  // NOLINT(runtime/int)
  const int msb = top_word * 64 + (63 - lz);  // >= 64
  int shift = msb - 52;  // >= 12
  const int widx = shift >> 6;
  const int boff = shift & 63;
  const uint64_t lo = (widx < 3) ? (v.w[widx] >> boff) : 0ULL;
  const uint64_t hi = (boff > 0 && widx + 1 < 3) ? (v.w[widx + 1] << (64 - boff)) : 0ULL;
  uint64_t sig = lo | hi;  // 53 bits, bit 52 == 1
  const int rbit_idx = shift - 1;  // >= 11
  const uint64_t round_bit = (v.w[rbit_idx >> 6] >> (rbit_idx & 63)) & 1ULL;
  uint64_t sticky = 0ULL;
  for (int w = 0; w < 3; ++w) {
    const int lo_b = w * 64;
    if (lo_b >= rbit_idx) break;
    const int hi_b = lo_b + 64;
    if (hi_b <= rbit_idx) {
      sticky |= v.w[w];
    } else {
      sticky |= (v.w[w] & ((1ULL << (rbit_idx - lo_b)) - 1ULL));
    }
  }
  if (round_bit != 0ULL && (sticky != 0ULL || (sig & 1ULL) != 0ULL)) {
    sig += 1ULL;
    if (sig == (1ULL << 53)) {
      sig >>= 1;
      shift += 1;
    }
  }
  return ldexp(static_cast<double>(sig), shift);
}

struct DeviceOzaki2CrtParams {
  int s;
  uint32_t m[kMaxModuli];
  uint32_t magic[kMaxModuli];
  uint32_t pow24_mod[kMaxModuli];
  uint32_t w_inv[kMaxModuli];
  double inv_m[kMaxModuli];
  U192 M_i[kMaxModuli];
  U192 P;
  U192 P_half;
};

DeviceOzaki2CrtParams BuildCrtParamsHost(const int s) {
  DeviceOzaki2CrtParams p{};
  p.s = s;
  p.P = {{1ULL, 0ULL, 0ULL}};
  for (int i = 0; i < s; ++i) {
    const uint32_t mod = kModuli[i];
    p.m[i] = mod;
    p.magic[i] = static_cast<uint32_t>((1ULL << 32) / mod);
    p.pow24_mod[i] = static_cast<uint32_t>((1ULL << 24) % mod);
    p.inv_m[i] = 1.0 / static_cast<double>(mod);
    p.P = U192MulU32(p.P, mod);
  }
  p.P_half = U192DivU32Host(p.P, 2u);
  for (int i = 0; i < s; ++i) {
    p.M_i[i] = U192DivU32Host(p.P, p.m[i]);
    uint32_t rem = 0;
    U192DivU32Host(p.M_i[i], p.m[i], &rem);
    p.w_inv[i] = ModInvU32Host(rem, p.m[i]);
  }
  return p;
}

// ============================================================================
// Pure-integer float32 -> exponent / 53-bit int64 / Barrett mod m (ZERO FP64!)
// ============================================================================
__device__ __forceinline__ bool FloatIsFiniteBits(const uint32_t bits) {
  return (bits & 0x7F800000u) != 0x7F800000u;
}

__device__ __forceinline__ int FloatExactExp(const uint32_t abs_bits) {
  const uint32_t exp_raw = abs_bits >> 23;
  if (exp_raw != 0u) {
    return static_cast<int>(exp_raw) - 127;
  }
  const uint32_t mant = abs_bits & 0x7FFFFFu;
  return -126 - 23 + (31 - __clz(static_cast<int>(mant)));
}

__device__ __forceinline__ int FloatMulExactExp(const uint32_t ax, const uint32_t ah) {
  const uint32_t ex_raw = ax >> 23;
  const uint32_t eh_raw = ah >> 23;
  const uint32_t mx = (ex_raw == 0u) ? (ax & 0x7FFFFFu) : ((ax & 0x7FFFFFu) | 0x800000u);
  const uint32_t mh = (eh_raw == 0u) ? (ah & 0x7FFFFFu) : ((ah & 0x7FFFFFu) | 0x800000u);
  const int ex = (ex_raw == 0u) ? -126 : (static_cast<int>(ex_raw) - 127);
  const int eh = (eh_raw == 0u) ? -126 : (static_cast<int>(eh_raw) - 127);
  const uint64_t prod = static_cast<uint64_t>(mx) * static_cast<uint64_t>(mh);
  const int msb = 63 - __clzll(static_cast<long long>(prod));  // NOLINT(runtime/int)
  return ex + eh - 46 + msb;
}

__device__ __forceinline__ int64_t FloatToScaledI64(const float x, const int shift) {
  const uint32_t bits = __float_as_uint(x);
  const uint32_t abs_bits = bits & 0x7FFFFFFFu;
  if (abs_bits == 0u) return 0;
  const uint32_t exp_raw = abs_bits >> 23;
  const uint32_t mant = (exp_raw == 0u) ? (abs_bits & 0x7FFFFFu) : ((abs_bits & 0x7FFFFFu) | 0x800000u);
  const int exp = (exp_raw == 0u) ? -126 : (static_cast<int>(exp_raw) - 127);
  const int sh = exp - 23 + shift;
  uint64_t u;
  if (sh >= 0) {
    u = static_cast<uint64_t>(mant) << sh;
  } else if (sh > -24) {
    u = static_cast<uint64_t>(mant) >> (-sh);
  } else {
    u = 0ULL;
  }
  return ((bits >> 31) != 0u) ? -static_cast<int64_t>(u) : static_cast<int64_t>(u);
}

__device__ __forceinline__ int64_t FloatMulToScaledI64(const float x, const float h, const int shift) {
  const uint32_t bx = __float_as_uint(x);
  const uint32_t bh = __float_as_uint(h);
  const uint32_t ax = bx & 0x7FFFFFFFu;
  const uint32_t ah = bh & 0x7FFFFFFFu;
  if (ax == 0u || ah == 0u) return 0;
  const uint32_t ex_raw = ax >> 23;
  const uint32_t eh_raw = ah >> 23;
  const uint32_t mx = (ex_raw == 0u) ? (ax & 0x7FFFFFu) : ((ax & 0x7FFFFFu) | 0x800000u);
  const uint32_t mh = (eh_raw == 0u) ? (ah & 0x7FFFFFu) : ((ah & 0x7FFFFFu) | 0x800000u);
  const int ex = (ex_raw == 0u) ? -126 : (static_cast<int>(ex_raw) - 127);
  const int eh = (eh_raw == 0u) ? -126 : (static_cast<int>(eh_raw) - 127);
  const uint64_t prod = static_cast<uint64_t>(mx) * static_cast<uint64_t>(mh);
  const int sh = ex + eh - 46 + shift;
  uint64_t u;
  if (sh >= 0) {
    u = prod << sh;
  } else if (sh > -48) {
    u = prod >> (-sh);
  } else {
    u = 0ULL;
  }
  return (((bx ^ bh) >> 31) != 0u) ? -static_cast<int64_t>(u) : static_cast<int64_t>(u);
}

__device__ __forceinline__ int8_t ReduceI64ModBalanced(
    const int64_t x, const uint32_t m, const uint32_t magic, const uint32_t pow24_mod) {
  const uint64_t u = (x < 0) ? static_cast<uint64_t>(-x) : static_cast<uint64_t>(x);
  const uint32_t hi = static_cast<uint32_t>(u >> 24);
  const uint32_t lo = static_cast<uint32_t>(u & 0xFFFFFFu);
  const uint32_t q1 = __umulhi(hi, magic);
  uint32_t r1 = hi - q1 * m;
  if (r1 >= m) r1 -= m;
  const uint32_t v = r1 * pow24_mod + lo;
  const uint32_t q2 = __umulhi(v, magic);
  uint32_t r = v - q2 * m;
  if (r >= m) r -= m;
  int32_t s = (x < 0 && r != 0u) ? static_cast<int32_t>(m - r) : static_cast<int32_t>(r);
  if (s > static_cast<int32_t>(m >> 1)) s -= static_cast<int32_t>(m);
  return static_cast<int8_t>(s);
}

__device__ __forceinline__ uint32_t ReduceI32ModPos(const int32_t x, const uint32_t m, const uint32_t magic) {
  const uint32_t u = (x < 0) ? static_cast<uint32_t>(-static_cast<int64_t>(x)) : static_cast<uint32_t>(x);
  const uint32_t q = __umulhi(u, magic);
  uint32_t r = u - q * m;
  if (r >= m) r -= m;
  if (r >= m) r -= m;
  return (x < 0 && r != 0u) ? (m - r) : r;
}

// ============================================================================
// Step 0: Complete-row mask & leaf_nonzero (only launched when leaf_has_nan)
// ============================================================================
__global__ void ComputeLinearLeafRowValidKernel(
    const int nf,
    const data_size_t N,
    const data_size_t* __restrict__ leaf_indices,
    const float* __restrict__ raw_data,
    const data_size_t num_data_stride,
    const int* __restrict__ feat_cols,
    uint8_t* __restrict__ row_valid,
    int* __restrict__ nonzero_out) {
  const int64_t r = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int valid = 0;
  if (r < static_cast<int64_t>(N)) {
    const data_size_t idx = leaf_indices[r];
    int is_bad = 0;
    for (int f = 0; f < nf; ++f) {
      const float x = raw_data[static_cast<size_t>(feat_cols[f]) * num_data_stride + idx];
      is_bad |= isnan(x) ? 1 : 0;
    }
    valid = 1 - is_bad;
    row_valid[r] = static_cast<uint8_t>(valid);
  }
  __shared__ int s_cnt[32];
  const int block_valid = ShuffleReduceSum<int>(valid, s_cnt, blockDim.x);
  if (threadIdx.x == 0 && block_valid > 0) {
    atomicAdd(nonzero_out, block_valid);
  }
}

__global__ void InitConstHessKernel(
    const data_size_t* __restrict__ leaf_indices,
    const score_t* __restrict__ hessians,
    float* __restrict__ const_h0,
    int* __restrict__ flags) {
  const float h0 = static_cast<float>(hessians[leaf_indices[0]]);
  const_h0[0] = h0;
  if (!FloatIsFiniteBits(__float_as_uint(h0))) {
    flags[1] = 1;  // force general-hessian path so bad-row masking handles NaN/Inf cleanly
  }
}

// ============================================================================
// Step 1: Parallel per-column exact min/max exponents + deterministic X^T g + guards
// ============================================================================
template <bool HAS_NAN_MASK, bool CONST_HESS>
__global__ void ParallelScaleAndXtgKernel(
    const int nf,
    const data_size_t N,
    const data_size_t* __restrict__ leaf_indices,
    const float* __restrict__ raw_data,
    const data_size_t num_data_stride,
    const score_t* __restrict__ gradients,
    const score_t* __restrict__ hessians,
    const int* __restrict__ feat_cols,
    const uint8_t* __restrict__ row_valid,
    const float* __restrict__ const_h0,
    int* __restrict__ max_exp_a,
    int* __restrict__ min_exp_a,
    int* __restrict__ max_exp_b,
    int* __restrict__ min_exp_b,
    double* __restrict__ xtg_partial,
    int* __restrict__ flags) {
  const int f = static_cast<int>(blockIdx.y);
  const int m = nf + 1;
  const int col = (f < nf) ? feat_cols[f] : -1;
  const int tid = static_cast<int>(threadIdx.x);
  const int64_t r_begin = (static_cast<int64_t>(blockIdx.x) * N) / gridDim.x;
  const int64_t r_end = (static_cast<int64_t>(blockIdx.x + 1) * N) / gridDim.x;
  const float h0 = CONST_HESS ? const_h0[0] : 0.0f;

  int local_max_a = kExpMaxUnset;
  int local_min_a = kExpMinUnset;
  int local_max_b = kExpMaxUnset;
  int local_min_b = kExpMinUnset;
  double local_xtg = 0.0;
  int local_nonfinite = 0;
  int local_hess_varies = 0;

  for (int64_t r = r_begin + tid; r < r_end; r += blockDim.x) {
    if (HAS_NAN_MASK && row_valid[r] == 0u) {
      continue;
    }
    const data_size_t idx = leaf_indices[r];
    const float x = (col >= 0) ? raw_data[static_cast<size_t>(col) * num_data_stride + idx] : 1.0f;
    const float g = static_cast<float>(gradients[idx]);
    const float h = static_cast<float>(hessians[idx]);
    const uint32_t bx = __float_as_uint(x);
    const uint32_t bg = __float_as_uint(g);
    const uint32_t bh = __float_as_uint(h);
    if (!FloatIsFiniteBits(bx) || !FloatIsFiniteBits(bg) || !FloatIsFiniteBits(bh)) {
      local_nonfinite = 1;
      continue;
    }
    local_xtg = __dadd_rn(local_xtg, __dmul_rn(static_cast<double>(x), static_cast<double>(g)));
    const uint32_t ax = bx & 0x7FFFFFFFu;
    const uint32_t ah = bh & 0x7FFFFFFFu;
    if (CONST_HESS) {
      if (h != h0) {
        local_hess_varies = 1;
      }
    }
    // Rows with h == 0 contribute 0 to X^T diag(h) X; skip them from A/B exponent scaling so a
    // zero-weight outlier row (e.g. x = 2^60, h = 0) never erases active rows.
    if (ax != 0u && ah != 0u) {
      const int ex = FloatExactExp(ax);
      if (ex > local_max_a) local_max_a = ex;
      if (ex < local_min_a) local_min_a = ex;
      if (!CONST_HESS) {
        const int eb = FloatMulExactExp(ax, ah);
        if (eb > local_max_b) local_max_b = eb;
        if (eb < local_min_b) local_min_b = eb;
      }
    }
  }

  __shared__ int s_max_a[256];
  __shared__ int s_min_a[256];
  __shared__ int s_max_b[256];
  __shared__ int s_min_b[256];
  __shared__ double s_xtg[256];
  s_max_a[tid] = local_max_a;
  s_min_a[tid] = local_min_a;
  if (!CONST_HESS) {
    s_max_b[tid] = local_max_b;
    s_min_b[tid] = local_min_b;
  }
  s_xtg[tid] = local_xtg;
  __syncthreads();

  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
      if (s_max_a[tid + stride] > s_max_a[tid]) s_max_a[tid] = s_max_a[tid + stride];
      if (s_min_a[tid + stride] < s_min_a[tid]) s_min_a[tid] = s_min_a[tid + stride];
      if (!CONST_HESS) {
        if (s_max_b[tid + stride] > s_max_b[tid]) s_max_b[tid] = s_max_b[tid + stride];
        if (s_min_b[tid + stride] < s_min_b[tid]) s_min_b[tid] = s_min_b[tid + stride];
      }
      s_xtg[tid] = __dadd_rn(s_xtg[tid], s_xtg[tid + stride]);
    }
    __syncthreads();
  }
  if (tid == 0) {
    if (s_max_a[0] != kExpMaxUnset) atomicMax(&max_exp_a[f], s_max_a[0]);
    if (s_min_a[0] != kExpMinUnset) atomicMin(&min_exp_a[f], s_min_a[0]);
    if (!CONST_HESS) {
      if (s_max_b[0] != kExpMaxUnset) atomicMax(&max_exp_b[f], s_max_b[0]);
      if (s_min_b[0] != kExpMinUnset) atomicMin(&min_exp_b[f], s_min_b[0]);
    }
    xtg_partial[static_cast<size_t>(blockIdx.x) * m + f] = s_xtg[0];
  }
  if (__syncthreads_or(local_nonfinite) != 0 && tid == 0) {
    atomicExch(&flags[0], 1);
  }
  if (CONST_HESS && __syncthreads_or(local_hess_varies) != 0 && tid == 0) {
    atomicExch(&flags[1], 1);
  }
}

template <bool CONST_HESS>
__global__ void FinalizeShiftsAndXtgKernel(
    const int m,
    const int row_blks,
    const int* __restrict__ max_exp_a,
    const int* __restrict__ min_exp_a,
    const int* __restrict__ max_exp_b,
    const int* __restrict__ min_exp_b,
    const double* __restrict__ xtg_partial,
    int* __restrict__ shift_a,
    int* __restrict__ shift_b,
    double* __restrict__ gram_out,
    int* __restrict__ flags) {
  const int f = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
  if (f >= m) return;
  const int ea_max = max_exp_a[f];
  const int ea_min = min_exp_a[f];
  if (ea_max != kExpMaxUnset && ea_min != kExpMinUnset && (ea_max - ea_min) > kMaxExpSpanA) {
    atomicExch(&flags[2], 1);
  }
  const int sa = (ea_max == kExpMaxUnset) ? 0 : (52 - ea_max);
  shift_a[f] = sa;
  if (CONST_HESS) {
    shift_b[f] = sa;
  } else {
    const int eb_max = max_exp_b[f];
    const int eb_min = min_exp_b[f];
    if (eb_max != kExpMaxUnset && eb_min != kExpMinUnset && (eb_max - eb_min) > kMaxExpSpanB) {
      atomicExch(&flags[2], 1);
    }
    shift_b[f] = (eb_max == kExpMaxUnset) ? 0 : (52 - eb_max);
  }
  if (flags[0] == 0) {
    double xtg = 0.0;
    for (int b = 0; b < row_blks; ++b) {
      xtg = __dadd_rn(xtg, xtg_partial[static_cast<size_t>(b) * m + f]);
    }
    gram_out[f] = xtg;
  }
}

// ============================================================================
// Step 2: Single-pass pure-integer Reduce into contiguous int8 residue planes
// ============================================================================
template <bool HAS_NAN_MASK, bool CONST_HESS>
__global__ void ReduceToInt8PlanesKernel(
    const int nf,
    const int m_pad,
    const data_size_t N,
    const int K_slab_pad,
    const int64_t row_offset,
    const DeviceOzaki2CrtParams* __restrict__ crt,
    const data_size_t* __restrict__ leaf_indices,
    const float* __restrict__ raw_data,
    const data_size_t num_data_stride,
    const score_t* __restrict__ hessians,
    const int* __restrict__ feat_cols,
    const uint8_t* __restrict__ row_valid,
    const int* __restrict__ shift_a,
    const int* __restrict__ shift_b,
    int8_t* __restrict__ A_res,
    int8_t* __restrict__ B_res) {
  const int r = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
  const int f = static_cast<int>(blockIdx.y);
  if (r >= K_slab_pad) return;
  const int m = nf + 1;
  const int s = crt->s;
  const size_t plane_stride = static_cast<size_t>(m_pad) * K_slab_pad;
  const size_t pos = static_cast<size_t>(f) * K_slab_pad + r;
  const int64_t global_r = row_offset + r;
  if (f >= m || global_r >= static_cast<int64_t>(N) || (HAS_NAN_MASK && row_valid[global_r] == 0u)) {
    for (int k = 0; k < s; ++k) {
      A_res[static_cast<size_t>(k) * plane_stride + pos] = 0;
      if (!CONST_HESS) B_res[static_cast<size_t>(k) * plane_stride + pos] = 0;
    }
    return;
  }
  const data_size_t idx = leaf_indices[global_r];
  const float x = (f < nf) ? raw_data[static_cast<size_t>(feat_cols[f]) * num_data_stride + idx] : 1.0f;
  int64_t xa = 0;
  int64_t xb = 0;
  if (CONST_HESS) {
    xa = FloatToScaledI64(x, shift_a[f]);
  } else {
    const float h = static_cast<float>(hessians[idx]);
    // Zero-hessian rows were excluded from max_exp_a; zero both operands so they never overflow 53 bits.
    if ((__float_as_uint(h) & 0x7FFFFFFFu) != 0u) {
      xa = FloatToScaledI64(x, shift_a[f]);
      xb = FloatMulToScaledI64(x, h, shift_b[f]);
    }
  }
  for (int k = 0; k < s; ++k) {
    const uint32_t mod = crt->m[k];
    const uint32_t mag = crt->magic[k];
    const uint32_t p24 = crt->pow24_mod[k];
    A_res[static_cast<size_t>(k) * plane_stride + pos] = ReduceI64ModBalanced(xa, mod, mag, p24);
    if (!CONST_HESS) {
      B_res[static_cast<size_t>(k) * plane_stride + pos] = ReduceI64ModBalanced(xb, mod, mag, p24);
    }
  }
}

// ============================================================================
// Step 3: Zero-dependency PTX upper-triangle INT8 Tensor Core GEMM (sm_80+)
// ============================================================================
__device__ __forceinline__ void MmaM16N8K32S8(
    int32_t* d0, int32_t* d1, int32_t* d2, int32_t* d3,
    const uint32_t a0, const uint32_t a1, const uint32_t a2, const uint32_t a3,
    const uint32_t b0, const uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && !defined(__HIP_PLATFORM_AMD__)
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(*d0), "+r"(*d1), "+r"(*d2), "+r"(*d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  // Host dispatch verifies both device cc >= 8.0 and loaded PTX/CUBIN arch >= 80; trap loudly if ever reached.
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
  __trap();
#endif
}

template <bool CONST_HESS>
__global__ void __launch_bounds__(256) PtxInt8UpperTriGemmKernel(
    const int m,
    const int m_pad,
    const int K_slab_pad,
    const int k_chunk_len,
    const DeviceOzaki2CrtParams* __restrict__ crt,
    const int2* __restrict__ ut_tiles,
    const int8_t* __restrict__ A_res,
    const int8_t* __restrict__ B_res,
    uint32_t* __restrict__ chunk_res) {
  const int tile_idx = static_cast<int>(blockIdx.x);
  const int k_mod = static_cast<int>(blockIdx.y);
  const int k_chunk = static_cast<int>(blockIdx.z);

  const int2 tile_ij = ut_tiles[tile_idx];
  const int row_m0 = tile_ij.x * kPtxTileM;
  const int col_n0 = tile_ij.y * kPtxTileN;
  const bool diag_tile = (tile_ij.x == tile_ij.y);

  const int k_begin = k_chunk * k_chunk_len;
  const int k_end = min(K_slab_pad, k_begin + k_chunk_len);
  if (k_begin >= k_end) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id >> 2;
  const int warp_n = warp_id & 3;
  const int group_id = lane >> 2;
  const int tid_in_grp = lane & 3;

  const int ld_row = tid >> 2;
  const int ld_k_off = (tid & 3) * 16;

  __shared__ __align__(16) int8_t smem_a[kPtxTileM][kPtxSmemStride];
  __shared__ __align__(16) int8_t smem_b[kPtxTileN][kPtxSmemStride];

  const size_t plane8 = static_cast<size_t>(m_pad) * K_slab_pad;
  const int8_t* A_plane = A_res + static_cast<size_t>(k_mod) * plane8;
  const int8_t* B_plane = (CONST_HESS ? A_res : B_res) + static_cast<size_t>(k_mod) * plane8;

  const int fa = row_m0 + ld_row;
  const int fb = col_n0 + ld_row;
  const int8_t* a_row_ptr = (fa < m_pad) ? (A_plane + static_cast<size_t>(fa) * K_slab_pad) : nullptr;
  const int8_t* b_row_ptr = (fb < m_pad) ? (B_plane + static_cast<size_t>(fb) * K_slab_pad) : nullptr;

  int32_t acc[2][2][4] = {};

  for (int k0 = k_begin; k0 < k_end; k0 += kPtxTileK) {
    const uint4 va = (a_row_ptr != nullptr)
        ? *reinterpret_cast<const uint4*>(a_row_ptr + k0 + ld_k_off)
        : make_uint4(0u, 0u, 0u, 0u);
    uint32_t* sa_dst = reinterpret_cast<uint32_t*>(&smem_a[ld_row][ld_k_off]);
    sa_dst[0] = va.x;
    sa_dst[1] = va.y;
    sa_dst[2] = va.z;
    sa_dst[3] = va.w;
    if (!(CONST_HESS && diag_tile)) {
      const uint4 vb = (b_row_ptr != nullptr)
          ? *reinterpret_cast<const uint4*>(b_row_ptr + k0 + ld_k_off)
          : make_uint4(0u, 0u, 0u, 0u);
      uint32_t* sb_dst = reinterpret_cast<uint32_t*>(&smem_b[ld_row][ld_k_off]);
      sb_dst[0] = vb.x;
      sb_dst[1] = vb.y;
      sb_dst[2] = vb.z;
      sb_dst[3] = vb.w;
    }
    __syncthreads();

    const int8_t (*b_src)[kPtxSmemStride] = (CONST_HESS && diag_tile) ? smem_a : smem_b;

    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int k_base = ks * 32;
      uint32_t a_frag[2][4];
      uint32_t b_frag[2][2];
      #pragma unroll
      for (int im = 0; im < 2; ++im) {
        const int r_a0 = warp_m * 32 + im * 16 + group_id;
        const int r_a1 = r_a0 + 8;
        a_frag[im][0] = *reinterpret_cast<const uint32_t*>(&smem_a[r_a0][k_base + tid_in_grp * 4]);
        a_frag[im][1] = *reinterpret_cast<const uint32_t*>(&smem_a[r_a1][k_base + tid_in_grp * 4]);
        a_frag[im][2] = *reinterpret_cast<const uint32_t*>(&smem_a[r_a0][k_base + tid_in_grp * 4 + 16]);
        a_frag[im][3] = *reinterpret_cast<const uint32_t*>(&smem_a[r_a1][k_base + tid_in_grp * 4 + 16]);
      }
      #pragma unroll
      for (int in = 0; in < 2; ++in) {
        const int c_b = warp_n * 16 + in * 8 + group_id;
        b_frag[in][0] = *reinterpret_cast<const uint32_t*>(&b_src[c_b][k_base + tid_in_grp * 4]);
        b_frag[in][1] = *reinterpret_cast<const uint32_t*>(&b_src[c_b][k_base + tid_in_grp * 4 + 16]);
      }
      #pragma unroll
      for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int in = 0; in < 2; ++in) {
          MmaM16N8K32S8(
              &acc[im][in][0], &acc[im][in][1], &acc[im][in][2], &acc[im][in][3],
              a_frag[im][0], a_frag[im][1], a_frag[im][2], a_frag[im][3],
              b_frag[in][0], b_frag[in][1]);
        }
      }
    }
    __syncthreads();
  }

  const uint32_t mod = crt->m[k_mod];
  const uint32_t mag = crt->magic[k_mod];
  const int s = crt->s;
  const size_t plane = static_cast<size_t>(m_pad) * m_pad;
  uint32_t* out = chunk_res + (static_cast<size_t>(k_chunk) * s + k_mod) * plane;
  #pragma unroll
  for (int im = 0; im < 2; ++im) {
    const int r0 = row_m0 + warp_m * 32 + im * 16 + group_id;
    const int r1 = r0 + 8;
    #pragma unroll
    for (int in = 0; in < 2; ++in) {
      const int c0 = col_n0 + warp_n * 16 + in * 8 + tid_in_grp * 2;
      const int c1 = c0 + 1;
      if (r0 < m && c0 < m && c0 >= r0) {
        out[static_cast<size_t>(r0) * m_pad + c0] = ReduceI32ModPos(acc[im][in][0], mod, mag);
      }
      if (r0 < m && c1 < m && c1 >= r0) {
        out[static_cast<size_t>(r0) * m_pad + c1] = ReduceI32ModPos(acc[im][in][1], mod, mag);
      }
      if (r1 < m && c0 < m && c0 >= r1) {
        out[static_cast<size_t>(r1) * m_pad + c0] = ReduceI32ModPos(acc[im][in][2], mod, mag);
      }
      if (r1 < m && c1 < m && c1 >= r1) {
        out[static_cast<size_t>(r1) * m_pad + c1] = ReduceI32ModPos(acc[im][in][3], mod, mag);
      }
    }
  }
}

__global__ void AccumulateChunksIntoRunningResidueKernel(
    const int m,
    const int m_pad,
    const int num_k_chunks,
    const bool first_slab,
    const DeviceOzaki2CrtParams* __restrict__ crt,
    const uint32_t* __restrict__ chunk_res,
    uint32_t* __restrict__ running_res) {
  const int i = static_cast<int>(blockIdx.y) * blockDim.y + static_cast<int>(threadIdx.y);
  const int j = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
  const int k = static_cast<int>(blockIdx.z);
  if (i >= m || j >= m || j < i) return;
  const int s = crt->s;
  const uint32_t mod = crt->m[k];
  const uint32_t mag = crt->magic[k];
  const size_t plane = static_cast<size_t>(m_pad) * m_pad;
  const size_t pos = static_cast<size_t>(i) * m_pad + j;
  uint32_t acc = first_slab ? 0u : running_res[static_cast<size_t>(k) * plane + pos];
  for (int c = 0; c < num_k_chunks; ++c) {
    acc += chunk_res[(static_cast<size_t>(c) * s + k) * plane + pos];
  }
  const uint32_t q = __umulhi(acc, mag);
  uint32_t r = acc - q * mod;
  if (r >= mod) r -= mod;
  if (r >= mod) r -= mod;
  running_res[static_cast<size_t>(k) * plane + pos] = r;
}

// ============================================================================
// Step 4: Exact 192-bit CRT reconstruction directly into Falcata's packed gram
// ============================================================================
template <bool CONST_HESS>
__global__ void ExactCRTReconstructPackedKernel(
    const int m,
    const int m_pad,
    const DeviceOzaki2CrtParams* __restrict__ crt,
    const uint32_t* __restrict__ running_res,
    const int* __restrict__ shift_a,
    const int* __restrict__ shift_b,
    const float* __restrict__ const_h0,
    double* __restrict__ gram_out) {
  const int i = static_cast<int>(blockIdx.y) * blockDim.y + static_cast<int>(threadIdx.y);
  const int j = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
  if (i >= m || j >= m || j < i) return;
  const int s = crt->s;
  const size_t plane = static_cast<size_t>(m_pad) * m_pad;
  const size_t pos = static_cast<size_t>(i) * m_pad + j;

  U192 sum = U192Zero();
  double q_est = 0.0;
  for (int k = 0; k < s; ++k) {
    const uint32_t mod = crt->m[k];
    const uint32_t r = running_res[static_cast<size_t>(k) * plane + pos];
    const uint32_t c = (r * crt->w_inv[k]) % mod;
    q_est += static_cast<double>(c) * crt->inv_m[k];
    sum = U192Add(sum, U192MulU32(crt->M_i[k], c));
  }
  const uint32_t q_int = static_cast<uint32_t>(floor(q_est));
  U192 qP = U192MulU32(crt->P, q_int);
  while (!U192Ge(sum, qP)) {
    qP = U192Sub(qP, crt->P);
  }
  U192 rem = U192Sub(sum, qP);
  while (U192Ge(rem, crt->P)) {
    rem = U192Sub(rem, crt->P);
  }
  double val = U192Ge(rem, crt->P_half)
      ? -U192ToDoubleExact(U192Sub(crt->P, rem))
      :  U192ToDoubleExact(rem);
  val = ldexp(val, -(shift_a[i] + shift_b[j]));
  if (CONST_HESS) {
    val = __dmul_rn(val, static_cast<double>(const_h0[0]));
  }
  // Falcata packed layout: [0..m-1] is X^T g; [m..] is upper-triangle X^T H X row-major.
  const int packed_idx = m + i * m - (i * (i - 1)) / 2 + (j - i);
  gram_out[packed_idx] = val;
}

__global__ void FillIntKernel(int* __restrict__ ptr, const int n, const int val) {
  const int i = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
  if (i < n) ptr[i] = val;
}

template <typename T>
bool TryReserveDiscard(CUDAVector<T>* vec, const size_t n) {
  const size_t want = std::max<size_t>(n, 1);
  if (vec->Size() >= want) {
    return true;
  }
  return vec->TryResizeDiscard(want);
}

void ReleaseLargeScratchOnOom(CUDALinearGramOzaki2Workspace* ws) {
  ws->oom_disabled = true;
  ws->a_res.Clear();
  ws->b_res.Clear();
  ws->chunk_res.Clear();
  ws->running_res.Clear();
  ws->row_valid.Clear();
}

bool EnsureCrtTablesInitialized(const int device_id, CUDALinearGramOzaki2Workspace* ws) {
  if (ws->crt_initialized && ws->crt_device_id == device_id) {
    return true;
  }
  std::vector<DeviceOzaki2CrtParams> host_tables(kNumCrtConfigs);
  for (int i = 0; i < kNumCrtConfigs; ++i) {
    host_tables[i] = BuildCrtParamsHost(kMinModuli + i);
  }
  const size_t bytes = kNumCrtConfigs * sizeof(DeviceOzaki2CrtParams);
  if (!TryReserveDiscard(&ws->crt_tables, bytes)) {
    return false;
  }
  CopyFromHostToCUDADevice<uint8_t>(
      ws->crt_tables.RawData(),
      reinterpret_cast<const uint8_t*>(host_tables.data()),
      bytes, __FILE__, __LINE__);
  ws->crt_initialized = true;
  ws->crt_device_id = device_id;
  return true;
}

int CachedDeviceSMCount(const int device_id) {
#if defined(USE_ROCM)
  (void)device_id;
  return 64;
#else
  constexpr int kMaxCachedDevices = 64;
  static std::atomic<int> sm_counts[kMaxCachedDevices];
  const int dev = device_id < 0 ? 0 : device_id;
  if (dev >= 0 && dev < kMaxCachedDevices) {
    const int cached = sm_counts[dev].load(std::memory_order_relaxed);
    if (cached > 0) return cached;
  }
  int count = 0;
  if (cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || count <= 0) {
    count = 64;
  }
  if (dev >= 0 && dev < kMaxCachedDevices) {
    sm_counts[dev].store(count, std::memory_order_relaxed);
  }
  return count;
#endif
}

}  // namespace

bool CUDALinearGramOzaki2Supported(const int device_id) {
#if defined(USE_ROCM)
  (void)device_id;
  return false;
#else
  constexpr int kMaxCachedDevices = 64;
  static std::atomic<int> supported[kMaxCachedDevices];  // 0=unknown, 1=no, 2=yes
  const int dev = device_id < 0 ? 0 : device_id;
  if (dev >= 0 && dev < kMaxCachedDevices) {
    const int cached = supported[dev].load(std::memory_order_relaxed);
    if (cached != 0) return cached == 2;
  }
  int major = 0;
  bool ok =
      (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) &&
      (major >= 8);
  if (ok) {
    // Also verify the loaded device-code image actually compiled with __CUDA_ARCH__ >= 800
    // (guards against an sm_75-only PTX build JIT-loaded onto an sm_80+ GPU).
    cudaFuncAttributes attr{};
    const cudaError_t err = cudaFuncGetAttributes(&attr, PtxInt8UpperTriGemmKernel<false>);
    if (err != cudaSuccess) {
      cudaGetLastError();  // clear sticky error so subsequent CUDASUCCESS_OR_FATAL calls stay clean
      ok = false;
    } else {
      ok = (attr.ptxVersion >= 80);
    }
  }
  if (dev >= 0 && dev < kMaxCachedDevices) {
    supported[dev].store(ok ? 2 : 1, std::memory_order_relaxed);
  }
  return ok;
#endif
}

int CUDALinearGramOzaki2Mode() {
  const char* env = std::getenv("FALCATA_LINEAR_GRAM_OZAKI2");
  if (env == nullptr || env[0] == '\0') {
    return 1;  // auto
  }
  if (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0 || std::strcmp(env, "false") == 0) {
    return 0;  // disabled
  }
  if (std::strcmp(env, "force") == 0 || std::strcmp(env, "all") == 0) {
    return 2;  // force all non-empty leaves (for unit testing)
  }
  return 1;
}

bool CUDALinearGramOzaki2Eligible(const int nf, const data_size_t leaf_num, const int mode) {
  if (mode == 0 || leaf_num <= 0) {
    return false;
  }
  if (mode == 2) {
    return nf >= 1;
  }
  const int m = nf + 1;
  // Wide leaves where FP64 CalcLinearGramChunkKernel hits single-group / multi-pass saturation
  // and Ozaki II INT8 Tensor Cores beat native FP64 by 1.5x-900x.
  return m >= 16 && (leaf_num >= 1024 || (m >= 32 && leaf_num >= 256));
}

bool LaunchCalcLinearGramOzaki2Leaf(
    const int device_id,
    const int nf,
    const data_size_t leaf_num,
    const bool leaf_has_nan,
    const bool const_hess_hint,
    const data_size_t* cuda_leaf_indices,
    const float* cuda_raw_data,
    const data_size_t num_data_stride,
    const score_t* cuda_gradients,
    const score_t* cuda_hessians,
    const int* cuda_leaf_feat_col,
    double* cuda_gram_out,
    int* cuda_nonzero_out,
    CUDALinearGramOzaki2Workspace* ws) {
  if (leaf_num <= 0 || nf <= 0 || ws->oom_disabled) {
    return false;
  }
  if (!EnsureCrtTablesInitialized(device_id, ws)) {
    ReleaseLargeScratchOnOom(ws);
    return false;
  }

  const int m = nf + 1;
  const int m_pad = ((m + 15) / 16) * 16;
  const int entries = m + m * (m + 1) / 2;

  int crt_idx = 0;  // s = 16 (N <= 151,647)
  if (leaf_num > 28927306) {
    crt_idx = 2;  // s = 18 (entire int32 range)
  } else if (leaf_num > 151647) {
    crt_idx = 1;  // s = 17 (N <= 28,927,306)
  }
  const int s = kMinModuli + crt_idx;
  const DeviceOzaki2CrtParams* d_crt =
      reinterpret_cast<const DeviceOzaki2CrtParams*>(ws->crt_tables.RawData()) + crt_idx;

  // Step 0: Complete-row mask if any feature on this leaf can contain NaN.
  if (leaf_has_nan) {
    if (!TryReserveDiscard(&ws->row_valid, static_cast<size_t>(leaf_num))) {
      ReleaseLargeScratchOnOom(ws);
      return false;
    }
    CUDASUCCESS_OR_FATAL(cudaMemsetAsync(cuda_nonzero_out, 0, sizeof(int)));
    const int rgrid = static_cast<int>((static_cast<int64_t>(leaf_num) + 255) / 256);
    ComputeLinearLeafRowValidKernel<<<rgrid, 256>>>(
        nf, leaf_num, cuda_leaf_indices, cuda_raw_data, num_data_stride,
        cuda_leaf_feat_col, ws->row_valid.RawData(), cuda_nonzero_out);
  } else {
    FillIntKernel<<<1, 1>>>(cuda_nonzero_out, 1, static_cast<int>(leaf_num));
  }

  // Step 1: Parallel per-column min/max exponents + deterministic X^T g + finiteness & dynamic-range guards.
  const int row_blks = std::min(64, std::max(1, static_cast<int>((static_cast<int64_t>(leaf_num) + 4095) / 4096)));
  if (!TryReserveDiscard(&ws->max_exp_a, static_cast<size_t>(m)) ||
      !TryReserveDiscard(&ws->min_exp_a, static_cast<size_t>(m)) ||
      !TryReserveDiscard(&ws->max_exp_b, static_cast<size_t>(m)) ||
      !TryReserveDiscard(&ws->min_exp_b, static_cast<size_t>(m)) ||
      !TryReserveDiscard(&ws->shift_a, static_cast<size_t>(m)) ||
      !TryReserveDiscard(&ws->shift_b, static_cast<size_t>(m)) ||
      !TryReserveDiscard(&ws->xtg_partial, static_cast<size_t>(row_blks) * m) ||
      !TryReserveDiscard(&ws->flags, 3) ||
      !TryReserveDiscard(&ws->const_h0, 1)) {
    ReleaseLargeScratchOnOom(ws);
    return false;
  }

  bool use_const_hess = const_hess_hint;
  auto run_scale_and_finalize = [&](const bool ch) {
    CUDASUCCESS_OR_FATAL(cudaMemsetAsync(ws->flags.RawData(), 0, 3 * sizeof(int)));
    FillIntKernel<<<(m + 255) / 256, 256>>>(ws->max_exp_a.RawData(), m, kExpMaxUnset);
    FillIntKernel<<<(m + 255) / 256, 256>>>(ws->min_exp_a.RawData(), m, kExpMinUnset);
    if (!ch) {
      FillIntKernel<<<(m + 255) / 256, 256>>>(ws->max_exp_b.RawData(), m, kExpMaxUnset);
      FillIntKernel<<<(m + 255) / 256, 256>>>(ws->min_exp_b.RawData(), m, kExpMinUnset);
    } else {
      InitConstHessKernel<<<1, 1>>>(cuda_leaf_indices, cuda_hessians, ws->const_h0.RawData(), ws->flags.RawData());
    }
    const dim3 sgrid(static_cast<unsigned int>(row_blks), static_cast<unsigned int>(m));
    if (leaf_has_nan) {
      if (ch) {
        ParallelScaleAndXtgKernel<true, true><<<sgrid, 256>>>(
            nf, leaf_num, cuda_leaf_indices, cuda_raw_data, num_data_stride,
            cuda_gradients, cuda_hessians, cuda_leaf_feat_col, ws->row_valid.RawData(),
            ws->const_h0.RawData(), ws->max_exp_a.RawData(), ws->min_exp_a.RawData(),
            ws->max_exp_b.RawData(), ws->min_exp_b.RawData(),
            ws->xtg_partial.RawData(), ws->flags.RawData());
      } else {
        ParallelScaleAndXtgKernel<true, false><<<sgrid, 256>>>(
            nf, leaf_num, cuda_leaf_indices, cuda_raw_data, num_data_stride,
            cuda_gradients, cuda_hessians, cuda_leaf_feat_col, ws->row_valid.RawData(),
            ws->const_h0.RawData(), ws->max_exp_a.RawData(), ws->min_exp_a.RawData(),
            ws->max_exp_b.RawData(), ws->min_exp_b.RawData(),
            ws->xtg_partial.RawData(), ws->flags.RawData());
      }
    } else {
      if (ch) {
        ParallelScaleAndXtgKernel<false, true><<<sgrid, 256>>>(
            nf, leaf_num, cuda_leaf_indices, cuda_raw_data, num_data_stride,
            cuda_gradients, cuda_hessians, cuda_leaf_feat_col, nullptr,
            ws->const_h0.RawData(), ws->max_exp_a.RawData(), ws->min_exp_a.RawData(),
            ws->max_exp_b.RawData(), ws->min_exp_b.RawData(),
            ws->xtg_partial.RawData(), ws->flags.RawData());
      } else {
        ParallelScaleAndXtgKernel<false, false><<<sgrid, 256>>>(
            nf, leaf_num, cuda_leaf_indices, cuda_raw_data, num_data_stride,
            cuda_gradients, cuda_hessians, cuda_leaf_feat_col, nullptr,
            ws->const_h0.RawData(), ws->max_exp_a.RawData(), ws->min_exp_a.RawData(),
            ws->max_exp_b.RawData(), ws->min_exp_b.RawData(),
            ws->xtg_partial.RawData(), ws->flags.RawData());
      }
    }
    if (ch) {
      FinalizeShiftsAndXtgKernel<true><<<(m + 255) / 256, 256>>>(
          m, row_blks, ws->max_exp_a.RawData(), ws->min_exp_a.RawData(),
          ws->max_exp_b.RawData(), ws->min_exp_b.RawData(),
          ws->xtg_partial.RawData(), ws->shift_a.RawData(), ws->shift_b.RawData(),
          cuda_gram_out, ws->flags.RawData());
    } else {
      FinalizeShiftsAndXtgKernel<false><<<(m + 255) / 256, 256>>>(
          m, row_blks, ws->max_exp_a.RawData(), ws->min_exp_a.RawData(),
          ws->max_exp_b.RawData(), ws->min_exp_b.RawData(),
          ws->xtg_partial.RawData(), ws->shift_a.RawData(), ws->shift_b.RawData(),
          cuda_gram_out, ws->flags.RawData());
    }
  };

  run_scale_and_finalize(use_const_hess);
  int h_flags[3] = {0, 0, 0};
  CopyFromCUDADeviceToHost<int>(h_flags, ws->flags.RawData(), 3, __FILE__, __LINE__);
  if (h_flags[0] != 0) {
    // Non-finite x, g, or h on a complete row -> fall back to FP64 CalcLinearGramChunkKernel.
    return false;
  }
  if (use_const_hess && h_flags[1] != 0) {
    // Hessians were not constant on this leaf; re-run Scale in general-hessian mode.
    use_const_hess = false;
    run_scale_and_finalize(false);
    CopyFromCUDADeviceToHost<int>(h_flags, ws->flags.RawData(), 3, __FILE__, __LINE__);
    if (h_flags[0] != 0) {
      return false;
    }
  }
  if (h_flags[2] != 0) {
    // Intra-column exponent span exceeded Ozaki II precision guard -> fall back to native FP64.
    return false;
  }

  if (use_const_hess) {
    float h0 = 0.0f;
    CopyFromCUDADeviceToHost<float>(&h0, ws->const_h0.RawData(), 1, __FILE__, __LINE__);
    if (h0 == 0.0f) {
      CUDASUCCESS_OR_FATAL(cudaMemsetAsync(
          cuda_gram_out + m, 0, static_cast<size_t>(entries - m) * sizeof(double)));
      return true;
    }
  }

  const int max_slab = (m_pad > 128) ? 32768 : 65536;
  const int K_slab = std::min<int>(static_cast<int>(leaf_num), max_slab);
  const int K_slab_pad = ((K_slab + 63) / 64) * 64;
  const int num_slabs = static_cast<int>((static_cast<int64_t>(leaf_num) + K_slab - 1) / K_slab);

  const int nt = (m + kPtxTileM - 1) / kPtxTileM;
  std::vector<int2> h_ut;
  h_ut.reserve(static_cast<size_t>(nt) * (nt + 1) / 2);
  for (int ti = 0; ti < nt; ++ti) {
    for (int tj = ti; tj < nt; ++tj) {
      h_ut.push_back(make_int2(ti, tj));
    }
  }
  const int num_ut = static_cast<int>(h_ut.size());
  const int target_ctas = 2 * CachedDeviceSMCount(device_id);
  const int desired_k_chunks = std::max(1, (target_ctas + num_ut * s - 1) / (num_ut * s));
  int k_chunk_len = (K_slab_pad + desired_k_chunks - 1) / desired_k_chunks;
  k_chunk_len = ((k_chunk_len + 63) / 64) * 64;
  k_chunk_len = std::max(k_chunk_len, 256);
  const int max_num_k_chunks = std::max((K_slab_pad + k_chunk_len - 1) / k_chunk_len, desired_k_chunks);

  const size_t plane8 = static_cast<size_t>(m_pad) * K_slab_pad;
  const size_t out_plane = static_cast<size_t>(m_pad) * m_pad;
  if (!TryReserveDiscard(&ws->a_res, static_cast<size_t>(s) * plane8) ||
      (!use_const_hess && !TryReserveDiscard(&ws->b_res, static_cast<size_t>(s) * plane8)) ||
      !TryReserveDiscard(&ws->ut_tiles, static_cast<size_t>(num_ut)) ||
      !TryReserveDiscard(&ws->chunk_res, static_cast<size_t>(max_num_k_chunks) * s * out_plane) ||
      !TryReserveDiscard(&ws->running_res, static_cast<size_t>(s) * out_plane)) {
    ReleaseLargeScratchOnOom(ws);
    return false;
  }
  CopyFromHostToCUDADevice<int2>(ws->ut_tiles.RawData(), h_ut.data(), h_ut.size(), __FILE__, __LINE__);

  // Steps 2 & 3: Slabbed Reduce + Upper-Triangle PTX INT8 Tensor Core GEMM + Modular Accumulation.
  for (int sl = 0; sl < num_slabs; ++sl) {
    const int64_t row_off = static_cast<int64_t>(sl) * K_slab;
    const int slab_rows = static_cast<int>(std::min<int64_t>(K_slab, static_cast<int64_t>(leaf_num) - row_off));
    const int slab_pad = ((slab_rows + 63) / 64) * 64;
    int slab_k_chunk_len = (slab_pad + desired_k_chunks - 1) / desired_k_chunks;
    slab_k_chunk_len = ((slab_k_chunk_len + 63) / 64) * 64;
    slab_k_chunk_len = std::max(slab_k_chunk_len, 256);
    const int slab_num_k_chunks = (slab_pad + slab_k_chunk_len - 1) / slab_k_chunk_len;
    CHECK_LE(slab_num_k_chunks, max_num_k_chunks);
    const dim3 rgrid(static_cast<unsigned int>((slab_pad + 255) / 256), static_cast<unsigned int>(m_pad));
    if (leaf_has_nan) {
      if (use_const_hess) {
        ReduceToInt8PlanesKernel<true, true><<<rgrid, 256>>>(
            nf, m_pad, leaf_num, slab_pad, row_off, d_crt,
            cuda_leaf_indices, cuda_raw_data, num_data_stride, cuda_hessians,
            cuda_leaf_feat_col, ws->row_valid.RawData(),
            ws->shift_a.RawData(), ws->shift_b.RawData(),
            ws->a_res.RawData(), ws->a_res.RawData());
      } else {
        ReduceToInt8PlanesKernel<true, false><<<rgrid, 256>>>(
            nf, m_pad, leaf_num, slab_pad, row_off, d_crt,
            cuda_leaf_indices, cuda_raw_data, num_data_stride, cuda_hessians,
            cuda_leaf_feat_col, ws->row_valid.RawData(),
            ws->shift_a.RawData(), ws->shift_b.RawData(),
            ws->a_res.RawData(), ws->b_res.RawData());
      }
    } else {
      if (use_const_hess) {
        ReduceToInt8PlanesKernel<false, true><<<rgrid, 256>>>(
            nf, m_pad, leaf_num, slab_pad, row_off, d_crt,
            cuda_leaf_indices, cuda_raw_data, num_data_stride, cuda_hessians,
            cuda_leaf_feat_col, nullptr,
            ws->shift_a.RawData(), ws->shift_b.RawData(),
            ws->a_res.RawData(), ws->a_res.RawData());
      } else {
        ReduceToInt8PlanesKernel<false, false><<<rgrid, 256>>>(
            nf, m_pad, leaf_num, slab_pad, row_off, d_crt,
            cuda_leaf_indices, cuda_raw_data, num_data_stride, cuda_hessians,
            cuda_leaf_feat_col, nullptr,
            ws->shift_a.RawData(), ws->shift_b.RawData(),
            ws->a_res.RawData(), ws->b_res.RawData());
      }
    }

    const dim3 pgrid(static_cast<unsigned int>(num_ut),
                     static_cast<unsigned int>(s),
                     static_cast<unsigned int>(slab_num_k_chunks));
    if (use_const_hess) {
      PtxInt8UpperTriGemmKernel<true><<<pgrid, 256>>>(
          m, m_pad, slab_pad, slab_k_chunk_len, d_crt, ws->ut_tiles.RawData(),
          ws->a_res.RawData(), ws->a_res.RawData(), ws->chunk_res.RawData());
    } else {
      PtxInt8UpperTriGemmKernel<false><<<pgrid, 256>>>(
          m, m_pad, slab_pad, slab_k_chunk_len, d_crt, ws->ut_tiles.RawData(),
          ws->a_res.RawData(), ws->b_res.RawData(), ws->chunk_res.RawData());
    }

    const dim3 ablk(16, 16);
    const dim3 agrd(static_cast<unsigned int>((m + 15) / 16),
                    static_cast<unsigned int>((m + 15) / 16),
                    static_cast<unsigned int>(s));
    AccumulateChunksIntoRunningResidueKernel<<<agrd, ablk>>>(
        m, m_pad, slab_num_k_chunks, sl == 0, d_crt, ws->chunk_res.RawData(), ws->running_res.RawData());
  }

  // Step 4: Exact 192-bit CRT reconstruction directly into packed upper-triangle gram_out.
  const dim3 cblk(16, 16);
  const dim3 cgrd(static_cast<unsigned int>((m + 15) / 16), static_cast<unsigned int>((m + 15) / 16));
  if (use_const_hess) {
    ExactCRTReconstructPackedKernel<true><<<cgrd, cblk>>>(
        m, m_pad, d_crt, ws->running_res.RawData(),
        ws->shift_a.RawData(), ws->shift_b.RawData(), ws->const_h0.RawData(), cuda_gram_out);
  } else {
    ExactCRTReconstructPackedKernel<false><<<cgrd, cblk>>>(
        m, m_pad, d_crt, ws->running_res.RawData(),
        ws->shift_a.RawData(), ws->shift_b.RawData(), ws->const_h0.RawData(), cuda_gram_out);
  }
  return true;
}

}  // namespace Falcata

#endif  // USE_CUDA
