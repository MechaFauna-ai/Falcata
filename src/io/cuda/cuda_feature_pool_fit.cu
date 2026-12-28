/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include <Falcata/c_api.h>
#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>
#include <math_constants.h>

#include <cub/cub.cuh>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include "../feature_pool_transform.hpp"

namespace Falcata {

namespace {

constexpr int kFPBlock = 256;
constexpr int kHistBlock = 128;
constexpr size_t kPseudoBinsDevFP = 8;

inline int DivUpFP(int64_t n) {
  return static_cast<int>((n + kFPBlock - 1) / kFPBlock);
}

struct WelfordStatFP {
  double c;
  double m;
  double m2;
};

struct ChanMergeFP {
  __host__ __device__ __forceinline__ WelfordStatFP operator()(const WelfordStatFP& a,
                                                               const WelfordStatFP& b) const {
    if (a.c <= 0.0) return b;
    if (b.c <= 0.0) return a;
    const double nc = a.c + b.c;
    const double delta = b.m - a.m;
    WelfordStatFP res;
    res.c = nc;
    res.m = a.m + delta * (b.c / nc);
    res.m2 = a.m2 + b.m2 + delta * delta * (a.c * b.c / nc);
    return res;
  }
};

struct DoubleMinFP {
  __host__ __device__ __forceinline__ double operator()(double a, double b) const {
    return (b < a) ? b : a;
  }
};

struct DoubleMaxFP {
  __host__ __device__ __forceinline__ double operator()(double a, double b) const {
    return (b > a) ? b : a;
  }
};

struct Double2AddFP {
  __host__ __device__ __forceinline__ double2 operator()(const double2& a, const double2& b) const {
    return make_double2(a.x + b.x, a.y + b.y);
  }
};

struct Int64MinFP {
  __host__ __device__ __forceinline__ int64_t operator()(int64_t a, int64_t b) const {
    return (b < a) ? b : a;
  }
};

struct Int64AddFP {
  __host__ __device__ __forceinline__ int64_t operator()(int64_t a, int64_t b) const {
    return a + b;
  }
};

struct ScopedFPDeviceGuard {
  int prev_dev = -1;
  bool switched = false;
  explicit ScopedFPDeviceGuard(int target_dev) {
    int cur = -1;
    if (cudaGetDevice(&cur) == cudaSuccess) {
      prev_dev = cur;
    }
    if (cur != target_dev) {
      CUDASUCCESS_OR_FATAL(cudaSetDevice(target_dev));
      switched = true;
    }
  }
  ~ScopedFPDeviceGuard() noexcept {
    if (switched && prev_dev >= 0) {
      (void)cudaSetDevice(prev_dev);
    }
  }
};

inline void EnsureTempStorageFP(CUDAVector<uint8_t>* buf, size_t needed) {
  const size_t sz = std::max<size_t>(needed, 16u);
  if (buf->Size() < sz) {
    buf->ResizeDiscard(sz);
  }
}

// ---------------------------------------------------------------------------
// Sums whose additions always happen in the same order.
//
// Neither an atomicAdd per row nor cub::DeviceReduce::ReduceByKey adds doubles in a fixed order, so
// their last bits differ between identical fits. The helpers below use fixed tiles of rows, a cub block
// primitive (a fixed tree) inside a tile and tile order across tiles.
// ---------------------------------------------------------------------------

constexpr uint32_t kNoSegmentFP = 0xFFFFFFFFu;
constexpr int32_t kKeySumTileRowsFP = 16 * kFPBlock;
constexpr int32_t kKeySumChunkFP = 8;

__host__ __device__ __forceinline__ double AddFP(double a, double b) {
  return a + b;
}

__host__ __device__ __forceinline__ double2 AddFP(const double2& a, const double2& b) {
  return make_double2(a.x + b.x, a.y + b.y);
}

/*! \brief A value of a segmented scan; `head` is nonzero where a new segment starts. */
template <typename T>
struct SegValueFP {
  T v;
  uint32_t head;
};

template <typename T>
struct SegAddFP {
  __host__ __device__ __forceinline__ SegValueFP<T> operator()(const SegValueFP<T>& a,
                                                               const SegValueFP<T>& b) const {
    SegValueFP<T> res;
    res.v = (b.head != 0u) ? b.v : AddFP(a.v, b.v);
    res.head = a.head | b.head;
    return res;
  }
};

/*!
 * \brief One level of SumSortedSegmentsFP: one block per tile of kFPBlock entries.
 *
 * A segment inside the tile is written to out. A segment that continues in a neighbouring tile leaves its
 * partial sum in one of the two entries this tile has on the next level. Unused entries hold a zero of the
 * neighbouring segment, or kNoSegmentFP, so that the entries of a segment stay adjacent.
 */
template <typename T>
__global__ void SumSortedSegmentsLevelKernel(const uint32_t* __restrict__ seg,
                                             const T* __restrict__ val,
                                             int32_t n,
                                             T* __restrict__ out,
                                             uint32_t* __restrict__ next_seg,
                                             T* __restrict__ next_val) {
  using BlockScanT = cub::BlockScan<SegValueFP<T>, kFPBlock>;
  __shared__ typename BlockScanT::TempStorage temp_st;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t start = static_cast<int32_t>(blockIdx.x) * kFPBlock;
  const int32_t end = (n - start < kFPBlock) ? n : (start + kFPBlock);
  const int32_t i = start + tid;
  const bool active = tid < end - start;
  const uint32_t s = active ? seg[i] : kNoSegmentFP;

  SegValueFP<T> item;
  item.v = active ? val[i] : T{};
  item.head = (!active || tid == 0 || seg[i - 1] != s) ? 1u : 0u;
  SegValueFP<T> sum;
  BlockScanT(temp_st).InclusiveScan(item, sum, SegAddFP<T>{});

  const uint32_t first_seg = seg[start];
  const uint32_t last_seg = seg[end - 1];
  const bool first_open = first_seg != kNoSegmentFP && start > 0 && seg[start - 1] == first_seg;
  const bool last_open = last_seg != kNoSegmentFP && end < n && seg[end] == last_seg;
  if (active && (i + 1 == end || seg[i + 1] != s)) {
    if (first_open && s == first_seg) {
      next_seg[2 * blockIdx.x] = s;
      next_val[2 * blockIdx.x] = sum.v;
    } else if (last_open && s == last_seg) {
      next_seg[2 * blockIdx.x + 1] = s;
      next_val[2 * blockIdx.x + 1] = sum.v;
    } else if (s != kNoSegmentFP) {
      out[s] = sum.v;
    }
  }
  if (tid == 0 && next_seg != nullptr) {
    if (!first_open) {
      next_seg[2 * blockIdx.x] = last_open ? last_seg : kNoSegmentFP;
      next_val[2 * blockIdx.x] = T{};
    }
    if (!last_open || (first_open && first_seg == last_seg)) {
      next_seg[2 * blockIdx.x + 1] = first_open ? first_seg : kNoSegmentFP;
      next_val[2 * blockIdx.x + 1] = T{};
    }
  }
}

struct SegmentSumBuffersFP {
  CUDAVector<uint32_t> seg[2];
  CUDAVector<uint8_t> val[2];
};

/*!
 * \brief out[s] = sum of val[i] over all i with seg[i] == s, the same bits on every run.
 * \param seg n ascending segment numbers; every number below the segment count occurs
 */
template <typename T>
void SumSortedSegmentsFP(const uint32_t* seg, const T* val, int32_t n, T* out, SegmentSumBuffersFP* buf) {
  for (int level = 0; n > 0; level ^= 1) {
    const int tiles = DivUpFP(n);
    const int32_t n_next = (tiles > 1) ? 2 * tiles : 0;
    uint32_t* next_seg = nullptr;
    T* next_val = nullptr;
    if (n_next > 0) {
      if (buf->seg[level].Size() < static_cast<size_t>(n_next)) {
        buf->seg[level].ResizeDiscard(static_cast<size_t>(n_next));
      }
      EnsureTempStorageFP(&buf->val[level], static_cast<size_t>(n_next) * sizeof(T));
      next_seg = buf->seg[level].RawData();
      next_val = reinterpret_cast<T*>(buf->val[level].RawData());
    }
    SumSortedSegmentsLevelKernel<T><<<tiles, kFPBlock>>>(seg, val, n, out, next_seg, next_val);
    seg = next_seg;
    val = next_val;
    n = n_next;
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

/*!
 * \brief Per tile of kKeySumTileRowsFP rows: sum and count of the values of each key.
 *
 * row(r, &key, &value) returns false for a row that does not count.
 */
template <typename ROW_FN>
__global__ void SumByKeyTilesKernel(ROW_FN row, int32_t nrow, int32_t n_keys, double2* __restrict__ part) {
  using BlockReduceD2 = cub::BlockReduce<double2, kFPBlock>;
  __shared__ typename BlockReduceD2::TempStorage temp_st;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t start = static_cast<int32_t>(blockIdx.x) * kKeySumTileRowsFP;
  const int32_t end = (nrow - start < kKeySumTileRowsFP) ? nrow : (start + kKeySumTileRowsFP);
  for (int32_t k0 = 0; k0 < n_keys; k0 += kKeySumChunkFP) {
    const int32_t kc = ((n_keys - k0) < kKeySumChunkFP) ? (n_keys - k0) : kKeySumChunkFP;
    double2 acc[kKeySumChunkFP];
    for (int32_t k = 0; k < kKeySumChunkFP; ++k) acc[k] = make_double2(0.0, 0.0);
    for (int32_t off = tid; off < end - start; off += kFPBlock) {
      int32_t key = 0;
      double v = 0.0;
      if (row(start + off, &key, &v) && key >= k0 && key < k0 + kc) {
        acc[key - k0].x += v;
        acc[key - k0].y += 1.0;
      }
    }
    for (int32_t k = 0; k < kc; ++k) {
      const double2 res = BlockReduceD2(temp_st).Reduce(acc[k], Double2AddFP{});
      if (tid == 0) part[static_cast<size_t>(blockIdx.x) * static_cast<size_t>(n_keys) + k0 + k] = res;
      __syncthreads();
    }
  }
}

/*! \brief Adds the tiles of SumByKeyTilesKernel, one block per key. */
__global__ void SumKeyTilesKernel(const double2* __restrict__ part, int32_t tiles, int32_t n_keys,
                                  double2* __restrict__ out) {
  using BlockReduceD2 = cub::BlockReduce<double2, kFPBlock>;
  __shared__ typename BlockReduceD2::TempStorage temp_st;
  const size_t key = static_cast<size_t>(blockIdx.x);
  double2 acc = make_double2(0.0, 0.0);
  for (int32_t t = static_cast<int32_t>(threadIdx.x); t < tiles; t += kFPBlock) {
    acc = AddFP(acc, part[static_cast<size_t>(t) * static_cast<size_t>(n_keys) + key]);
  }
  const double2 res = BlockReduceD2(temp_st).Reduce(acc, Double2AddFP{});
  if (threadIdx.x == 0) out[key] = res;
}

/*! \brief Sum and count of the values of each key, the same bits on every run. */
template <typename ROW_FN>
void SumByKeyFP(const ROW_FN& row, int32_t nrow, int32_t n_keys, CUDAVector<double2>* part_buf,
                std::vector<double>* out_sum, std::vector<double>* out_cnt) {
  const int32_t tiles = static_cast<int32_t>((static_cast<int64_t>(nrow) + kKeySumTileRowsFP - 1) / kKeySumTileRowsFP);
  const size_t n_part = static_cast<size_t>(tiles) * static_cast<size_t>(n_keys);
  // The sums per key follow the partial sums in the same buffer.
  const size_t n_buf = n_part + static_cast<size_t>(n_keys);
  if (part_buf->Size() < n_buf) part_buf->ResizeDiscard(n_buf);
  double2* part = part_buf->RawData();
  SumByKeyTilesKernel<ROW_FN><<<tiles, kFPBlock>>>(row, nrow, n_keys, part);
  SumKeyTilesKernel<<<n_keys, kFPBlock>>>(part, tiles, n_keys, part + n_part);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  std::vector<double2> res(static_cast<size_t>(n_keys));
  CopyFromCUDADeviceToHost<double2>(res.data(), part + n_part, res.size(), __FILE__, __LINE__);
  out_sum->resize(res.size());
  out_cnt->resize(res.size());
  for (size_t k = 0; k < res.size(); ++k) {
    (*out_sum)[k] = res[k].x;
    (*out_cnt)[k] = res[k].y;
  }
}

/*! \brief Two sums and a count per key, for SumSortedKeysInBlockFP. */
struct KeySumFP {
  double a;
  double b;
  int32_t n;
  uint32_t head;
};

struct KeySumAddFP {
  __host__ __device__ __forceinline__ KeySumFP operator()(const KeySumFP& x, const KeySumFP& y) const {
    if (y.head != 0u) return y;
    KeySumFP res;
    res.a = x.a + y.a;
    res.b = x.b + y.b;
    res.n = x.n + y.n;
    res.head = x.head;
    return res;
  }
};

using KeySumScanFP = cub::BlockScan<KeySumFP, kFPBlock>;

/*!
 * \brief Sums per key inside one block over n positions that are sorted by key.
 *
 * Every tile of kFPBlock positions is a segmented scan; `carry` takes a key that continues in the next tile.
 * store(key, sums) runs once for each key, on the thread that holds its last position.
 */
template <typename KEY_FN, typename VALUE_FN, typename STORE_FN>
__device__ __forceinline__ void SumSortedKeysInBlockFP(int32_t n, const KEY_FN& key_at, const VALUE_FN& value_at,
                                                       const STORE_FN& store, KeySumFP* carry,
                                                       typename KeySumScanFP::TempStorage* temp_st) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const KeySumAddFP add;
  for (int32_t start = 0; start < n; start += kFPBlock) {
    const int32_t pos = start + tid;
    const bool active = pos < n;
    const int32_t key = active ? key_at(pos) : -1;
    KeySumFP item = {0.0, 0.0, 0, 0u};
    if (active) value_at(pos, &item);
    const bool head = !active || pos == 0 || key_at(pos - 1) != key;
    if (tid == 0 && !head) item = add(*carry, item);
    item.head = head ? 1u : 0u;
    KeySumFP sum;
    KeySumScanFP(*temp_st).InclusiveScan(item, sum, add);
    __syncthreads();
    if (active && (pos + 1 == n || key_at(pos + 1) != key)) store(key, sum);
    if (tid == kFPBlock - 1) {
      *carry = sum;
      carry->head = 0u;
    }
    __syncthreads();
  }
}

__device__ __forceinline__ uint64_t SplitMix64DevFP(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

__device__ __forceinline__ uint32_t EncodeCatCodeDevFP(double v) {
  if (!isfinite(v) || v < 0.0) return 0u;
  const double r = floor(v + 0.5);
  if (r < 0.0 || r > 2147483646.0) return 0u;
  return static_cast<uint32_t>(static_cast<int64_t>(r)) + 1u;
}

__device__ __forceinline__ uint32_t EncodeBinKeyDevFP(double v, const double* __restrict__ edges, int32_t n_edges) {
  if (n_edges <= 0) {
    return EncodeCatCodeDevFP(v);
  }
  if (!isfinite(v)) return 0u;
  const double qv = static_cast<double>(static_cast<float>(v));
  if (!isfinite(qv)) return 0u;
  int32_t l = 0;
  int32_t r = n_edges;
  while (l < r) {
    const int32_t mid = l + ((r - l) >> 1);
    if (edges[mid] < qv) {
      l = mid + 1;
    } else {
      r = mid;
    }
  }
  return static_cast<uint32_t>(l + 1);
}

__device__ __forceinline__ double ClampAbsDevFP(double v) {
  if (isnan(v)) return v;
  if (v > EmbeddedFeaturePool::kMaxAbsValue) return EmbeddedFeaturePool::kMaxAbsValue;
  if (v < -EmbeddedFeaturePool::kMaxAbsValue) return -EmbeddedFeaturePool::kMaxAbsValue;
  return v;
}

__device__ __forceinline__ double CanonicalizeGenValDevFP(double v) {
  return static_cast<double>(static_cast<float>(ClampAbsDevFP(v)));
}

__device__ __forceinline__ double SignedLog1pDevFP(double u) {
  return (u < 0.0) ? -log1p(-u) : log1p(u);
}

__device__ __forceinline__ double EvalInteractionOpDevFP(double a, double b, int32_t op) {
  if (!isfinite(a) || !isfinite(b)) {
    return nan("");
  }
  double val = 0.0;
  if (op == EmbeddedFeaturePool::kOpDiff) {
    val = a - b;
  } else if (op == EmbeddedFeaturePool::kOpSum) {
    val = a + b;
  } else if (op == EmbeddedFeaturePool::kOpProd) {
    val = a * b;
  } else if (op == EmbeddedFeaturePool::kOpSignedRatio) {
    const double denom = b + ((b < 0.0) ? -EmbeddedFeaturePool::kRatioEps : EmbeddedFeaturePool::kRatioEps);
    val = a / denom;
  } else if (op == EmbeddedFeaturePool::kOpNormDiff) {
    val = (a - b) / (fabs(a) + fabs(b) + EmbeddedFeaturePool::kRatioEps);
  } else if (op == EmbeddedFeaturePool::kOpLogRatio) {
    val = SignedLog1pDevFP(a) - SignedLog1pDevFP(b);
  } else {
    val = a / (fabs(b) + EmbeddedFeaturePool::kRatioEps);
  }
  if (!isfinite(val)) return nan("");
  return ClampAbsDevFP(val);
}

__device__ __forceinline__ void MixMuSdDevFP(double n_g, double mu_g, double var_g,
                                             double alpha, double mu_0, double var_0,
                                             double* out_mu, double* out_sd) {
  const double denom = n_g + alpha;
  const double mu = (n_g * mu_g + alpha * mu_0) / denom;
  const double d_g = mu_g - mu;
  const double d_0 = mu_0 - mu;
  const double var = (n_g * (var_g + d_g * d_g) + alpha * (var_0 + d_0 * d_0)) / denom;
  *out_mu = mu;
  *out_sd = sqrt(var > 0.0 ? var : 0.0);
}

__device__ __forceinline__ double ReadDevMatrixFP(const void* data, int data_type,
                                                  int64_t nrow, int32_t ncol, int is_row_major,
                                                  int64_t row, int32_t col) {
  const size_t idx = (is_row_major != 0)
                         ? (static_cast<size_t>(row) * static_cast<size_t>(ncol) + static_cast<size_t>(col))
                         : (static_cast<size_t>(col) * static_cast<size_t>(nrow) + static_cast<size_t>(row));
  if (data_type == C_API_DTYPE_FLOAT32) {
    return static_cast<double>(reinterpret_cast<const float*>(data)[idx]);
  }
  return reinterpret_cast<const double*>(data)[idx];
}

// ============================================================================
// Part 1: Pairwise Interaction Screening Kernels (Linear + 16-bin Histogram CV)
// ============================================================================

__global__ void ScreenInterLinearScalarKernel(const double* __restrict__ top_sub,
                                              int32_t n_sub,
                                              const double* __restrict__ y_sub,
                                              const int32_t* __restrict__ eval_idx,
                                              int32_t n_eval,
                                              const FPInterCandGPU* __restrict__ cands,
                                              int32_t n_cands,
                                              uint8_t* __restrict__ out_valid,
                                              double* __restrict__ out_scores,
                                              uint8_t* __restrict__ out_ok) {
  const int32_t cid = static_cast<int32_t>(blockIdx.x);
  if (cid >= n_cands) return;
  const FPInterCandGPU c = cands[cid];
  const double* xa = top_sub + static_cast<size_t>(c.ia) * static_cast<size_t>(n_sub);
  const double* xb = top_sub + static_cast<size_t>(c.ib) * static_cast<size_t>(n_sub);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  double sx = 0.0;
  double sy = 0.0;
  double min_x = CUDART_INF;
  double max_x = -CUDART_INF;
  int32_t cnt = 0;
  int32_t x_fin_cnt = 0;

  for (int32_t pos = tid; pos < n_eval; pos += blockDim.x) {
    const int32_t r = (eval_idx != nullptr) ? eval_idx[pos] : pos;
    const double va = (c.swap_ab != 0u) ? xb[r] : xa[r];
    const double vb = (c.swap_ab != 0u) ? xa[r] : xb[r];
    const double cv = CanonicalizeGenValDevFP(EvalInteractionOpDevFP(va, vb, c.op));
    if (isfinite(cv)) {
      ++x_fin_cnt;
      if (cv < min_x) min_x = cv;
      if (cv > max_x) max_x = cv;
      const double yv = y_sub[r];
      if (isfinite(yv)) {
        sx += cv;
        sy += yv;
        ++cnt;
      }
    }
  }

  using BlockReduceD = cub::BlockReduce<double, kFPBlock>;
  using BlockReduceI = cub::BlockReduce<int32_t, kFPBlock>;
  __shared__ union {
    typename BlockReduceD::TempStorage d_st;
    typename BlockReduceI::TempStorage i_st;
  } temp_st;
  __shared__ double s_mx, s_my;
  __shared__ int32_t s_cnt, s_valid;

  const double tot_sx = BlockReduceD(temp_st.d_st).Sum(sx);
  __syncthreads();
  const double tot_sy = BlockReduceD(temp_st.d_st).Sum(sy);
  __syncthreads();
  const double g_min = BlockReduceD(temp_st.d_st).Reduce(min_x, DoubleMinFP{});
  __syncthreads();
  const double g_max = BlockReduceD(temp_st.d_st).Reduce(max_x, DoubleMaxFP{});
  __syncthreads();
  const int32_t tot_cnt = BlockReduceI(temp_st.i_st).Sum(cnt);
  __syncthreads();
  const int32_t tot_xfin = BlockReduceI(temp_st.i_st).Sum(x_fin_cnt);
  __syncthreads();

  if (tid == 0) {
    s_valid = (tot_xfin >= 10 && g_max > g_min) ? 1 : 0;
    s_cnt = tot_cnt;
    out_valid[cid] = static_cast<uint8_t>(s_valid);
    if (tot_cnt >= 10 && s_valid != 0) {
      s_mx = tot_sx / static_cast<double>(tot_cnt);
      s_my = tot_sy / static_cast<double>(tot_cnt);
    } else {
      s_mx = 0.0;
      s_my = 0.0;
    }
  }
  __syncthreads();

  if (s_valid == 0 || s_cnt < 10) {
    if (tid == 0) {
      out_scores[cid] = 0.0;
      out_ok[cid] = 0u;
    }
    return;
  }

  const double mx = s_mx;
  const double my = s_my;
  double vx = 0.0;
  double vy = 0.0;
  double cov = 0.0;
  for (int32_t pos = tid; pos < n_eval; pos += blockDim.x) {
    const int32_t r = (eval_idx != nullptr) ? eval_idx[pos] : pos;
    const double va = (c.swap_ab != 0u) ? xb[r] : xa[r];
    const double vb = (c.swap_ab != 0u) ? xa[r] : xb[r];
    const double cv = CanonicalizeGenValDevFP(EvalInteractionOpDevFP(va, vb, c.op));
    const double yv = y_sub[r];
    if (isfinite(cv) && isfinite(yv)) {
      const double dx = cv - mx;
      const double dy = yv - my;
      vx += dx * dx;
      vy += dy * dy;
      cov += dx * dy;
    }
  }

  const double g_vx = BlockReduceD(temp_st.d_st).Sum(vx);
  __syncthreads();
  const double g_vy = BlockReduceD(temp_st.d_st).Sum(vy);
  __syncthreads();
  const double g_cov = BlockReduceD(temp_st.d_st).Sum(cov);

  if (tid == 0) {
    double score = 0.0;
    if (g_vx > 1e-12 && g_vy > 1e-12) {
      const double r = fabs(g_cov) / sqrt(g_vx * g_vy);
      score = isfinite(r) ? (r < 1.0 ? r : 1.0) : 0.0;
    }
    out_scores[cid] = score;
    out_ok[cid] = 1u;
  }
}

__global__ void ScreenInterLinearMulticlassKernel(const double* __restrict__ top_sub,
                                                  int32_t n_sub,
                                                  const int32_t* __restrict__ cls_sub,
                                                  int32_t num_classes,
                                                  const int32_t* __restrict__ eval_idx,
                                                  int32_t n_eval,
                                                  const int32_t* __restrict__ slot_rows,
                                                  const int32_t* __restrict__ slot_of,
                                                  const FPInterCandGPU* __restrict__ cands,
                                                  int32_t n_cands,
                                                  uint8_t* __restrict__ out_valid,
                                                  double* __restrict__ out_scores,
                                                  uint8_t* __restrict__ out_ok) {
  extern __shared__ double smem_raw[];
  double* c_sum = smem_raw;
  int32_t* c_cnt = reinterpret_cast<int32_t*>(c_sum + num_classes);

  const int32_t cid = static_cast<int32_t>(blockIdx.x);
  if (cid >= n_cands) return;
  const FPInterCandGPU c = cands[cid];
  const double* xa = top_sub + static_cast<size_t>(c.ia) * static_cast<size_t>(n_sub);
  const double* xb = top_sub + static_cast<size_t>(c.ib) * static_cast<size_t>(n_sub);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  using BlockReduceD = cub::BlockReduce<double, kFPBlock>;
  using BlockReduceI = cub::BlockReduce<int32_t, kFPBlock>;
  __shared__ union {
    typename BlockReduceD::TempStorage d_st;
    typename BlockReduceI::TempStorage i_st;
    typename KeySumScanFP::TempStorage k_st;
  } temp_st;
  __shared__ KeySumFP s_carry;
  __shared__ double s_mu;
  __shared__ int32_t s_tot_n, s_valid;

  for (int32_t k = tid; k < num_classes; k += blockDim.x) {
    c_sum[k] = 0.0;
    c_cnt[k] = 0;
  }
  __syncthreads();

  double min_x = CUDART_INF;
  double max_x = -CUDART_INF;
  int32_t x_fin_cnt = 0;
  if (num_classes <= 32) {
    // Chunked register reduction in a fixed order.
    constexpr int32_t kCChunk = 8;
    for (int32_t c0 = 0; c0 < num_classes; c0 += kCChunk) {
      const int32_t cc = ((num_classes - c0) < kCChunk) ? (num_classes - c0) : kCChunk;
      double ls[kCChunk];
      int32_t ln[kCChunk];
      for (int32_t k = 0; k < cc; ++k) {
        ls[k] = 0.0;
        ln[k] = 0;
      }
      for (int32_t pos = tid; pos < n_eval; pos += blockDim.x) {
        const int32_t r = (eval_idx != nullptr) ? eval_idx[pos] : pos;
        const double va = (c.swap_ab != 0u) ? xb[r] : xa[r];
        const double vb = (c.swap_ab != 0u) ? xa[r] : xb[r];
        const double cv = CanonicalizeGenValDevFP(EvalInteractionOpDevFP(va, vb, c.op));
        if (isfinite(cv)) {
          if (c0 == 0) {
            ++x_fin_cnt;
            if (cv < min_x) min_x = cv;
            if (cv > max_x) max_x = cv;
          }
          const int32_t cls = cls_sub[r];
          if (cls >= c0 && cls < c0 + cc) {
            ls[cls - c0] += cv;
            ++ln[cls - c0];
          }
        }
      }
      for (int32_t k = 0; k < cc; ++k) {
        const double gs = BlockReduceD(temp_st.d_st).Sum(ls[k]);
        __syncthreads();
        const int32_t gn = BlockReduceI(temp_st.i_st).Sum(ln[k]);
        __syncthreads();
        if (tid == 0) {
          c_sum[c0 + k] = gs;
          c_cnt[c0 + k] = gn;
        }
      }
    }
    __syncthreads();
  } else {
    // Rows sorted by class (slot_of == num_classes: no valid class).
    SumSortedKeysInBlockFP(
        n_eval, [&](int32_t pos) { return slot_of[pos]; },
        [&](int32_t pos, KeySumFP* item) {
          const int32_t r = slot_rows[pos];
          const double va = (c.swap_ab != 0u) ? xb[r] : xa[r];
          const double vb = (c.swap_ab != 0u) ? xa[r] : xb[r];
          const double cv = CanonicalizeGenValDevFP(EvalInteractionOpDevFP(va, vb, c.op));
          if (isfinite(cv)) {
            ++x_fin_cnt;
            if (cv < min_x) min_x = cv;
            if (cv > max_x) max_x = cv;
            item->a = cv;
            item->n = 1;
          }
        },
        [&](int32_t slot, const KeySumFP& sum) {
          if (slot < num_classes) {
            c_sum[slot] = sum.a;
            c_cnt[slot] = sum.n;
          }
        },
        &s_carry, &temp_st.k_st);
    __syncthreads();
  }

  const double g_min = BlockReduceD(temp_st.d_st).Reduce(min_x, DoubleMinFP{});
  __syncthreads();
  const double g_max = BlockReduceD(temp_st.d_st).Reduce(max_x, DoubleMaxFP{});
  __syncthreads();
  const int32_t tot_xfin = BlockReduceI(temp_st.i_st).Sum(x_fin_cnt);
  __syncthreads();

  double local_s = 0.0;
  int32_t local_n = 0;
  for (int32_t k = tid; k < num_classes; k += blockDim.x) {
    local_s += c_sum[k];
    local_n += c_cnt[k];
  }
  const double tot_s = BlockReduceD(temp_st.d_st).Sum(local_s);
  __syncthreads();
  const int32_t tot_n = BlockReduceI(temp_st.i_st).Sum(local_n);
  __syncthreads();

  if (tid == 0) {
    s_valid = (tot_xfin >= 10 && g_max > g_min) ? 1 : 0;
    s_tot_n = tot_n;
    out_valid[cid] = static_cast<uint8_t>(s_valid);
    s_mu = (tot_n >= 10 && s_valid != 0) ? (tot_s / static_cast<double>(tot_n)) : 0.0;
  }
  __syncthreads();

  if (s_valid == 0 || s_tot_n < 10) {
    if (tid == 0) {
      out_scores[cid] = 0.0;
      out_ok[cid] = 0u;
    }
    return;
  }

  const double mu = s_mu;
  double ss_tot = 0.0;
  for (int32_t pos = tid; pos < n_eval; pos += blockDim.x) {
    const int32_t r = (eval_idx != nullptr) ? eval_idx[pos] : pos;
    const double va = (c.swap_ab != 0u) ? xb[r] : xa[r];
    const double vb = (c.swap_ab != 0u) ? xa[r] : xb[r];
    const double cv = CanonicalizeGenValDevFP(EvalInteractionOpDevFP(va, vb, c.op));
    if (isfinite(cv)) {
      const int32_t cls = cls_sub[r];
      if (cls >= 0 && cls < num_classes) {
        const double d = cv - mu;
        ss_tot += d * d;
      }
    }
  }
  const double g_ss_tot = BlockReduceD(temp_st.d_st).Sum(ss_tot);
  __syncthreads();

  double local_bet = 0.0;
  for (int32_t k = tid; k < num_classes; k += blockDim.x) {
    if (c_cnt[k] > 0) {
      const double cn = static_cast<double>(c_cnt[k]);
      const double d = (c_sum[k] / cn) - mu;
      local_bet += cn * d * d;
    }
  }
  const double g_ss_bet = BlockReduceD(temp_st.d_st).Sum(local_bet);
  if (tid == 0) {
    double score = 0.0;
    if (g_ss_tot > 1e-12) {
      double ratio = g_ss_bet / g_ss_tot;
      if (ratio < 0.0) ratio = 0.0;
      if (ratio > 1.0) ratio = 1.0;
      score = sqrt(ratio);
    }
    out_scores[cid] = score;
    out_ok[cid] = 1u;
  }
}

/*! \brief Rows and their slot fold * num_classes + class; rows without a valid class get the slot after the last. */
__global__ void FillRowSlotsKernel(const int32_t* __restrict__ eval_idx,
                                   int32_t n_eval,
                                   const int32_t* __restrict__ cls_sub,
                                   int32_t num_classes,
                                   const int16_t* __restrict__ sub_folds,
                                   int32_t n_folds,
                                   int32_t* __restrict__ slot_of,
                                   int32_t* __restrict__ slot_rows) {
  const int32_t pos = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (pos >= n_eval) return;
  const int32_t r = (eval_idx != nullptr) ? eval_idx[pos] : pos;
  const int32_t cls = cls_sub[r];
  const int32_t f = (sub_folds != nullptr) ? static_cast<int32_t>(sub_folds[r]) : 0;
  slot_rows[pos] = r;
  slot_of[pos] = (cls >= 0 && cls < num_classes) ? (f * num_classes + cls) : (n_folds * num_classes);
}

__global__ void ScreenInterLinearKFoldScalarKernel(const double* __restrict__ top_sub,
                                                   int32_t n_sub,
                                                   const double* __restrict__ y_sub,
                                                   const int32_t* __restrict__ eval_idx,
                                                   int32_t n_eval,
                                                   const int16_t* __restrict__ sub_folds,
                                                   int32_t F,
                                                   const FPInterCandGPU* __restrict__ cands,
                                                   int32_t n_cands,
                                                   uint8_t* __restrict__ out_valid,
                                                   double* __restrict__ out_fold_scores,
                                                   uint8_t* __restrict__ out_fold_ok) {
  extern __shared__ double smem_raw[];
  double* f_mx = smem_raw;
  double* f_my = f_mx + F;
  double* f_m2x = f_my + F;
  double* f_cxy = f_m2x + F;
  double* tr_mx = f_cxy + F;
  double* tr_my = tr_mx + F;
  double* tr_slope = tr_my + F;
  double* sse_va = tr_slope + F;
  double* sst_va = sse_va + F;
  int32_t* f_n = reinterpret_cast<int32_t*>(sst_va + F);
  uint8_t* f_fit_ok = reinterpret_cast<uint8_t*>(f_n + F);

  const int32_t cid = static_cast<int32_t>(blockIdx.x);
  if (cid >= n_cands) return;
  const FPInterCandGPU c = cands[cid];
  const double* xa = top_sub + static_cast<size_t>(c.ia) * static_cast<size_t>(n_sub);
  const double* xb = top_sub + static_cast<size_t>(c.ib) * static_cast<size_t>(n_sub);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  for (int32_t f = tid; f < F; f += blockDim.x) {
    f_mx[f] = 0.0;
    f_my[f] = 0.0;
    f_m2x[f] = 0.0;
    f_cxy[f] = 0.0;
    tr_mx[f] = 0.0;
    tr_my[f] = 0.0;
    tr_slope[f] = 0.0;
    sse_va[f] = 0.0;
    sst_va[f] = 0.0;
    f_n[f] = 0;
    f_fit_ok[f] = 0u;
    out_fold_scores[static_cast<size_t>(cid) * static_cast<size_t>(F) + static_cast<size_t>(f)] = 0.0;
    out_fold_ok[static_cast<size_t>(cid) * static_cast<size_t>(F) + static_cast<size_t>(f)] = 0u;
  }
  __syncthreads();

  // Pass 1: deterministic per-fold means (chunked registers + BlockReduce, zero atomicAdd nondeterminism).
  using BlockReduceD = cub::BlockReduce<double, kFPBlock>;
  using BlockReduceI = cub::BlockReduce<int32_t, kFPBlock>;
  __shared__ union {
    typename BlockReduceD::TempStorage d_st;
    typename BlockReduceI::TempStorage i_st;
  } temp_st;
  __shared__ int32_t s_valid, s_gcnt;

  double min_x = CUDART_INF;
  double max_x = -CUDART_INF;
  int32_t x_fin_cnt = 0;
  constexpr int32_t kFChunk = 8;
  for (int32_t f0 = 0; f0 < F; f0 += kFChunk) {
    const int32_t f_cnt_c = ((F - f0) < kFChunk) ? (F - f0) : kFChunk;
    double lsx[kFChunk];
    double lsy[kFChunk];
    int32_t ln[kFChunk];
    for (int32_t k = 0; k < f_cnt_c; ++k) {
      lsx[k] = 0.0;
      lsy[k] = 0.0;
      ln[k] = 0;
    }
    for (int32_t pos = tid; pos < n_eval; pos += blockDim.x) {
      const int32_t r = (eval_idx != nullptr) ? eval_idx[pos] : pos;
      const double va = (c.swap_ab != 0u) ? xb[r] : xa[r];
      const double vb = (c.swap_ab != 0u) ? xa[r] : xb[r];
      const double cv = CanonicalizeGenValDevFP(EvalInteractionOpDevFP(va, vb, c.op));
      if (isfinite(cv)) {
        if (f0 == 0) {
          ++x_fin_cnt;
          if (cv < min_x) min_x = cv;
          if (cv > max_x) max_x = cv;
        }
        const double yv = y_sub[r];
        if (isfinite(yv)) {
          const int32_t f = static_cast<int32_t>(sub_folds[r]);
          if (f >= f0 && f < f0 + f_cnt_c) {
            const int32_t k = f - f0;
            lsx[k] += cv;
            lsy[k] += yv;
            ++ln[k];
          }
        }
      }
    }
    for (int32_t k = 0; k < f_cnt_c; ++k) {
      const double gsx = BlockReduceD(temp_st.d_st).Sum(lsx[k]);
      __syncthreads();
      const double gsy = BlockReduceD(temp_st.d_st).Sum(lsy[k]);
      __syncthreads();
      const int32_t gn = BlockReduceI(temp_st.i_st).Sum(ln[k]);
      __syncthreads();
      if (tid == 0) {
        f_n[f0 + k] = gn;
        f_mx[f0 + k] = (gn > 0) ? (gsx / static_cast<double>(gn)) : 0.0;
        f_my[f0 + k] = (gn > 0) ? (gsy / static_cast<double>(gn)) : 0.0;
      }
    }
  }
  __syncthreads();

  const double g_min = BlockReduceD(temp_st.d_st).Reduce(min_x, DoubleMinFP{});
  __syncthreads();
  const double g_max = BlockReduceD(temp_st.d_st).Reduce(max_x, DoubleMaxFP{});
  __syncthreads();
  const int32_t tot_xfin = BlockReduceI(temp_st.i_st).Sum(x_fin_cnt);
  __syncthreads();

  if (tid == 0) {
    int32_t gcnt = 0;
    for (int32_t f = 0; f < F; ++f) gcnt += f_n[f];
    s_valid = (tot_xfin >= 10 && g_max > g_min) ? 1 : 0;
    s_gcnt = gcnt;
    out_valid[cid] = static_cast<uint8_t>(s_valid);
  }
  __syncthreads();

  if (s_valid == 0 || s_gcnt < 14) return;

  // Pass 2: deterministic per-fold centered second moments.
  for (int32_t f0 = 0; f0 < F; f0 += kFChunk) {
    const int32_t f_cnt_c = ((F - f0) < kFChunk) ? (F - f0) : kFChunk;
    double lm2x[kFChunk];
    double lcxy[kFChunk];
    for (int32_t k = 0; k < f_cnt_c; ++k) {
      lm2x[k] = 0.0;
      lcxy[k] = 0.0;
    }
    for (int32_t pos = tid; pos < n_eval; pos += blockDim.x) {
      const int32_t r = (eval_idx != nullptr) ? eval_idx[pos] : pos;
      const double va = (c.swap_ab != 0u) ? xb[r] : xa[r];
      const double vb = (c.swap_ab != 0u) ? xa[r] : xb[r];
      const double cv = CanonicalizeGenValDevFP(EvalInteractionOpDevFP(va, vb, c.op));
      const double yv = y_sub[r];
      if (isfinite(cv) && isfinite(yv)) {
        const int32_t f = static_cast<int32_t>(sub_folds[r]);
        if (f >= f0 && f < f0 + f_cnt_c) {
          const double dx = cv - f_mx[f];
          const double dy = yv - f_my[f];
          lm2x[f - f0] += dx * dx;
          lcxy[f - f0] += dx * dy;
        }
      }
    }
    for (int32_t k = 0; k < f_cnt_c; ++k) {
      const double gm2 = BlockReduceD(temp_st.d_st).Sum(lm2x[k]);
      __syncthreads();
      const double gcxy = BlockReduceD(temp_st.d_st).Sum(lcxy[k]);
      __syncthreads();
      if (tid == 0) {
        f_m2x[f0 + k] = gm2;
        f_cxy[f0 + k] = gcxy;
      }
    }
  }
  __syncthreads();

  // Chan's parallel merge across complement j != f for each fold f.
  for (int32_t f = tid; f < F; f += blockDim.x) {
    const int32_t n_va = f_n[f];
    const int32_t n_tr = s_gcnt - n_va;
    if (n_tr < 10 || n_va < 4) continue;
    double cur_n = 0.0;
    double mx = 0.0;
    double my = 0.0;
    double vx = 0.0;
    double cxy = 0.0;
    for (int32_t j = 0; j < F; ++j) {
      if (j == f || f_n[j] == 0) continue;
      const double nj = static_cast<double>(f_n[j]);
      if (cur_n == 0.0) {
        cur_n = nj;
        mx = f_mx[j];
        my = f_my[j];
        vx = f_m2x[j];
        cxy = f_cxy[j];
      } else {
        const double dx = f_mx[j] - mx;
        const double dy = f_my[j] - my;
        const double comb = cur_n + nj;
        const double scale = (cur_n * nj) / comb;
        mx += dx * (nj / comb);
        my += dy * (nj / comb);
        vx += f_m2x[j] + dx * dx * scale;
        cxy += f_cxy[j] + dx * dy * scale;
        cur_n = comb;
      }
    }
    if (!(vx > 1e-12) || !isfinite(vx) || !isfinite(cxy)) continue;
    const double slope = cxy / vx;
    if (!isfinite(slope)) continue;
    tr_mx[f] = mx;
    tr_my[f] = my;
    tr_slope[f] = slope;
    f_fit_ok[f] = 1u;
  }
  __syncthreads();

  // Pass 3: deterministic held-out residual sums.
  for (int32_t f0 = 0; f0 < F; f0 += kFChunk) {
    const int32_t f_cnt_c = ((F - f0) < kFChunk) ? (F - f0) : kFChunk;
    double lsse[kFChunk];
    double lsst[kFChunk];
    for (int32_t k = 0; k < f_cnt_c; ++k) {
      lsse[k] = 0.0;
      lsst[k] = 0.0;
    }
    for (int32_t pos = tid; pos < n_eval; pos += blockDim.x) {
      const int32_t r = (eval_idx != nullptr) ? eval_idx[pos] : pos;
      const double va = (c.swap_ab != 0u) ? xb[r] : xa[r];
      const double vb = (c.swap_ab != 0u) ? xa[r] : xb[r];
      const double cv = CanonicalizeGenValDevFP(EvalInteractionOpDevFP(va, vb, c.op));
      const double yv = y_sub[r];
      if (isfinite(cv) && isfinite(yv)) {
        const int32_t f = static_cast<int32_t>(sub_folds[r]);
        if (f >= f0 && f < f0 + f_cnt_c && f_fit_ok[f] != 0u) {
          const double d_null = yv - tr_my[f];
          const double d_pred = d_null - tr_slope[f] * (cv - tr_mx[f]);
          lsse[f - f0] += d_pred * d_pred;
          lsst[f - f0] += d_null * d_null;
        }
      }
    }
    for (int32_t k = 0; k < f_cnt_c; ++k) {
      const double gsse = BlockReduceD(temp_st.d_st).Sum(lsse[k]);
      __syncthreads();
      const double gsst = BlockReduceD(temp_st.d_st).Sum(lsst[k]);
      __syncthreads();
      if (tid == 0) {
        sse_va[f0 + k] = gsse;
        sst_va[f0 + k] = gsst;
      }
    }
  }
  __syncthreads();

  for (int32_t f = tid; f < F; f += blockDim.x) {
    if (f_fit_ok[f] == 0u || !(sst_va[f] > 1e-12) || !isfinite(sse_va[f])) continue;
    const size_t out_i = static_cast<size_t>(cid) * static_cast<size_t>(F) + static_cast<size_t>(f);
    out_fold_ok[out_i] = 1u;
    const double r2 = 1.0 - (sse_va[f] / sst_va[f]);
    if (isfinite(r2) && r2 > 0.0) {
      out_fold_scores[out_i] = sqrt(r2 < 1.0 ? r2 : 1.0);
    }
  }
}

__global__ void ScreenInterLinearKFoldMulticlassKernel(const double* __restrict__ top_sub,
                                                       int32_t n_sub,
                                                       int32_t num_classes,
                                                       const int32_t* __restrict__ slot_rows,
                                                       const int32_t* __restrict__ slot_of,
                                                       int32_t n_eval,
                                                       int32_t F,
                                                       const FPInterCandGPU* __restrict__ cands,
                                                       int32_t n_cands,
                                                       int32_t cand_offset,
                                                       double* __restrict__ ws_fc_mx,
                                                       double* __restrict__ ws_tr_mu_c,
                                                       int32_t* __restrict__ ws_fc_n,
                                                       uint8_t* __restrict__ out_valid,
                                                       double* __restrict__ out_fold_scores,
                                                       uint8_t* __restrict__ out_fold_ok) {
  const int32_t local_b = static_cast<int32_t>(blockIdx.x);
  const int32_t cid = cand_offset + local_b;
  if (cid >= n_cands) return;

  const size_t FC = static_cast<size_t>(F) * static_cast<size_t>(num_classes);
  double* fc_mx = ws_fc_mx + static_cast<size_t>(local_b) * FC;
  double* tr_mu_c = ws_tr_mu_c + static_cast<size_t>(local_b) * FC;
  int32_t* fc_n = ws_fc_n + static_cast<size_t>(local_b) * FC;

  extern __shared__ double smem_raw[];
  double* f_mx = smem_raw;
  double* tr_mu = f_mx + F;
  double* sse_va = tr_mu + F;
  double* sst_va = sse_va + F;
  int32_t* f_n = reinterpret_cast<int32_t*>(sst_va + F);
  uint8_t* f_fit_ok = reinterpret_cast<uint8_t*>(f_n + F);

  const FPInterCandGPU c = cands[cid];
  const double* xa = top_sub + static_cast<size_t>(c.ia) * static_cast<size_t>(n_sub);
  const double* xb = top_sub + static_cast<size_t>(c.ib) * static_cast<size_t>(n_sub);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  for (size_t idx = static_cast<size_t>(tid); idx < FC; idx += static_cast<size_t>(blockDim.x)) {
    fc_mx[idx] = 0.0;
    tr_mu_c[idx] = 0.0;
    fc_n[idx] = 0;
  }
  for (int32_t f = tid; f < F; f += blockDim.x) {
    f_mx[f] = 0.0;
    tr_mu[f] = 0.0;
    sse_va[f] = 0.0;
    sst_va[f] = 0.0;
    f_n[f] = 0;
    f_fit_ok[f] = 0u;
    out_fold_scores[static_cast<size_t>(cid) * static_cast<size_t>(F) + static_cast<size_t>(f)] = 0.0;
    out_fold_ok[static_cast<size_t>(cid) * static_cast<size_t>(F) + static_cast<size_t>(f)] = 0u;
  }
  __syncthreads();

  using BlockReduceD = cub::BlockReduce<double, kFPBlock>;
  using BlockReduceI = cub::BlockReduce<int32_t, kFPBlock>;
  __shared__ union {
    typename BlockReduceD::TempStorage d_st;
    typename BlockReduceI::TempStorage i_st;
    typename KeySumScanFP::TempStorage k_st;
  } temp_st;
  __shared__ KeySumFP s_carry;
  __shared__ int32_t s_valid, s_gcnt;

  const auto value_of_row = [&](int32_t r) {
    const double va = (c.swap_ab != 0u) ? xb[r] : xa[r];
    const double vb = (c.swap_ab != 0u) ? xa[r] : xb[r];
    return CanonicalizeGenValDevFP(EvalInteractionOpDevFP(va, vb, c.op));
  };
  double min_x = CUDART_INF;
  double max_x = -CUDART_INF;
  int32_t x_fin_cnt = 0;
  // Rows sorted by slot = fold * num_classes + class (slot == F * num_classes: no valid class).
  SumSortedKeysInBlockFP(
      n_eval, [&](int32_t pos) { return slot_of[pos]; },
      [&](int32_t pos, KeySumFP* item) {
        const double cv = value_of_row(slot_rows[pos]);
        if (isfinite(cv)) {
          ++x_fin_cnt;
          if (cv < min_x) min_x = cv;
          if (cv > max_x) max_x = cv;
          item->a = cv;
          item->n = 1;
        }
      },
      [&](int32_t slot, const KeySumFP& sum) {
        if (slot < static_cast<int32_t>(FC)) {
          fc_mx[slot] = sum.a;
          fc_n[slot] = sum.n;
        }
      },
      &s_carry, &temp_st.k_st);
  for (int32_t f = tid; f < F; f += blockDim.x) {
    for (int32_t cl = 0; cl < num_classes; ++cl) {
      const size_t slot = static_cast<size_t>(f) * static_cast<size_t>(num_classes) + static_cast<size_t>(cl);
      f_mx[f] += fc_mx[slot];
      f_n[f] += fc_n[slot];
    }
  }
  __syncthreads();

  const double g_min = BlockReduceD(temp_st.d_st).Reduce(min_x, DoubleMinFP{});
  __syncthreads();
  const double g_max = BlockReduceD(temp_st.d_st).Reduce(max_x, DoubleMaxFP{});
  __syncthreads();
  const int32_t tot_xfin = BlockReduceI(temp_st.i_st).Sum(x_fin_cnt);
  __syncthreads();

  int32_t local_gcnt = 0;
  for (int32_t f = tid; f < F; f += blockDim.x) {
    local_gcnt += f_n[f];
    if (f_n[f] > 0) f_mx[f] /= static_cast<double>(f_n[f]);
  }
  for (size_t idx = static_cast<size_t>(tid); idx < FC; idx += static_cast<size_t>(blockDim.x)) {
    if (fc_n[idx] > 0) fc_mx[idx] /= static_cast<double>(fc_n[idx]);
  }
  const int32_t gcnt = BlockReduceI(temp_st.i_st).Sum(local_gcnt);
  if (tid == 0) {
    s_valid = (tot_xfin >= 10 && g_max > g_min) ? 1 : 0;
    s_gcnt = gcnt;
    out_valid[cid] = static_cast<uint8_t>(s_valid);
  }
  __syncthreads();

  if (s_valid == 0 || s_gcnt < 14) return;

  for (int32_t f = tid; f < F; f += blockDim.x) {
    const int32_t n_va = f_n[f];
    const int32_t n_tr = s_gcnt - n_va;
    if (n_tr < 10 || n_va < 4) continue;
    double cur_n = 0.0;
    double mu = 0.0;
    for (int32_t j = 0; j < F; ++j) {
      if (j == f || f_n[j] == 0) continue;
      const double nj = static_cast<double>(f_n[j]);
      if (cur_n == 0.0) {
        cur_n = nj;
        mu = f_mx[j];
      } else {
        const double comb = cur_n + nj;
        mu += (f_mx[j] - mu) * (nj / comb);
        cur_n = comb;
      }
    }
    tr_mu[f] = mu;
    f_fit_ok[f] = 1u;
  }
  __syncthreads();

  for (size_t idx = static_cast<size_t>(tid); idx < FC; idx += static_cast<size_t>(blockDim.x)) {
    const int32_t f = static_cast<int32_t>(idx / static_cast<size_t>(num_classes));
    const int32_t cl = static_cast<int32_t>(idx % static_cast<size_t>(num_classes));
    if (f_fit_ok[f] == 0u) continue;
    double cc_n = 0.0;
    double cmu = tr_mu[f];
    for (int32_t j = 0; j < F; ++j) {
      if (j == f) continue;
      const size_t slot = static_cast<size_t>(j) * static_cast<size_t>(num_classes) + static_cast<size_t>(cl);
      if (fc_n[slot] == 0) continue;
      const double nj = static_cast<double>(fc_n[slot]);
      if (cc_n == 0.0) {
        cc_n = nj;
        cmu = fc_mx[slot];
      } else {
        const double comb = cc_n + nj;
        cmu += (fc_mx[slot] - cmu) * (nj / comb);
        cc_n = comb;
      }
    }
    tr_mu_c[idx] = cmu;
  }
  __syncthreads();

  SumSortedKeysInBlockFP(
      n_eval, [&](int32_t pos) { return slot_of[pos] / num_classes; },
      [&](int32_t pos, KeySumFP* item) {
        const int32_t slot = slot_of[pos];
        const int32_t f = slot / num_classes;
        const double cv = value_of_row(slot_rows[pos]);
        if (f < F && isfinite(cv) && f_fit_ok[f] != 0u) {
          const double d_null = cv - tr_mu[f];
          const double d_pred = cv - tr_mu_c[slot];
          item->a = d_pred * d_pred;
          item->b = d_null * d_null;
        }
      },
      [&](int32_t f, const KeySumFP& sum) {
        if (f < F) {
          sse_va[f] = sum.a;
          sst_va[f] = sum.b;
        }
      },
      &s_carry, &temp_st.k_st);
  __syncthreads();

  for (int32_t f = tid; f < F; f += blockDim.x) {
    if (f_fit_ok[f] == 0u || !(sst_va[f] > 1e-12) || !isfinite(sse_va[f])) continue;
    const size_t out_i = static_cast<size_t>(cid) * static_cast<size_t>(F) + static_cast<size_t>(f);
    out_fold_ok[out_i] = 1u;
    const double eta2 = 1.0 - (sse_va[f] / sst_va[f]);
    if (isfinite(eta2) && eta2 > 0.0) {
      out_fold_scores[out_i] = sqrt(eta2 < 1.0 ? eta2 : 1.0);
    }
  }
}

// --- 16-bin Histogram CV GPU kernels (batched via CUB DeviceSegmentedRadixSort) ---

__global__ void FillHistHashBatchKernel(const double* __restrict__ top_sub,
                                        int32_t n_sub,
                                        const double* __restrict__ y_sub,
                                        const int32_t* __restrict__ cls_sub,
                                        int32_t num_classes,
                                        const int32_t* __restrict__ hist_idx,
                                        int32_t n_hist,
                                        uint64_t split_seed,
                                        const FPInterCandGPU* __restrict__ cands,
                                        const int32_t* __restrict__ batch_cids,
                                        int32_t batch_size,
                                        uint64_t* __restrict__ out_hash,
                                        int32_t* __restrict__ out_pos,
                                        int32_t* __restrict__ out_n_valid) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (b >= batch_size) return;
  const FPInterCandGPU c = cands[batch_cids[b]];
  const double* xa = top_sub + static_cast<size_t>(c.ia) * static_cast<size_t>(n_sub);
  const double* xb = top_sub + static_cast<size_t>(c.ib) * static_cast<size_t>(n_sub);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const size_t base = static_cast<size_t>(b) * static_cast<size_t>(n_hist);

  int32_t local_valid = 0;
  for (int32_t hi = tid; hi < n_hist; hi += blockDim.x) {
    const int32_t r = hist_idx[hi];
    const double va = (c.swap_ab != 0u) ? xb[r] : xa[r];
    const double vb = (c.swap_ab != 0u) ? xa[r] : xb[r];
    const double cv = CanonicalizeGenValDevFP(EvalInteractionOpDevFP(va, vb, c.op));
    bool ok = isfinite(cv);
    if (ok) {
      if (num_classes <= 1) {
        ok = isfinite(y_sub[r]);
      } else {
        const int32_t cls = cls_sub[r];
        ok = (cls >= 0 && cls < num_classes);
      }
    }
    if (ok) {
      ++local_valid;
      out_hash[base + static_cast<size_t>(hi)] = SplitMix64DevFP(split_seed ^ static_cast<uint64_t>(r));
    } else {
      out_hash[base + static_cast<size_t>(hi)] = ~uint64_t(0);
    }
    out_pos[base + static_cast<size_t>(hi)] = hi;
  }
  using BlockReduceI = cub::BlockReduce<int32_t, kFPBlock>;
  __shared__ typename BlockReduceI::TempStorage temp_st;
  const int32_t tot_valid = BlockReduceI(temp_st).Sum(local_valid);
  if (tid == 0) {
    out_n_valid[b] = tot_valid;
  }
}

__global__ void SplitHashToHalvesKernel(const double* __restrict__ top_sub,
                                        int32_t n_sub,
                                        const int32_t* __restrict__ hist_idx,
                                        int32_t n_hist,
                                        const FPInterCandGPU* __restrict__ cands,
                                        const int32_t* __restrict__ batch_cids,
                                        int32_t batch_size,
                                        const int32_t* __restrict__ sorted_pos,
                                        const int32_t* __restrict__ n_valid_arr,
                                        double* __restrict__ out_xv,
                                        int32_t* __restrict__ out_pos,
                                        int32_t* __restrict__ seg_offsets) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (b >= batch_size) return;
  const FPInterCandGPU c = cands[batch_cids[b]];
  const double* xa = top_sub + static_cast<size_t>(c.ia) * static_cast<size_t>(n_sub);
  const double* xb = top_sub + static_cast<size_t>(c.ib) * static_cast<size_t>(n_sub);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t nv = n_valid_arr[b];
  const int32_t mid = nv / 2;
  const size_t base = static_cast<size_t>(b) * static_cast<size_t>(n_hist);

  if (tid == 0) {
    seg_offsets[2 * b] = static_cast<int32_t>(base);
    seg_offsets[2 * b + 1] = static_cast<int32_t>(base + static_cast<size_t>(mid));
    if (b == batch_size - 1) {
      seg_offsets[2 * batch_size] = static_cast<int32_t>(static_cast<size_t>(batch_size) * static_cast<size_t>(n_hist));
    }
  }
  for (int32_t k = tid; k < n_hist; k += blockDim.x) {
    const int32_t hi = sorted_pos[base + static_cast<size_t>(k)];
    out_pos[base + static_cast<size_t>(k)] = hi;
    if (k < nv) {
      const int32_t r = hist_idx[hi];
      const double va = (c.swap_ab != 0u) ? xb[r] : xa[r];
      const double vb = (c.swap_ab != 0u) ? xa[r] : xb[r];
      out_xv[base + static_cast<size_t>(k)] = CanonicalizeGenValDevFP(EvalInteractionOpDevFP(va, vb, c.op));
    } else {
      out_xv[base + static_cast<size_t>(k)] = CUDART_INF;
    }
  }
}

__global__ void FillHistXVBatchKernel(const double* __restrict__ top_sub,
                                      int32_t n_sub,
                                      const double* __restrict__ y_sub,
                                      const int32_t* __restrict__ cls_sub,
                                      int32_t num_classes,
                                      const int32_t* __restrict__ hist_idx,
                                      int32_t n_hist,
                                      const FPInterCandGPU* __restrict__ cands,
                                      const int32_t* __restrict__ batch_cids,
                                      int32_t batch_size,
                                      double* __restrict__ out_xv,
                                      int32_t* __restrict__ out_pos,
                                      int32_t* __restrict__ out_n_valid) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (b >= batch_size) return;
  const FPInterCandGPU c = cands[batch_cids[b]];
  const double* xa = top_sub + static_cast<size_t>(c.ia) * static_cast<size_t>(n_sub);
  const double* xb = top_sub + static_cast<size_t>(c.ib) * static_cast<size_t>(n_sub);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const size_t base = static_cast<size_t>(b) * static_cast<size_t>(n_hist);

  int32_t local_valid = 0;
  for (int32_t hi = tid; hi < n_hist; hi += blockDim.x) {
    const int32_t r = hist_idx[hi];
    const double va = (c.swap_ab != 0u) ? xb[r] : xa[r];
    const double vb = (c.swap_ab != 0u) ? xa[r] : xb[r];
    const double cv = CanonicalizeGenValDevFP(EvalInteractionOpDevFP(va, vb, c.op));
    bool ok = isfinite(cv);
    if (ok) {
      if (num_classes <= 1) {
        ok = isfinite(y_sub[r]);
      } else {
        const int32_t cls = cls_sub[r];
        ok = (cls >= 0 && cls < num_classes);
      }
    }
    if (ok) {
      ++local_valid;
      out_xv[base + static_cast<size_t>(hi)] = cv;
    } else {
      out_xv[base + static_cast<size_t>(hi)] = CUDART_INF;
    }
    out_pos[base + static_cast<size_t>(hi)] = hi;
  }
  using BlockReduceI = cub::BlockReduce<int32_t, kFPBlock>;
  __shared__ typename BlockReduceI::TempStorage temp_st;
  const int32_t tot_valid = BlockReduceI(temp_st).Sum(local_valid);
  if (tid == 0) {
    out_n_valid[b] = tot_valid;
  }
}

// Cooperative kHistBlock-thread 16-bin histogram CV evaluators (all threads in block enter/exit together).
__device__ double EvalScalarHistSortedCoopDev(const double* __restrict__ tr_xv,
                                              const int32_t* __restrict__ tr_pos,
                                              int32_t n_tr,
                                              const double* __restrict__ va_xv,
                                              const int32_t* __restrict__ va_pos_arr,
                                              int32_t n_va,
                                              const int32_t* __restrict__ hist_idx,
                                              const double* __restrict__ y_sub,
                                              bool is_binary_y) {
  constexpr double kBinPrior = 10.0;
  if (n_tr < 32 || n_va < 8) return 0.0;
  if (tr_xv[0] == tr_xv[n_tr - 1]) return 0.0;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  using BlockReduceH = cub::BlockReduce<double, kHistBlock>;
  __shared__ typename BlockReduceH::TempStorage h_red;
  __shared__ double s_mu_tr, s_ret;
  __shared__ int32_t s_start[16];
  __shared__ int32_t s_end[16];
  __shared__ double s_edges[16];
  __shared__ double s_bin_mu[16];
  __shared__ int32_t s_n_built, s_n_edges;

  const double y_ref = is_binary_y ? 0.0 : y_sub[hist_idx[tr_pos[0]]];
  double local_sy = 0.0;
  for (int32_t i = tid; i < n_tr; i += kHistBlock) {
    local_sy += (y_sub[hist_idx[tr_pos[i]]] - y_ref);
  }
  const double tot_sy = BlockReduceH(h_red).Sum(local_sy);
  if (tid == 0) {
    s_mu_tr = tot_sy / static_cast<double>(n_tr);
  }
  __syncthreads();

  const double mu_tr = s_mu_tr;
  if (is_binary_y && (mu_tr <= 1e-6 || mu_tr >= 1.0 - 1e-6)) return 0.0;

  if (tid == 0) {
    int32_t n_bins = n_tr / 32;
    if (n_bins < 2) n_bins = 2;
    if (n_bins > 16) n_bins = 16;
    int32_t n_built = 0;
    int32_t n_edges = 0;
    int32_t start = 0;
    for (int32_t b = 0; b < n_bins && start < n_tr; ++b) {
      int32_t target_end = ((b + 1) * n_tr) / n_bins;
      if (target_end <= start) target_end = start + 1;
      if (target_end > n_tr) target_end = n_tr;
      const double edge_x = tr_xv[target_end - 1];
      while (target_end < n_tr && tr_xv[target_end] == edge_x) {
        ++target_end;
      }
      s_start[n_built] = start;
      s_end[n_built] = target_end;
      ++n_built;
      if (target_end < n_tr) {
        s_edges[n_edges++] = edge_x;
      }
      start = target_end;
    }
    s_n_built = n_built;
    s_n_edges = n_edges;
  }
  __syncthreads();

  const int32_t n_built = s_n_built;
  const int32_t n_edges = s_n_edges;
  if (n_built < 2) return 0.0;

  for (int32_t b = 0; b < n_built; ++b) {
    const int32_t st = s_start[b];
    const int32_t en = s_end[b];
    double local_sb = 0.0;
    for (int32_t i = st + tid; i < en; i += kHistBlock) {
      local_sb += (y_sub[hist_idx[tr_pos[i]]] - y_ref);
    }
    const double sb = BlockReduceH(h_red).Sum(local_sb);
    __syncthreads();
    if (tid == 0) {
      double bm = (sb + kBinPrior * mu_tr) / (static_cast<double>(en - st) + kBinPrior);
      if (is_binary_y) {
        if (bm < 1e-6) bm = 1e-6;
        if (bm > 1.0 - 1e-6) bm = 1.0 - 1e-6;
      }
      s_bin_mu[b] = bm;
    }
  }
  __syncthreads();

  if (is_binary_y) {
    double p0 = mu_tr;
    if (p0 < 1e-6) p0 = 1e-6;
    if (p0 > 1.0 - 1e-6) p0 = 1.0 - 1e-6;
    const double log_p0 = log(p0);
    const double log_1mp0 = log(1.0 - p0);
    double local_ll_val = 0.0;
    double local_ll_null = 0.0;
    for (int32_t i = tid; i < n_va; i += kHistBlock) {
      const double xv = va_xv[i];
      int32_t l = 0;
      int32_t r = n_edges;
      while (l < r) {
        const int32_t mid = l + ((r - l) >> 1);
        if (s_edges[mid] < xv) l = mid + 1;
        else r = mid;
      }
      const double pred = s_bin_mu[l < n_built ? l : (n_built - 1)];
      const double yv = y_sub[hist_idx[va_pos_arr[i]]];
      if (yv > 0.5) {
        local_ll_val -= log(pred);
        local_ll_null -= log_p0;
      } else {
        local_ll_val -= log(1.0 - pred);
        local_ll_null -= log_1mp0;
      }
    }
    const double ll_val = BlockReduceH(h_red).Sum(local_ll_val);
    __syncthreads();
    const double ll_null = BlockReduceH(h_red).Sum(local_ll_null);
    if (tid == 0) {
      s_ret = (ll_null > 1e-12) ? (1.0 - (ll_val / ll_null)) : 0.0;
    }
    __syncthreads();
    return s_ret;
  }

  double local_sse = 0.0;
  double local_sst = 0.0;
  for (int32_t i = tid; i < n_va; i += kHistBlock) {
    const double xv = va_xv[i];
    int32_t l = 0;
    int32_t r = n_edges;
    while (l < r) {
      const int32_t mid = l + ((r - l) >> 1);
      if (s_edges[mid] < xv) l = mid + 1;
      else r = mid;
    }
    const double pred = s_bin_mu[l < n_built ? l : (n_built - 1)];
    const double yr = y_sub[hist_idx[va_pos_arr[i]]] - y_ref;
    const double d_pred = yr - pred;
    const double d_null = yr - mu_tr;
    local_sse += d_pred * d_pred;
    local_sst += d_null * d_null;
  }
  const double sse_val = BlockReduceH(h_red).Sum(local_sse);
  __syncthreads();
  const double sst_val = BlockReduceH(h_red).Sum(local_sst);
  if (tid == 0) {
    s_ret = (sst_val > 1e-12) ? (1.0 - (sse_val / sst_val)) : 0.0;
  }
  __syncthreads();
  return s_ret;
}

__device__ double EvalMulticlassHistSortedCoopDev(const double* __restrict__ tr_xv,
                                                  const int32_t* __restrict__ tr_pos,
                                                  int32_t n_tr,
                                                  const double* __restrict__ va_xv,
                                                  const int32_t* __restrict__ va_pos_arr,
                                                  int32_t n_va,
                                                  const int32_t* __restrict__ hist_idx,
                                                  const int32_t* __restrict__ cls_sub,
                                                  int32_t num_classes,
                                                  int32_t* __restrict__ s_counts,
                                                  double* __restrict__ s_p_global,
                                                  double* __restrict__ s_bin_p) {
  constexpr double kBinPrior = 10.0;
  if (n_tr < 32 || n_va < 8) return 0.0;
  if (tr_xv[0] == tr_xv[n_tr - 1]) return 0.0;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  using BlockReduceH = cub::BlockReduce<double, kHistBlock>;
  __shared__ typename BlockReduceH::TempStorage h_red;
  __shared__ double s_sum_pg2, s_sq, s_ret;
  __shared__ int32_t s_start[16];
  __shared__ int32_t s_end[16];
  __shared__ int32_t s_va_lo[16];
  __shared__ int32_t s_va_hi[16];
  __shared__ int32_t s_n_built;

  for (int32_t c = tid; c < num_classes; c += kHistBlock) s_counts[c] = 0;
  __syncthreads();
  for (int32_t i = tid; i < n_tr; i += kHistBlock) {
    atomicAdd(&s_counts[cls_sub[hist_idx[tr_pos[i]]]], 1);
  }
  __syncthreads();

  double local_pg2 = 0.0;
  for (int32_t c = tid; c < num_classes; c += kHistBlock) {
    const double pc = static_cast<double>(s_counts[c]) / static_cast<double>(n_tr);
    s_p_global[c] = pc;
    local_pg2 += pc * pc;
  }
  const double sum_pg2_0 = BlockReduceH(h_red).Sum(local_pg2);
  if (tid == 0) {
    s_sum_pg2 = sum_pg2_0;
    int32_t n_bins = n_tr / 32;
    if (n_bins < 2) n_bins = 2;
    if (n_bins > 16) n_bins = 16;
    int32_t n_built = 0;
    int32_t start = 0;
    int32_t va_cur = 0;
    for (int32_t b = 0; b < n_bins && start < n_tr; ++b) {
      int32_t target_end = ((b + 1) * n_tr) / n_bins;
      if (target_end <= start) target_end = start + 1;
      if (target_end > n_tr) target_end = n_tr;
      const double edge_x = tr_xv[target_end - 1];
      while (target_end < n_tr && tr_xv[target_end] == edge_x) ++target_end;
      const bool is_last = (target_end >= n_tr || b == n_bins - 1);
      int32_t va_next = n_va;
      if (!is_last) {
        int32_t l = va_cur;
        int32_t r = n_va;
        while (l < r) {
          const int32_t mid = l + ((r - l) >> 1);
          if (va_xv[mid] <= edge_x) l = mid + 1;
          else r = mid;
        }
        va_next = l;
      }
      s_start[n_built] = start;
      s_end[n_built] = target_end;
      s_va_lo[n_built] = va_cur;
      s_va_hi[n_built] = va_next;
      ++n_built;
      va_cur = va_next;
      start = target_end;
    }
    s_n_built = n_built;
  }
  __syncthreads();

  const int32_t n_built = s_n_built;
  if (n_built < 2) return 0.0;
  const double sum_pg2 = s_sum_pg2;

  double local_brier_val = 0.0;
  double local_brier_null = 0.0;
  for (int32_t b = 0; b < n_built; ++b) {
    const int32_t st = s_start[b];
    const int32_t en = s_end[b];
    const int32_t nb = en - st;
    for (int32_t c = tid; c < num_classes; c += kHistBlock) s_counts[c] = 0;
    __syncthreads();
    for (int32_t i = st + tid; i < en; i += kHistBlock) {
      atomicAdd(&s_counts[cls_sub[hist_idx[tr_pos[i]]]], 1);
    }
    __syncthreads();
    const double denom = static_cast<double>(nb) + kBinPrior;
    double local_sq = 0.0;
    for (int32_t c = tid; c < num_classes; c += kHistBlock) {
      const double v = (static_cast<double>(s_counts[c]) + kBinPrior * s_p_global[c]) / denom;
      s_bin_p[c] = v;
      local_sq += v * v;
    }
    const double sq_0 = BlockReduceH(h_red).Sum(local_sq);
    if (tid == 0) s_sq = sq_0;
    __syncthreads();

    const double sq = s_sq;
    const int32_t vlo = s_va_lo[b];
    const int32_t vhi = s_va_hi[b];
    for (int32_t i = vlo + tid; i < vhi; i += kHistBlock) {
      const int32_t cls = cls_sub[hist_idx[va_pos_arr[i]]];
      local_brier_val += 1.0 - 2.0 * s_bin_p[cls] + sq;
      local_brier_null += 1.0 - 2.0 * s_p_global[cls] + sum_pg2;
    }
    __syncthreads();
  }

  const double brier_val = BlockReduceH(h_red).Sum(local_brier_val);
  __syncthreads();
  const double brier_null = BlockReduceH(h_red).Sum(local_brier_null);
  if (tid == 0) {
    s_ret = (brier_null > 1e-12) ? (1.0 - (brier_val / brier_null)) : 0.0;
  }
  __syncthreads();
  return s_ret;
}

__global__ void EvalHist2FoldBatchKernel(const double* __restrict__ sorted_xv,
                                         const int32_t* __restrict__ sorted_pos,
                                         const int32_t* __restrict__ n_valid_arr,
                                         int32_t n_hist,
                                         const int32_t* __restrict__ hist_idx,
                                         const double* __restrict__ y_sub,
                                         const int32_t* __restrict__ cls_sub,
                                         int32_t num_classes,
                                         int is_binary_y,
                                         const int32_t* __restrict__ batch_cids,
                                         int32_t batch_size,
                                         double* __restrict__ out_hist_scores,
                                         uint8_t* __restrict__ out_hist_ok) {
  extern __shared__ double smem_raw[];
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (b >= batch_size) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t cid = batch_cids[b];
  const int32_t nv = n_valid_arr[b];
  if (nv < 128) {
    if (tid == 0) {
      out_hist_scores[cid] = 0.0;
      out_hist_ok[cid] = 0u;
    }
    return;
  }
  const int32_t mid = nv / 2;
  const int32_t n1 = nv - mid;
  const size_t base = static_cast<size_t>(b) * static_cast<size_t>(n_hist);
  const double* h0_xv = sorted_xv + base;
  const int32_t* h0_pos = sorted_pos + base;
  const double* h1_xv = sorted_xv + base + static_cast<size_t>(mid);
  const int32_t* h1_pos = sorted_pos + base + static_cast<size_t>(mid);

  double cv = 0.0;
  if (num_classes <= 1) {
    const double e0 = EvalScalarHistSortedCoopDev(h0_xv, h0_pos, mid, h1_xv, h1_pos, n1, hist_idx, y_sub, is_binary_y != 0);
    const double e1 = EvalScalarHistSortedCoopDev(h1_xv, h1_pos, n1, h0_xv, h0_pos, mid, hist_idx, y_sub, is_binary_y != 0);
    cv = 0.5 * (e0 + e1);
  } else {
    double* s_p_global = smem_raw;
    double* s_bin_p = s_p_global + num_classes;
    int32_t* s_counts = reinterpret_cast<int32_t*>(s_bin_p + num_classes);
    const double e0 = EvalMulticlassHistSortedCoopDev(
        h0_xv, h0_pos, mid, h1_xv, h1_pos, n1, hist_idx, cls_sub, num_classes, s_counts, s_p_global, s_bin_p);
    const double e1 = EvalMulticlassHistSortedCoopDev(
        h1_xv, h1_pos, n1, h0_xv, h0_pos, mid, hist_idx, cls_sub, num_classes, s_counts, s_p_global, s_bin_p);
    cv = 0.5 * (e0 + e1);
  }
  if (tid == 0) {
    out_hist_ok[cid] = 1u;
    out_hist_scores[cid] = (cv > 0.0) ? sqrt(cv < 1.0 ? cv : 1.0) : 0.0;
  }
}

__global__ void EvalHistKFoldBatchKernel(const double* __restrict__ sorted_xv,
                                         const int32_t* __restrict__ sorted_pos,
                                         const int32_t* __restrict__ n_valid_arr,
                                         int32_t n_hist,
                                         const int32_t* __restrict__ hist_idx,
                                         const double* __restrict__ y_sub,
                                         const int32_t* __restrict__ cls_sub,
                                         int32_t num_classes,
                                         int is_binary_y,
                                         const int16_t* __restrict__ sub_folds,
                                         int32_t F,
                                         const int32_t* __restrict__ batch_cids,
                                         int32_t batch_size,
                                         double* __restrict__ scratch_tr_xv,
                                         int32_t* __restrict__ scratch_tr_pos,
                                         double* __restrict__ scratch_va_xv,
                                         int32_t* __restrict__ scratch_va_pos,
                                         double* __restrict__ out_hist_scores,
                                         uint8_t* __restrict__ out_hist_ok) {
  extern __shared__ double smem_raw[];
  const int32_t task = static_cast<int32_t>(blockIdx.x);
  const int32_t total_tasks = batch_size * F;
  if (task >= total_tasks) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  const int32_t b = task / F;
  const int32_t f = task % F;
  const int32_t cid = batch_cids[b];
  const size_t out_i = static_cast<size_t>(cid) * static_cast<size_t>(F) + static_cast<size_t>(f);
  if (tid == 0) {
    out_hist_scores[out_i] = 0.0;
    out_hist_ok[out_i] = 0u;
  }

  const int32_t nv = n_valid_arr[b];
  if (nv < 40) return;

  const size_t base = static_cast<size_t>(b) * static_cast<size_t>(n_hist);
  const size_t tbase = static_cast<size_t>(task) * static_cast<size_t>(n_hist);
  double* tr_xv = scratch_tr_xv + tbase;
  int32_t* tr_pos = scratch_tr_pos + tbase;
  double* va_xv = scratch_va_xv + tbase;
  int32_t* va_pos = scratch_va_pos + tbase;

  // Cooperative order-preserving partition into sorted train/val folds via CUB BlockScan.
  using BlockScanI = cub::BlockScan<int32_t, kHistBlock>;
  __shared__ typename BlockScanI::TempStorage scan_st;
  __shared__ int32_t s_va_tot, s_tr_tot;
  int32_t n_tr = 0;
  int32_t n_va = 0;
  for (int32_t base_i = 0; base_i < nv; base_i += kHistBlock) {
    const int32_t i = base_i + tid;
    const bool in_b = (i < nv);
    int32_t hi = 0;
    double xv = 0.0;
    int32_t is_va = 0;
    int32_t is_tr = 0;
    if (in_b) {
      hi = sorted_pos[base + static_cast<size_t>(i)];
      xv = sorted_xv[base + static_cast<size_t>(i)];
      if (static_cast<int32_t>(sub_folds[hist_idx[hi]]) == f) {
        is_va = 1;
      } else {
        is_tr = 1;
      }
    }
    int32_t va_off = 0;
    int32_t tr_off = 0;
    BlockScanI(scan_st).ExclusiveSum(is_va, va_off);
    __syncthreads();
    BlockScanI(scan_st).ExclusiveSum(is_tr, tr_off);
    if (tid == kHistBlock - 1) {
      s_va_tot = va_off + is_va;
      s_tr_tot = tr_off + is_tr;
    }
    __syncthreads();
    if (is_va != 0) {
      va_xv[n_va + va_off] = xv;
      va_pos[n_va + va_off] = hi;
    } else if (is_tr != 0) {
      tr_xv[n_tr + tr_off] = xv;
      tr_pos[n_tr + tr_off] = hi;
    }
    n_va += s_va_tot;
    n_tr += s_tr_tot;
    __syncthreads();
  }
  if (n_tr < 32 || n_va < 8 || tr_xv[0] == tr_xv[n_tr - 1]) return;

  double r2 = 0.0;
  if (num_classes <= 1) {
    r2 = EvalScalarHistSortedCoopDev(tr_xv, tr_pos, n_tr, va_xv, va_pos, n_va, hist_idx, y_sub, is_binary_y != 0);
  } else {
    double* s_p_global = smem_raw;
    double* s_bin_p = s_p_global + num_classes;
    int32_t* s_counts = reinterpret_cast<int32_t*>(s_bin_p + num_classes);
    r2 = EvalMulticlassHistSortedCoopDev(
        tr_xv, tr_pos, n_tr, va_xv, va_pos, n_va, hist_idx, cls_sub, num_classes, s_counts, s_p_global, s_bin_p);
  }
  if (tid == 0) {
    out_hist_ok[out_i] = 1u;
    out_hist_scores[out_i] = (r2 > 0.0) ? sqrt(r2 < 1.0 ? r2 : 1.0) : 0.0;
  }
}

// ============================================================================
// Part 2: Group-By R^2 Screening Kernels
// ============================================================================

__global__ void MarkFiniteValsKernel(const double* __restrict__ vals, int32_t n, uint8_t* __restrict__ flags) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (i >= n) return;
  flags[i] = isfinite(vals[i]) ? 1u : 0u;
}

__global__ void ComputeSquaredDevKernel(const double* __restrict__ vals, int32_t n, double mu,
                                        double* __restrict__ out_sq) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (i >= n) return;
  const double d = vals[i] - mu;
  out_sq[i] = d * d;
}

__global__ void PackCountAndValKernel(const double* __restrict__ vals, int32_t n, double2* __restrict__ out_pair) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (i >= n) return;
  out_pair[i] = make_double2(1.0, vals[i]);
}

__global__ void ComputeGroupBetweenSSKernel(const double2* __restrict__ grp_pair,
                                            int32_t n_groups,
                                            double mu,
                                            double prior,
                                            double* __restrict__ out_bet) {
  const int32_t g = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (g >= n_groups) return;
  const double gc = grp_pair[g].x;
  const double gs = grp_pair[g].y;
  if (gc >= 3.0) {
    const double gmu = (gs + prior * mu) / (gc + prior);
    const double d = gmu - mu;
    out_bet[g] = gc * d * d;
  } else {
    out_bet[g] = 0.0;
  }
}

// ============================================================================
// Part 3: Full-Dataset Fit & Materialization Kernels
// ============================================================================

template <typename OUT_T>
__global__ void CopyAndInterKernel(const void* __restrict__ raw_data,
                                   int data_type,
                                   int64_t nrow,
                                   int32_t ncol,
                                   int is_row_major,
                                   int copy_orig,
                                   int32_t n_inter,
                                   const int32_t* __restrict__ inter_c0,
                                   const int32_t* __restrict__ inter_c1,
                                   const int32_t* __restrict__ inter_op,
                                   int32_t out_stride,
                                   int32_t inter_col_off,
                                   OUT_T* __restrict__ out_buf) {
  const int64_t r = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                    static_cast<int64_t>(threadIdx.x);
  if (r >= nrow) return;
  OUT_T* dst = out_buf + static_cast<size_t>(r) * static_cast<size_t>(out_stride);
  if (copy_orig != 0) {
    for (int32_t c = 0; c < ncol; ++c) {
      dst[c] = static_cast<OUT_T>(ReadDevMatrixFP(raw_data, data_type, nrow, ncol, is_row_major, r, c));
    }
  }
  for (int32_t k = 0; k < n_inter; ++k) {
    const double a = ReadDevMatrixFP(raw_data, data_type, nrow, ncol, is_row_major, r, inter_c0[k]);
    const double b = ReadDevMatrixFP(raw_data, data_type, nrow, ncol, is_row_major, r, inter_c1[k]);
    dst[inter_col_off + k] =
        static_cast<OUT_T>(CanonicalizeGenValDevFP(EvalInteractionOpDevFP(a, b, inter_op[k])));
  }
}

__global__ void ExtractColDoubleKernel(const void* __restrict__ raw_data,
                                       int data_type,
                                       int64_t nrow,
                                       int32_t ncol,
                                       int is_row_major,
                                       int32_t col,
                                       double* __restrict__ dst) {
  const int64_t r = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                    static_cast<int64_t>(threadIdx.x);
  if (r >= nrow) return;
  dst[r] = ReadDevMatrixFP(raw_data, data_type, nrow, ncol, is_row_major, r, col);
}

__global__ void EncodeGroupKeysKernel(const double* __restrict__ c_col,
                                      int32_t nrow,
                                      const double* __restrict__ edges,
                                      int32_t n_edges,
                                      uint32_t* __restrict__ out_keys,
                                      int32_t* __restrict__ out_rows) {
  const int32_t r = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (r >= nrow) return;
  out_keys[r] = EncodeBinKeyDevFP(c_col[r], edges, n_edges);
  out_rows[r] = r;
}

__global__ void MarkHeadU32Kernel(const uint32_t* __restrict__ sorted_keys, int32_t n, uint32_t* __restrict__ is_head) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (i >= n) return;
  is_head[i] = (i == 0 || sorted_keys[i] != sorted_keys[i - 1]) ? 1u : 0u;
}

__global__ void MarkHeadU64Kernel(const uint64_t* __restrict__ sorted_keys, int32_t n, uint32_t* __restrict__ is_head) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (i >= n) return;
  is_head[i] = (i == 0 || sorted_keys[i] != sorted_keys[i - 1]) ? 1u : 0u;
}

__global__ void DecrementU32Kernel(int32_t n, uint32_t* __restrict__ v) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (i < n) --v[i];
}

__global__ void ScatterUIDAndKeysU32Kernel(const uint32_t* __restrict__ sorted_keys,
                                           const int32_t* __restrict__ sorted_rows,
                                           const uint32_t* __restrict__ is_head,
                                           const uint32_t* __restrict__ incl_uid,
                                           int32_t n,
                                           uint32_t* __restrict__ row_uid,
                                           uint32_t* __restrict__ sorted_uid,
                                           uint32_t* __restrict__ uniq_keys) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (i >= n) return;
  const uint32_t u = incl_uid[i] - 1u;
  sorted_uid[i] = u;
  if (row_uid != nullptr) row_uid[sorted_rows[i]] = u;
  if (is_head[i] != 0u) uniq_keys[u] = sorted_keys[i];
}

/*! \brief Finite value of a row, keyed by its fold (one key without folds). */
struct FoldValueRowFP {
  const double* x_col;
  const uint8_t* row_fold;
  __device__ __forceinline__ bool operator()(int32_t r, int32_t* key, double* v) const {
    *v = x_col[r];
    *key = (row_fold != nullptr) ? static_cast<int32_t>(row_fold[r]) : 0;
    return isfinite(*v);
  }
};

/*! \brief Squared distance of a row to the mean of its fold, or to gmean without folds. */
struct FoldSquareRowFP {
  const double* x_col;
  const uint8_t* row_fold;
  const double* fold_m;
  double gmean;
  int32_t F;
  __device__ __forceinline__ bool operator()(int32_t r, int32_t* key, double* v) const {
    const double xv = x_col[r];
    if (!isfinite(xv)) return false;
    *key = (row_fold != nullptr) ? static_cast<int32_t>(row_fold[r]) : 0;
    if (*key >= F) return false;
    const double d = xv - ((row_fold != nullptr) ? fold_m[*key] : gmean);
    *v = d * d;
    return true;
  }
};

__global__ void GatherFiniteXPairKernel(const int32_t* __restrict__ sorted_rows,
                                        const double* __restrict__ x_col,
                                        int32_t n,
                                        double2* __restrict__ out_pair) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (i >= n) return;
  const double xv = x_col[sorted_rows[i]];
  out_pair[i] = isfinite(xv) ? make_double2(1.0, xv) : make_double2(0.0, 0.0);
}

__global__ void ComputeMeanFromPairKernel(const double2* __restrict__ pair_in, int32_t n, double* __restrict__ out_mean) {
  const int32_t u = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (u >= n) return;
  const double c = pair_in[u].x;
  out_mean[u] = (c > 0.0) ? (pair_in[u].y / c) : 0.0;
}

__global__ void GatherCenteredSqKernel(const int32_t* __restrict__ sorted_rows,
                                       const uint32_t* __restrict__ sorted_id,
                                       const double* __restrict__ x_col,
                                       const double* __restrict__ group_mean,
                                       int32_t n,
                                       double* __restrict__ out_sq) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (i >= n) return;
  const double xv = x_col[sorted_rows[i]];
  if (isfinite(xv)) {
    const double d = xv - group_mean[sorted_id[i]];
    out_sq[i] = d * d;
  } else {
    out_sq[i] = 0.0;
  }
}

__global__ void ComputeFullGBTableKernel(const double2* __restrict__ gc_gx,
                                         const double* __restrict__ gm_k,
                                         const double* __restrict__ gss,
                                         int32_t n_uniq,
                                         double alpha,
                                         double gmean,
                                         double gvar,
                                         double* __restrict__ out_mu,
                                         double* __restrict__ out_sd) {
  const int32_t u = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (u >= n_uniq) return;
  const double gc = gc_gx[u].x;
  const double gv = (gc > 0.0) ? (gss[u] / gc) : 0.0;
  double mu = 0.0;
  double sd = 0.0;
  MixMuSdDevFP(gc, gm_k[u], gv, alpha, gmean, gvar, &mu, &sd);
  out_mu[u] = mu;
  out_sd[u] = sd;
}

template <typename OUT_T>
__device__ __forceinline__ void WriteGB5DevFP(OUT_T* dst, double xv, double mu, double sd) {
  const bool x_fin = isfinite(xv);
  const double z = x_fin ? CanonicalizeGenValDevFP((xv - mu) / (sd + EmbeddedFeaturePool::kZScoreEps)) : nan("");
  const double rdiff = x_fin ? CanonicalizeGenValDevFP(xv - mu) : nan("");
  const double rratio = x_fin ? CanonicalizeGenValDevFP(xv / (fabs(mu) + sd + EmbeddedFeaturePool::kRatioEps)) : nan("");
  dst[0] = static_cast<OUT_T>(CanonicalizeGenValDevFP(mu));
  dst[1] = static_cast<OUT_T>(CanonicalizeGenValDevFP(sd));
  dst[2] = static_cast<OUT_T>(z);
  dst[3] = static_cast<OUT_T>(rdiff);
  dst[4] = static_cast<OUT_T>(rratio);
}

template <typename OUT_T>
__global__ void WriteGBLOOKernel(const int32_t* __restrict__ sorted_rows,
                                 const uint32_t* __restrict__ sorted_uid,
                                 const double* __restrict__ x_col,
                                 const double2* __restrict__ gc_gx,
                                 const double* __restrict__ gm_k_arr,
                                 const double* __restrict__ gss_arr,
                                 double tot_c,
                                 double gmean,
                                 double tot_ss,
                                 double gvar,
                                 double alpha,
                                 int32_t nrow,
                                 int32_t out_stride,
                                 int32_t col_off,
                                 OUT_T* __restrict__ out_buf) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (i >= nrow) return;
  const int32_t r = sorted_rows[i];
  const uint32_t u = sorted_uid[i];
  const double xv = x_col[r];
  const double gc = gc_gx[u].x;
  const double gm_k = gm_k_arr[u];
  const double gss = gss_arr[u];
  const double gv_k = (gc > 0.0) ? (gss / gc) : 0.0;

  double tr_c = gc, tr_m = gm_k, tr_v = gv_k;
  double g_tr_m = gmean, g_tr_v = gvar;
  if (isfinite(xv)) {
    if (gc <= 1.0) {
      tr_c = 0.0;
      tr_m = 0.0;
      tr_v = 0.0;
    } else {
      tr_c = gc - 1.0;
      tr_m = gm_k + (gm_k - xv) / tr_c;
      const double tr_ss = gss - (xv - gm_k) * (xv - tr_m);
      tr_v = (tr_ss > 0.0 ? tr_ss : 0.0) / tr_c;
    }
    if (tot_c <= 1.0) {
      g_tr_m = 0.0;
      g_tr_v = 0.0;
    } else {
      const double g_rem = tot_c - 1.0;
      g_tr_m = gmean + (gmean - xv) / g_rem;
      const double g_rem_ss = tot_ss - (xv - gmean) * (xv - g_tr_m);
      g_tr_v = (g_rem_ss > 0.0 ? g_rem_ss : 0.0) / g_rem;
    }
  }
  double mu = 0.0, sd = 0.0;
  MixMuSdDevFP(tr_c, tr_m, tr_v, alpha, g_tr_m, g_tr_v, &mu, &sd);
  WriteGB5DevFP(out_buf + static_cast<size_t>(r) * static_cast<size_t>(out_stride) + static_cast<size_t>(col_off),
                xv, mu, sd);
}

__global__ void PackUFKeyFPKernel(const uint32_t* __restrict__ row_uid,
                                  const uint8_t* __restrict__ row_fold,
                                  int32_t nrow,
                                  uint64_t* __restrict__ out_keys,
                                  int32_t* __restrict__ out_rows) {
  const int32_t r = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (r >= nrow) return;
  out_keys[r] = (static_cast<uint64_t>(row_uid[r]) << 8) | static_cast<uint64_t>(row_fold[r]);
  out_rows[r] = r;
}

__global__ void ScatterUFMetaFPKernel(const uint64_t* __restrict__ comp_sorted,
                                      const uint32_t* __restrict__ is_head,
                                      const uint32_t* __restrict__ incl_uf,
                                      int32_t nrow,
                                      uint32_t* __restrict__ sorted_uf,
                                      uint32_t* __restrict__ uf_uid,
                                      uint8_t* __restrict__ uf_fold) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (i >= nrow) return;
  const uint32_t m = incl_uf[i] - 1u;
  sorted_uf[i] = m;
  if (is_head[i] != 0u) {
    const uint64_t ck = comp_sorted[i];
    uf_uid[m] = static_cast<uint32_t>(ck >> 8);
    uf_fold[m] = static_cast<uint8_t>(ck & 0xFFu);
  }
}

__global__ void BuildUIDSegBoundsFPKernel(const uint32_t* __restrict__ uf_uid,
                                          int32_t n_uf,
                                          int32_t* __restrict__ seg_lo,
                                          int32_t* __restrict__ seg_hi) {
  const int32_t m = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (m >= n_uf) return;
  const uint32_t u = uf_uid[m];
  if (m == 0 || uf_uid[m - 1] != u) seg_lo[u] = m;
  if (m == n_uf - 1 || uf_uid[m + 1] != u) seg_hi[u] = m + 1;
}

// Prefix + suffix Chan parallel variance merge across active folds of each uid (ZERO subtraction cancellation!).
__global__ void ComputeGBFoldComplementChanKernel(const int32_t* __restrict__ seg_lo,
                                                  const int32_t* __restrict__ seg_hi,
                                                  const uint8_t* __restrict__ uf_fold,
                                                  const double2* __restrict__ uf_cx,
                                                  const double* __restrict__ uf_m,
                                                  const double* __restrict__ uf_ss,
                                                  const double* __restrict__ f_gmean,
                                                  const double* __restrict__ f_gvar,
                                                  double alpha,
                                                  int32_t n_uniq,
                                                  double* __restrict__ tmp_pc,
                                                  double* __restrict__ tmp_pm,
                                                  double* __restrict__ tmp_pss,
                                                  double* __restrict__ out_oof_mu,
                                                  double* __restrict__ out_oof_sd) {
  const int32_t u = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (u >= n_uniq) return;
  const int32_t lo = seg_lo[u];
  const int32_t hi = seg_hi[u];

  // Forward exclusive Chan prefix
  double pc = 0.0, pm = 0.0, pss = 0.0;
  for (int32_t m = lo; m < hi; ++m) {
    tmp_pc[m] = pc;
    tmp_pm[m] = pm;
    tmp_pss[m] = pss;
    const double hc = uf_cx[m].x;
    if (hc > 0.0) {
      const double nc = pc + hc;
      const double delta = uf_m[m] - pm;
      pss += uf_ss[m] + delta * delta * (pc * hc / nc);
      pm += delta * (hc / nc);
      pc = nc;
    }
  }
  // Backward exclusive Chan suffix merged with prefix
  double sc = 0.0, sm = 0.0, sss = 0.0;
  for (int32_t m = hi - 1; m >= lo; --m) {
    double oc = tmp_pc[m];
    double om = tmp_pm[m];
    double oss = tmp_pss[m];
    if (sc > 0.0) {
      if (oc <= 0.0) {
        oc = sc;
        om = sm;
        oss = sss;
      } else {
        const double nc = oc + sc;
        const double delta = sm - om;
        oss += sss + delta * delta * (oc * sc / nc);
        om += delta * (sc / nc);
        oc = nc;
      }
    }
    const double ovar = (oc > 0.0) ? (oss / oc) : 0.0;
    const int32_t fi = static_cast<int32_t>(uf_fold[m]);
    double mu = 0.0, sd = 0.0;
    MixMuSdDevFP(oc, om, ovar, alpha, f_gmean[fi], f_gvar[fi], &mu, &sd);
    out_oof_mu[m] = mu;
    out_oof_sd[m] = sd;

    const double hc = uf_cx[m].x;
    if (hc > 0.0) {
      const double nc = sc + hc;
      const double delta = uf_m[m] - sm;
      sss += uf_ss[m] + delta * delta * (sc * hc / nc);
      sm += delta * (hc / nc);
      sc = nc;
    }
  }
}

template <typename OUT_T>
__global__ void WriteGBFoldOOFKernel(const int32_t* __restrict__ sorted_rows,
                                     const uint32_t* __restrict__ sorted_uf,
                                     const double* __restrict__ x_col,
                                     const double* __restrict__ oof_mu,
                                     const double* __restrict__ oof_sd,
                                     int32_t nrow,
                                     int32_t out_stride,
                                     int32_t col_off,
                                     OUT_T* __restrict__ out_buf) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (i >= nrow) return;
  const int32_t r = sorted_rows[i];
  const uint32_t m = sorted_uf[i];
  WriteGB5DevFP(out_buf + static_cast<size_t>(r) * static_cast<size_t>(out_stride) + static_cast<size_t>(col_off),
                x_col[r], oof_mu[m], oof_sd[m]);
}

// Pseudo-categorical fold-complement kernels (<= 9 bins per fold)
__global__ void MarkPseudoCompFinKernel(const double* __restrict__ c_col,
                                        const uint8_t* __restrict__ row_fold,
                                        uint8_t target_fold,
                                        int32_t nrow,
                                        uint8_t* __restrict__ flags) {
  const int32_t r = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (r >= nrow) return;
  flags[r] = (row_fold[r] != target_fold && isfinite(c_col[r])) ? 1u : 0u;
}

__global__ void ExtractPseudoQuantilesKernel(const double* __restrict__ sorted_fin,
                                             int32_t n_fin,
                                             double* __restrict__ out_q) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    out_q[0] = sorted_fin[0];
    out_q[1] = sorted_fin[n_fin - 1];
    for (int32_t b = 1; b < static_cast<int32_t>(kPseudoBinsDevFP); ++b) {
      const int64_t pos = (static_cast<int64_t>(b) * static_cast<int64_t>(n_fin)) /
                          static_cast<int64_t>(kPseudoBinsDevFP);
      const int32_t idx = (pos >= static_cast<int64_t>(n_fin)) ? (n_fin - 1) : static_cast<int32_t>(pos);
      out_q[1 + b] = sorted_fin[idx];
    }
  }
}

/*!
 * \brief Rows outside target_fold, keyed by their pseudo-categorical bin: the value, or its squared distance to
 * the mean of the bin when bm is given.
 */
struct PseudoBinRowFP {
  const double* c_col;
  const double* x_col;
  const uint8_t* row_fold;
  const double* f_edges;
  const double* bm;
  int32_t n_edges;
  uint8_t target_fold;
  __device__ __forceinline__ bool operator()(int32_t r, int32_t* key, double* v) const {
    if (row_fold[r] == target_fold) return false;
    const double xv = x_col[r];
    if (!isfinite(xv)) return false;
    *key = static_cast<int32_t>(EncodeBinKeyDevFP(c_col[r], f_edges, n_edges));
    const double d = (bm != nullptr) ? (xv - bm[*key]) : 0.0;
    *v = (bm != nullptr) ? d * d : xv;
    return true;
  }
};

template <typename OUT_T>
__global__ void WritePseudoFoldOOFKernel(const double* __restrict__ c_col,
                                         const double* __restrict__ x_col,
                                         const uint8_t* __restrict__ row_fold,
                                         uint8_t target_fold,
                                         int32_t nrow,
                                         const double* __restrict__ f_edges,
                                         int32_t n_edges,
                                         const double* __restrict__ b_mu,
                                         const double* __restrict__ b_sd,
                                         double fallback_mu,
                                         double fallback_sd,
                                         int32_t out_stride,
                                         int32_t col_off,
                                         OUT_T* __restrict__ out_buf) {
  const int32_t r = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (r >= nrow || row_fold[r] != target_fold) return;
  double mu = fallback_mu;
  double sd = fallback_sd;
  if (n_edges > 0) {
    const uint32_t bk = EncodeBinKeyDevFP(c_col[r], f_edges, n_edges);
    mu = b_mu[bk];
    sd = b_sd[bk];
  }
  WriteGB5DevFP(out_buf + static_cast<size_t>(r) * static_cast<size_t>(out_stride) + static_cast<size_t>(col_off),
                x_col[r], mu, sd);
}

// --- Frequency Encoding Kernels ---

__global__ void FillOnesI64Kernel(int32_t n, int64_t* __restrict__ dst) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (i >= n) return;
  dst[i] = 1;
}

__global__ void ComputeFullFreqValsKernel(const int64_t* __restrict__ tot_k,
                                          int32_t n_uniq,
                                          double log_denom_full,
                                          double* __restrict__ out_vals) {
  const int32_t u = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (u >= n_uniq) return;
  out_vals[u] = (log_denom_full > 0.0) ? (log1p(static_cast<double>(tot_k[u])) / log_denom_full) : 0.0;
}

template <typename OUT_T>
__global__ void WriteFreqLOOKernel(const int32_t* __restrict__ sorted_rows,
                                   const uint32_t* __restrict__ sorted_uid,
                                   const int64_t* __restrict__ tot_k,
                                   double log_denom_loo,
                                   int32_t nrow,
                                   int32_t out_stride,
                                   int32_t col_off,
                                   OUT_T* __restrict__ out_buf) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (i >= nrow) return;
  const int32_t r = sorted_rows[i];
  const int64_t tk = tot_k[sorted_uid[i]];
  const int64_t rem_k = (tk > 1) ? (tk - 1) : 0;
  const double v = (log_denom_loo > 0.0) ? (log1p(static_cast<double>(rem_k)) / log_denom_loo) : 0.0;
  out_buf[static_cast<size_t>(r) * static_cast<size_t>(out_stride) + static_cast<size_t>(col_off)] =
      static_cast<OUT_T>(CanonicalizeGenValDevFP(v));
}

template <typename OUT_T>
__global__ void WriteFreqFoldOOFKernel(const int32_t* __restrict__ sorted_rows,
                                       const uint32_t* __restrict__ sorted_uf,
                                       const uint32_t* __restrict__ uf_uid,
                                       const uint8_t* __restrict__ uf_fold,
                                       const int64_t* __restrict__ tot_k,
                                       const int64_t* __restrict__ uf_cnt,
                                       const int64_t* __restrict__ fold_sizes,
                                       int64_t nrow_i64,
                                       int32_t nrow,
                                       int32_t out_stride,
                                       int32_t col_off,
                                       OUT_T* __restrict__ out_buf) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (i >= nrow) return;
  const int32_t r = sorted_rows[i];
  const uint32_t m = sorted_uf[i];
  const uint32_t u = uf_uid[m];
  const int32_t fi = static_cast<int32_t>(uf_fold[m]);
  const int64_t rem_k = (tot_k[u] > uf_cnt[m]) ? (tot_k[u] - uf_cnt[m]) : 0;
  const int64_t rem_n_raw = nrow_i64 - fold_sizes[fi];
  const int64_t rem_n = (rem_n_raw > 1) ? rem_n_raw : 1;
  const double v = log1p(static_cast<double>(rem_k)) / log1p(static_cast<double>(rem_n));
  out_buf[static_cast<size_t>(r) * static_cast<size_t>(out_stride) + static_cast<size_t>(col_off)] =
      static_cast<OUT_T>(CanonicalizeGenValDevFP(v));
}

// --- Row-Wise Summary Parameter Fitting & Output Kernels ---

__global__ void FitRowBinIDFKernel(const void* __restrict__ raw_data,
                                   int data_type,
                                   int64_t nrow,
                                   int32_t ncol,
                                   int is_row_major,
                                   const int32_t* __restrict__ bin_cols,
                                   int32_t nb,
                                   const uint8_t* __restrict__ row_fold,
                                   int32_t F,
                                   double* __restrict__ out_full_idf,
                                   double* __restrict__ out_fold_idf) {
  extern __shared__ int32_t smem_i32[];
  int32_t* f_fin = smem_i32;
  int32_t* f_pos = smem_i32 + F;

  const int32_t j = static_cast<int32_t>(blockIdx.x);
  if (j >= nb) return;
  const int32_t col = bin_cols[j];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  if (row_fold != nullptr) {
    for (int32_t f = tid; f < F; f += blockDim.x) {
      f_fin[f] = 0;
      f_pos[f] = 0;
    }
  }
  __syncthreads();

  int32_t local_fin = 0;
  int32_t local_pos = 0;
  for (int64_t i = tid; i < nrow; i += blockDim.x) {
    const double x = ReadDevMatrixFP(raw_data, data_type, nrow, ncol, is_row_major, i, col);
    if (isfinite(x)) {
      ++local_fin;
      const bool is_p = (x > 0.5);
      if (is_p) ++local_pos;
      if (row_fold != nullptr) {
        const int32_t fi = static_cast<int32_t>(row_fold[i]);
        atomicAdd(&f_fin[fi], 1);
        if (is_p) atomicAdd(&f_pos[fi], 1);
      }
    }
  }
  __syncthreads();

  using BlockReduceI = cub::BlockReduce<int32_t, kFPBlock>;
  __shared__ typename BlockReduceI::TempStorage temp_st;
  __shared__ int32_t s_fin_tot;
  __shared__ int32_t s_pos_tot;
  const int32_t fin_tot_0 = BlockReduceI(temp_st).Sum(local_fin);
  __syncthreads();
  const int32_t pos_tot_0 = BlockReduceI(temp_st).Sum(local_pos);
  if (tid == 0) {
    s_fin_tot = fin_tot_0;
    s_pos_tot = pos_tot_0;
    const double p_full = (static_cast<double>(pos_tot_0) + 1.0) / (static_cast<double>(fin_tot_0) + 2.0);
    const double idf = -log(p_full);
    out_full_idf[j] = (idf > 0.0) ? idf : 0.0;
  }
  __syncthreads();
  const int32_t fin_tot = s_fin_tot;
  const int32_t pos_tot = s_pos_tot;
  if (row_fold != nullptr) {
    for (int32_t fi = tid; fi < F; fi += blockDim.x) {
      const int32_t rf = (fin_tot > f_fin[fi]) ? (fin_tot - f_fin[fi]) : 0;
      const int32_t rp = (pos_tot > f_pos[fi]) ? (pos_tot - f_pos[fi]) : 0;
      const double pf = (static_cast<double>(rp) + 1.0) / (static_cast<double>(rf) + 2.0);
      const double idf = -log(pf);
      out_fold_idf[static_cast<size_t>(fi) * static_cast<size_t>(nb) + static_cast<size_t>(j)] =
          (idf > 0.0) ? idf : 0.0;
    }
  }
}

__global__ void FitRowNumStatsKernel(const void* __restrict__ raw_data,
                                     int data_type,
                                     int64_t nrow,
                                     int32_t ncol,
                                     int is_row_major,
                                     const int32_t* __restrict__ num_cols,
                                     int32_t nn,
                                     const uint8_t* __restrict__ row_fold,
                                     int32_t F,
                                     double* __restrict__ out_full_mean,
                                     double* __restrict__ out_full_inv_sd,
                                     double* __restrict__ out_fold_mean,
                                     double* __restrict__ out_fold_inv_sd) {
  extern __shared__ double smem_raw[];
  double* fc = smem_raw;
  double* fm = fc + F;
  double* fss = fm + F;

  const int32_t j = static_cast<int32_t>(blockIdx.x);
  if (j >= nn) return;
  const int32_t col = num_cols[j];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  using BlockReduceW = cub::BlockReduce<WelfordStatFP, kFPBlock>;
  using BlockReduceI64 = cub::BlockReduce<int64_t, kFPBlock>;
  __shared__ union {
    typename BlockReduceW::TempStorage w_st;
    typename BlockReduceI64::TempStorage i64_st;
  } temp_st;
  __shared__ double s_xref;
  __shared__ int32_t s_has_ref;

  // Locate first finite row index to obtain an exact shift reference x_ref (matches CPU shift-Welford).
  int64_t local_first = nrow;
  for (int64_t i = tid; i < nrow; i += blockDim.x) {
    const double raw_x = ReadDevMatrixFP(raw_data, data_type, nrow, ncol, is_row_major, i, col);
    if (isfinite(raw_x)) {
      local_first = i;
      break;
    }
  }
  const int64_t first_idx = BlockReduceI64(temp_st.i64_st).Reduce(local_first, Int64MinFP{});
  if (tid == 0) {
    if (first_idx < nrow) {
      s_has_ref = 1;
      s_xref = ClampAbsDevFP(ReadDevMatrixFP(raw_data, data_type, nrow, ncol, is_row_major, first_idx, col));
    } else {
      s_has_ref = 0;
      s_xref = 0.0;
    }
  }
  __syncthreads();

  const bool has_ref = (s_has_ref != 0);
  const double x_ref = s_xref;

  if (row_fold == nullptr) {
    // Single-pass deterministic shifted Welford + Chan parallel merge (zero cancellation even at 1e14 +- 1).
    WelfordStatFP st{0.0, 0.0, 0.0};
    if (has_ref) {
      for (int64_t i = tid; i < nrow; i += blockDim.x) {
        const double raw_x = ReadDevMatrixFP(raw_data, data_type, nrow, ncol, is_row_major, i, col);
        if (isfinite(raw_x)) {
          const double dx = ClampAbsDevFP(raw_x) - x_ref;
          st.c += 1.0;
          const double delta = dx - st.m;
          st.m += delta / st.c;
          st.m2 += delta * (dx - st.m);
        }
      }
    }
    const WelfordStatFP g = BlockReduceW(temp_st.w_st).Reduce(st, ChanMergeFP{});
    if (tid == 0) {
      const double mu_full = (g.c > 0.0 && isfinite(g.m)) ? (x_ref + g.m) : 0.0;
      const double sd_full = (g.c > 0.0 && isfinite(g.m2))
                                 ? sqrt((g.m2 / g.c) > 0.0 ? (g.m2 / g.c) : 0.0)
                                 : 0.0;
      const double inv_sd = 1.0 / (sd_full + EmbeddedFeaturePool::kZScoreEps);
      out_full_mean[j] = isfinite(mu_full) ? mu_full : 0.0;
      out_full_inv_sd[j] = (isfinite(inv_sd) && inv_sd > 0.0) ? inv_sd : 1.0;
    }
    return;
  }

  // Per-fold deterministic shifted Welford + Chan parallel merge in chunks of 4 folds.
  constexpr int32_t kFChunk = 4;
  for (int32_t f0 = 0; f0 < F; f0 += kFChunk) {
    const int32_t f_cnt = ((F - f0) < kFChunk) ? (F - f0) : kFChunk;
    WelfordStatFP fst[kFChunk];
    for (int32_t k = 0; k < f_cnt; ++k) fst[k] = WelfordStatFP{0.0, 0.0, 0.0};
    if (has_ref) {
      for (int64_t i = tid; i < nrow; i += blockDim.x) {
        const int32_t fi = static_cast<int32_t>(row_fold[i]);
        if (fi >= f0 && fi < f0 + f_cnt) {
          const double raw_x = ReadDevMatrixFP(raw_data, data_type, nrow, ncol, is_row_major, i, col);
          if (isfinite(raw_x)) {
            const double dx = ClampAbsDevFP(raw_x) - x_ref;
            WelfordStatFP& s = fst[fi - f0];
            s.c += 1.0;
            const double delta = dx - s.m;
            s.m += delta / s.c;
            s.m2 += delta * (dx - s.m);
          }
        }
      }
    }
    for (int32_t k = 0; k < f_cnt; ++k) {
      const WelfordStatFP gf = BlockReduceW(temp_st.w_st).Reduce(fst[k], ChanMergeFP{});
      __syncthreads();
      if (tid == 0) {
        fc[f0 + k] = gf.c;
        fm[f0 + k] = gf.m;
        fss[f0 + k] = gf.m2;
      }
    }
  }
  __syncthreads();

  if (tid == 0) {
    WelfordStatFP all{0.0, 0.0, 0.0};
    ChanMergeFP merge;
    for (int32_t h = 0; h < F; ++h) {
      all = merge(all, WelfordStatFP{fc[h], fm[h], fss[h]});
    }
    const double mu_full = (all.c > 0.0 && isfinite(all.m)) ? (x_ref + all.m) : 0.0;
    const double sd_full = (all.c > 0.0 && isfinite(all.m2))
                               ? sqrt((all.m2 / all.c) > 0.0 ? (all.m2 / all.c) : 0.0)
                               : 0.0;
    const double inv_sd = 1.0 / (sd_full + EmbeddedFeaturePool::kZScoreEps);
    out_full_mean[j] = isfinite(mu_full) ? mu_full : 0.0;
    out_full_inv_sd[j] = (isfinite(inv_sd) && inv_sd > 0.0) ? inv_sd : 1.0;
  }

  for (int32_t fi = tid; fi < F; fi += blockDim.x) {
    WelfordStatFP comp{0.0, 0.0, 0.0};
    ChanMergeFP merge;
    for (int32_t h = 0; h < F; ++h) {
      if (h == fi) continue;
      comp = merge(comp, WelfordStatFP{fc[h], fm[h], fss[h]});
    }
    const double om = (comp.c > 0.0 && isfinite(comp.m)) ? (x_ref + comp.m) : 0.0;
    const double osd = (comp.c > 0.0 && isfinite(comp.m2))
                           ? sqrt((comp.m2 / comp.c) > 0.0 ? (comp.m2 / comp.c) : 0.0)
                           : 0.0;
    const double oinv = 1.0 / (osd + EmbeddedFeaturePool::kZScoreEps);
    const size_t idx = static_cast<size_t>(fi) * static_cast<size_t>(nn) + static_cast<size_t>(j);
    out_fold_mean[idx] = isfinite(om) ? om : 0.0;
    out_fold_inv_sd[idx] = (isfinite(oinv) && oinv > 0.0) ? oinv : 1.0;
  }
}

template <typename OUT_T>
__global__ void WriteRowStatsKernel(const void* __restrict__ raw_data,
                                    int data_type,
                                    int64_t nrow,
                                    int32_t ncol,
                                    int is_row_major,
                                    const uint8_t* __restrict__ row_fold,
                                    const int32_t* __restrict__ bin_cols,
                                    int32_t nb,
                                    const double* __restrict__ full_bin_idf,
                                    const double* __restrict__ fold_bin_idf,
                                    const int32_t* __restrict__ num_cols,
                                    int32_t nn,
                                    const double* __restrict__ full_num_mean,
                                    const double* __restrict__ full_num_inv_sd,
                                    const double* __restrict__ fold_num_mean,
                                    const double* __restrict__ fold_num_inv_sd,
                                    int32_t out_stride,
                                    int32_t col_off,
                                    OUT_T* __restrict__ out_buf) {
  const int64_t r = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                    static_cast<int64_t>(threadIdx.x);
  if (r >= nrow) return;
  const int32_t fi = (row_fold != nullptr) ? static_cast<int32_t>(row_fold[r]) : -1;
  OUT_T* dst = out_buf + static_cast<size_t>(r) * static_cast<size_t>(out_stride) + static_cast<size_t>(col_off);
  int32_t pos = 0;

  if (nb > 0) {
    const double* idf_vec = (row_fold != nullptr)
                                ? (fold_bin_idf + static_cast<size_t>(fi) * static_cast<size_t>(nb))
                                : full_bin_idf;
    int32_t n_fin = 0;
    int32_t n_pos = 0;
    double idf_sum = 0.0;
    double idf_max = 0.0;
    for (int32_t j = 0; j < nb; ++j) {
      const double x = ReadDevMatrixFP(raw_data, data_type, nrow, ncol, is_row_major, r, bin_cols[j]);
      if (isfinite(x)) {
        ++n_fin;
        if (x > 0.5) {
          ++n_pos;
          const double w = idf_vec[j];
          idf_sum += w;
          if (w > idf_max) idf_max = w;
        }
      }
    }
    if (n_fin > 0) {
      dst[pos++] = static_cast<OUT_T>(CanonicalizeGenValDevFP(static_cast<double>(n_pos)));
      dst[pos++] = static_cast<OUT_T>(CanonicalizeGenValDevFP(static_cast<double>(n_pos) / static_cast<double>(n_fin)));
      dst[pos++] = static_cast<OUT_T>(CanonicalizeGenValDevFP(idf_sum));
      dst[pos++] = static_cast<OUT_T>(CanonicalizeGenValDevFP(idf_max));
    } else {
      const OUT_T qnan = static_cast<OUT_T>(nan(""));
      for (int32_t k = 0; k < EmbeddedFeaturePool::kRowBinFeatures; ++k) dst[pos++] = qnan;
    }
  }
  if (nn > 0) {
    const double* mu_vec = (row_fold != nullptr)
                               ? (fold_num_mean + static_cast<size_t>(fi) * static_cast<size_t>(nn))
                               : full_num_mean;
    const double* isd_vec = (row_fold != nullptr)
                                ? (fold_num_inv_sd + static_cast<size_t>(fi) * static_cast<size_t>(nn))
                                : full_num_inv_sd;
    int32_t n_fin = 0;
    int32_t n_nz = 0;
    double mean = 0.0;
    double m2 = 0.0;
    double sum_sq = 0.0;
    double z_min = CUDART_INF;
    double z_max = -CUDART_INF;
    for (int32_t j = 0; j < nn; ++j) {
      const double x = ReadDevMatrixFP(raw_data, data_type, nrow, ncol, is_row_major, r, num_cols[j]);
      if (isfinite(x)) {
        if (x != 0.0) ++n_nz;
        double z = (x - mu_vec[j]) * isd_vec[j];
        if (z > EmbeddedFeaturePool::kRowZClamp) z = EmbeddedFeaturePool::kRowZClamp;
        if (z < -EmbeddedFeaturePool::kRowZClamp) z = -EmbeddedFeaturePool::kRowZClamp;
        ++n_fin;
        const double delta = z - mean;
        mean += delta / static_cast<double>(n_fin);
        m2 += delta * (z - mean);
        sum_sq += z * z;
        if (z < z_min) z_min = z;
        if (z > z_max) z_max = z;
      }
    }
    if (n_fin > 0) {
      const double dn = static_cast<double>(n_fin);
      dst[pos++] = static_cast<OUT_T>(CanonicalizeGenValDevFP(mean));
      dst[pos++] = static_cast<OUT_T>(CanonicalizeGenValDevFP(sqrt((m2 / dn) > 0.0 ? (m2 / dn) : 0.0)));
      dst[pos++] = static_cast<OUT_T>(CanonicalizeGenValDevFP(z_min));
      dst[pos++] = static_cast<OUT_T>(CanonicalizeGenValDevFP(z_max));
      dst[pos++] = static_cast<OUT_T>(CanonicalizeGenValDevFP(sqrt((sum_sq / dn) > 0.0 ? (sum_sq / dn) : 0.0)));
      dst[pos++] = static_cast<OUT_T>(CanonicalizeGenValDevFP(static_cast<double>(n_nz) / dn));
    } else {
      const OUT_T qnan = static_cast<OUT_T>(nan(""));
      for (int32_t k = 0; k < EmbeddedFeaturePool::kRowNumFeatures; ++k) dst[pos++] = qnan;
    }
  }
}

template <typename OUT_T>
__global__ void WriteSparseSVDKernel(const void* __restrict__ raw_data,
                                     int data_type,
                                     int64_t nrow,
                                     int32_t ncol,
                                     int is_row_major,
                                     int32_t svd_rank,
                                     const int32_t* __restrict__ svd_na_cols,
                                     int32_t n_na,
                                     const int32_t* __restrict__ svd_bin_cols,
                                     int32_t n_bin,
                                     const int32_t* __restrict__ svd_cat_cols,
                                     int32_t n_sc,
                                     const int64_t* __restrict__ svd_cat_offsets,
                                     const uint32_t* __restrict__ svd_cat_keys,
                                     const int32_t* __restrict__ svd_cat_term_ids,
                                     const double* __restrict__ svd_weights,
                                     const double* __restrict__ svd_V,
                                     int32_t out_stride,
                                     int32_t col_off,
                                     OUT_T* __restrict__ out_buf) {
  const int64_t r = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                    static_cast<int64_t>(threadIdx.x);
  if (r >= nrow) return;
  double acc[EmbeddedFeaturePool::kMaxSVDRank];
  for (int32_t k = 0; k < svd_rank; ++k) acc[k] = 0.0;
  double norm_sq = 0.0;

  for (int32_t j = 0; j < n_na; ++j) {
    const double x = ReadDevMatrixFP(raw_data, data_type, nrow, ncol, is_row_major, r, svd_na_cols[j]);
    if (!isfinite(x)) {
      const double w = svd_weights[j];
      norm_sq += w * w;
      const double* vr = svd_V + static_cast<size_t>(j) * static_cast<size_t>(svd_rank);
      for (int32_t k = 0; k < svd_rank; ++k) acc[k] += w * vr[k];
    }
  }
  for (int32_t j = 0; j < n_bin; ++j) {
    const double x = ReadDevMatrixFP(raw_data, data_type, nrow, ncol, is_row_major, r, svd_bin_cols[j]);
    if (isfinite(x) && x > 0.5) {
      const int32_t tid = n_na + j;
      const double w = svd_weights[tid];
      norm_sq += w * w;
      const double* vr = svd_V + static_cast<size_t>(tid) * static_cast<size_t>(svd_rank);
      for (int32_t k = 0; k < svd_rank; ++k) acc[k] += w * vr[k];
    }
  }
  for (int32_t ci = 0; ci < n_sc; ++ci) {
    const double x = ReadDevMatrixFP(raw_data, data_type, nrow, ncol, is_row_major, r, svd_cat_cols[ci]);
    const uint32_t key = EncodeCatCodeDevFP(x);
    int64_t lo = svd_cat_offsets[ci];
    int64_t hi = svd_cat_offsets[ci + 1];
    while (lo < hi) {
      const int64_t mid = lo + ((hi - lo) >> 1);
      if (svd_cat_keys[mid] < key) lo = mid + 1;
      else hi = mid;
    }
    if (lo < svd_cat_offsets[ci + 1] && svd_cat_keys[lo] == key) {
      const int32_t tid = svd_cat_term_ids[lo];
      const double w = svd_weights[tid];
      norm_sq += w * w;
      const double* vr = svd_V + static_cast<size_t>(tid) * static_cast<size_t>(svd_rank);
      for (int32_t k = 0; k < svd_rank; ++k) acc[k] += w * vr[k];
    }
  }
  const double inv_n = (norm_sq > 0.0) ? (1.0 / sqrt(norm_sq)) : 0.0;
  OUT_T* dst = out_buf + static_cast<size_t>(r) * static_cast<size_t>(out_stride) + static_cast<size_t>(col_off);
  for (int32_t k = 0; k < svd_rank; ++k) {
    dst[k] = static_cast<OUT_T>(CanonicalizeGenValDevFP(acc[k] * inv_n));
  }
}

template <typename OUT_T>
void CopyColsToHostFP(const OUT_T* h_stage,
                      int64_t nrow,
                      int32_t stage_width,
                      int32_t out_width,
                      int32_t col_dst_off,
                      int nthreads,
                      void* dst_void) {
  OUT_T* dst = reinterpret_cast<OUT_T*>(dst_void);
  const int cp_threads = (nrow >= 2048) ? nthreads : 1;
  (void)cp_threads;
  #pragma omp parallel for num_threads(cp_threads) schedule(static)
  for (int64_t r = 0; r < nrow; ++r) {
    std::memcpy(
        dst + static_cast<size_t>(r) * static_cast<size_t>(out_width) + static_cast<size_t>(col_dst_off),
        h_stage + static_cast<size_t>(r) * static_cast<size_t>(stage_width),
        static_cast<size_t>(stage_width) * sizeof(OUT_T));
  }
}

inline void CopyRawToHostFP(const void* data,
                            int data_type,
                            int64_t nrow,
                            int32_t ncol,
                            int is_row_major,
                            int out_dtype,
                            int32_t out_width,
                            int nthreads,
                            void* dst_void) {
  const int cp_threads = (nrow >= 2048) ? nthreads : 1;
  (void)cp_threads;
  const bool in_f32 = (data_type == C_API_DTYPE_FLOAT32);
  const bool out_f64 = (out_dtype == C_API_DTYPE_FLOAT64);
  #pragma omp parallel for num_threads(cp_threads) schedule(static)
  for (int64_t r = 0; r < nrow; ++r) {
    const size_t dst_row = static_cast<size_t>(r) * static_cast<size_t>(out_width);
    for (int32_t c = 0; c < ncol; ++c) {
      const size_t src_idx = (is_row_major != 0)
                                 ? (static_cast<size_t>(r) * static_cast<size_t>(ncol) + static_cast<size_t>(c))
                                 : (static_cast<size_t>(c) * static_cast<size_t>(nrow) + static_cast<size_t>(r));
      const double v = in_f32 ? static_cast<double>(reinterpret_cast<const float*>(data)[src_idx])
                              : reinterpret_cast<const double*>(data)[src_idx];
      if (!out_f64) {
        reinterpret_cast<float*>(dst_void)[dst_row + static_cast<size_t>(c)] = static_cast<float>(v);
      } else {
        reinterpret_cast<double*>(dst_void)[dst_row + static_cast<size_t>(c)] = v;
      }
    }
  }
}

}  // namespace

void ValidateFeaturePoolCUDADevice(int gpu_device_id) {
  int dev_count = 0;
  CUDASUCCESS_OR_FATAL(cudaGetDeviceCount(&dev_count));
  const int dev = (gpu_device_id >= 0) ? gpu_device_id : 0;
  if (dev_count <= 0 || dev >= dev_count) {
    Log::Fatal("GPU FeaturePool fit: invalid gpu_device_id %d (available CUDA devices: %d).", dev, dev_count);
  }
  ScopedFPDeviceGuard guard(dev);
}

void ScreenFeaturePoolInteractionsCUDA(
    const std::vector<std::vector<double>>& top_sub,
    const std::vector<double>& y_sub,
    const std::vector<int32_t>& cls_sub,
    int32_t num_classes,
    bool is_binary_y,
    const std::vector<int64_t>& eval_idx,
    const std::vector<int64_t>& hist_idx,
    bool use_nested_folds,
    const std::vector<int16_t>& sub_folds,
    int F,
    uint64_t split_seed,
    const std::vector<FPInterCandGPU>& cands,
    int gpu_device_id,
    std::vector<uint8_t>* out_valid,
    std::vector<double>* out_lin_scores,
    std::vector<uint8_t>* out_lin_ok,
    std::vector<double>* out_hist_scores,
    std::vector<uint8_t>* out_hist_ok) {
  const int32_t n_cands = static_cast<int32_t>(cands.size());
  const int32_t n_folds = use_nested_folds ? F : 1;
  out_valid->assign(static_cast<size_t>(n_cands), 0u);
  out_lin_scores->assign(static_cast<size_t>(n_cands) * static_cast<size_t>(n_folds), 0.0);
  out_lin_ok->assign(static_cast<size_t>(n_cands) * static_cast<size_t>(n_folds), 0u);
  if (out_hist_scores != nullptr) {
    out_hist_scores->assign(static_cast<size_t>(n_cands) * static_cast<size_t>(n_folds), 0.0);
  }
  if (out_hist_ok != nullptr) {
    out_hist_ok->assign(static_cast<size_t>(n_cands) * static_cast<size_t>(n_folds), 0u);
  }
  if (n_cands == 0 || top_sub.empty() || top_sub[0].empty()) {
    return;
  }
  const int32_t m_top = static_cast<int32_t>(top_sub.size());
  const int32_t n_sub = static_cast<int32_t>(top_sub[0].size());
  const int32_t n_eval = eval_idx.empty() ? n_sub : static_cast<int32_t>(eval_idx.size());

  const int dev = (gpu_device_id >= 0) ? gpu_device_id : 0;
  ScopedFPDeviceGuard guard(dev);

  // Upload top_sub [m_top * n_sub] contiguous column-major by top feature.
  CUDAVector<double> d_top_sub(static_cast<size_t>(m_top) * static_cast<size_t>(n_sub));
  for (int32_t k = 0; k < m_top; ++k) {
    CopyFromHostToCUDADevice<double>(
        d_top_sub.RawData() + static_cast<size_t>(k) * static_cast<size_t>(n_sub),
        top_sub[static_cast<size_t>(k)].data(), static_cast<size_t>(n_sub), __FILE__, __LINE__);
  }

  CUDAVector<double> d_y_sub;
  CUDAVector<int32_t> d_cls_sub;
  if (num_classes <= 1) {
    d_y_sub.InitFromHostVector(y_sub);
  } else {
    d_cls_sub.InitFromHostVector(cls_sub);
  }

  CUDAVector<int32_t> d_eval_idx;
  if (!eval_idx.empty()) {
    std::vector<int32_t> h_eval_i32(eval_idx.size());
    for (size_t i = 0; i < eval_idx.size(); ++i) h_eval_i32[i] = static_cast<int32_t>(eval_idx[i]);
    d_eval_idx.InitFromHostVector(h_eval_i32);
  }

  CUDAVector<int16_t> d_sub_folds;
  if (use_nested_folds) {
    d_sub_folds.InitFromHostVector(sub_folds);
  }

  // Rows in the order of their (fold, class) slot, for the per-slot sums of the multiclass kernels.
  CUDAVector<int32_t> d_slot_rows, d_slot_of;
  if (num_classes > 1 && (use_nested_folds || num_classes > 32)) {
    CUDAVector<int32_t> d_rows_in(static_cast<size_t>(n_eval)), d_slot_in(static_cast<size_t>(n_eval));
    d_slot_rows.Resize(static_cast<size_t>(n_eval));
    d_slot_of.Resize(static_cast<size_t>(n_eval));
    FillRowSlotsKernel<<<DivUpFP(n_eval), kFPBlock>>>(
        eval_idx.empty() ? nullptr : d_eval_idx.RawDataReadOnly(), n_eval, d_cls_sub.RawDataReadOnly(), num_classes,
        use_nested_folds ? d_sub_folds.RawDataReadOnly() : nullptr, n_folds, d_slot_in.RawData(), d_rows_in.RawData());
    size_t temp_bytes = 0;
    CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortPairs(
        nullptr, temp_bytes, d_slot_in.RawDataReadOnly(), d_slot_of.RawData(),
        d_rows_in.RawDataReadOnly(), d_slot_rows.RawData(), n_eval));
    CUDAVector<uint8_t> d_sort_temp(std::max<size_t>(temp_bytes, 16u));
    CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortPairs(
        d_sort_temp.RawData(), temp_bytes, d_slot_in.RawDataReadOnly(), d_slot_of.RawData(),
        d_rows_in.RawDataReadOnly(), d_slot_rows.RawData(), n_eval));
  }

  CUDAVector<FPInterCandGPU> d_cands;
  d_cands.InitFromHostVector(cands);

  CUDAVector<uint8_t> d_valid(static_cast<size_t>(n_cands));
  CUDAVector<double> d_lin_scores(static_cast<size_t>(n_cands) * static_cast<size_t>(n_folds));
  CUDAVector<uint8_t> d_lin_ok(static_cast<size_t>(n_cands) * static_cast<size_t>(n_folds));

  // 1) Launch GPU Linear Screening Kernel.
  if (!use_nested_folds) {
    if (num_classes <= 1) {
      ScreenInterLinearScalarKernel<<<n_cands, kFPBlock>>>(
          d_top_sub.RawDataReadOnly(), n_sub, d_y_sub.RawDataReadOnly(),
          eval_idx.empty() ? nullptr : d_eval_idx.RawDataReadOnly(), n_eval,
          d_cands.RawDataReadOnly(), n_cands,
          d_valid.RawData(), d_lin_scores.RawData(), d_lin_ok.RawData());
    } else {
      const size_t smem = static_cast<size_t>(num_classes) * (sizeof(double) + sizeof(int32_t));
      ScreenInterLinearMulticlassKernel<<<n_cands, kFPBlock, smem>>>(
          d_top_sub.RawDataReadOnly(), n_sub, d_cls_sub.RawDataReadOnly(), num_classes,
          eval_idx.empty() ? nullptr : d_eval_idx.RawDataReadOnly(), n_eval,
          d_slot_rows.Size() > 0 ? d_slot_rows.RawDataReadOnly() : nullptr,
          d_slot_of.Size() > 0 ? d_slot_of.RawDataReadOnly() : nullptr,
          d_cands.RawDataReadOnly(), n_cands,
          d_valid.RawData(), d_lin_scores.RawData(), d_lin_ok.RawData());
    }
  } else {
    if (num_classes <= 1) {
      const size_t smem = static_cast<size_t>(F) * (9u * sizeof(double) + sizeof(int32_t) + sizeof(uint8_t));
      ScreenInterLinearKFoldScalarKernel<<<n_cands, kFPBlock, smem>>>(
          d_top_sub.RawDataReadOnly(), n_sub, d_y_sub.RawDataReadOnly(),
          eval_idx.empty() ? nullptr : d_eval_idx.RawDataReadOnly(), n_eval,
          d_sub_folds.RawDataReadOnly(), F, d_cands.RawDataReadOnly(), n_cands,
          d_valid.RawData(), d_lin_scores.RawData(), d_lin_ok.RawData());
    } else {
      const size_t FC = static_cast<size_t>(F) * static_cast<size_t>(num_classes);
      const size_t per_cand_bytes = FC * (2u * sizeof(double) + sizeof(int32_t));
      const int32_t batch = std::max<int32_t>(
          1, std::min<int32_t>(n_cands, static_cast<int32_t>((size_t(64) << 20) / std::max<size_t>(per_cand_bytes, 1u))));
      CUDAVector<double> d_ws_fc_mx(static_cast<size_t>(batch) * FC);
      CUDAVector<double> d_ws_tr_mu_c(static_cast<size_t>(batch) * FC);
      CUDAVector<int32_t> d_ws_fc_n(static_cast<size_t>(batch) * FC);
      const size_t smem = static_cast<size_t>(F) * (4u * sizeof(double) + sizeof(int32_t) + sizeof(uint8_t));
      for (int32_t c0 = 0; c0 < n_cands; c0 += batch) {
        const int32_t cur = std::min<int32_t>(batch, n_cands - c0);
        ScreenInterLinearKFoldMulticlassKernel<<<cur, kFPBlock, smem>>>(
            d_top_sub.RawDataReadOnly(), n_sub, num_classes,
            d_slot_rows.RawDataReadOnly(), d_slot_of.RawDataReadOnly(), n_eval, F,
            d_cands.RawDataReadOnly(), n_cands, c0,
            d_ws_fc_mx.RawData(), d_ws_tr_mu_c.RawData(), d_ws_fc_n.RawData(),
            d_valid.RawData(), d_lin_scores.RawData(), d_lin_ok.RawData());
      }
    }
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  CopyFromCUDADeviceToHost<uint8_t>(out_valid->data(), d_valid.RawDataReadOnly(),
                                    static_cast<size_t>(n_cands), __FILE__, __LINE__);
  CopyFromCUDADeviceToHost<double>(out_lin_scores->data(), d_lin_scores.RawDataReadOnly(),
                                   out_lin_scores->size(), __FILE__, __LINE__);
  CopyFromCUDADeviceToHost<uint8_t>(out_lin_ok->data(), d_lin_ok.RawDataReadOnly(),
                                    out_lin_ok->size(), __FILE__, __LINE__);

  // 2) Optional 16-bin Histogram CV Screening on GPU (batched CUB DeviceSegmentedRadixSort).
  if (hist_idx.empty() || out_hist_scores == nullptr || out_hist_ok == nullptr) {
    return;
  }
  const int32_t n_hist = static_cast<int32_t>(hist_idx.size());
  const int32_t min_req = use_nested_folds ? 40 : 128;
  if (n_hist < min_req) {
    return;
  }

  std::vector<int32_t> valid_cids;
  valid_cids.reserve(static_cast<size_t>(n_cands));
  for (int32_t c = 0; c < n_cands; ++c) {
    if ((*out_valid)[static_cast<size_t>(c)] != 0u) {
      valid_cids.push_back(c);
    }
  }
  if (valid_cids.empty()) {
    return;
  }

  std::vector<int32_t> h_hist_i32(static_cast<size_t>(n_hist));
  for (int32_t i = 0; i < n_hist; ++i) h_hist_i32[static_cast<size_t>(i)] = static_cast<int32_t>(hist_idx[static_cast<size_t>(i)]);
  CUDAVector<int32_t> d_hist_idx;
  d_hist_idx.InitFromHostVector(h_hist_i32);

  CUDAVector<double> d_hist_scores(static_cast<size_t>(n_cands) * static_cast<size_t>(n_folds));
  CUDAVector<uint8_t> d_hist_ok(static_cast<size_t>(n_cands) * static_cast<size_t>(n_folds));
  CUDASUCCESS_OR_FATAL(cudaMemset(d_hist_scores.RawData(), 0, d_hist_scores.Size() * sizeof(double)));
  CUDASUCCESS_OR_FATAL(cudaMemset(d_hist_ok.RawData(), 0, d_hist_ok.Size() * sizeof(uint8_t)));

  const int32_t n_valid_cands = static_cast<int32_t>(valid_cids.size());
  const int32_t max_batch = use_nested_folds
                                ? std::max<int32_t>(1, std::min<int32_t>(64, 512 / std::max<int32_t>(1, F)))
                                : 64;
  const size_t max_seg_elems = static_cast<size_t>(max_batch) * static_cast<size_t>(n_hist);

  CUDAVector<int32_t> d_batch_cids(static_cast<size_t>(max_batch));
  CUDAVector<int32_t> d_n_valid(static_cast<size_t>(max_batch));
  CUDAVector<int32_t> d_pos_in(max_seg_elems);
  CUDAVector<int32_t> d_pos_sorted(max_seg_elems);
  CUDAVector<double> d_xv_in(max_seg_elems);
  CUDAVector<double> d_xv_sorted(max_seg_elems);
  CUDAVector<int32_t> d_seg_off(static_cast<size_t>(2 * max_batch) + 1u);
  CUDAVector<uint8_t> d_cub_temp;

  CUDAVector<uint64_t> d_hash_in;
  CUDAVector<uint64_t> d_hash_sorted;
  CUDAVector<int32_t> d_pos_mid;
  CUDAVector<double> d_kf_tr_xv;
  CUDAVector<int32_t> d_kf_tr_pos;
  CUDAVector<double> d_kf_va_xv;
  CUDAVector<int32_t> d_kf_va_pos;
  if (!use_nested_folds) {
    d_hash_in.Resize(max_seg_elems);
    d_hash_sorted.Resize(max_seg_elems);
    d_pos_mid.Resize(max_seg_elems);
  } else {
    const size_t kf_elems = static_cast<size_t>(max_batch) * static_cast<size_t>(F) * static_cast<size_t>(n_hist);
    d_kf_tr_xv.Resize(kf_elems);
    d_kf_tr_pos.Resize(kf_elems);
    d_kf_va_xv.Resize(kf_elems);
    d_kf_va_pos.Resize(kf_elems);
  }

  const size_t mc_smem = (num_classes > 1)
                             ? (static_cast<size_t>(num_classes) * (2u * sizeof(double) + sizeof(int32_t)))
                             : size_t(0);

  for (int32_t b0 = 0; b0 < n_valid_cands; b0 += max_batch) {
    const int32_t cur_b = std::min<int32_t>(max_batch, n_valid_cands - b0);
    const int32_t cur_elems = cur_b * n_hist;
    CopyFromHostToCUDADevice<int32_t>(
        d_batch_cids.RawData(), valid_cids.data() + b0, static_cast<size_t>(cur_b), __FILE__, __LINE__);

    std::vector<int32_t> h_uniform_off(static_cast<size_t>(cur_b) + 1u);
    for (int32_t i = 0; i <= cur_b; ++i) h_uniform_off[static_cast<size_t>(i)] = i * n_hist;
    CopyFromHostToCUDADevice<int32_t>(
        d_seg_off.RawData(), h_uniform_off.data(), h_uniform_off.size(), __FILE__, __LINE__);

    if (!use_nested_folds) {
      FillHistHashBatchKernel<<<cur_b, kFPBlock>>>(
          d_top_sub.RawDataReadOnly(), n_sub,
          (num_classes <= 1) ? d_y_sub.RawDataReadOnly() : nullptr,
          (num_classes > 1) ? d_cls_sub.RawDataReadOnly() : nullptr,
          num_classes, d_hist_idx.RawDataReadOnly(), n_hist, split_seed,
          d_cands.RawDataReadOnly(), d_batch_cids.RawDataReadOnly(), cur_b,
          d_hash_in.RawData(), d_pos_in.RawData(), d_n_valid.RawData());

      size_t temp_bytes = 0;
      CUDASUCCESS_OR_FATAL(cub::DeviceSegmentedRadixSort::SortPairs(
          nullptr, temp_bytes, d_hash_in.RawDataReadOnly(), d_hash_sorted.RawData(),
          d_pos_in.RawDataReadOnly(), d_pos_mid.RawData(), cur_elems, cur_b,
          d_seg_off.RawDataReadOnly(), d_seg_off.RawDataReadOnly() + 1));
      EnsureTempStorageFP(&d_cub_temp, temp_bytes);
      CUDASUCCESS_OR_FATAL(cub::DeviceSegmentedRadixSort::SortPairs(
          d_cub_temp.RawData(), temp_bytes, d_hash_in.RawDataReadOnly(), d_hash_sorted.RawData(),
          d_pos_in.RawDataReadOnly(), d_pos_mid.RawData(), cur_elems, cur_b,
          d_seg_off.RawDataReadOnly(), d_seg_off.RawDataReadOnly() + 1));

      SplitHashToHalvesKernel<<<cur_b, kFPBlock>>>(
          d_top_sub.RawDataReadOnly(), n_sub, d_hist_idx.RawDataReadOnly(), n_hist,
          d_cands.RawDataReadOnly(), d_batch_cids.RawDataReadOnly(), cur_b,
          d_pos_mid.RawDataReadOnly(), d_n_valid.RawDataReadOnly(),
          d_xv_in.RawData(), d_pos_in.RawData(), d_seg_off.RawData());

      temp_bytes = 0;
      CUDASUCCESS_OR_FATAL(cub::DeviceSegmentedRadixSort::SortPairs(
          nullptr, temp_bytes, d_xv_in.RawDataReadOnly(), d_xv_sorted.RawData(),
          d_pos_in.RawDataReadOnly(), d_pos_sorted.RawData(), cur_elems, 2 * cur_b,
          d_seg_off.RawDataReadOnly(), d_seg_off.RawDataReadOnly() + 1));
      EnsureTempStorageFP(&d_cub_temp, temp_bytes);
      CUDASUCCESS_OR_FATAL(cub::DeviceSegmentedRadixSort::SortPairs(
          d_cub_temp.RawData(), temp_bytes, d_xv_in.RawDataReadOnly(), d_xv_sorted.RawData(),
          d_pos_in.RawDataReadOnly(), d_pos_sorted.RawData(), cur_elems, 2 * cur_b,
          d_seg_off.RawDataReadOnly(), d_seg_off.RawDataReadOnly() + 1));

      EvalHist2FoldBatchKernel<<<cur_b, kHistBlock, mc_smem>>>(
          d_xv_sorted.RawDataReadOnly(), d_pos_sorted.RawDataReadOnly(), d_n_valid.RawDataReadOnly(),
          n_hist, d_hist_idx.RawDataReadOnly(),
          (num_classes <= 1) ? d_y_sub.RawDataReadOnly() : nullptr,
          (num_classes > 1) ? d_cls_sub.RawDataReadOnly() : nullptr,
          num_classes, is_binary_y ? 1 : 0, d_batch_cids.RawDataReadOnly(), cur_b,
          d_hist_scores.RawData(), d_hist_ok.RawData());
    } else {
      FillHistXVBatchKernel<<<cur_b, kFPBlock>>>(
          d_top_sub.RawDataReadOnly(), n_sub,
          (num_classes <= 1) ? d_y_sub.RawDataReadOnly() : nullptr,
          (num_classes > 1) ? d_cls_sub.RawDataReadOnly() : nullptr,
          num_classes, d_hist_idx.RawDataReadOnly(), n_hist,
          d_cands.RawDataReadOnly(), d_batch_cids.RawDataReadOnly(), cur_b,
          d_xv_in.RawData(), d_pos_in.RawData(), d_n_valid.RawData());

      size_t temp_bytes = 0;
      CUDASUCCESS_OR_FATAL(cub::DeviceSegmentedRadixSort::SortPairs(
          nullptr, temp_bytes, d_xv_in.RawDataReadOnly(), d_xv_sorted.RawData(),
          d_pos_in.RawDataReadOnly(), d_pos_sorted.RawData(), cur_elems, cur_b,
          d_seg_off.RawDataReadOnly(), d_seg_off.RawDataReadOnly() + 1));
      EnsureTempStorageFP(&d_cub_temp, temp_bytes);
      CUDASUCCESS_OR_FATAL(cub::DeviceSegmentedRadixSort::SortPairs(
          d_cub_temp.RawData(), temp_bytes, d_xv_in.RawDataReadOnly(), d_xv_sorted.RawData(),
          d_pos_in.RawDataReadOnly(), d_pos_sorted.RawData(), cur_elems, cur_b,
          d_seg_off.RawDataReadOnly(), d_seg_off.RawDataReadOnly() + 1));

      EvalHistKFoldBatchKernel<<<cur_b * F, kHistBlock, mc_smem>>>(
          d_xv_sorted.RawDataReadOnly(), d_pos_sorted.RawDataReadOnly(), d_n_valid.RawDataReadOnly(),
          n_hist, d_hist_idx.RawDataReadOnly(),
          (num_classes <= 1) ? d_y_sub.RawDataReadOnly() : nullptr,
          (num_classes > 1) ? d_cls_sub.RawDataReadOnly() : nullptr,
          num_classes, is_binary_y ? 1 : 0, d_sub_folds.RawDataReadOnly(), F,
          d_batch_cids.RawDataReadOnly(), cur_b,
          d_kf_tr_xv.RawData(), d_kf_tr_pos.RawData(), d_kf_va_xv.RawData(), d_kf_va_pos.RawData(),
          d_hist_scores.RawData(), d_hist_ok.RawData());
    }
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
  }

  CopyFromCUDADeviceToHost<double>(out_hist_scores->data(), d_hist_scores.RawDataReadOnly(),
                                   out_hist_scores->size(), __FILE__, __LINE__);
  CopyFromCUDADeviceToHost<uint8_t>(out_hist_ok->data(), d_hist_ok.RawDataReadOnly(),
                                    out_hist_ok->size(), __FILE__, __LINE__);
}

void ScreenFeaturePoolGroupByCUDA(
    const std::vector<std::vector<uint32_t>>& cat_sub_codes,
    const std::vector<std::vector<double>>& gb_num_sub,
    const std::vector<std::pair<size_t, size_t>>& gb_pairs,
    double groupby_prior,
    int gpu_device_id,
    std::vector<double>* out_r2) {
  const size_t n_gb = gb_pairs.size();
  out_r2->assign(n_gb, 0.0);
  if (n_gb == 0 || cat_sub_codes.empty() || gb_num_sub.empty()) return;
  const int32_t n_sub = static_cast<int32_t>(cat_sub_codes[0].size());
  if (n_sub < 10) return;

  const int dev = (gpu_device_id >= 0) ? gpu_device_id : 0;
  ScopedFPDeviceGuard guard(dev);
  const int blocks_s = DivUpFP(n_sub);

  const size_t n_cats = cat_sub_codes.size();
  const size_t n_nums = gb_num_sub.size();
  CUDAVector<uint32_t> d_cats(n_cats * static_cast<size_t>(n_sub));
  for (size_t ci = 0; ci < n_cats; ++ci) {
    CopyFromHostToCUDADevice<uint32_t>(
        d_cats.RawData() + ci * static_cast<size_t>(n_sub),
        cat_sub_codes[ci].data(), static_cast<size_t>(n_sub), __FILE__, __LINE__);
  }
  CUDAVector<double> d_nums(n_nums * static_cast<size_t>(n_sub));
  for (size_t ni = 0; ni < n_nums; ++ni) {
    CopyFromHostToCUDADevice<double>(
        d_nums.RawData() + ni * static_cast<size_t>(n_sub),
        gb_num_sub[ni].data(), static_cast<size_t>(n_sub), __FILE__, __LINE__);
  }

  CUDAVector<uint8_t> d_flags(static_cast<size_t>(n_sub));
  CUDAVector<uint32_t> d_sel_codes(static_cast<size_t>(n_sub));
  CUDAVector<uint32_t> d_sorted_codes(static_cast<size_t>(n_sub));
  CUDAVector<uint32_t> d_is_head(static_cast<size_t>(n_sub));
  CUDAVector<uint32_t> d_group(static_cast<size_t>(n_sub));
  SegmentSumBuffersFP seg_buf;
  CUDAVector<double> d_sel_vals(static_cast<size_t>(n_sub));
  CUDAVector<double> d_sorted_vals(static_cast<size_t>(n_sub));
  CUDAVector<double> d_sq(static_cast<size_t>(n_sub));
  CUDAVector<double2> d_pair_in(static_cast<size_t>(n_sub));
  CUDAVector<double2> d_pair_out(static_cast<size_t>(n_sub));
  CUDAVector<int32_t> d_num_out(1);
  CUDAVector<double> d_scalar_out(1);
  CUDAVector<uint8_t> d_cub_temp;

  for (size_t gi = 0; gi < n_gb; ++gi) {
    const uint32_t* c_ptr = d_cats.RawDataReadOnly() + gb_pairs[gi].first * static_cast<size_t>(n_sub);
    const double* x_ptr = d_nums.RawDataReadOnly() + gb_pairs[gi].second * static_cast<size_t>(n_sub);

    MarkFiniteValsKernel<<<blocks_s, kFPBlock>>>(x_ptr, n_sub, d_flags.RawData());
    size_t temp_bytes = 0;
    CUDASUCCESS_OR_FATAL(cub::DeviceSelect::Flagged(
        nullptr, temp_bytes, x_ptr, d_flags.RawDataReadOnly(), d_sel_vals.RawData(), d_num_out.RawData(), n_sub));
    EnsureTempStorageFP(&d_cub_temp, temp_bytes);
    CUDASUCCESS_OR_FATAL(cub::DeviceSelect::Flagged(
        d_cub_temp.RawData(), temp_bytes, x_ptr, d_flags.RawDataReadOnly(), d_sel_vals.RawData(), d_num_out.RawData(), n_sub));
    int32_t cnt = 0;
    CopyFromCUDADeviceToHost<int32_t>(&cnt, d_num_out.RawDataReadOnly(), 1, __FILE__, __LINE__);
    if (cnt < 10) continue;

    temp_bytes = 0;
    CUDASUCCESS_OR_FATAL(cub::DeviceSelect::Flagged(
        nullptr, temp_bytes, c_ptr, d_flags.RawDataReadOnly(), d_sel_codes.RawData(), d_num_out.RawData(), n_sub));
    EnsureTempStorageFP(&d_cub_temp, temp_bytes);
    CUDASUCCESS_OR_FATAL(cub::DeviceSelect::Flagged(
        d_cub_temp.RawData(), temp_bytes, c_ptr, d_flags.RawDataReadOnly(), d_sel_codes.RawData(), d_num_out.RawData(), n_sub));

    temp_bytes = 0;
    CUDASUCCESS_OR_FATAL(cub::DeviceReduce::Sum(
        nullptr, temp_bytes, d_sel_vals.RawDataReadOnly(), d_scalar_out.RawData(), cnt));
    EnsureTempStorageFP(&d_cub_temp, temp_bytes);
    CUDASUCCESS_OR_FATAL(cub::DeviceReduce::Sum(
        d_cub_temp.RawData(), temp_bytes, d_sel_vals.RawDataReadOnly(), d_scalar_out.RawData(), cnt));
    double tot_s = 0.0;
    CopyFromCUDADeviceToHost<double>(&tot_s, d_scalar_out.RawDataReadOnly(), 1, __FILE__, __LINE__);
    const double mu = tot_s / static_cast<double>(cnt);

    const int blocks_c = DivUpFP(cnt);
    ComputeSquaredDevKernel<<<blocks_c, kFPBlock>>>(d_sel_vals.RawDataReadOnly(), cnt, mu, d_sq.RawData());
    CUDASUCCESS_OR_FATAL(cub::DeviceReduce::Sum(
        d_cub_temp.RawData(), temp_bytes, d_sq.RawDataReadOnly(), d_scalar_out.RawData(), cnt));
    double ss_tot = 0.0;
    CopyFromCUDADeviceToHost<double>(&ss_tot, d_scalar_out.RawDataReadOnly(), 1, __FILE__, __LINE__);
    if (!(ss_tot > 1e-12)) continue;

    temp_bytes = 0;
    CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortPairs(
        nullptr, temp_bytes, d_sel_codes.RawDataReadOnly(), d_sorted_codes.RawData(),
        d_sel_vals.RawDataReadOnly(), d_sorted_vals.RawData(), cnt));
    EnsureTempStorageFP(&d_cub_temp, temp_bytes);
    CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortPairs(
        d_cub_temp.RawData(), temp_bytes, d_sel_codes.RawDataReadOnly(), d_sorted_codes.RawData(),
        d_sel_vals.RawDataReadOnly(), d_sorted_vals.RawData(), cnt));

    PackCountAndValKernel<<<blocks_c, kFPBlock>>>(d_sorted_vals.RawDataReadOnly(), cnt, d_pair_in.RawData());
    MarkHeadU32Kernel<<<blocks_c, kFPBlock>>>(d_sorted_codes.RawDataReadOnly(), cnt, d_is_head.RawData());
    temp_bytes = 0;
    CUDASUCCESS_OR_FATAL(cub::DeviceScan::InclusiveSum(
        nullptr, temp_bytes, d_is_head.RawDataReadOnly(), d_group.RawData(), cnt));
    EnsureTempStorageFP(&d_cub_temp, temp_bytes);
    CUDASUCCESS_OR_FATAL(cub::DeviceScan::InclusiveSum(
        d_cub_temp.RawData(), temp_bytes, d_is_head.RawDataReadOnly(), d_group.RawData(), cnt));
    uint32_t last_group = 0;
    CopyFromCUDADeviceToHost<uint32_t>(&last_group, d_group.RawDataReadOnly() + (cnt - 1), 1, __FILE__, __LINE__);
    DecrementU32Kernel<<<blocks_c, kFPBlock>>>(cnt, d_group.RawData());
    SumSortedSegmentsFP(d_group.RawDataReadOnly(), d_pair_in.RawDataReadOnly(), cnt, d_pair_out.RawData(), &seg_buf);
    const int32_t n_groups = static_cast<int32_t>(last_group);

    const int blocks_g = DivUpFP(n_groups);
    ComputeGroupBetweenSSKernel<<<blocks_g, kFPBlock>>>(
        d_pair_out.RawDataReadOnly(), n_groups, mu, groupby_prior, d_sq.RawData());
    temp_bytes = 0;
    CUDASUCCESS_OR_FATAL(cub::DeviceReduce::Sum(
        nullptr, temp_bytes, d_sq.RawDataReadOnly(), d_scalar_out.RawData(), n_groups));
    EnsureTempStorageFP(&d_cub_temp, temp_bytes);
    CUDASUCCESS_OR_FATAL(cub::DeviceReduce::Sum(
        d_cub_temp.RawData(), temp_bytes, d_sq.RawDataReadOnly(), d_scalar_out.RawData(), n_groups));
    double ss_bet = 0.0;
    CopyFromCUDADeviceToHost<double>(&ss_bet, d_scalar_out.RawDataReadOnly(), 1, __FILE__, __LINE__);
    (*out_r2)[gi] = std::max(0.0, std::min(1.0, ss_bet / ss_tot));
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void FitAndMaterializeFeaturePoolCUDA(
    const void* data,
    int data_type,
    int64_t nrow_i64,
    int32_t ncol,
    int is_row_major,
    const std::vector<FPInterSpecGPU>& selected_inters,
    const std::vector<FPGroupBySpecGPU>& selected_gbs,
    double groupby_prior,
    const std::vector<int32_t>& selected_freq_cols,
    const std::vector<int32_t>& selected_row_bin_cols,
    const std::vector<int32_t>& selected_row_num_cols,
    const EmbeddedFeaturePool& svd_holder,
    bool use_fold_oof,
    int F,
    const uint8_t* fold_ids,
    const int fold_to_idx[256],
    int gpu_device_id,
    int num_threads,
    int out_dtype,
    int copy_orig,
    void* out_buf,
    int32_t out_width,
    int32_t fp_col_off,
    std::vector<double>* gb_gmean,
    std::vector<double>* gb_gstd,
    std::vector<std::vector<uint32_t>>* gb_keys,
    std::vector<std::vector<double>>* gb_means,
    std::vector<std::vector<double>>* gb_stds,
    std::vector<std::vector<uint32_t>>* freq_keys_per,
    std::vector<std::vector<double>>* freq_vals_per,
    std::vector<double>* row_bin_idf,
    std::vector<double>* row_num_mean,
    std::vector<double>* row_num_inv_std) {
  if (nrow_i64 <= 0) return;
  if (nrow_i64 > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) - kFPBlock) {
    Log::Fatal("GPU FeaturePool fit requires nrow <= INT32_MAX - %d, got %" PRId64, kFPBlock, nrow_i64);
  }
  const int32_t nrow = static_cast<int32_t>(nrow_i64);
  const int32_t n_inter = static_cast<int32_t>(selected_inters.size());
  const int32_t n_gb = static_cast<int32_t>(selected_gbs.size());
  const int32_t n_freq = static_cast<int32_t>(selected_freq_cols.size());
  const int32_t nb = static_cast<int32_t>(selected_row_bin_cols.size());
  const int32_t nn = static_cast<int32_t>(selected_row_num_cols.size());
  const int32_t n_row_stats = (nb > 0 ? EmbeddedFeaturePool::kRowBinFeatures : 0) +
                              (nn > 0 ? EmbeddedFeaturePool::kRowNumFeatures : 0);
  const int32_t n_svd = svd_holder.svd_rank;
  constexpr int32_t kGbFeats = EmbeddedFeaturePool::kGroupByFeaturesV2;

  const int dev = (gpu_device_id >= 0) ? gpu_device_id : 0;
  ScopedFPDeviceGuard guard(dev);
  const int blocks_n = DivUpFP(nrow_i64);

  const size_t in_elem_bytes = (data_type == C_API_DTYPE_FLOAT32) ? sizeof(float) : sizeof(double);
  const size_t raw_bytes = static_cast<size_t>(nrow) * static_cast<size_t>(ncol) * in_elem_bytes;
  // Upload full input matrix to GPU (chunked row-wise fallback if > 512 MiB would only be needed
  // for extreme matrices; for typical GPU tables upload directly once).
  CUDAVector<uint8_t> d_raw(raw_bytes);
  CopyFromHostToCUDADevice<uint8_t>(
      d_raw.RawData(), reinterpret_cast<const uint8_t*>(data), raw_bytes, __FILE__, __LINE__);

  // Dense fold array [0..F) on GPU when use_fold_oof.
  CUDAVector<uint8_t> d_row_fold;
  std::vector<int64_t> h_fold_sizes;
  CUDAVector<int64_t> d_fold_sizes;
  if (use_fold_oof) {
    std::vector<uint8_t> h_row_fold(static_cast<size_t>(nrow));
    h_fold_sizes.assign(static_cast<size_t>(F), 0);
    for (int32_t r = 0; r < nrow; ++r) {
      const int fi = fold_to_idx[fold_ids[r]];
      h_row_fold[static_cast<size_t>(r)] = static_cast<uint8_t>(fi);
      ++h_fold_sizes[static_cast<size_t>(fi)];
    }
    d_row_fold.InitFromHostVector(h_row_fold);
    d_fold_sizes.InitFromHostVector(h_fold_sizes);
  }

  // Output buffer strategy: resident d_out when <= 256 MiB, else per-stage bounded buffer + host scatter.
  const bool write_f64 = (out_dtype == C_API_DTYPE_FLOAT64);
  const size_t out_elem_bytes = write_f64 ? sizeof(double) : sizeof(float);
  const size_t full_out_bytes = (out_buf != nullptr)
                                    ? (static_cast<size_t>(nrow) * static_cast<size_t>(out_width) * out_elem_bytes)
                                    : size_t(0);
  const bool use_full_d_out = (out_buf != nullptr && full_out_bytes <= (size_t(256) << 20));
  CUDAVector<uint8_t> d_full_out;
  if (use_full_d_out && full_out_bytes > 0) {
    d_full_out.ResizeDiscard(full_out_bytes);
  }

  CUDAVector<uint8_t> d_stage_out;
  std::vector<uint8_t> h_stage_out;
  auto acquire_stage_buf = [&](int32_t stage_cols, int32_t global_col_off,
                               uint8_t** out_ptr, int32_t* out_stride, int32_t* local_col_off) {
    if (use_full_d_out) {
      *out_ptr = d_full_out.RawData();
      *out_stride = out_width;
      *local_col_off = global_col_off;
    } else {
      const size_t bytes = static_cast<size_t>(nrow) * static_cast<size_t>(stage_cols) * out_elem_bytes;
      if (d_stage_out.Size() < bytes) d_stage_out.ResizeDiscard(bytes);
      *out_ptr = d_stage_out.RawData();
      *out_stride = stage_cols;
      *local_col_off = 0;
    }
  };
  auto flush_stage_buf = [&](int32_t stage_cols, int32_t global_col_off) {
    if (use_full_d_out || out_buf == nullptr || stage_cols <= 0) return;
    const size_t bytes = static_cast<size_t>(nrow) * static_cast<size_t>(stage_cols) * out_elem_bytes;
    if (h_stage_out.size() < bytes) h_stage_out.resize(bytes);
    CopyFromCUDADeviceToHost<uint8_t>(h_stage_out.data(), d_stage_out.RawDataReadOnly(), bytes, __FILE__, __LINE__);
    if (!write_f64) {
      CopyColsToHostFP<float>(reinterpret_cast<const float*>(h_stage_out.data()),
                              nrow_i64, stage_cols, out_width, global_col_off, num_threads, out_buf);
    } else {
      CopyColsToHostFP<double>(reinterpret_cast<const double*>(h_stage_out.data()),
                               nrow_i64, stage_cols, out_width, global_col_off, num_threads, out_buf);
    }
  };

  // =========================================================================
  // Stage 1: Raw Copy + Pairwise Interactions
  // =========================================================================
  if (out_buf != nullptr && (copy_orig != 0 || n_inter > 0)) {
    // In staged mode (!use_full_d_out), copy raw columns directly on host so the raw matrix
    // never allocates a redundant GPU staging buffer or round-trips over PCIe.
    if (!use_full_d_out && copy_orig != 0) {
      CopyRawToHostFP(data, data_type, nrow_i64, ncol, is_row_major,
                      out_dtype, out_width, num_threads, out_buf);
    }
    const int gpu_copy_orig = use_full_d_out ? copy_orig : 0;
    if (gpu_copy_orig != 0 || n_inter > 0) {
      CUDAVector<int32_t> d_ic0, d_ic1, d_iop;
      if (n_inter > 0) {
        std::vector<int32_t> h0(static_cast<size_t>(n_inter));
        std::vector<int32_t> h1(static_cast<size_t>(n_inter));
        std::vector<int32_t> hop(static_cast<size_t>(n_inter));
        for (int32_t k = 0; k < n_inter; ++k) {
          h0[static_cast<size_t>(k)] = selected_inters[static_cast<size_t>(k)].c0;
          h1[static_cast<size_t>(k)] = selected_inters[static_cast<size_t>(k)].c1;
          hop[static_cast<size_t>(k)] = selected_inters[static_cast<size_t>(k)].op;
        }
        d_ic0.InitFromHostVector(h0);
        d_ic1.InitFromHostVector(h1);
        d_iop.InitFromHostVector(hop);
      }
      const int32_t stage_cols = (gpu_copy_orig != 0 ? ncol : 0) + n_inter;
      const int32_t global_col_off = (gpu_copy_orig != 0) ? 0 : fp_col_off;
      uint8_t* ptr = nullptr;
      int32_t stride = 0, coff = 0;
      acquire_stage_buf(stage_cols, global_col_off, &ptr, &stride, &coff);
      const int32_t inter_off = coff + (gpu_copy_orig != 0 ? ncol : 0);
      if (!write_f64) {
        CopyAndInterKernel<float><<<blocks_n, kFPBlock>>>(
            d_raw.RawDataReadOnly(), data_type, nrow_i64, ncol, is_row_major,
            gpu_copy_orig, n_inter,
            n_inter > 0 ? d_ic0.RawDataReadOnly() : nullptr,
            n_inter > 0 ? d_ic1.RawDataReadOnly() : nullptr,
            n_inter > 0 ? d_iop.RawDataReadOnly() : nullptr,
            stride, inter_off, reinterpret_cast<float*>(ptr));
      } else {
        CopyAndInterKernel<double><<<blocks_n, kFPBlock>>>(
            d_raw.RawDataReadOnly(), data_type, nrow_i64, ncol, is_row_major,
            gpu_copy_orig, n_inter,
            n_inter > 0 ? d_ic0.RawDataReadOnly() : nullptr,
            n_inter > 0 ? d_ic1.RawDataReadOnly() : nullptr,
            n_inter > 0 ? d_iop.RawDataReadOnly() : nullptr,
            stride, inter_off, reinterpret_cast<double*>(ptr));
      }
      flush_stage_buf(stage_cols, global_col_off);
    }
  }

  // Reusable sort / scan / reduce workspaces for Group-By and Frequency stages.
  CUDAVector<uint8_t> d_cub_temp;
  CUDAVector<double> d_c_col;
  CUDAVector<double> d_x_col;
  CUDAVector<uint32_t> d_k32_in, d_k32_sorted, d_uniq_k32;
  CUDAVector<int32_t> d_rows_in, d_rows_sorted;
  CUDAVector<uint32_t> d_is_head, d_uid_incl, d_sorted_uid, d_row_uid, d_uniq_uid_out;
  CUDAVector<int32_t> d_num_runs;
  CUDAVector<uint64_t> d_k64_in, d_k64_sorted;
  CUDAVector<uint32_t> d_uf_uid;
  CUDAVector<uint8_t> d_uf_fold;
  if (n_gb > 0 || n_freq > 0) {
    d_c_col.Resize(static_cast<size_t>(nrow));
    d_k32_in.Resize(static_cast<size_t>(nrow));
    d_k32_sorted.Resize(static_cast<size_t>(nrow));
    d_uniq_k32.Resize(static_cast<size_t>(nrow));
    d_rows_in.Resize(static_cast<size_t>(nrow));
    d_rows_sorted.Resize(static_cast<size_t>(nrow));
    d_is_head.Resize(static_cast<size_t>(nrow));
    d_uid_incl.Resize(static_cast<size_t>(nrow));
    d_sorted_uid.Resize(static_cast<size_t>(nrow));
    d_row_uid.Resize(static_cast<size_t>(nrow));
    if (n_freq > 0) d_uniq_uid_out.Resize(static_cast<size_t>(nrow));
    d_num_runs.Resize(1);
    if (use_fold_oof) {
      d_k64_in.Resize(static_cast<size_t>(nrow));
      d_k64_sorted.Resize(static_cast<size_t>(nrow));
      d_uf_uid.Resize(static_cast<size_t>(nrow));
      d_uf_fold.Resize(static_cast<size_t>(nrow));
    }
  }

  // =========================================================================
  // Stage 2: Group-By CSR Tables + OOF/LOO Relative Transform
  // =========================================================================
  if (n_gb > 0) {
    d_x_col.Resize(static_cast<size_t>(nrow));
    CUDAVector<double2> d_pair_in(static_cast<size_t>(nrow));
    CUDAVector<double2> d_pair_out(static_cast<size_t>(nrow));
    CUDAVector<double> d_gm(static_cast<size_t>(nrow));
    CUDAVector<double> d_sq_in(static_cast<size_t>(nrow));
    CUDAVector<double> d_gss(static_cast<size_t>(nrow));
    CUDAVector<double> d_full_mu(static_cast<size_t>(nrow));
    CUDAVector<double> d_full_sd(static_cast<size_t>(nrow));
    CUDAVector<double> d_edges;
    CUDAVector<double2> d_key_part;
    SegmentSumBuffersFP seg_buf;

    CUDAVector<double> d_fold_m, d_f_gmean, d_f_gvar;
    CUDAVector<int32_t> d_seg_lo, d_seg_hi;
    CUDAVector<double> d_tmp_pc, d_tmp_pm, d_tmp_pss, d_oof_mu, d_oof_sd;
    CUDAVector<uint8_t> d_pseudo_flags;
    CUDAVector<double> d_pseudo_fin_in, d_pseudo_fin_sorted, d_pseudo_q;
    CUDAVector<double> d_bm, d_bmu, d_bsd;
    if (use_fold_oof) {
      d_fold_m.Resize(static_cast<size_t>(F));
      d_f_gmean.Resize(static_cast<size_t>(F));
      d_f_gvar.Resize(static_cast<size_t>(F));
      d_seg_lo.Resize(static_cast<size_t>(nrow));
      d_seg_hi.Resize(static_cast<size_t>(nrow));
      d_tmp_pc.Resize(static_cast<size_t>(nrow));
      d_tmp_pm.Resize(static_cast<size_t>(nrow));
      d_tmp_pss.Resize(static_cast<size_t>(nrow));
      d_oof_mu.Resize(static_cast<size_t>(nrow));
      d_oof_sd.Resize(static_cast<size_t>(nrow));
      d_pseudo_flags.Resize(static_cast<size_t>(nrow));
      d_pseudo_fin_in.Resize(static_cast<size_t>(nrow));
      d_pseudo_fin_sorted.Resize(static_cast<size_t>(nrow));
      d_pseudo_q.Resize(1 + kPseudoBinsDevFP);
      d_bm.Resize(kPseudoBinsDevFP + 2u);
      d_bmu.Resize(kPseudoBinsDevFP + 2u);
      d_bsd.Resize(kPseudoBinsDevFP + 2u);
    }

    auto mix_mu_sd_host = [](double n_g, double mu_g, double var_g, double alpha, double mu_0, double var_0,
                             double* out_mu, double* out_sd) {
      const double denom = n_g + alpha;
      const double mu = (n_g * mu_g + alpha * mu_0) / denom;
      const double d_g = mu_g - mu;
      const double d_0 = mu_0 - mu;
      const double var = (n_g * (var_g + d_g * d_g) + alpha * (var_0 + d_0 * d_0)) / denom;
      *out_mu = mu;
      *out_sd = std::sqrt(std::max(0.0, var));
    };

    for (int32_t g = 0; g < n_gb; ++g) {
      const int32_t cc = selected_gbs[static_cast<size_t>(g)].cat_col;
      const int32_t nc = selected_gbs[static_cast<size_t>(g)].num_col;
      const auto& edges = selected_gbs[static_cast<size_t>(g)].bin_edges;
      const int32_t n_edges = static_cast<int32_t>(edges.size());

      ExtractColDoubleKernel<<<blocks_n, kFPBlock>>>(
          d_raw.RawDataReadOnly(), data_type, nrow_i64, ncol, is_row_major, cc, d_c_col.RawData());
      ExtractColDoubleKernel<<<blocks_n, kFPBlock>>>(
          d_raw.RawDataReadOnly(), data_type, nrow_i64, ncol, is_row_major, nc, d_x_col.RawData());

      // Global & per-fold stats of x_col (2-pass).
      std::vector<double> h_sum, h_cnt;
      SumByKeyFP(FoldValueRowFP{d_x_col.RawDataReadOnly(), nullptr}, nrow, 1, &d_key_part, &h_sum, &h_cnt);
      const double tot_c = h_cnt[0];
      const double gmean = (tot_c > 0.0) ? (h_sum[0] / tot_c) : 0.0;

      std::vector<double> h_fold_c(use_fold_oof ? static_cast<size_t>(F) : 0u, 0.0);
      std::vector<double> h_fold_x(use_fold_oof ? static_cast<size_t>(F) : 0u, 0.0);
      std::vector<double> h_fold_m(use_fold_oof ? static_cast<size_t>(F) : 0u, 0.0);
      if (use_fold_oof) {
        SumByKeyFP(FoldValueRowFP{d_x_col.RawDataReadOnly(), d_row_fold.RawDataReadOnly()}, nrow, F,
                   &d_key_part, &h_fold_x, &h_fold_c);
        for (int fi = 0; fi < F; ++fi) {
          if (h_fold_c[static_cast<size_t>(fi)] > 0.0) {
            h_fold_m[static_cast<size_t>(fi)] = h_fold_x[static_cast<size_t>(fi)] / h_fold_c[static_cast<size_t>(fi)];
          }
        }
        CopyFromHostToCUDADevice<double>(d_fold_m.RawData(), h_fold_m.data(), static_cast<size_t>(F), __FILE__, __LINE__);
      }

      SumByKeyFP(FoldSquareRowFP{d_x_col.RawDataReadOnly(), nullptr, nullptr, gmean, 1}, nrow, 1,
                 &d_key_part, &h_sum, &h_cnt);
      const double tot_ss = h_sum[0];
      const double gvar = (tot_c > 0.0) ? (tot_ss / tot_c) : 0.0;
      (*gb_gmean)[static_cast<size_t>(g)] = gmean;
      (*gb_gstd)[static_cast<size_t>(g)] = std::sqrt(std::max(0.0, gvar));

      std::vector<double> h_f_gmean(use_fold_oof ? static_cast<size_t>(F) : 0u, 0.0);
      std::vector<double> h_f_gvar(use_fold_oof ? static_cast<size_t>(F) : 0u, 0.0);
      if (use_fold_oof) {
        std::vector<double> h_fold_ss;
        SumByKeyFP(FoldSquareRowFP{d_x_col.RawDataReadOnly(), d_row_fold.RawDataReadOnly(),
                                   d_fold_m.RawDataReadOnly(), 0.0, F},
                   nrow, F, &d_key_part, &h_fold_ss, &h_cnt);
        for (int fi = 0; fi < F; ++fi) {
          double oc = 0.0, om = 0.0, oss = 0.0;
          for (int h = 0; h < F; ++h) {
            const double hc = h_fold_c[static_cast<size_t>(h)];
            if (h == fi || hc <= 0.0) continue;
            const double nc_tot = oc + hc;
            const double delta = h_fold_m[static_cast<size_t>(h)] - om;
            oss += h_fold_ss[static_cast<size_t>(h)] + delta * delta * (oc * hc / nc_tot);
            om += delta * (hc / nc_tot);
            oc = nc_tot;
          }
          if (oc > 0.0) {
            h_f_gmean[static_cast<size_t>(fi)] = om;
            h_f_gvar[static_cast<size_t>(fi)] = oss / oc;
          }
        }
        CopyFromHostToCUDADevice<double>(d_f_gmean.RawData(), h_f_gmean.data(), static_cast<size_t>(F), __FILE__, __LINE__);
        CopyFromHostToCUDADevice<double>(d_f_gvar.RawData(), h_f_gvar.data(), static_cast<size_t>(F), __FILE__, __LINE__);
      }

      // Full-data CSR table build on GPU.
      if (n_edges > 0) {
        d_edges.InitFromHostVector(edges);
      }
      EncodeGroupKeysKernel<<<blocks_n, kFPBlock>>>(
          d_c_col.RawDataReadOnly(), nrow, n_edges > 0 ? d_edges.RawDataReadOnly() : nullptr,
          n_edges, d_k32_in.RawData(), d_rows_in.RawData());
      size_t temp_bytes = 0;
      CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortPairs(
          nullptr, temp_bytes, d_k32_in.RawDataReadOnly(), d_k32_sorted.RawData(),
          d_rows_in.RawDataReadOnly(), d_rows_sorted.RawData(), nrow));
      EnsureTempStorageFP(&d_cub_temp, temp_bytes);
      CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortPairs(
          d_cub_temp.RawData(), temp_bytes, d_k32_in.RawDataReadOnly(), d_k32_sorted.RawData(),
          d_rows_in.RawDataReadOnly(), d_rows_sorted.RawData(), nrow));

      MarkHeadU32Kernel<<<blocks_n, kFPBlock>>>(d_k32_sorted.RawDataReadOnly(), nrow, d_is_head.RawData());
      temp_bytes = 0;
      CUDASUCCESS_OR_FATAL(cub::DeviceScan::InclusiveSum(
          nullptr, temp_bytes, d_is_head.RawDataReadOnly(), d_uid_incl.RawData(), nrow));
      EnsureTempStorageFP(&d_cub_temp, temp_bytes);
      CUDASUCCESS_OR_FATAL(cub::DeviceScan::InclusiveSum(
          d_cub_temp.RawData(), temp_bytes, d_is_head.RawDataReadOnly(), d_uid_incl.RawData(), nrow));
      uint32_t n_uniq_u32 = 0;
      CopyFromCUDADeviceToHost<uint32_t>(&n_uniq_u32, d_uid_incl.RawDataReadOnly() + (nrow - 1), 1, __FILE__, __LINE__);
      const int32_t n_uniq = static_cast<int32_t>(n_uniq_u32);
      const int blocks_u = DivUpFP(n_uniq);

      ScatterUIDAndKeysU32Kernel<<<blocks_n, kFPBlock>>>(
          d_k32_sorted.RawDataReadOnly(), d_rows_sorted.RawDataReadOnly(),
          d_is_head.RawDataReadOnly(), d_uid_incl.RawDataReadOnly(),
          nrow, d_row_uid.RawData(), d_sorted_uid.RawData(), d_uniq_k32.RawData());

      GatherFiniteXPairKernel<<<blocks_n, kFPBlock>>>(
          d_rows_sorted.RawDataReadOnly(), d_x_col.RawDataReadOnly(), nrow, d_pair_in.RawData());
      SumSortedSegmentsFP(d_sorted_uid.RawDataReadOnly(), d_pair_in.RawDataReadOnly(), nrow,
                          d_pair_out.RawData(), &seg_buf);

      ComputeMeanFromPairKernel<<<blocks_u, kFPBlock>>>(d_pair_out.RawDataReadOnly(), n_uniq, d_gm.RawData());
      GatherCenteredSqKernel<<<blocks_n, kFPBlock>>>(
          d_rows_sorted.RawDataReadOnly(), d_sorted_uid.RawDataReadOnly(),
          d_x_col.RawDataReadOnly(), d_gm.RawDataReadOnly(), nrow, d_sq_in.RawData());
      SumSortedSegmentsFP(d_sorted_uid.RawDataReadOnly(), d_sq_in.RawDataReadOnly(), nrow,
                          d_gss.RawData(), &seg_buf);

      ComputeFullGBTableKernel<<<blocks_u, kFPBlock>>>(
          d_pair_out.RawDataReadOnly(), d_gm.RawDataReadOnly(), d_gss.RawDataReadOnly(),
          n_uniq, groupby_prior, gmean, gvar, d_full_mu.RawData(), d_full_sd.RawData());

      (*gb_keys)[static_cast<size_t>(g)].resize(static_cast<size_t>(n_uniq));
      (*gb_means)[static_cast<size_t>(g)].resize(static_cast<size_t>(n_uniq));
      (*gb_stds)[static_cast<size_t>(g)].resize(static_cast<size_t>(n_uniq));
      CopyFromCUDADeviceToHost<uint32_t>((*gb_keys)[static_cast<size_t>(g)].data(),
                                         d_uniq_k32.RawDataReadOnly(), static_cast<size_t>(n_uniq), __FILE__, __LINE__);
      CopyFromCUDADeviceToHost<double>((*gb_means)[static_cast<size_t>(g)].data(),
                                       d_full_mu.RawDataReadOnly(), static_cast<size_t>(n_uniq), __FILE__, __LINE__);
      CopyFromCUDADeviceToHost<double>((*gb_stds)[static_cast<size_t>(g)].data(),
                                       d_full_sd.RawDataReadOnly(), static_cast<size_t>(n_uniq), __FILE__, __LINE__);

      // Training output materialization for group-by spec g.
      if (out_buf != nullptr) {
        const int32_t global_gb_off = fp_col_off + n_inter + g * kGbFeats;
        uint8_t* ptr = nullptr;
        int32_t stride = 0, coff = 0;
        acquire_stage_buf(kGbFeats, global_gb_off, &ptr, &stride, &coff);

        if (!use_fold_oof) {
          if (!write_f64) {
            WriteGBLOOKernel<float><<<blocks_n, kFPBlock>>>(
                d_rows_sorted.RawDataReadOnly(), d_sorted_uid.RawDataReadOnly(),
                d_x_col.RawDataReadOnly(), d_pair_out.RawDataReadOnly(),
                d_gm.RawDataReadOnly(), d_gss.RawDataReadOnly(),
                tot_c, gmean, tot_ss, gvar, groupby_prior, nrow, stride, coff,
                reinterpret_cast<float*>(ptr));
          } else {
            WriteGBLOOKernel<double><<<blocks_n, kFPBlock>>>(
                d_rows_sorted.RawDataReadOnly(), d_sorted_uid.RawDataReadOnly(),
                d_x_col.RawDataReadOnly(), d_pair_out.RawDataReadOnly(),
                d_gm.RawDataReadOnly(), d_gss.RawDataReadOnly(),
                tot_c, gmean, tot_ss, gvar, groupby_prior, nrow, stride, coff,
                reinterpret_cast<double*>(ptr));
          }
        } else if (n_edges == 0) {
          // True categorical fold-OOF via (uid << 8 | fold) + prefix/suffix Chan parallel variance merge.
          PackUFKeyFPKernel<<<blocks_n, kFPBlock>>>(
              d_row_uid.RawDataReadOnly(), d_row_fold.RawDataReadOnly(),
              nrow, d_k64_in.RawData(), d_rows_in.RawData());
          temp_bytes = 0;
          CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortPairs(
              nullptr, temp_bytes, d_k64_in.RawDataReadOnly(), d_k64_sorted.RawData(),
              d_rows_in.RawDataReadOnly(), d_rows_sorted.RawData(), nrow));
          EnsureTempStorageFP(&d_cub_temp, temp_bytes);
          CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortPairs(
              d_cub_temp.RawData(), temp_bytes, d_k64_in.RawDataReadOnly(), d_k64_sorted.RawData(),
              d_rows_in.RawDataReadOnly(), d_rows_sorted.RawData(), nrow));

          MarkHeadU64Kernel<<<blocks_n, kFPBlock>>>(d_k64_sorted.RawDataReadOnly(), nrow, d_is_head.RawData());
          temp_bytes = 0;
          CUDASUCCESS_OR_FATAL(cub::DeviceScan::InclusiveSum(
              nullptr, temp_bytes, d_is_head.RawDataReadOnly(), d_uid_incl.RawData(), nrow));
          EnsureTempStorageFP(&d_cub_temp, temp_bytes);
          CUDASUCCESS_OR_FATAL(cub::DeviceScan::InclusiveSum(
              d_cub_temp.RawData(), temp_bytes, d_is_head.RawDataReadOnly(), d_uid_incl.RawData(), nrow));
          uint32_t n_uf_u32 = 0;
          CopyFromCUDADeviceToHost<uint32_t>(&n_uf_u32, d_uid_incl.RawDataReadOnly() + (nrow - 1), 1, __FILE__, __LINE__);
          const int32_t n_uf = static_cast<int32_t>(n_uf_u32);
          const int blocks_uf = DivUpFP(n_uf);

          ScatterUFMetaFPKernel<<<blocks_n, kFPBlock>>>(
              d_k64_sorted.RawDataReadOnly(), d_is_head.RawDataReadOnly(), d_uid_incl.RawDataReadOnly(),
              nrow, d_sorted_uid.RawData(), d_uf_uid.RawData(), d_uf_fold.RawData());
          BuildUIDSegBoundsFPKernel<<<blocks_uf, kFPBlock>>>(
              d_uf_uid.RawDataReadOnly(), n_uf, d_seg_lo.RawData(), d_seg_hi.RawData());

          GatherFiniteXPairKernel<<<blocks_n, kFPBlock>>>(
              d_rows_sorted.RawDataReadOnly(), d_x_col.RawDataReadOnly(), nrow, d_pair_in.RawData());
          SumSortedSegmentsFP(d_sorted_uid.RawDataReadOnly(), d_pair_in.RawDataReadOnly(), nrow,
                              d_pair_out.RawData(), &seg_buf);

          ComputeMeanFromPairKernel<<<blocks_uf, kFPBlock>>>(d_pair_out.RawDataReadOnly(), n_uf, d_gm.RawData());
          GatherCenteredSqKernel<<<blocks_n, kFPBlock>>>(
              d_rows_sorted.RawDataReadOnly(), d_sorted_uid.RawDataReadOnly(),
              d_x_col.RawDataReadOnly(), d_gm.RawDataReadOnly(), nrow, d_sq_in.RawData());
          SumSortedSegmentsFP(d_sorted_uid.RawDataReadOnly(), d_sq_in.RawDataReadOnly(), nrow,
                              d_gss.RawData(), &seg_buf);

          ComputeGBFoldComplementChanKernel<<<blocks_u, kFPBlock>>>(
              d_seg_lo.RawDataReadOnly(), d_seg_hi.RawDataReadOnly(), d_uf_fold.RawDataReadOnly(),
              d_pair_out.RawDataReadOnly(), d_gm.RawDataReadOnly(), d_gss.RawDataReadOnly(),
              d_f_gmean.RawDataReadOnly(), d_f_gvar.RawDataReadOnly(), groupby_prior, n_uniq,
              d_tmp_pc.RawData(), d_tmp_pm.RawData(), d_tmp_pss.RawData(),
              d_oof_mu.RawData(), d_oof_sd.RawData());

          if (!write_f64) {
            WriteGBFoldOOFKernel<float><<<blocks_n, kFPBlock>>>(
                d_rows_sorted.RawDataReadOnly(), d_sorted_uid.RawDataReadOnly(),
                d_x_col.RawDataReadOnly(), d_oof_mu.RawDataReadOnly(), d_oof_sd.RawDataReadOnly(),
                nrow, stride, coff, reinterpret_cast<float*>(ptr));
          } else {
            WriteGBFoldOOFKernel<double><<<blocks_n, kFPBlock>>>(
                d_rows_sorted.RawDataReadOnly(), d_sorted_uid.RawDataReadOnly(),
                d_x_col.RawDataReadOnly(), d_oof_mu.RawDataReadOnly(), d_oof_sd.RawDataReadOnly(),
                nrow, stride, coff, reinterpret_cast<double*>(ptr));
          }
        } else {
          // Pseudo-categorical fold-complement quantile edges & bin stats on GPU.
          for (int fi = 0; fi < F; ++fi) {
            MarkPseudoCompFinKernel<<<blocks_n, kFPBlock>>>(
                d_c_col.RawDataReadOnly(), d_row_fold.RawDataReadOnly(),
                static_cast<uint8_t>(fi), nrow, d_pseudo_flags.RawData());
            temp_bytes = 0;
            CUDASUCCESS_OR_FATAL(cub::DeviceSelect::Flagged(
                nullptr, temp_bytes, d_c_col.RawDataReadOnly(), d_pseudo_flags.RawDataReadOnly(),
                d_pseudo_fin_in.RawData(), d_num_runs.RawData(), nrow));
            EnsureTempStorageFP(&d_cub_temp, temp_bytes);
            CUDASUCCESS_OR_FATAL(cub::DeviceSelect::Flagged(
                d_cub_temp.RawData(), temp_bytes, d_c_col.RawDataReadOnly(), d_pseudo_flags.RawDataReadOnly(),
                d_pseudo_fin_in.RawData(), d_num_runs.RawData(), nrow));
            int32_t n_fin = 0;
            CopyFromCUDADeviceToHost<int32_t>(&n_fin, d_num_runs.RawDataReadOnly(), 1, __FILE__, __LINE__);

            std::vector<double> f_edges;
            if (n_fin >= 64) {
              temp_bytes = 0;
              CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortKeys(
                  nullptr, temp_bytes, d_pseudo_fin_in.RawDataReadOnly(), d_pseudo_fin_sorted.RawData(), n_fin));
              EnsureTempStorageFP(&d_cub_temp, temp_bytes);
              CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortKeys(
                  d_cub_temp.RawData(), temp_bytes, d_pseudo_fin_in.RawDataReadOnly(), d_pseudo_fin_sorted.RawData(), n_fin));
              ExtractPseudoQuantilesKernel<<<1, 1>>>(d_pseudo_fin_sorted.RawDataReadOnly(), n_fin, d_pseudo_q.RawData());
              double h_q[1 + kPseudoBinsDevFP] = {};
              CopyFromCUDADeviceToHost<double>(h_q, d_pseudo_q.RawDataReadOnly(), 1 + kPseudoBinsDevFP, __FILE__, __LINE__);
              if (h_q[0] != h_q[1]) {
                for (size_t b = 1; b < kPseudoBinsDevFP; ++b) {
                  const double e = static_cast<double>(static_cast<float>(h_q[1 + b]));
                  if (std::isfinite(e) && (f_edges.empty() || e > f_edges.back())) {
                    f_edges.push_back(e);
                  }
                }
              }
            }
            const int32_t n_fe = static_cast<int32_t>(f_edges.size());
            const size_t n_keys = f_edges.size() + 2u;
            if (n_fe > 0) {
              d_edges.InitFromHostVector(f_edges);
              PseudoBinRowFP bin_row{d_c_col.RawDataReadOnly(), d_x_col.RawDataReadOnly(), d_row_fold.RawDataReadOnly(),
                                     d_edges.RawDataReadOnly(), nullptr, n_fe, static_cast<uint8_t>(fi)};
              std::vector<double> h_bc, h_bx, h_bm(n_keys, 0.0), h_bss;
              SumByKeyFP(bin_row, nrow, static_cast<int32_t>(n_keys), &d_key_part, &h_bx, &h_bc);
              for (size_t bk = 0; bk < n_keys; ++bk) {
                if (h_bc[bk] > 0.0) h_bm[bk] = h_bx[bk] / h_bc[bk];
              }
              CopyFromHostToCUDADevice<double>(d_bm.RawData(), h_bm.data(), n_keys, __FILE__, __LINE__);
              bin_row.bm = d_bm.RawDataReadOnly();
              SumByKeyFP(bin_row, nrow, static_cast<int32_t>(n_keys), &d_key_part, &h_bss, &h_cnt);
              std::vector<double> h_bmu(n_keys, 0.0), h_bsd(n_keys, 0.0);
              for (size_t bk = 0; bk < n_keys; ++bk) {
                const double bv = (h_bc[bk] > 0.0) ? (h_bss[bk] / h_bc[bk]) : 0.0;
                mix_mu_sd_host(h_bc[bk], h_bm[bk], bv, groupby_prior,
                               h_f_gmean[static_cast<size_t>(fi)], h_f_gvar[static_cast<size_t>(fi)],
                               &h_bmu[bk], &h_bsd[bk]);
              }
              CopyFromHostToCUDADevice<double>(d_bmu.RawData(), h_bmu.data(), n_keys, __FILE__, __LINE__);
              CopyFromHostToCUDADevice<double>(d_bsd.RawData(), h_bsd.data(), n_keys, __FILE__, __LINE__);
            }
            const double fb_mu = h_f_gmean[static_cast<size_t>(fi)];
            const double fb_sd = std::sqrt(std::max(0.0, h_f_gvar[static_cast<size_t>(fi)]));
            if (!write_f64) {
              WritePseudoFoldOOFKernel<float><<<blocks_n, kFPBlock>>>(
                  d_c_col.RawDataReadOnly(), d_x_col.RawDataReadOnly(), d_row_fold.RawDataReadOnly(),
                  static_cast<uint8_t>(fi), nrow, n_fe > 0 ? d_edges.RawDataReadOnly() : nullptr, n_fe,
                  d_bmu.RawDataReadOnly(), d_bsd.RawDataReadOnly(), fb_mu, fb_sd, stride, coff,
                  reinterpret_cast<float*>(ptr));
            } else {
              WritePseudoFoldOOFKernel<double><<<blocks_n, kFPBlock>>>(
                  d_c_col.RawDataReadOnly(), d_x_col.RawDataReadOnly(), d_row_fold.RawDataReadOnly(),
                  static_cast<uint8_t>(fi), nrow, n_fe > 0 ? d_edges.RawDataReadOnly() : nullptr, n_fe,
                  d_bmu.RawDataReadOnly(), d_bsd.RawDataReadOnly(), fb_mu, fb_sd, stride, coff,
                  reinterpret_cast<double*>(ptr));
            }
          }
        }
        flush_stage_buf(kGbFeats, global_gb_off);
      }
    }
  }

  // =========================================================================
  // Stage 3: Frequency Encoding CSR Tables + OOF/LOO Transform
  // =========================================================================
  if (n_freq > 0) {
    CUDAVector<int64_t> d_ones_i64(static_cast<size_t>(nrow));
    FillOnesI64Kernel<<<blocks_n, kFPBlock>>>(nrow, d_ones_i64.RawData());
    CUDAVector<int64_t> d_tot_k(static_cast<size_t>(nrow));
    CUDAVector<int64_t> d_uf_cnt;
    if (use_fold_oof) d_uf_cnt.Resize(static_cast<size_t>(nrow));
    CUDAVector<double> d_fvals(static_cast<size_t>(nrow));

    const double log_denom_full = std::log1p(static_cast<double>(nrow_i64));
    const double log_denom_loo = std::log1p(static_cast<double>(std::max<int64_t>(1, nrow_i64 - 1)));
    const int32_t freq_col_base = fp_col_off + n_inter + n_gb * kGbFeats;

    for (int32_t f = 0; f < n_freq; ++f) {
      const int32_t fc = selected_freq_cols[static_cast<size_t>(f)];
      ExtractColDoubleKernel<<<blocks_n, kFPBlock>>>(
          d_raw.RawDataReadOnly(), data_type, nrow_i64, ncol, is_row_major, fc, d_c_col.RawData());
      EncodeGroupKeysKernel<<<blocks_n, kFPBlock>>>(
          d_c_col.RawDataReadOnly(), nrow, nullptr, 0, d_k32_in.RawData(), d_rows_in.RawData());

      size_t temp_bytes = 0;
      CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortPairs(
          nullptr, temp_bytes, d_k32_in.RawDataReadOnly(), d_k32_sorted.RawData(),
          d_rows_in.RawDataReadOnly(), d_rows_sorted.RawData(), nrow));
      EnsureTempStorageFP(&d_cub_temp, temp_bytes);
      CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortPairs(
          d_cub_temp.RawData(), temp_bytes, d_k32_in.RawDataReadOnly(), d_k32_sorted.RawData(),
          d_rows_in.RawDataReadOnly(), d_rows_sorted.RawData(), nrow));

      MarkHeadU32Kernel<<<blocks_n, kFPBlock>>>(d_k32_sorted.RawDataReadOnly(), nrow, d_is_head.RawData());
      temp_bytes = 0;
      CUDASUCCESS_OR_FATAL(cub::DeviceScan::InclusiveSum(
          nullptr, temp_bytes, d_is_head.RawDataReadOnly(), d_uid_incl.RawData(), nrow));
      EnsureTempStorageFP(&d_cub_temp, temp_bytes);
      CUDASUCCESS_OR_FATAL(cub::DeviceScan::InclusiveSum(
          d_cub_temp.RawData(), temp_bytes, d_is_head.RawDataReadOnly(), d_uid_incl.RawData(), nrow));
      uint32_t n_uniq_u32 = 0;
      CopyFromCUDADeviceToHost<uint32_t>(&n_uniq_u32, d_uid_incl.RawDataReadOnly() + (nrow - 1), 1, __FILE__, __LINE__);
      const int32_t n_uniq = static_cast<int32_t>(n_uniq_u32);
      const int blocks_u = DivUpFP(n_uniq);

      ScatterUIDAndKeysU32Kernel<<<blocks_n, kFPBlock>>>(
          d_k32_sorted.RawDataReadOnly(), d_rows_sorted.RawDataReadOnly(),
          d_is_head.RawDataReadOnly(), d_uid_incl.RawDataReadOnly(),
          nrow, d_row_uid.RawData(), d_sorted_uid.RawData(), d_uniq_k32.RawData());

      temp_bytes = 0;
      CUDASUCCESS_OR_FATAL(cub::DeviceReduce::ReduceByKey(
          nullptr, temp_bytes, d_sorted_uid.RawDataReadOnly(), d_uniq_uid_out.RawData(),
          d_ones_i64.RawDataReadOnly(), d_tot_k.RawData(), d_num_runs.RawData(), Int64AddFP{}, nrow));
      EnsureTempStorageFP(&d_cub_temp, temp_bytes);
      CUDASUCCESS_OR_FATAL(cub::DeviceReduce::ReduceByKey(
          d_cub_temp.RawData(), temp_bytes, d_sorted_uid.RawDataReadOnly(), d_uniq_uid_out.RawData(),
          d_ones_i64.RawDataReadOnly(), d_tot_k.RawData(), d_num_runs.RawData(), Int64AddFP{}, nrow));

      ComputeFullFreqValsKernel<<<blocks_u, kFPBlock>>>(
          d_tot_k.RawDataReadOnly(), n_uniq, log_denom_full, d_fvals.RawData());
      (*freq_keys_per)[static_cast<size_t>(f)].resize(static_cast<size_t>(n_uniq));
      (*freq_vals_per)[static_cast<size_t>(f)].resize(static_cast<size_t>(n_uniq));
      CopyFromCUDADeviceToHost<uint32_t>((*freq_keys_per)[static_cast<size_t>(f)].data(),
                                         d_uniq_k32.RawDataReadOnly(), static_cast<size_t>(n_uniq), __FILE__, __LINE__);
      CopyFromCUDADeviceToHost<double>((*freq_vals_per)[static_cast<size_t>(f)].data(),
                                       d_fvals.RawDataReadOnly(), static_cast<size_t>(n_uniq), __FILE__, __LINE__);

      if (out_buf != nullptr) {
        const int32_t global_col = freq_col_base + f;
        uint8_t* ptr = nullptr;
        int32_t stride = 0, coff = 0;
        acquire_stage_buf(1, global_col, &ptr, &stride, &coff);
        if (!use_fold_oof) {
          if (!write_f64) {
            WriteFreqLOOKernel<float><<<blocks_n, kFPBlock>>>(
                d_rows_sorted.RawDataReadOnly(), d_sorted_uid.RawDataReadOnly(),
                d_tot_k.RawDataReadOnly(), log_denom_loo, nrow, stride, coff,
                reinterpret_cast<float*>(ptr));
          } else {
            WriteFreqLOOKernel<double><<<blocks_n, kFPBlock>>>(
                d_rows_sorted.RawDataReadOnly(), d_sorted_uid.RawDataReadOnly(),
                d_tot_k.RawDataReadOnly(), log_denom_loo, nrow, stride, coff,
                reinterpret_cast<double*>(ptr));
          }
        } else {
          PackUFKeyFPKernel<<<blocks_n, kFPBlock>>>(
              d_row_uid.RawDataReadOnly(), d_row_fold.RawDataReadOnly(),
              nrow, d_k64_in.RawData(), d_rows_in.RawData());
          temp_bytes = 0;
          CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortPairs(
              nullptr, temp_bytes, d_k64_in.RawDataReadOnly(), d_k64_sorted.RawData(),
              d_rows_in.RawDataReadOnly(), d_rows_sorted.RawData(), nrow));
          EnsureTempStorageFP(&d_cub_temp, temp_bytes);
          CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortPairs(
              d_cub_temp.RawData(), temp_bytes, d_k64_in.RawDataReadOnly(), d_k64_sorted.RawData(),
              d_rows_in.RawDataReadOnly(), d_rows_sorted.RawData(), nrow));

          MarkHeadU64Kernel<<<blocks_n, kFPBlock>>>(d_k64_sorted.RawDataReadOnly(), nrow, d_is_head.RawData());
          temp_bytes = 0;
          CUDASUCCESS_OR_FATAL(cub::DeviceScan::InclusiveSum(
              nullptr, temp_bytes, d_is_head.RawDataReadOnly(), d_uid_incl.RawData(), nrow));
          EnsureTempStorageFP(&d_cub_temp, temp_bytes);
          CUDASUCCESS_OR_FATAL(cub::DeviceScan::InclusiveSum(
              d_cub_temp.RawData(), temp_bytes, d_is_head.RawDataReadOnly(), d_uid_incl.RawData(), nrow));

          ScatterUFMetaFPKernel<<<blocks_n, kFPBlock>>>(
              d_k64_sorted.RawDataReadOnly(), d_is_head.RawDataReadOnly(), d_uid_incl.RawDataReadOnly(),
              nrow, d_sorted_uid.RawData(), d_uf_uid.RawData(), d_uf_fold.RawData());
          temp_bytes = 0;
          CUDASUCCESS_OR_FATAL(cub::DeviceReduce::ReduceByKey(
              nullptr, temp_bytes, d_sorted_uid.RawDataReadOnly(), d_uniq_uid_out.RawData(),
              d_ones_i64.RawDataReadOnly(), d_uf_cnt.RawData(), d_num_runs.RawData(), Int64AddFP{}, nrow));
          EnsureTempStorageFP(&d_cub_temp, temp_bytes);
          CUDASUCCESS_OR_FATAL(cub::DeviceReduce::ReduceByKey(
              d_cub_temp.RawData(), temp_bytes, d_sorted_uid.RawDataReadOnly(), d_uniq_uid_out.RawData(),
              d_ones_i64.RawDataReadOnly(), d_uf_cnt.RawData(), d_num_runs.RawData(), Int64AddFP{}, nrow));

          if (!write_f64) {
            WriteFreqFoldOOFKernel<float><<<blocks_n, kFPBlock>>>(
                d_rows_sorted.RawDataReadOnly(), d_sorted_uid.RawDataReadOnly(),
                d_uf_uid.RawDataReadOnly(), d_uf_fold.RawDataReadOnly(),
                d_tot_k.RawDataReadOnly(), d_uf_cnt.RawDataReadOnly(),
                d_fold_sizes.RawDataReadOnly(), nrow_i64, nrow, stride, coff,
                reinterpret_cast<float*>(ptr));
          } else {
            WriteFreqFoldOOFKernel<double><<<blocks_n, kFPBlock>>>(
                d_rows_sorted.RawDataReadOnly(), d_sorted_uid.RawDataReadOnly(),
                d_uf_uid.RawDataReadOnly(), d_uf_fold.RawDataReadOnly(),
                d_tot_k.RawDataReadOnly(), d_uf_cnt.RawDataReadOnly(),
                d_fold_sizes.RawDataReadOnly(), nrow_i64, nrow, stride, coff,
                reinterpret_cast<double*>(ptr));
          }
        }
        flush_stage_buf(1, global_col);
      }
    }
  }

  // =========================================================================
  // Stage 4: Row-Wise Summary Parameter Fitting & Output Materialization
  // =========================================================================
  if (n_row_stats > 0) {
    CUDAVector<int32_t> d_bin_cols, d_num_cols;
    CUDAVector<double> d_full_bin_idf, d_fold_bin_idf;
    CUDAVector<double> d_full_num_mean, d_full_num_inv_sd, d_fold_num_mean, d_fold_num_inv_sd;

    if (nb > 0) {
      d_bin_cols.InitFromHostVector(selected_row_bin_cols);
      d_full_bin_idf.Resize(static_cast<size_t>(nb));
      if (use_fold_oof) d_fold_bin_idf.Resize(static_cast<size_t>(F) * static_cast<size_t>(nb));
      const size_t smem = use_fold_oof ? (2u * static_cast<size_t>(F) * sizeof(int32_t)) : size_t(0);
      FitRowBinIDFKernel<<<nb, kFPBlock, smem>>>(
          d_raw.RawDataReadOnly(), data_type, nrow_i64, ncol, is_row_major,
          d_bin_cols.RawDataReadOnly(), nb,
          use_fold_oof ? d_row_fold.RawDataReadOnly() : nullptr, F,
          d_full_bin_idf.RawData(), use_fold_oof ? d_fold_bin_idf.RawData() : nullptr);
      CopyFromCUDADeviceToHost<double>(row_bin_idf->data(), d_full_bin_idf.RawDataReadOnly(),
                                       static_cast<size_t>(nb), __FILE__, __LINE__);
    }
    if (nn > 0) {
      d_num_cols.InitFromHostVector(selected_row_num_cols);
      d_full_num_mean.Resize(static_cast<size_t>(nn));
      d_full_num_inv_sd.Resize(static_cast<size_t>(nn));
      if (use_fold_oof) {
        d_fold_num_mean.Resize(static_cast<size_t>(F) * static_cast<size_t>(nn));
        d_fold_num_inv_sd.Resize(static_cast<size_t>(F) * static_cast<size_t>(nn));
      }
      const size_t smem = use_fold_oof ? (3u * static_cast<size_t>(F) * sizeof(double)) : size_t(0);
      FitRowNumStatsKernel<<<nn, kFPBlock, smem>>>(
          d_raw.RawDataReadOnly(), data_type, nrow_i64, ncol, is_row_major,
          d_num_cols.RawDataReadOnly(), nn,
          use_fold_oof ? d_row_fold.RawDataReadOnly() : nullptr, F,
          d_full_num_mean.RawData(), d_full_num_inv_sd.RawData(),
          use_fold_oof ? d_fold_num_mean.RawData() : nullptr,
          use_fold_oof ? d_fold_num_inv_sd.RawData() : nullptr);
      CopyFromCUDADeviceToHost<double>(row_num_mean->data(), d_full_num_mean.RawDataReadOnly(),
                                       static_cast<size_t>(nn), __FILE__, __LINE__);
      CopyFromCUDADeviceToHost<double>(row_num_inv_std->data(), d_full_num_inv_sd.RawDataReadOnly(),
                                       static_cast<size_t>(nn), __FILE__, __LINE__);
    }

    if (out_buf != nullptr) {
      const int32_t rs_col_base = fp_col_off + n_inter + n_gb * kGbFeats + n_freq;
      uint8_t* ptr = nullptr;
      int32_t stride = 0, coff = 0;
      acquire_stage_buf(n_row_stats, rs_col_base, &ptr, &stride, &coff);
      if (!write_f64) {
        WriteRowStatsKernel<float><<<blocks_n, kFPBlock>>>(
            d_raw.RawDataReadOnly(), data_type, nrow_i64, ncol, is_row_major,
            use_fold_oof ? d_row_fold.RawDataReadOnly() : nullptr,
            nb > 0 ? d_bin_cols.RawDataReadOnly() : nullptr, nb,
            nb > 0 ? d_full_bin_idf.RawDataReadOnly() : nullptr,
            (nb > 0 && use_fold_oof) ? d_fold_bin_idf.RawDataReadOnly() : nullptr,
            nn > 0 ? d_num_cols.RawDataReadOnly() : nullptr, nn,
            nn > 0 ? d_full_num_mean.RawDataReadOnly() : nullptr,
            nn > 0 ? d_full_num_inv_sd.RawDataReadOnly() : nullptr,
            (nn > 0 && use_fold_oof) ? d_fold_num_mean.RawDataReadOnly() : nullptr,
            (nn > 0 && use_fold_oof) ? d_fold_num_inv_sd.RawDataReadOnly() : nullptr,
            stride, coff, reinterpret_cast<float*>(ptr));
      } else {
        WriteRowStatsKernel<double><<<blocks_n, kFPBlock>>>(
            d_raw.RawDataReadOnly(), data_type, nrow_i64, ncol, is_row_major,
            use_fold_oof ? d_row_fold.RawDataReadOnly() : nullptr,
            nb > 0 ? d_bin_cols.RawDataReadOnly() : nullptr, nb,
            nb > 0 ? d_full_bin_idf.RawDataReadOnly() : nullptr,
            (nb > 0 && use_fold_oof) ? d_fold_bin_idf.RawDataReadOnly() : nullptr,
            nn > 0 ? d_num_cols.RawDataReadOnly() : nullptr, nn,
            nn > 0 ? d_full_num_mean.RawDataReadOnly() : nullptr,
            nn > 0 ? d_full_num_inv_sd.RawDataReadOnly() : nullptr,
            (nn > 0 && use_fold_oof) ? d_fold_num_mean.RawDataReadOnly() : nullptr,
            (nn > 0 && use_fold_oof) ? d_fold_num_inv_sd.RawDataReadOnly() : nullptr,
            stride, coff, reinterpret_cast<double*>(ptr));
      }
      flush_stage_buf(n_row_stats, rs_col_base);
    }
  }

  // =========================================================================
  // Stage 5: Sparse SVD Projection Materialization
  // =========================================================================
  if (out_buf != nullptr && n_svd > 0) {
    CUDAVector<int32_t> d_na_cols, d_bin_cols, d_cat_cols, d_cat_tids;
    CUDAVector<int64_t> d_cat_off;
    CUDAVector<uint32_t> d_cat_keys;
    CUDAVector<double> d_svd_w, d_svd_V;
    if (!svd_holder.svd_na_cols.empty()) d_na_cols.InitFromHostVector(svd_holder.svd_na_cols);
    if (!svd_holder.svd_bin_cols.empty()) d_bin_cols.InitFromHostVector(svd_holder.svd_bin_cols);
    if (!svd_holder.svd_cat_cols.empty()) d_cat_cols.InitFromHostVector(svd_holder.svd_cat_cols);
    if (!svd_holder.svd_cat_offsets.empty()) d_cat_off.InitFromHostVector(svd_holder.svd_cat_offsets);
    if (!svd_holder.svd_cat_keys.empty()) d_cat_keys.InitFromHostVector(svd_holder.svd_cat_keys);
    if (!svd_holder.svd_cat_term_ids.empty()) d_cat_tids.InitFromHostVector(svd_holder.svd_cat_term_ids);
    d_svd_w.InitFromHostVector(svd_holder.svd_weights);
    d_svd_V.InitFromHostVector(svd_holder.svd_V);

    const int32_t svd_col_base = fp_col_off + n_inter + n_gb * kGbFeats + n_freq + n_row_stats;
    uint8_t* ptr = nullptr;
    int32_t stride = 0, coff = 0;
    acquire_stage_buf(n_svd, svd_col_base, &ptr, &stride, &coff);
    if (!write_f64) {
      WriteSparseSVDKernel<float><<<blocks_n, kFPBlock>>>(
          d_raw.RawDataReadOnly(), data_type, nrow_i64, ncol, is_row_major, n_svd,
          d_na_cols.RawDataReadOnly(), static_cast<int32_t>(svd_holder.svd_na_cols.size()),
          d_bin_cols.RawDataReadOnly(), static_cast<int32_t>(svd_holder.svd_bin_cols.size()),
          d_cat_cols.RawDataReadOnly(), static_cast<int32_t>(svd_holder.svd_cat_cols.size()),
          d_cat_off.RawDataReadOnly(), d_cat_keys.RawDataReadOnly(), d_cat_tids.RawDataReadOnly(),
          d_svd_w.RawDataReadOnly(), d_svd_V.RawDataReadOnly(),
          stride, coff, reinterpret_cast<float*>(ptr));
    } else {
      WriteSparseSVDKernel<double><<<blocks_n, kFPBlock>>>(
          d_raw.RawDataReadOnly(), data_type, nrow_i64, ncol, is_row_major, n_svd,
          d_na_cols.RawDataReadOnly(), static_cast<int32_t>(svd_holder.svd_na_cols.size()),
          d_bin_cols.RawDataReadOnly(), static_cast<int32_t>(svd_holder.svd_bin_cols.size()),
          d_cat_cols.RawDataReadOnly(), static_cast<int32_t>(svd_holder.svd_cat_cols.size()),
          d_cat_off.RawDataReadOnly(), d_cat_keys.RawDataReadOnly(), d_cat_tids.RawDataReadOnly(),
          d_svd_w.RawDataReadOnly(), d_svd_V.RawDataReadOnly(),
          stride, coff, reinterpret_cast<double*>(ptr));
    }
    flush_stage_buf(n_svd, svd_col_base);
  }

  // Final single D2H copy when full output lived on GPU.
  if (use_full_d_out && full_out_bytes > 0) {
    CopyFromCUDADeviceToHost<uint8_t>(
        reinterpret_cast<uint8_t*>(out_buf), d_full_out.RawDataReadOnly(), full_out_bytes, __FILE__, __LINE__);
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

}  // namespace Falcata

#endif  // USE_CUDA
