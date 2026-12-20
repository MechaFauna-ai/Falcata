/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/isolation_forest.h>
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace Falcata {

namespace {

constexpr uint32_t kIFDomainSplit = 0x49534F46u;
constexpr uint32_t kIFDomainNormal = 0x49534F4Eu;
constexpr int32_t kIFMaxAxisRandomTries = 64;
constexpr double kIFInfClamp = 1e30;

constexpr int kIFFitBlock = 128;
constexpr int kIFScoreBlock = 256;
constexpr int kIFMaxStackDepth = 36;
constexpr int64_t kIFScoreChunkRows = 65536;

static_assert(kIFMaxStackDepth >= kIsolationMaxDepth + 1,
              "CUDA IsolationForest DFS stack must hold max_depth + 1 frames.");
static_assert(kIFFitBlock == 128, "CUDA IsolationForest fit kernel requires 128 threads (4 warps).");

class ScopedCUDADevice {
 public:
  explicit ScopedCUDADevice(int target_device, bool strict = true) noexcept(false)
      : prev_device_(-1), switched_(false) {
    int cur = -1;
    const cudaError_t get_err = cudaGetDevice(&cur);
    if (get_err == cudaSuccess) {
      prev_device_ = cur;
    }
    if (cur != target_device) {
      if (strict) {
        SetCUDADevice(target_device, __FILE__, __LINE__);
        switched_ = true;
      } else {
        if (cudaSetDevice(target_device) == cudaSuccess) {
          switched_ = true;
        }
      }
    }
  }

  ~ScopedCUDADevice() noexcept {
    if (switched_ && prev_device_ >= 0) {
      (void)cudaSetDevice(prev_device_);
    }
  }

  ScopedCUDADevice(const ScopedCUDADevice&) = delete;
  ScopedCUDADevice& operator=(const ScopedCUDADevice&) = delete;

 private:
  int prev_device_;
  bool switched_;
};

template <typename T>
T* AllocDeviceBuffer(size_t count) {
  if (count == 0) {
    return nullptr;
  }
  if (count > std::numeric_limits<size_t>::max() / sizeof(T)) {
    Log::Fatal("IsolationForest CUDA allocation byte-count overflow.");
  }
  T* ptr = nullptr;
  CUDASUCCESS_OR_FATAL(cudaMalloc(reinterpret_cast<void**>(&ptr), count * sizeof(T)));
  return ptr;
}

template <typename T>
void FreeDeviceBufferNoThrow(T*& ptr) noexcept {
  if (ptr != nullptr) {
    const cudaError_t err = cudaFree(ptr);
    (void)err;
    ptr = nullptr;
  }
}

template <typename T>
struct NoThrowDeviceBuffer {
  T* ptr = nullptr;
  int device_id = 0;

  NoThrowDeviceBuffer() = default;
  NoThrowDeviceBuffer(size_t count, int dev) : ptr(AllocDeviceBuffer<T>(count)), device_id(dev) {}
  ~NoThrowDeviceBuffer() noexcept {
    if (ptr != nullptr) {
      ScopedCUDADevice guard(device_id, /*strict=*/false);
      FreeDeviceBufferNoThrow(ptr);
    }
  }
  NoThrowDeviceBuffer(const NoThrowDeviceBuffer&) = delete;
  NoThrowDeviceBuffer& operator=(const NoThrowDeviceBuffer&) = delete;
};

__device__ __forceinline__ uint4 IFPhiloxRound(const uint4 ctr, const uint2 key) {
  const uint32_t hi0 = __umulhi(0xD2511F53u, ctr.x);
  const uint32_t lo0 = 0xD2511F53u * ctr.x;
  const uint32_t hi1 = __umulhi(0xCD9E8D57u, ctr.z);
  const uint32_t lo1 = 0xCD9E8D57u * ctr.z;
  return make_uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
}

__device__ __forceinline__ uint4 IFPhilox10(uint4 ctr, uint2 key) {
#pragma unroll
  for (int r = 0; r < 10; ++r) {
    ctr = IFPhiloxRound(ctr, key);
    key.x += 0x9E3779B9u;
    key.y += 0xBB67AE85u;
  }
  return ctr;
}

__device__ __forceinline__ uint32_t IFPhiloxU32Dev(uint32_t key_lo,
                                                   uint32_t key_hi,
                                                   uint32_t tree_id,
                                                   uint32_t step,
                                                   uint32_t sub,
                                                   uint32_t domain) {
  return IFPhilox10(make_uint4(tree_id, step, sub, domain), make_uint2(key_lo, key_hi)).x;
}

__device__ __forceinline__ uint32_t IFPhiloxBoundedDev(uint32_t key_lo,
                                                       uint32_t key_hi,
                                                       uint32_t tree_id,
                                                       uint32_t* step,
                                                       uint32_t sub,
                                                       uint32_t domain,
                                                       uint32_t range) {
  if (range <= 1u) {
    return 0u;
  }
  const uint32_t threshold = (0u - range) % range;
  while (true) {
    const uint32_t r = IFPhiloxU32Dev(key_lo, key_hi, tree_id, (*step)++, sub, domain);
    const uint64_t m = static_cast<uint64_t>(r) * static_cast<uint64_t>(range);
    if (static_cast<uint32_t>(m) >= threshold) {
      return static_cast<uint32_t>(m >> 32);
    }
  }
}

__device__ __forceinline__ double IFPhiloxUniformDev(uint32_t key_lo,
                                                     uint32_t key_hi,
                                                     uint32_t tree_id,
                                                     uint32_t step,
                                                     uint32_t sub) {
  return static_cast<double>(IFPhiloxU32Dev(key_lo, key_hi, tree_id, step, sub, kIFDomainSplit) >> 8) *
         5.9604644775390625e-08;
}

__device__ __forceinline__ double IFPhiloxNormalDev(uint32_t key_lo,
                                                    uint32_t key_hi,
                                                    uint32_t tree_id,
                                                    uint32_t step,
                                                    uint32_t sub) {
  const uint4 r = IFPhilox10(make_uint4(tree_id, step, sub, kIFDomainNormal), make_uint2(key_lo, key_hi));
  const double u1 = (static_cast<double>(r.x >> 8) + 0.5) * 5.9604644775390625e-08;
  const double u2 = static_cast<double>(r.y >> 8) * 5.9604644775390625e-08;
  return sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
}

__device__ __forceinline__ double IFAvgPathLenDev(int32_t n) {
  if (n <= 1) {
    return 0.0;
  }
  if (n == 2) {
    return 1.0;
  }
  const double dn = static_cast<double>(n);
  return 2.0 * (log(dn - 1.0) + 0.5772156649015328606) - 2.0 * (dn - 1.0) / dn;
}

__device__ __forceinline__ int32_t SparseFYGetDev(
    const int32_t* sw_pos, const int32_t* sw_val, int32_t num_swaps, int32_t idx) {
  int32_t cur = idx;
  for (int32_t s = num_swaps - 1; s >= 0; --s) {
    if (cur == sw_pos[s]) {
      cur = sw_val[s];
    } else if (cur == sw_val[s]) {
      cur = sw_pos[s];
    }
  }
  return cur;
}

__device__ __forceinline__ double ObliqueCenteredDeltaDev(float v, double imp) {
  if (isnan(v)) {
    return 0.0;
  }
  if (isinf(v)) {
    return (v > 0.0f) ? kIFInfClamp : -kIFInfClamp;
  }
  return __dsub_rn(static_cast<double>(v), imp);
}

struct IFDevFrame {
  int32_t node_id;
  int32_t start;
  int32_t count;
  int32_t depth;
};

__device__ bool TryAxisFeatureDev(const float* __restrict__ data,
                                  int32_t ncol,
                                  const int32_t* s_rows,
                                  int32_t start,
                                  int32_t count,
                                  int32_t min_leaf,
                                  int32_t f,
                                  uint32_t key_lo,
                                  uint32_t key_hi,
                                  uint32_t u_tree,
                                  uint32_t* split_step,
                                  double* out_thresh,
                                  uint8_t* out_miss_left) {
  float fin_min = CUDART_INF_F;
  float fin_max = -CUDART_INF_F;
  int32_t fin_cnt = 0;
  int32_t neg_inf_cnt = 0;
  int32_t pos_inf_cnt = 0;
  int32_t nan_cnt = 0;

  for (int32_t i = 0; i < count; ++i) {
    const int32_t row = s_rows[start + i];
    const float v = data[static_cast<size_t>(row) * static_cast<size_t>(ncol) + static_cast<size_t>(f)];
    if (isnan(v)) {
      ++nan_cnt;
    } else if (isinf(v)) {
      if (v < 0.0f) {
        ++neg_inf_cnt;
      } else {
        ++pos_inf_cnt;
      }
    } else {
      if (v < fin_min) fin_min = v;
      if (v > fin_max) fin_max = v;
      ++fin_cnt;
    }
  }

  const bool has_finite_range = (fin_cnt >= 2 && fin_max > fin_min);
  const bool has_fin_inf_split = (fin_cnt >= 1 && (neg_inf_cnt > 0 || pos_inf_cnt > 0));
  const bool has_inf_split = (neg_inf_cnt > 0 && pos_inf_cnt > 0);
  if (!has_finite_range && !has_fin_inf_split && !has_inf_split) {
    return false;
  }

  const int32_t max_thresh_tries = (has_finite_range && min_leaf > 1) ? 8 : 1;
  for (int32_t tt = 0; tt < max_thresh_tries; ++tt) {
    double thresh = 0.0;
    if (has_finite_range) {
      const double u = IFPhiloxUniformDev(key_lo, key_hi, u_tree, (*split_step)++, static_cast<uint32_t>(tt));
      const double lo = static_cast<double>(fin_min);
      const double hi = static_cast<double>(fin_max);
      thresh = __dadd_rn(lo, __dmul_rn(u, __dsub_rn(hi, lo)));
      if (!(thresh < hi)) {
        thresh = nextafter(hi, lo);
      }
    } else if (has_fin_inf_split) {
      const double c = static_cast<double>(fin_min);
      thresh = (pos_inf_cnt > 0) ? c : nextafter(c, -CUDART_INF);
    } else {
      thresh = 0.0;
    }

    int32_t l_non_miss = 0;
    int32_t r_non_miss = 0;
    for (int32_t i = 0; i < count; ++i) {
      const int32_t row = s_rows[start + i];
      const float v = data[static_cast<size_t>(row) * static_cast<size_t>(ncol) + static_cast<size_t>(f)];
      if (!isnan(v)) {
        if (static_cast<double>(v) <= thresh) {
          ++l_non_miss;
        } else {
          ++r_non_miss;
        }
      }
    }

    uint8_t miss_left = (l_non_miss <= r_non_miss) ? 1u : 0u;
    int32_t l_tot = l_non_miss + (miss_left ? nan_cnt : 0);
    int32_t r_tot = count - l_tot;
    if ((l_tot < min_leaf || r_tot < min_leaf) && nan_cnt > 0) {
      const uint8_t alt_miss = 1u - miss_left;
      const int32_t alt_l = l_non_miss + (alt_miss ? nan_cnt : 0);
      const int32_t alt_r = count - alt_l;
      if (alt_l >= min_leaf && alt_r >= min_leaf) {
        miss_left = alt_miss;
        l_tot = alt_l;
        r_tot = alt_r;
      }
    }

    if (l_tot >= min_leaf && r_tot >= min_leaf) {
      *out_thresh = thresh;
      *out_miss_left = miss_left;
      return true;
    }
  }
  return false;
}

__global__ void IsolationForestFitKernel(const float* __restrict__ data,
                                         const int32_t* __restrict__ sample_rows,
                                         const int32_t ncol,
                                         const int32_t psi,
                                         const int32_t max_depth,
                                         const int32_t min_leaf,
                                         const int32_t stride_nodes,
                                         const int32_t split_axis,
                                         const int32_t k_obl,
                                         const uint32_t key_lo,
                                         const uint32_t key_hi,
                                         int32_t* __restrict__ left_child,
                                         int32_t* __restrict__ right_child,
                                         int32_t* __restrict__ split_feature,
                                         double* __restrict__ threshold,
                                         double* __restrict__ leaf_depth,
                                         uint8_t* __restrict__ missing_go_left,
                                         int32_t* __restrict__ proj_cols,
                                         double* __restrict__ proj_weights,
                                         double* __restrict__ proj_impute) {
  const int32_t tree_id = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const uint32_t u_tree = static_cast<uint32_t>(tree_id);
  const size_t base_node = static_cast<size_t>(tree_id) * static_cast<size_t>(stride_nodes);

  // Initialize ALL node metadata and projection buffers in parallel (eliminates uninitialized memory).
  for (int32_t i = tid; i < stride_nodes; i += kIFFitBlock) {
    const size_t gn = base_node + static_cast<size_t>(i);
    left_child[gn] = -1;
    right_child[gn] = -1;
    split_feature[gn] = 0;
    threshold[gn] = 0.0;
    leaf_depth[gn] = 0.0;
    missing_go_left[gn] = 1u;
    if (split_axis == kIsolationSplitSparseOblique) {
      const size_t pbase = gn * static_cast<size_t>(k_obl);
      for (int32_t j = 0; j < k_obl; ++j) {
        proj_cols[pbase + static_cast<size_t>(j)] = 0;
        proj_weights[pbase + static_cast<size_t>(j)] = 0.0;
        proj_impute[pbase + static_cast<size_t>(j)] = 0.0;
      }
    }
  }

  __shared__ int32_t s_rows[kIsolationMaxSharedSamples];
  __shared__ int32_t s_rows_tmp[kIsolationMaxSharedSamples];
  __shared__ double s_vals[kIsolationMaxSharedSamples];
  __shared__ IFDevFrame s_stack[kIFMaxStackDepth];
  __shared__ int32_t s_sp;
  __shared__ int32_t s_next_node;
  __shared__ uint32_t s_split_step;
  __shared__ IFDevFrame s_cur;
  __shared__ int32_t s_cols[kIsolationMaxObliqueFeatures];
  __shared__ double s_w[kIsolationMaxObliqueFeatures];
  __shared__ double s_imp[kIsolationMaxObliqueFeatures];
  __shared__ int32_t s_active_feats;
  __shared__ int32_t s_split_ok;

  // Load pre-sampled exact without-replacement rows in parallel.
  const size_t sample_base = static_cast<size_t>(tree_id) * static_cast<size_t>(psi);
  for (int32_t i = tid; i < psi; i += kIFFitBlock) {
    s_rows[i] = (sample_rows != nullptr)
                    ? sample_rows[sample_base + static_cast<size_t>(i)]
                    : static_cast<int32_t>(sample_base + static_cast<size_t>(i));
  }

  if (tid == 0) {
    s_stack[0] = IFDevFrame{0, 0, psi, 0};
    s_sp = 1;
    s_next_node = 1;
    s_split_step = 0u;
  }
  __syncthreads();

  while (true) {
    if (tid == 0) {
      if (s_sp > 0) {
        s_cur = s_stack[--s_sp];
      } else {
        s_cur.node_id = -1;
      }
    }
    __syncthreads();
    if (s_cur.node_id < 0) {
      break;
    }

    const int32_t node_id = s_cur.node_id;
    const int32_t start = s_cur.start;
    const int32_t cnt = s_cur.count;
    const int32_t depth = s_cur.depth;
    const size_t gn = base_node + static_cast<size_t>(node_id);

    if (cnt / 2 < min_leaf || depth >= max_depth || stride_nodes - s_next_node < 2) {
      if (tid == 0) {
        left_child[gn] = -1;
        right_child[gn] = -1;
        leaf_depth[gn] = __dadd_rn(static_cast<double>(depth), IFAvgPathLenDev(cnt));
      }
      __syncthreads();
      continue;
    }

    if (split_axis == kIsolationSplitAxisAligned) {
      if (tid == 0) {
        bool split_found = false;
        int32_t chosen_feat = 0;
        double chosen_thresh = 0.0;
        uint8_t chosen_miss_left = 1u;

        const int32_t n_rand = (ncol < kIFMaxAxisRandomTries) ? ncol : kIFMaxAxisRandomTries;
        int32_t picked[kIFMaxAxisRandomTries];
        int32_t sw_a[kIFMaxAxisRandomTries];
        int32_t sw_b[kIFMaxAxisRandomTries];
        int32_t n_swaps = 0;
        for (int32_t k = 0; k < n_rand; ++k) {
          const int32_t r = k + static_cast<int32_t>(IFPhiloxBoundedDev(
              key_lo, key_hi, u_tree, &s_split_step, static_cast<uint32_t>(k), kIFDomainSplit,
              static_cast<uint32_t>(ncol - k)));
          const int32_t cand = SparseFYGetDev(sw_a, sw_b, n_swaps, r);
          sw_a[n_swaps] = k;
          sw_b[n_swaps] = r;
          ++n_swaps;
          picked[k] = cand;
          if (TryAxisFeatureDev(data, ncol, s_rows, start, cnt, min_leaf, cand, key_lo, key_hi, u_tree,
                                &s_split_step, &chosen_thresh, &chosen_miss_left)) {
            chosen_feat = cand;
            split_found = true;
            break;
          }
        }

        if (!split_found && n_rand < ncol) {
          const int32_t start_f = static_cast<int32_t>(
              IFPhiloxBoundedDev(key_lo, key_hi, u_tree, &s_split_step, 0u, kIFDomainSplit, static_cast<uint32_t>(ncol)));
          for (int32_t step = 0; step < ncol; ++step) {
            const int32_t cand = (start_f + step) % ncol;
            bool tried = false;
            for (int32_t j = 0; j < n_rand; ++j) {
              if (picked[j] == cand) {
                tried = true;
                break;
              }
            }
            if (tried) {
              continue;
            }
            if (TryAxisFeatureDev(data, ncol, s_rows, start, cnt, min_leaf, cand, key_lo, key_hi, u_tree,
                                  &s_split_step, &chosen_thresh, &chosen_miss_left)) {
              chosen_feat = cand;
              split_found = true;
              break;
            }
          }
        }

        if (split_found) {
          int32_t lpos = 0;
          int32_t rpos = cnt;
          for (int32_t i = 0; i < cnt; ++i) {
            const int32_t row = s_rows[start + i];
            const float v = data[static_cast<size_t>(row) * static_cast<size_t>(ncol) + static_cast<size_t>(chosen_feat)];
            const bool go_left = isnan(v) ? (chosen_miss_left != 0u) : (static_cast<double>(v) <= chosen_thresh);
            if (go_left) {
              s_rows_tmp[lpos++] = row;
            } else {
              s_rows_tmp[--rpos] = row;
            }
          }
          for (int32_t i = 0; i < cnt; ++i) {
            s_rows[start + i] = s_rows_tmp[i];
          }
          const int32_t lc = s_next_node++;
          const int32_t rc = s_next_node++;
          left_child[gn] = lc;
          right_child[gn] = rc;
          split_feature[gn] = chosen_feat;
          threshold[gn] = chosen_thresh;
          missing_go_left[gn] = chosen_miss_left;
          s_stack[s_sp++] = IFDevFrame{rc, start + lpos, cnt - lpos, depth + 1};
          s_stack[s_sp++] = IFDevFrame{lc, start, lpos, depth + 1};
        } else {
          left_child[gn] = -1;
          right_child[gn] = -1;
          leaf_depth[gn] = __dadd_rn(static_cast<double>(depth), IFAvgPathLenDev(cnt));
        }
      }
      __syncthreads();
    } else {
      // Sparse-oblique split: deterministic two-pass variance + parallel centered projection.
      if (tid == 0) {
        s_split_ok = 0;
      }
      __syncthreads();

      const int32_t max_tries = 16;
      for (int32_t attempt = 0; attempt < max_tries; ++attempt) {
        if (tid == 0) {
          int32_t sw_a[kIsolationMaxObliqueFeatures];
          int32_t sw_b[kIsolationMaxObliqueFeatures];
          for (int32_t j = 0; j < k_obl; ++j) {
            const int32_t r = j + static_cast<int32_t>(IFPhiloxBoundedDev(
                key_lo, key_hi, u_tree, &s_split_step, static_cast<uint32_t>(j), kIFDomainSplit,
                static_cast<uint32_t>(ncol - j)));
            s_cols[j] = SparseFYGetDev(sw_a, sw_b, j, r);
            sw_a[j] = j;
            sw_b[j] = r;
          }

          int32_t active_feats = 0;
          double max_abs_w = 0.0;
          for (int32_t j = 0; j < k_obl; ++j) {
            const int32_t f = s_cols[j];
            double sum = 0.0;
            float fmin = CUDART_INF_F;
            float fmax = -CUDART_INF_F;
            int32_t fcnt = 0;
            for (int32_t i = 0; i < cnt; ++i) {
              const int32_t row = s_rows[start + i];
              const float v = data[static_cast<size_t>(row) * static_cast<size_t>(ncol) + static_cast<size_t>(f)];
              if (isfinite(v)) {
                sum = __dadd_rn(sum, static_cast<double>(v));
                if (v < fmin) fmin = v;
                if (v > fmax) fmax = v;
                ++fcnt;
              }
            }
            const double mean = (fcnt > 0) ? __ddiv_rn(sum, static_cast<double>(fcnt)) : 0.0;
            s_imp[j] = mean;
            double var = 0.0;
            if (fcnt >= 2 && fmax > fmin) {
              double sse = 0.0;
              for (int32_t i = 0; i < cnt; ++i) {
                const int32_t row = s_rows[start + i];
                const float v = data[static_cast<size_t>(row) * static_cast<size_t>(ncol) + static_cast<size_t>(f)];
                if (isfinite(v)) {
                  const double d = __dsub_rn(static_cast<double>(v), mean);
                  sse = __dadd_rn(sse, __dmul_rn(d, d));
                }
              }
              var = __ddiv_rn(sse, static_cast<double>(fcnt));
            }
            const double n_draw = IFPhiloxNormalDev(key_lo, key_hi, u_tree, s_split_step++, static_cast<uint32_t>(j));
            if (fcnt >= 2 && fmax > fmin && var > 0.0 && isfinite(var)) {
              const double std_v = sqrt(var);
              const double w = __ddiv_rn(n_draw, std_v);
              if (isfinite(w) && fabs(w) > 0.0) {
                s_w[j] = w;
                if (fabs(w) > max_abs_w) {
                  max_abs_w = fabs(w);
                }
                ++active_feats;
              } else {
                s_w[j] = 0.0;
              }
            } else {
              s_w[j] = 0.0;
            }
          }
          if (active_feats > 0 && max_abs_w > 0.0 && isfinite(max_abs_w)) {
            const double inv_scale = __ddiv_rn(1.0, max_abs_w);
            for (int32_t j = 0; j < k_obl; ++j) {
              s_w[j] = __dmul_rn(s_w[j], inv_scale);
            }
            s_active_feats = active_feats;
          } else {
            s_active_feats = 0;
          }
        }
        __syncthreads();

        if (s_active_feats == 0) {
          continue;
        }

        // Compute centered projections in parallel across threads.
        for (int32_t i = tid; i < cnt; i += kIFFitBlock) {
          const int32_t row = s_rows[start + i];
          const float* row_ptr = data + static_cast<size_t>(row) * static_cast<size_t>(ncol);
          double z = 0.0;
          for (int32_t j = 0; j < k_obl; ++j) {
            const double w = s_w[j];
            if (w != 0.0) {
              const double dx = ObliqueCenteredDeltaDev(row_ptr[s_cols[j]], s_imp[j]);
              z = __dadd_rn(z, __dmul_rn(w, dx));
            }
          }
          s_vals[i] = z;
        }
        __syncthreads();

        if (tid == 0) {
          double min_z = CUDART_INF;
          double max_z = -CUDART_INF;
          for (int32_t i = 0; i < cnt; ++i) {
            const double z = s_vals[i];
            if (z < min_z) min_z = z;
            if (z > max_z) max_z = z;
          }

          if (isfinite(min_z) && isfinite(max_z) && max_z > min_z) {
            const int32_t max_thresh_tries = (min_leaf > 1) ? 8 : 1;
            for (int32_t tt = 0; tt < max_thresh_tries; ++tt) {
              const double u = IFPhiloxUniformDev(key_lo, key_hi, u_tree, s_split_step++, static_cast<uint32_t>(tt));
              double thresh = __dadd_rn(min_z, __dmul_rn(u, __dsub_rn(max_z, min_z)));
              if (!(thresh < max_z)) {
                thresh = nextafter(max_z, min_z);
              }
              int32_t lpos = 0;
              for (int32_t i = 0; i < cnt; ++i) {
                if (s_vals[i] <= thresh) {
                  ++lpos;
                }
              }
              if (lpos >= min_leaf && cnt - lpos >= min_leaf) {
                int32_t lp = 0;
                int32_t rp = cnt;
                for (int32_t i = 0; i < cnt; ++i) {
                  const int32_t row = s_rows[start + i];
                  if (s_vals[i] <= thresh) {
                    s_rows_tmp[lp++] = row;
                  } else {
                    s_rows_tmp[--rp] = row;
                  }
                }
                for (int32_t i = 0; i < cnt; ++i) {
                  s_rows[start + i] = s_rows_tmp[i];
                }
                const int32_t lc = s_next_node++;
                const int32_t rc = s_next_node++;
                left_child[gn] = lc;
                right_child[gn] = rc;
                split_feature[gn] = 0;
                threshold[gn] = thresh;
                missing_go_left[gn] = 1u;
                const size_t pbase = gn * static_cast<size_t>(k_obl);
                for (int32_t j = 0; j < k_obl; ++j) {
                  proj_cols[pbase + static_cast<size_t>(j)] = s_cols[j];
                  proj_weights[pbase + static_cast<size_t>(j)] = s_w[j];
                  proj_impute[pbase + static_cast<size_t>(j)] = s_imp[j];
                }
                s_stack[s_sp++] = IFDevFrame{rc, start + lp, cnt - lp, depth + 1};
                s_stack[s_sp++] = IFDevFrame{lc, start, lp, depth + 1};
                s_split_ok = 1;
                break;
              }
            }
          }
        }
        __syncthreads();
        if (s_split_ok != 0) {
          break;
        }
      }

      if (s_split_ok == 0) {
        if (tid == 0) {
          left_child[gn] = -1;
          right_child[gn] = -1;
          leaf_depth[gn] = __dadd_rn(static_cast<double>(depth), IFAvgPathLenDev(cnt));
        }
        __syncthreads();
      }
    }
  }
}

__global__ void IsolationForestScoreKernel(const float* __restrict__ data,
                                           const int64_t nrow,
                                           const int32_t ncol,
                                           const int32_t num_trees,
                                           const int32_t stride_nodes,
                                           const int32_t split_axis,
                                           const int32_t k_obl,
                                           const double inv_num_trees,
                                           const double c_psi,
                                           const int32_t* __restrict__ left_child,
                                           const int32_t* __restrict__ right_child,
                                           const int32_t* __restrict__ split_feature,
                                           const double* __restrict__ threshold,
                                           const double* __restrict__ leaf_depth,
                                           const uint8_t* __restrict__ missing_go_left,
                                           const int32_t* __restrict__ proj_cols,
                                           const double* __restrict__ proj_weights,
                                           const double* __restrict__ proj_impute,
                                           double* __restrict__ out_scores) {
  const int64_t r = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                    static_cast<int64_t>(threadIdx.x);
  if (r >= nrow) {
    return;
  }
  const float* row = data + static_cast<size_t>(r) * static_cast<size_t>(ncol);
  double sum_depth = 0.0;
  for (int32_t t = 0; t < num_trees; ++t) {
    const size_t base = static_cast<size_t>(t) * static_cast<size_t>(stride_nodes);
    int32_t node = 0;
    while (true) {
      const size_t gn = base + static_cast<size_t>(node);
      const int32_t lc = left_child[gn];
      if (lc < 0) {
        sum_depth = __dadd_rn(sum_depth, leaf_depth[gn]);
        break;
      }
      bool go_left = false;
      if (split_axis == kIsolationSplitAxisAligned) {
        const float v = row[split_feature[gn]];
        go_left = isnan(v) ? (missing_go_left[gn] != 0u) : (static_cast<double>(v) <= threshold[gn]);
      } else {
        const size_t pbase = gn * static_cast<size_t>(k_obl);
        double z = 0.0;
        for (int32_t j = 0; j < k_obl; ++j) {
          const double w = proj_weights[pbase + static_cast<size_t>(j)];
          if (w != 0.0) {
            const float v = row[proj_cols[pbase + static_cast<size_t>(j)]];
            const double dx = ObliqueCenteredDeltaDev(v, proj_impute[pbase + static_cast<size_t>(j)]);
            z = __dadd_rn(z, __dmul_rn(w, dx));
          }
        }
        go_left = (z <= threshold[gn]);
      }
      node = go_left ? lc : right_child[gn];
    }
  }
  const double mean_depth = __dmul_rn(sum_depth, inv_num_trees);
  out_scores[r] = exp2(-__ddiv_rn(mean_depth, c_psi));
}

}  // namespace

struct CUDADeviceIsolationForest {
  int device_id = 0;
  int32_t* left_child = nullptr;
  int32_t* right_child = nullptr;
  int32_t* split_feature = nullptr;
  double* threshold = nullptr;
  double* leaf_depth = nullptr;
  uint8_t* missing_go_left = nullptr;
  int32_t* proj_cols = nullptr;
  double* proj_weights = nullptr;
  double* proj_impute = nullptr;
};

void CUDADeviceIsolationForestDeleter::operator()(CUDADeviceIsolationForest* ptr) const noexcept {
  if (ptr == nullptr) {
    return;
  }
  ScopedCUDADevice guard(ptr->device_id, /*strict=*/false);
  FreeDeviceBufferNoThrow(ptr->left_child);
  FreeDeviceBufferNoThrow(ptr->right_child);
  FreeDeviceBufferNoThrow(ptr->split_feature);
  FreeDeviceBufferNoThrow(ptr->threshold);
  FreeDeviceBufferNoThrow(ptr->leaf_depth);
  FreeDeviceBufferNoThrow(ptr->missing_go_left);
  FreeDeviceBufferNoThrow(ptr->proj_cols);
  FreeDeviceBufferNoThrow(ptr->proj_weights);
  FreeDeviceBufferNoThrow(ptr->proj_impute);
  delete ptr;
}

namespace {

void EnsureDeviceForestLocked(const IsolationForestModel& model) {
  if (model.device_forest != nullptr) {
    return;
  }
  ScopedCUDADevice guard(model.device_id);
  std::unique_ptr<CUDADeviceIsolationForest, CUDADeviceIsolationForestDeleter> df(new CUDADeviceIsolationForest());
  df->device_id = model.device_id;
  const size_t total_nodes = static_cast<size_t>(model.num_trees) * static_cast<size_t>(model.stride_nodes);
  df->left_child = AllocDeviceBuffer<int32_t>(total_nodes);
  df->right_child = AllocDeviceBuffer<int32_t>(total_nodes);
  df->split_feature = AllocDeviceBuffer<int32_t>(total_nodes);
  df->threshold = AllocDeviceBuffer<double>(total_nodes);
  df->leaf_depth = AllocDeviceBuffer<double>(total_nodes);
  df->missing_go_left = AllocDeviceBuffer<uint8_t>(total_nodes);

  CUDASUCCESS_OR_FATAL(cudaMemcpy(df->left_child, model.left_child.data(), total_nodes * sizeof(int32_t), cudaMemcpyHostToDevice));
  CUDASUCCESS_OR_FATAL(cudaMemcpy(df->right_child, model.right_child.data(), total_nodes * sizeof(int32_t), cudaMemcpyHostToDevice));
  CUDASUCCESS_OR_FATAL(cudaMemcpy(df->split_feature, model.split_feature.data(), total_nodes * sizeof(int32_t), cudaMemcpyHostToDevice));
  CUDASUCCESS_OR_FATAL(cudaMemcpy(df->threshold, model.threshold.data(), total_nodes * sizeof(double), cudaMemcpyHostToDevice));
  CUDASUCCESS_OR_FATAL(cudaMemcpy(df->leaf_depth, model.leaf_depth.data(), total_nodes * sizeof(double), cudaMemcpyHostToDevice));
  CUDASUCCESS_OR_FATAL(cudaMemcpy(df->missing_go_left, model.missing_go_left.data(), total_nodes * sizeof(uint8_t), cudaMemcpyHostToDevice));

  if (model.split_axis == kIsolationSplitSparseOblique) {
    const size_t total_proj = total_nodes * static_cast<size_t>(model.oblique_num_features);
    df->proj_cols = AllocDeviceBuffer<int32_t>(total_proj);
    df->proj_weights = AllocDeviceBuffer<double>(total_proj);
    df->proj_impute = AllocDeviceBuffer<double>(total_proj);
    CUDASUCCESS_OR_FATAL(cudaMemcpy(df->proj_cols, model.proj_cols.data(), total_proj * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDASUCCESS_OR_FATAL(cudaMemcpy(df->proj_weights, model.proj_weights.data(), total_proj * sizeof(double), cudaMemcpyHostToDevice));
    CUDASUCCESS_OR_FATAL(cudaMemcpy(df->proj_impute, model.proj_impute.data(), total_proj * sizeof(double), cudaMemcpyHostToDevice));
  }
  model.device_forest = std::move(df);
}

}  // namespace

void FitIsolationForestCUDA(const float* data_row_major,
                            int64_t nrow,
                            const int32_t* sample_rows,
                            IsolationForestModel* model) {
  CHECK_NOTNULL(data_row_major);
  CHECK_NOTNULL(sample_rows);
  CHECK_NOTNULL(model);
  CHECK_GE(model->num_trees, 1);
  CHECK_LE(model->effective_samples, kIsolationMaxSharedSamples);
  CHECK_LE(model->max_depth, kIsolationMaxDepth);
  if (model->split_axis == kIsolationSplitSparseOblique) {
    CHECK_GE(model->oblique_num_features, 1);
    CHECK_LE(model->oblique_num_features, kIsolationMaxObliqueFeatures);
  }

  ScopedCUDADevice guard(model->device_id);
  const size_t total_nodes = static_cast<size_t>(model->num_trees) * static_cast<size_t>(model->stride_nodes);
  const size_t total_samples = static_cast<size_t>(model->num_trees) * static_cast<size_t>(model->effective_samples);
  const int32_t ncol = model->num_features;

  std::unique_ptr<CUDADeviceIsolationForest, CUDADeviceIsolationForestDeleter> df(new CUDADeviceIsolationForest());
  df->device_id = model->device_id;
  df->left_child = AllocDeviceBuffer<int32_t>(total_nodes);
  df->right_child = AllocDeviceBuffer<int32_t>(total_nodes);
  df->split_feature = AllocDeviceBuffer<int32_t>(total_nodes);
  df->threshold = AllocDeviceBuffer<double>(total_nodes);
  df->leaf_depth = AllocDeviceBuffer<double>(total_nodes);
  df->missing_go_left = AllocDeviceBuffer<uint8_t>(total_nodes);
  if (model->split_axis == kIsolationSplitSparseOblique) {
    const size_t total_proj = total_nodes * static_cast<size_t>(model->oblique_num_features);
    df->proj_cols = AllocDeviceBuffer<int32_t>(total_proj);
    df->proj_weights = AllocDeviceBuffer<double>(total_proj);
    df->proj_impute = AllocDeviceBuffer<double>(total_proj);
  }

  // Upload only the gathered sampled rows when nrow > num_trees * psi (avoids OOM on 100M-row tables).
  NoThrowDeviceBuffer<float> d_data;
  NoThrowDeviceBuffer<int32_t> d_sample_rows;
  const bool use_compact = (static_cast<uint64_t>(nrow) > static_cast<uint64_t>(total_samples));
  if (use_compact) {
    std::vector<float> compact(total_samples * static_cast<size_t>(ncol));
    const size_t row_bytes = static_cast<size_t>(ncol) * sizeof(float);
    for (size_t i = 0; i < total_samples; ++i) {
      const int32_t r = sample_rows[i];
      std::memcpy(compact.data() + i * static_cast<size_t>(ncol),
                  data_row_major + static_cast<size_t>(r) * static_cast<size_t>(ncol),
                  row_bytes);
    }
    d_data.device_id = model->device_id;
    d_data.ptr = AllocDeviceBuffer<float>(compact.size());
    CUDASUCCESS_OR_FATAL(cudaMemcpy(d_data.ptr, compact.data(), compact.size() * sizeof(float), cudaMemcpyHostToDevice));
  } else {
    const size_t total_elems = static_cast<size_t>(nrow) * static_cast<size_t>(ncol);
    d_data.device_id = model->device_id;
    d_data.ptr = AllocDeviceBuffer<float>(total_elems);
    CUDASUCCESS_OR_FATAL(cudaMemcpy(d_data.ptr, data_row_major, total_elems * sizeof(float), cudaMemcpyHostToDevice));

    d_sample_rows.device_id = model->device_id;
    d_sample_rows.ptr = AllocDeviceBuffer<int32_t>(total_samples);
    CUDASUCCESS_OR_FATAL(cudaMemcpy(d_sample_rows.ptr, sample_rows, total_samples * sizeof(int32_t), cudaMemcpyHostToDevice));
  }

  const uint32_t key_lo = static_cast<uint32_t>(model->seed & 0xFFFFFFFFULL);
  const uint32_t key_hi = static_cast<uint32_t>(model->seed >> 32);
  IsolationForestFitKernel<<<model->num_trees, kIFFitBlock>>>(
      d_data.ptr,
      d_sample_rows.ptr,
      ncol,
      model->effective_samples,
      model->max_depth,
      model->min_samples_leaf,
      model->stride_nodes,
      model->split_axis,
      model->oblique_num_features,
      key_lo,
      key_hi,
      df->left_child,
      df->right_child,
      df->split_feature,
      df->threshold,
      df->leaf_depth,
      df->missing_go_left,
      df->proj_cols,
      df->proj_weights,
      df->proj_impute);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  SynchronizeCUDADevice(__FILE__, __LINE__);

  model->device_forest = std::move(df);
  model->host_synced = false;
}

void SyncIsolationForestToHostCUDA(const IsolationForestModel& model) {
  std::lock_guard<std::mutex> lock(model.sync_mutex);
  if (model.host_synced) {
    return;
  }
  CHECK_NOTNULL(model.device_forest.get());
  ScopedCUDADevice guard(model.device_forest->device_id);
  const size_t total_nodes = static_cast<size_t>(model.num_trees) * static_cast<size_t>(model.stride_nodes);

  std::vector<int32_t> left_child(total_nodes);
  std::vector<int32_t> right_child(total_nodes);
  std::vector<int32_t> split_feature(total_nodes);
  std::vector<double> threshold(total_nodes);
  std::vector<double> leaf_depth(total_nodes);
  std::vector<uint8_t> missing_go_left(total_nodes);

  CUDASUCCESS_OR_FATAL(cudaMemcpy(left_child.data(), model.device_forest->left_child, total_nodes * sizeof(int32_t), cudaMemcpyDeviceToHost));
  CUDASUCCESS_OR_FATAL(cudaMemcpy(right_child.data(), model.device_forest->right_child, total_nodes * sizeof(int32_t), cudaMemcpyDeviceToHost));
  CUDASUCCESS_OR_FATAL(cudaMemcpy(split_feature.data(), model.device_forest->split_feature, total_nodes * sizeof(int32_t), cudaMemcpyDeviceToHost));
  CUDASUCCESS_OR_FATAL(cudaMemcpy(threshold.data(), model.device_forest->threshold, total_nodes * sizeof(double), cudaMemcpyDeviceToHost));
  CUDASUCCESS_OR_FATAL(cudaMemcpy(leaf_depth.data(), model.device_forest->leaf_depth, total_nodes * sizeof(double), cudaMemcpyDeviceToHost));
  CUDASUCCESS_OR_FATAL(cudaMemcpy(missing_go_left.data(), model.device_forest->missing_go_left, total_nodes * sizeof(uint8_t), cudaMemcpyDeviceToHost));

  if (model.split_axis == kIsolationSplitSparseOblique) {
    const size_t total_proj = total_nodes * static_cast<size_t>(model.oblique_num_features);
    std::vector<int32_t> proj_cols(total_proj);
    std::vector<double> proj_weights(total_proj);
    std::vector<double> proj_impute(total_proj);
    CUDASUCCESS_OR_FATAL(cudaMemcpy(proj_cols.data(), model.device_forest->proj_cols, total_proj * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDASUCCESS_OR_FATAL(cudaMemcpy(proj_weights.data(), model.device_forest->proj_weights, total_proj * sizeof(double), cudaMemcpyDeviceToHost));
    CUDASUCCESS_OR_FATAL(cudaMemcpy(proj_impute.data(), model.device_forest->proj_impute, total_proj * sizeof(double), cudaMemcpyDeviceToHost));
    model.proj_cols = std::move(proj_cols);
    model.proj_weights = std::move(proj_weights);
    model.proj_impute = std::move(proj_impute);
  }

  model.left_child = std::move(left_child);
  model.right_child = std::move(right_child);
  model.split_feature = std::move(split_feature);
  model.threshold = std::move(threshold);
  model.leaf_depth = std::move(leaf_depth);
  model.missing_go_left = std::move(missing_go_left);
  model.host_synced = true;
}

void ScoreIsolationForestCUDA(const IsolationForestModel& model,
                              const float* data_row_major,
                              int64_t nrow,
                              double* out_scores) {
  if (nrow <= 0) {
    return;
  }
  const CUDADeviceIsolationForest* df = nullptr;
  {
    std::lock_guard<std::mutex> lock(model.sync_mutex);
    EnsureDeviceForestLocked(model);
    df = model.device_forest.get();
  }
  ScopedCUDADevice guard(df->device_id);
  const int32_t ncol = model.num_features;
  const double inv_num_trees = 1.0 / static_cast<double>(model.num_trees);
  const double c_psi = model.avg_path_length_psi;

  const int64_t chunk_cap = std::min<int64_t>(nrow, kIFScoreChunkRows);
  NoThrowDeviceBuffer<float> d_chunk_x(static_cast<size_t>(chunk_cap) * static_cast<size_t>(ncol), df->device_id);
  NoThrowDeviceBuffer<double> d_chunk_out(static_cast<size_t>(chunk_cap), df->device_id);

  int64_t offset = 0;
  while (offset < nrow) {
    const int64_t cur_rows = std::min<int64_t>(chunk_cap, nrow - offset);
    CUDASUCCESS_OR_FATAL(cudaMemcpy(
        d_chunk_x.ptr,
        data_row_major + static_cast<size_t>(offset) * static_cast<size_t>(ncol),
        static_cast<size_t>(cur_rows) * static_cast<size_t>(ncol) * sizeof(float),
        cudaMemcpyHostToDevice));

    const int num_blocks = static_cast<int>((cur_rows + kIFScoreBlock - 1) / kIFScoreBlock);
    IsolationForestScoreKernel<<<num_blocks, kIFScoreBlock>>>(
        d_chunk_x.ptr,
        cur_rows,
        ncol,
        model.num_trees,
        model.stride_nodes,
        model.split_axis,
        model.oblique_num_features,
        inv_num_trees,
        c_psi,
        df->left_child,
        df->right_child,
        df->split_feature,
        df->threshold,
        df->leaf_depth,
        df->missing_go_left,
        df->proj_cols,
        df->proj_weights,
        df->proj_impute,
        d_chunk_out.ptr);
    CUDASUCCESS_OR_FATAL(cudaGetLastError());

    CUDASUCCESS_OR_FATAL(cudaMemcpy(
        out_scores + offset,
        d_chunk_out.ptr,
        static_cast<size_t>(cur_rows) * sizeof(double),
        cudaMemcpyDeviceToHost));
    offset += cur_rows;
  }
}

}  // namespace Falcata

#endif  // USE_CUDA
