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
#include <limits>
#include <memory>
#include <utility>

namespace Falcata {

struct CUDADeviceIsolationForest {
  int device_id = 0;
  CUDAVector<int32_t> left_child;
  CUDAVector<int32_t> right_child;
  CUDAVector<int32_t> split_feature;
  CUDAVector<float> threshold;
  CUDAVector<float> leaf_depth;
  CUDAVector<uint8_t> missing_go_left;
  CUDAVector<int32_t> proj_cols;
  CUDAVector<float> proj_weights;
  CUDAVector<float> proj_impute;
};

void CUDADeviceIsolationForestDeleter::operator()(CUDADeviceIsolationForest* ptr) const {
  delete ptr;
}

namespace {

constexpr int kIFFitBlock = 128;
constexpr int kIFScoreBlock = 256;
constexpr int kIFMaxStackDepth = 36;
constexpr int64_t kIFScoreChunkRows = 65536;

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

__device__ __forceinline__ uint32_t IFPhiloxU32Dev(uint32_t seed, uint32_t tree_id, uint32_t step, uint32_t sub) {
  return IFPhilox10(make_uint4(tree_id, step, sub, 0x49534F46u), make_uint2(seed, 0x9E3779B9u)).x;
}

__device__ __forceinline__ float IFPhiloxUniformDev(uint32_t seed, uint32_t tree_id, uint32_t step, uint32_t sub) {
  return static_cast<float>(IFPhiloxU32Dev(seed, tree_id, step, sub) >> 8) * 5.9604644775390625e-08f;
}

__device__ __forceinline__ float IFPhiloxNormalDev(uint32_t seed, uint32_t tree_id, uint32_t step, uint32_t sub) {
  const uint4 r = IFPhilox10(make_uint4(tree_id, step, sub, 0x49534F4Eu), make_uint2(seed, 0x9E3779B9u));
  const double u1 = (static_cast<double>(r.x >> 8) + 0.5) * 5.9604644775390625e-08;
  const double u2 = static_cast<double>(r.y >> 8) * 5.9604644775390625e-08;
  return static_cast<float>(sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2));
}

__device__ __forceinline__ float IFAvgPathLenDev(int32_t n) {
  if (n <= 1) {
    return 0.0f;
  }
  if (n == 2) {
    return 1.0f;
  }
  const double dn = static_cast<double>(n);
  return static_cast<float>(2.0 * (log(dn - 1.0) + 0.5772156649015328606) - 2.0 * (dn - 1.0) / dn);
}

struct IFDevFrame {
  int32_t node_id;
  int32_t start;
  int32_t count;
  int32_t depth;
};

__global__ void IsolationForestFitKernel(const float* __restrict__ data,
                                         const int64_t nrow,
                                         const int32_t ncol,
                                         const int32_t psi,
                                         const int32_t max_depth,
                                         const int32_t min_leaf,
                                         const int32_t stride_nodes,
                                         const int32_t split_axis,
                                         const int32_t k_obl,
                                         const uint32_t seed,
                                         int32_t* __restrict__ left_child,
                                         int32_t* __restrict__ right_child,
                                         int32_t* __restrict__ split_feature,
                                         float* __restrict__ threshold,
                                         float* __restrict__ leaf_depth,
                                         uint8_t* __restrict__ missing_go_left,
                                         int32_t* __restrict__ proj_cols,
                                         float* __restrict__ proj_weights,
                                         float* __restrict__ proj_impute) {
  const int32_t tree_id = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const uint32_t u_tree = static_cast<uint32_t>(tree_id);
  const size_t base_node = static_cast<size_t>(tree_id) * static_cast<size_t>(stride_nodes);

  // Initialize node metadata to leaf defaults in parallel.
  for (int32_t n = tid; n < stride_nodes; n += kIFFitBlock) {
    left_child[base_node + static_cast<size_t>(n)] = -1;
    right_child[base_node + static_cast<size_t>(n)] = -1;
    split_feature[base_node + static_cast<size_t>(n)] = 0;
    threshold[base_node + static_cast<size_t>(n)] = 0.0f;
    leaf_depth[base_node + static_cast<size_t>(n)] = 0.0f;
    missing_go_left[base_node + static_cast<size_t>(n)] = 1u;
  }

  __shared__ int32_t s_rows[kIsolationMaxSharedSamples];
  __shared__ int32_t s_rows_tmp[kIsolationMaxSharedSamples];
  __shared__ float s_vals[kIsolationMaxSharedSamples];
  __shared__ IFDevFrame s_stack[kIFMaxStackDepth];
  __shared__ int32_t s_sp;
  __shared__ int32_t s_next_node;
  __shared__ uint32_t s_split_step;
  __shared__ IFDevFrame s_cur;
  __shared__ int32_t s_cand_feat;
  __shared__ int32_t s_cols[kIsolationMaxObliqueFeatures];
  __shared__ float s_w[kIsolationMaxObliqueFeatures];
  __shared__ float s_imp[kIsolationMaxObliqueFeatures];
  __shared__ int32_t s_split_found;
  __shared__ float s_reduce_min[4];
  __shared__ float s_reduce_max[4];
  __shared__ int32_t s_reduce_cnt[4];
  __shared__ double s_reduce_sum[4];
  __shared__ double s_reduce_sum2[4];

  // Step 1: Deterministic without-replacement sampling of psi rows (identical to FitSingleTreeCPU).
  if (tid == 0) {
    if (psi >= nrow) {
      for (int32_t i = 0; i < psi; ++i) {
        s_rows[i] = i;
      }
    } else {
      uint32_t draw_step = 0;
      for (int32_t i = 0; i < psi; ++i) {
        int32_t candidate = 0;
        for (int attempt = 0; attempt < 64; ++attempt) {
          const uint32_t r = IFPhiloxU32Dev(seed, u_tree, draw_step++, 0u);
          candidate = static_cast<int32_t>(static_cast<uint64_t>(r) % static_cast<uint64_t>(nrow));
          bool dup = false;
          for (int32_t j = 0; j < i; ++j) {
            if (s_rows[j] == candidate) {
              dup = true;
              break;
            }
          }
          if (!dup) {
            break;
          }
        }
        s_rows[i] = candidate;
      }
    }
    s_stack[0] = IFDevFrame{0, 0, psi, 0};
    s_sp = 1;
    s_next_node = 1;
    s_split_step = 100000u;
  }
  __syncthreads();

  const int lane = tid & 31;
  const int warp = tid >> 5;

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

    if (cnt <= min_leaf || depth >= max_depth || s_next_node + 2 > stride_nodes) {
      if (tid == 0) {
        left_child[gn] = -1;
        right_child[gn] = -1;
        leaf_depth[gn] = static_cast<float>(depth) + IFAvgPathLenDev(cnt);
      }
      __syncthreads();
      continue;
    }

    if (tid == 0) {
      s_split_found = 0;
    }
    __syncthreads();

    if (split_axis == kIsolationSplitAxisAligned) {
      const int32_t max_tries = (ncol < 32) ? ncol : 32;
      for (int32_t attempt = 0; attempt < max_tries; ++attempt) {
        if (tid == 0) {
          const uint32_t r = IFPhiloxU32Dev(seed, u_tree, s_split_step++, static_cast<uint32_t>(attempt));
          s_cand_feat = static_cast<int32_t>(r % static_cast<uint32_t>(ncol));
        }
        __syncthreads();

        const int32_t f = s_cand_feat;
        float tmin = CUDART_INF_F;
        float tmax = -CUDART_INF_F;
        int32_t tcnt = 0;
        for (int32_t i = tid; i < cnt; i += kIFFitBlock) {
          const int32_t row = s_rows[start + i];
          const float v = data[static_cast<size_t>(row) * static_cast<size_t>(ncol) + static_cast<size_t>(f)];
          s_vals[i] = v;
          if (isfinite(v)) {
            tmin = fminf(tmin, v);
            tmax = fmaxf(tmax, v);
            ++tcnt;
          }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          tmin = fminf(tmin, __shfl_down_sync(0xffffffffu, tmin, o));
          tmax = fmaxf(tmax, __shfl_down_sync(0xffffffffu, tmax, o));
          tcnt += __shfl_down_sync(0xffffffffu, tcnt, o);
        }
        if (lane == 0) {
          s_reduce_min[warp] = tmin;
          s_reduce_max[warp] = tmax;
          s_reduce_cnt[warp] = tcnt;
        }
        __syncthreads();
        if (tid == 0) {
          float bmin = s_reduce_min[0];
          float bmax = s_reduce_max[0];
          int32_t bcnt = s_reduce_cnt[0];
          for (int w = 1; w < 4; ++w) {
            bmin = fminf(bmin, s_reduce_min[w]);
            bmax = fmaxf(bmax, s_reduce_max[w]);
            bcnt += s_reduce_cnt[w];
          }
          if (bcnt >= 2 && bmax > bmin) {
            const float u = IFPhiloxUniformDev(seed, u_tree, s_split_step++, 1u);
            float thresh = bmin + u * (bmax - bmin);
            if (!(thresh < bmax)) {
              thresh = bmin;
            }
            int32_t n_left_fin = 0;
            int32_t n_right_fin = 0;
            for (int32_t i = 0; i < cnt; ++i) {
              const float v = s_vals[i];
              if (isfinite(v)) {
                if (v <= thresh) {
                  ++n_left_fin;
                } else {
                  ++n_right_fin;
                }
              }
            }
            if (n_left_fin > 0 && n_right_fin > 0) {
              const uint8_t miss_left = (n_left_fin <= n_right_fin) ? 1u : 0u;
              int32_t lpos = 0;
              int32_t rpos = cnt;
              for (int32_t i = 0; i < cnt; ++i) {
                const float v = s_vals[i];
                const bool go_left = isfinite(v) ? (v <= thresh) : (miss_left != 0u);
                if (go_left) {
                  s_rows_tmp[lpos++] = s_rows[start + i];
                } else {
                  s_rows_tmp[--rpos] = s_rows[start + i];
                }
              }
              for (int32_t i = 0; i < cnt; ++i) {
                s_rows[start + i] = s_rows_tmp[i];
              }
              const int32_t left_id = s_next_node++;
              const int32_t right_id = s_next_node++;
              left_child[gn] = left_id;
              right_child[gn] = right_id;
              split_feature[gn] = f;
              threshold[gn] = thresh;
              missing_go_left[gn] = miss_left;
              s_stack[s_sp++] = IFDevFrame{right_id, start + lpos, cnt - lpos, depth + 1};
              s_stack[s_sp++] = IFDevFrame{left_id, start, lpos, depth + 1};
              s_split_found = 1;
            }
          }
        }
        __syncthreads();
        if (s_split_found != 0) {
          break;
        }
      }
    } else {
      // Sparse oblique split with per-node std normalization (matching FitSingleTreeCPU).
      for (int32_t attempt = 0; attempt < 8; ++attempt) {
        if (tid == 0) {
          for (int32_t j = 0; j < k_obl; ++j) {
            int32_t col = 0;
            for (int tr = 0; tr < 16; ++tr) {
              const uint32_t r = IFPhiloxU32Dev(seed, u_tree, s_split_step++, static_cast<uint32_t>(j * 16 + tr));
              col = static_cast<int32_t>(r % static_cast<uint32_t>(ncol));
              bool dup = false;
              for (int32_t q = 0; q < j; ++q) {
                if (s_cols[q] == col) {
                  dup = true;
                  break;
                }
              }
              if (!dup) {
                break;
              }
            }
            s_cols[j] = col;
            s_w[j] = IFPhiloxNormalDev(seed, u_tree, s_split_step++, static_cast<uint32_t>(j));
            s_imp[j] = 0.0f;
          }
        }
        __syncthreads();

        // Compute per-feature node mean and std in parallel across block threads.
        for (int32_t j = 0; j < k_obl; ++j) {
          const int32_t c = s_cols[j];
          double tsum = 0.0;
          double tsum2 = 0.0;
          int32_t tcnt = 0;
          for (int32_t i = tid; i < cnt; i += kIFFitBlock) {
            const int32_t row = s_rows[start + i];
            const float v = data[static_cast<size_t>(row) * static_cast<size_t>(ncol) + static_cast<size_t>(c)];
            if (isfinite(v)) {
              const double dv = static_cast<double>(v);
              tsum += dv;
              tsum2 += dv * dv;
              ++tcnt;
            }
          }
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) {
            tsum += __shfl_down_sync(0xffffffffu, tsum, o);
            tsum2 += __shfl_down_sync(0xffffffffu, tsum2, o);
            tcnt += __shfl_down_sync(0xffffffffu, tcnt, o);
          }
          if (lane == 0) {
            s_reduce_sum[warp] = tsum;
            s_reduce_sum2[warp] = tsum2;
            s_reduce_cnt[warp] = tcnt;
          }
          __syncthreads();
          if (tid == 0) {
            double bsum = s_reduce_sum[0] + s_reduce_sum[1] + s_reduce_sum[2] + s_reduce_sum[3];
            double bsum2 = s_reduce_sum2[0] + s_reduce_sum2[1] + s_reduce_sum2[2] + s_reduce_sum2[3];
            int32_t bcnt = s_reduce_cnt[0] + s_reduce_cnt[1] + s_reduce_cnt[2] + s_reduce_cnt[3];
            if (bcnt >= 2) {
              const double mean = bsum / static_cast<double>(bcnt);
              const double var = fmax(0.0, bsum2 / static_cast<double>(bcnt) - mean * mean);
              s_imp[j] = static_cast<float>(mean);
              if (var > 1e-12) {
                s_w[j] = static_cast<float>(static_cast<double>(s_w[j]) / sqrt(var));
              } else {
                s_w[j] = 0.0f;
              }
            } else {
              s_imp[j] = (bcnt == 1) ? static_cast<float>(bsum) : 0.0f;
              s_w[j] = 0.0f;
            }
          }
          __syncthreads();
        }

        // Compute oblique projections and min/max in parallel.
        float tmin = CUDART_INF_F;
        float tmax = -CUDART_INF_F;
        for (int32_t i = tid; i < cnt; i += kIFFitBlock) {
          const int32_t row = s_rows[start + i];
          const float* row_ptr = data + static_cast<size_t>(row) * static_cast<size_t>(ncol);
          float z = 0.0f;
          for (int32_t j = 0; j < k_obl; ++j) {
            const float v = row_ptr[s_cols[j]];
            z += s_w[j] * (isfinite(v) ? v : s_imp[j]);
          }
          s_vals[i] = z;
          tmin = fminf(tmin, z);
          tmax = fmaxf(tmax, z);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          tmin = fminf(tmin, __shfl_down_sync(0xffffffffu, tmin, o));
          tmax = fmaxf(tmax, __shfl_down_sync(0xffffffffu, tmax, o));
        }
        if (lane == 0) {
          s_reduce_min[warp] = tmin;
          s_reduce_max[warp] = tmax;
        }
        __syncthreads();

        if (tid == 0) {
          float bmin = fminf(fminf(s_reduce_min[0], s_reduce_min[1]), fminf(s_reduce_min[2], s_reduce_min[3]));
          float bmax = fmaxf(fmaxf(s_reduce_max[0], s_reduce_max[1]), fmaxf(s_reduce_max[2], s_reduce_max[3]));
          if (isfinite(bmin) && isfinite(bmax) && bmax > bmin) {
            const float u = IFPhiloxUniformDev(seed, u_tree, s_split_step++, 2u);
            float thresh = bmin + u * (bmax - bmin);
            if (!(thresh < bmax)) {
              thresh = bmin;
            }
            int32_t lpos = 0;
            int32_t rpos = cnt;
            for (int32_t i = 0; i < cnt; ++i) {
              if (s_vals[i] <= thresh) {
                s_rows_tmp[lpos++] = s_rows[start + i];
              } else {
                s_rows_tmp[--rpos] = s_rows[start + i];
              }
            }
            if (lpos > 0 && lpos < cnt) {
              for (int32_t i = 0; i < cnt; ++i) {
                s_rows[start + i] = s_rows_tmp[i];
              }
              const size_t pbase = gn * static_cast<size_t>(k_obl);
              for (int32_t j = 0; j < k_obl; ++j) {
                proj_cols[pbase + static_cast<size_t>(j)] = s_cols[j];
                proj_weights[pbase + static_cast<size_t>(j)] = s_w[j];
                proj_impute[pbase + static_cast<size_t>(j)] = s_imp[j];
              }
              const int32_t left_id = s_next_node++;
              const int32_t right_id = s_next_node++;
              left_child[gn] = left_id;
              right_child[gn] = right_id;
              split_feature[gn] = k_obl;
              threshold[gn] = thresh;
              missing_go_left[gn] = 1u;
              s_stack[s_sp++] = IFDevFrame{right_id, start + lpos, cnt - lpos, depth + 1};
              s_stack[s_sp++] = IFDevFrame{left_id, start, lpos, depth + 1};
              s_split_found = 1;
            }
          }
        }
        __syncthreads();
        if (s_split_found != 0) {
          break;
        }
      }
    }

    if (s_split_found == 0 && tid == 0) {
      left_child[gn] = -1;
      right_child[gn] = -1;
      leaf_depth[gn] = static_cast<float>(depth) + IFAvgPathLenDev(cnt);
    }
    __syncthreads();
  }
}

template <int SPLIT_AXIS>
__global__ void IsolationForestScoreKernel(const float* __restrict__ data,
                                           const int64_t nrow,
                                           const int32_t ncol,
                                           const int32_t num_trees,
                                           const int32_t stride_nodes,
                                           const int32_t k_obl,
                                           const double inv_norm,
                                           const int32_t* __restrict__ left_child,
                                           const int32_t* __restrict__ right_child,
                                           const int32_t* __restrict__ split_feature,
                                           const float* __restrict__ threshold,
                                           const float* __restrict__ leaf_depth,
                                           const uint8_t* __restrict__ missing_go_left,
                                           const int32_t* __restrict__ proj_cols,
                                           const float* __restrict__ proj_weights,
                                           const float* __restrict__ proj_impute,
                                           double* __restrict__ out_scores) {
  const int64_t r = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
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
        sum_depth += static_cast<double>(leaf_depth[gn]);
        break;
      }
      bool go_left = false;
      if (SPLIT_AXIS == kIsolationSplitAxisAligned) {
        const float v = row[split_feature[gn]];
        go_left = isfinite(v) ? (v <= threshold[gn]) : (missing_go_left[gn] != 0u);
      } else {
        const size_t pbase = gn * static_cast<size_t>(k_obl);
        float z = 0.0f;
        for (int32_t j = 0; j < k_obl; ++j) {
          const float v = row[proj_cols[pbase + static_cast<size_t>(j)]];
          const float w = proj_weights[pbase + static_cast<size_t>(j)];
          z += w * (isfinite(v) ? v : proj_impute[pbase + static_cast<size_t>(j)]);
        }
        go_left = (z <= threshold[gn]);
      }
      node = go_left ? lc : right_child[gn];
    }
  }
  out_scores[r] = exp2(sum_depth * inv_norm);
}

void EnsureDeviceForest(const IsolationForestModel& model) {
  if (model.device_forest != nullptr) {
    return;
  }
  SetCUDADevice(model.device_id, __FILE__, __LINE__);
  auto df = std::unique_ptr<CUDADeviceIsolationForest, CUDADeviceIsolationForestDeleter>(
      new CUDADeviceIsolationForest());
  df->device_id = model.device_id;
  df->left_child.InitFromHostVector(model.left_child);
  df->right_child.InitFromHostVector(model.right_child);
  df->split_feature.InitFromHostVector(model.split_feature);
  df->threshold.InitFromHostVector(model.threshold);
  df->leaf_depth.InitFromHostVector(model.leaf_depth);
  df->missing_go_left.InitFromHostVector(model.missing_go_left);
  if (model.split_axis == kIsolationSplitSparseOblique) {
    df->proj_cols.InitFromHostVector(model.proj_cols);
    df->proj_weights.InitFromHostVector(model.proj_weights);
    df->proj_impute.InitFromHostVector(model.proj_impute);
  }
  model.device_forest = std::move(df);
}

}  // namespace

void FitIsolationForestCUDA(const float* data_row_major,
                            int64_t nrow,
                            IsolationForestModel* model) {
  SetCUDADevice(model->device_id, __FILE__, __LINE__);
  const size_t total_nodes = static_cast<size_t>(model->num_trees) * static_cast<size_t>(model->stride_nodes);
  auto df = std::unique_ptr<CUDADeviceIsolationForest, CUDADeviceIsolationForestDeleter>(
      new CUDADeviceIsolationForest());
  df->device_id = model->device_id;
  df->left_child.ResizeDiscard(total_nodes);
  df->right_child.ResizeDiscard(total_nodes);
  df->split_feature.ResizeDiscard(total_nodes);
  df->threshold.ResizeDiscard(total_nodes);
  df->leaf_depth.ResizeDiscard(total_nodes);
  df->missing_go_left.ResizeDiscard(total_nodes);
  if (model->split_axis == kIsolationSplitSparseOblique) {
    const size_t total_proj = total_nodes * static_cast<size_t>(model->oblique_num_features);
    df->proj_cols.ResizeDiscard(total_proj);
    df->proj_weights.ResizeDiscard(total_proj);
    df->proj_impute.ResizeDiscard(total_proj);
  }

  CUDAVector<float> d_data;
  d_data.InitFromHostMemory(data_row_major, static_cast<size_t>(nrow) * static_cast<size_t>(model->num_features));

  const uint32_t u_seed = static_cast<uint32_t>(model->seed ^ (model->seed >> 32));
  IsolationForestFitKernel<<<model->num_trees, kIFFitBlock>>>(
      d_data.RawDataReadOnly(), nrow, model->num_features, model->effective_samples,
      model->max_depth, model->min_samples_leaf, model->stride_nodes,
      model->split_axis, model->oblique_num_features, u_seed,
      df->left_child.RawData(), df->right_child.RawData(), df->split_feature.RawData(),
      df->threshold.RawData(), df->leaf_depth.RawData(), df->missing_go_left.RawData(),
      df->proj_cols.RawData(), df->proj_weights.RawData(), df->proj_impute.RawData());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  SynchronizeCUDADevice(__FILE__, __LINE__);

  model->device_forest = std::move(df);
  model->host_synced = false;
}

void SyncIsolationForestToHostCUDA(const IsolationForestModel& model) {
  if (model.host_synced || model.device_forest == nullptr) {
    return;
  }
  SetCUDADevice(model.device_forest->device_id, __FILE__, __LINE__);
  const size_t total_nodes = static_cast<size_t>(model.num_trees) * static_cast<size_t>(model.stride_nodes);
  model.left_child.resize(total_nodes);
  model.right_child.resize(total_nodes);
  model.split_feature.resize(total_nodes);
  model.threshold.resize(total_nodes);
  model.leaf_depth.resize(total_nodes);
  model.missing_go_left.resize(total_nodes);
  CopyFromCUDADeviceToHost<int32_t>(model.left_child.data(), model.device_forest->left_child.RawDataReadOnly(),
                                    total_nodes, __FILE__, __LINE__);
  CopyFromCUDADeviceToHost<int32_t>(model.right_child.data(), model.device_forest->right_child.RawDataReadOnly(),
                                    total_nodes, __FILE__, __LINE__);
  CopyFromCUDADeviceToHost<int32_t>(model.split_feature.data(), model.device_forest->split_feature.RawDataReadOnly(),
                                    total_nodes, __FILE__, __LINE__);
  CopyFromCUDADeviceToHost<float>(model.threshold.data(), model.device_forest->threshold.RawDataReadOnly(),
                                  total_nodes, __FILE__, __LINE__);
  CopyFromCUDADeviceToHost<float>(model.leaf_depth.data(), model.device_forest->leaf_depth.RawDataReadOnly(),
                                  total_nodes, __FILE__, __LINE__);
  CopyFromCUDADeviceToHost<uint8_t>(model.missing_go_left.data(),
                                    model.device_forest->missing_go_left.RawDataReadOnly(),
                                    total_nodes, __FILE__, __LINE__);
  if (model.split_axis == kIsolationSplitSparseOblique) {
    const size_t total_proj = total_nodes * static_cast<size_t>(model.oblique_num_features);
    model.proj_cols.resize(total_proj);
    model.proj_weights.resize(total_proj);
    model.proj_impute.resize(total_proj);
    CopyFromCUDADeviceToHost<int32_t>(model.proj_cols.data(), model.device_forest->proj_cols.RawDataReadOnly(),
                                      total_proj, __FILE__, __LINE__);
    CopyFromCUDADeviceToHost<float>(model.proj_weights.data(), model.device_forest->proj_weights.RawDataReadOnly(),
                                    total_proj, __FILE__, __LINE__);
    CopyFromCUDADeviceToHost<float>(model.proj_impute.data(), model.device_forest->proj_impute.RawDataReadOnly(),
                                    total_proj, __FILE__, __LINE__);
  }
  model.host_synced = true;
}

void ScoreIsolationForestCUDA(const IsolationForestModel& model,
                              const float* data_row_major,
                              int64_t nrow,
                              double* out_scores) {
  EnsureDeviceForest(model);
  SetCUDADevice(model.device_forest->device_id, __FILE__, __LINE__);
  const auto* df = model.device_forest.get();
  const double inv_norm = -1.0 / (static_cast<double>(model.num_trees) * model.avg_path_length_psi);

  const int64_t chunk_cap = std::min<int64_t>(nrow, kIFScoreChunkRows);
  CUDAVector<float> d_chunk(static_cast<size_t>(chunk_cap) * static_cast<size_t>(model.num_features));
  CUDAVector<double> d_out(static_cast<size_t>(chunk_cap));

  for (int64_t offset = 0; offset < nrow; offset += chunk_cap) {
    const int64_t chunk = std::min<int64_t>(chunk_cap, nrow - offset);
    CopyFromHostToCUDADevice<float>(
        d_chunk.RawData(),
        data_row_major + static_cast<size_t>(offset) * static_cast<size_t>(model.num_features),
        static_cast<size_t>(chunk) * static_cast<size_t>(model.num_features),
        __FILE__, __LINE__);
    const int num_blocks = static_cast<int>((chunk + kIFScoreBlock - 1) / kIFScoreBlock);
    if (model.split_axis == kIsolationSplitAxisAligned) {
      IsolationForestScoreKernel<kIsolationSplitAxisAligned><<<num_blocks, kIFScoreBlock>>>(
          d_chunk.RawDataReadOnly(), chunk, model.num_features, model.num_trees,
          model.stride_nodes, 0, inv_norm,
          df->left_child.RawDataReadOnly(), df->right_child.RawDataReadOnly(),
          df->split_feature.RawDataReadOnly(), df->threshold.RawDataReadOnly(),
          df->leaf_depth.RawDataReadOnly(), df->missing_go_left.RawDataReadOnly(),
          nullptr, nullptr, nullptr, d_out.RawData());
    } else {
      IsolationForestScoreKernel<kIsolationSplitSparseOblique><<<num_blocks, kIFScoreBlock>>>(
          d_chunk.RawDataReadOnly(), chunk, model.num_features, model.num_trees,
          model.stride_nodes, model.oblique_num_features, inv_norm,
          df->left_child.RawDataReadOnly(), df->right_child.RawDataReadOnly(),
          df->split_feature.RawDataReadOnly(), df->threshold.RawDataReadOnly(),
          df->leaf_depth.RawDataReadOnly(), df->missing_go_left.RawDataReadOnly(),
          df->proj_cols.RawDataReadOnly(), df->proj_weights.RawDataReadOnly(),
          df->proj_impute.RawDataReadOnly(), d_out.RawData());
    }
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    CopyFromCUDADeviceToHost<double>(out_scores + offset, d_out.RawDataReadOnly(),
                                     static_cast<size_t>(chunk), __FILE__, __LINE__);
  }
}

}  // namespace Falcata

#endif  // USE_CUDA
