/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/isolation_forest.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include <Falcata/utils/row_mult.hpp>

namespace Falcata {

IsolationForestModel::~IsolationForestModel() = default;

namespace {

inline int EffectiveIFThreads(int num_threads) {
  const int max_t = std::max(1, OMP_NUM_THREADS());
  if (num_threads <= 0) {
    return max_t;
  }
  return std::min(num_threads, max_t);
}

inline uint32_t IFPhiloxU32(uint32_t seed, uint32_t tree_id, uint32_t step, uint32_t sub) {
  const RowMultU32x4 r = RowMultPhilox10Host({tree_id, step, sub, 0x49534F46u}, seed, 0x9E3779B9u);
  return r.x;
}

inline float IFPhiloxUniform(uint32_t seed, uint32_t tree_id, uint32_t step, uint32_t sub) {
  return RowMultUniformHost(IFPhiloxU32(seed, tree_id, step, sub));
}

inline float IFPhiloxNormal(uint32_t seed, uint32_t tree_id, uint32_t step, uint32_t sub) {
  const RowMultU32x4 r = RowMultPhilox10Host({tree_id, step, sub, 0x49534F4Eu}, seed, 0x9E3779B9u);
  const double u1 = (static_cast<double>(r.x >> 8) + 0.5) * 5.9604644775390625e-08;
  const double u2 = static_cast<double>(r.y >> 8) * 5.9604644775390625e-08;
  return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2));
}

struct IFStackFrame {
  int32_t node_id;
  int32_t start;
  int32_t count;
  int32_t depth;
};

void FitSingleTreeCPU(const float* data,
                      int64_t nrow,
                      int32_t ncol,
                      int32_t tree_id,
                      IsolationForestModel* model) {
  const int32_t psi = model->effective_samples;
  const int32_t max_depth = model->max_depth;
  const int32_t min_leaf = model->min_samples_leaf;
  const int32_t stride = model->stride_nodes;
  const int32_t split_axis = model->split_axis;
  const int32_t k_obl = model->oblique_num_features;
  const uint32_t u_seed = static_cast<uint32_t>(model->seed ^ (model->seed >> 32));
  const uint32_t u_tree = static_cast<uint32_t>(tree_id);
  const size_t base_node = static_cast<size_t>(tree_id) * static_cast<size_t>(stride);

  std::vector<int32_t> rows(static_cast<size_t>(psi));
  std::vector<int32_t> rows_tmp(static_cast<size_t>(psi));
  std::vector<float> vals(static_cast<size_t>(psi));

  // Deterministic without-replacement sampling of psi rows from [0, nrow).
  if (psi >= nrow) {
    for (int32_t i = 0; i < psi; ++i) {
      rows[static_cast<size_t>(i)] = i;
    }
  } else {
    uint32_t draw_step = 0;
    for (int32_t i = 0; i < psi; ++i) {
      int32_t candidate = 0;
      for (int attempt = 0; attempt < 64; ++attempt) {
        const uint32_t r = IFPhiloxU32(u_seed, u_tree, draw_step++, 0u);
        candidate = static_cast<int32_t>(static_cast<uint64_t>(r) % static_cast<uint64_t>(nrow));
        bool dup = false;
        for (int32_t j = 0; j < i; ++j) {
          if (rows[static_cast<size_t>(j)] == candidate) {
            dup = true;
            break;
          }
        }
        if (!dup) {
          break;
        }
      }
      rows[static_cast<size_t>(i)] = candidate;
    }
  }

  std::vector<IFStackFrame> stack;
  stack.reserve(static_cast<size_t>(max_depth) + 4);
  stack.push_back(IFStackFrame{0, 0, psi, 0});
  int32_t next_node = 1;
  uint32_t split_step = 100000u;

  while (!stack.empty()) {
    const IFStackFrame frame = stack.back();
    stack.pop_back();
    const size_t gn = base_node + static_cast<size_t>(frame.node_id);

    if (frame.count <= min_leaf || frame.depth >= max_depth || next_node + 2 > stride) {
      model->left_child[gn] = -1;
      model->right_child[gn] = -1;
      model->leaf_depth[gn] = static_cast<float>(frame.depth + IsolationAvgPathLength(frame.count));
      continue;
    }

    bool split_found = false;
    int32_t chosen_feat = 0;
    float chosen_thresh = 0.0f;
    uint8_t chosen_miss_left = 1;
    int32_t left_cnt = 0;

    if (split_axis == kIsolationSplitAxisAligned) {
      const int32_t max_tries = std::min<int32_t>(ncol, 32);
      for (int32_t attempt = 0; attempt < max_tries; ++attempt) {
        const uint32_t r = IFPhiloxU32(u_seed, u_tree, split_step++, static_cast<uint32_t>(attempt));
        const int32_t f = static_cast<int32_t>(r % static_cast<uint32_t>(ncol));
        float min_v = std::numeric_limits<float>::infinity();
        float max_v = -std::numeric_limits<float>::infinity();
        int32_t fin_cnt = 0;
        for (int32_t i = 0; i < frame.count; ++i) {
          const int32_t row = rows[static_cast<size_t>(frame.start + i)];
          const float v = data[static_cast<size_t>(row) * static_cast<size_t>(ncol) + static_cast<size_t>(f)];
          vals[static_cast<size_t>(i)] = v;
          if (std::isfinite(v)) {
            min_v = std::min(min_v, v);
            max_v = std::max(max_v, v);
            ++fin_cnt;
          }
        }
        if (fin_cnt >= 2 && max_v > min_v) {
          const float u = IFPhiloxUniform(u_seed, u_tree, split_step++, 1u);
          float thresh = min_v + u * (max_v - min_v);
          if (!(thresh < max_v)) {
            thresh = min_v;
          }
          int32_t n_left_fin = 0;
          int32_t n_right_fin = 0;
          for (int32_t i = 0; i < frame.count; ++i) {
            const float v = vals[static_cast<size_t>(i)];
            if (std::isfinite(v)) {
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
            int32_t rpos = frame.count;
            for (int32_t i = 0; i < frame.count; ++i) {
              const float v = vals[static_cast<size_t>(i)];
              const bool go_left = std::isfinite(v) ? (v <= thresh) : (miss_left != 0u);
              if (go_left) {
                rows_tmp[static_cast<size_t>(lpos++)] = rows[static_cast<size_t>(frame.start + i)];
              } else {
                rows_tmp[static_cast<size_t>(--rpos)] = rows[static_cast<size_t>(frame.start + i)];
              }
            }
            for (int32_t i = 0; i < frame.count; ++i) {
              rows[static_cast<size_t>(frame.start + i)] = rows_tmp[static_cast<size_t>(i)];
            }
            chosen_feat = f;
            chosen_thresh = thresh;
            chosen_miss_left = miss_left;
            left_cnt = lpos;
            split_found = true;
            break;
          }
        }
      }
    } else {
      // Sparse oblique split (Extended / YDF Isolation Forest with per-node std normalization).
      int32_t cols[kIsolationMaxObliqueFeatures];
      float weights[kIsolationMaxObliqueFeatures];
      float imputes[kIsolationMaxObliqueFeatures];
      for (int32_t attempt = 0; attempt < 8; ++attempt) {
        int32_t k_used = 0;
        for (int32_t j = 0; j < k_obl; ++j) {
          int32_t col = 0;
          for (int tr = 0; tr < 16; ++tr) {
            const uint32_t r = IFPhiloxU32(u_seed, u_tree, split_step++, static_cast<uint32_t>(j * 16 + tr));
            col = static_cast<int32_t>(r % static_cast<uint32_t>(ncol));
            bool dup = false;
            for (int32_t q = 0; q < k_used; ++q) {
              if (cols[q] == col) {
                dup = true;
                break;
              }
            }
            if (!dup) {
              break;
            }
          }
          cols[k_used] = col;
          weights[k_used] = IFPhiloxNormal(u_seed, u_tree, split_step++, static_cast<uint32_t>(j));
          imputes[k_used] = 0.0f;
          ++k_used;
        }
        // Per-feature node mean & std normalization.
        for (int32_t j = 0; j < k_used; ++j) {
          const int32_t c = cols[j];
          double sum = 0.0;
          double sum2 = 0.0;
          int32_t fcnt = 0;
          for (int32_t i = 0; i < frame.count; ++i) {
            const int32_t row = rows[static_cast<size_t>(frame.start + i)];
            const float v = data[static_cast<size_t>(row) * static_cast<size_t>(ncol) + static_cast<size_t>(c)];
            if (std::isfinite(v)) {
              const double dv = static_cast<double>(v);
              sum += dv;
              sum2 += dv * dv;
              ++fcnt;
            }
          }
          if (fcnt >= 2) {
            const double mean = sum / static_cast<double>(fcnt);
            const double var = std::max(0.0, sum2 / static_cast<double>(fcnt) - mean * mean);
            imputes[j] = static_cast<float>(mean);
            if (var > 1e-12) {
              weights[j] = static_cast<float>(static_cast<double>(weights[j]) / std::sqrt(var));
            } else {
              weights[j] = 0.0f;
            }
          } else {
            imputes[j] = (fcnt == 1) ? static_cast<float>(sum) : 0.0f;
            weights[j] = 0.0f;
          }
        }
        float min_z = std::numeric_limits<float>::infinity();
        float max_z = -std::numeric_limits<float>::infinity();
        for (int32_t i = 0; i < frame.count; ++i) {
          const int32_t row = rows[static_cast<size_t>(frame.start + i)];
          const float* row_ptr = data + static_cast<size_t>(row) * static_cast<size_t>(ncol);
          float z = 0.0f;
          for (int32_t j = 0; j < k_used; ++j) {
            const float v = row_ptr[cols[j]];
            z += weights[j] * (std::isfinite(v) ? v : imputes[j]);
          }
          vals[static_cast<size_t>(i)] = z;
          min_z = std::min(min_z, z);
          max_z = std::max(max_z, z);
        }
        if (std::isfinite(min_z) && std::isfinite(max_z) && max_z > min_z) {
          const float u = IFPhiloxUniform(u_seed, u_tree, split_step++, 2u);
          float thresh = min_z + u * (max_z - min_z);
          if (!(thresh < max_z)) {
            thresh = min_z;
          }
          int32_t lpos = 0;
          int32_t rpos = frame.count;
          for (int32_t i = 0; i < frame.count; ++i) {
            if (vals[static_cast<size_t>(i)] <= thresh) {
              rows_tmp[static_cast<size_t>(lpos++)] = rows[static_cast<size_t>(frame.start + i)];
            } else {
              rows_tmp[static_cast<size_t>(--rpos)] = rows[static_cast<size_t>(frame.start + i)];
            }
          }
          if (lpos > 0 && lpos < frame.count) {
            for (int32_t i = 0; i < frame.count; ++i) {
              rows[static_cast<size_t>(frame.start + i)] = rows_tmp[static_cast<size_t>(i)];
            }
            const size_t pbase = gn * static_cast<size_t>(k_obl);
            for (int32_t j = 0; j < k_obl; ++j) {
              model->proj_cols[pbase + static_cast<size_t>(j)] = cols[j];
              model->proj_weights[pbase + static_cast<size_t>(j)] = weights[j];
              model->proj_impute[pbase + static_cast<size_t>(j)] = imputes[j];
            }
            chosen_feat = k_used;
            chosen_thresh = thresh;
            chosen_miss_left = 1u;
            left_cnt = lpos;
            split_found = true;
            break;
          }
        }
      }
    }

    if (!split_found) {
      model->left_child[gn] = -1;
      model->right_child[gn] = -1;
      model->leaf_depth[gn] = static_cast<float>(frame.depth + IsolationAvgPathLength(frame.count));
      continue;
    }

    const int32_t left_id = next_node++;
    const int32_t right_id = next_node++;
    model->left_child[gn] = left_id;
    model->right_child[gn] = right_id;
    model->split_feature[gn] = chosen_feat;
    model->threshold[gn] = chosen_thresh;
    model->missing_go_left[gn] = chosen_miss_left;
    stack.push_back(IFStackFrame{right_id, frame.start + left_cnt, frame.count - left_cnt, frame.depth + 1});
    stack.push_back(IFStackFrame{left_id, frame.start, left_cnt, frame.depth + 1});
  }
}

}  // namespace

void FitIsolationForest(const float* data_row_major,
                        int64_t nrow,
                        int32_t ncol,
                        int32_t num_trees,
                        int32_t max_samples,
                        int32_t max_depth,
                        int32_t min_samples_leaf,
                        int32_t split_axis,
                        int32_t oblique_num_features,
                        int32_t use_cuda,
                        int32_t gpu_device_id,
                        uint64_t seed,
                        int32_t num_threads,
                        std::unique_ptr<IsolationForestModel>* out_model) {
  CHECK_NOTNULL(data_row_major);
  CHECK_NOTNULL(out_model);
  if (nrow < 2 || ncol < 1) {
    Log::Fatal("IsolationForest requires nrow >= 2 and ncol >= 1 (got nrow=%lld, ncol=%d).",
               static_cast<long long>(nrow), ncol);  // NOLINT(runtime/int)
  }
  if (num_trees < 1) {
    Log::Fatal("IsolationForest requires num_trees >= 1 (got %d).", num_trees);
  }
  if (split_axis != kIsolationSplitAxisAligned && split_axis != kIsolationSplitSparseOblique) {
    Log::Fatal("Unknown IsolationForest split_axis=%d (expected 0=axis_aligned or 1=sparse_oblique).", split_axis);
  }

  auto model = std::unique_ptr<IsolationForestModel>(new IsolationForestModel());
  model->num_trees = num_trees;
  model->max_samples = (max_samples > 0) ? max_samples : 256;
  model->effective_samples = static_cast<int32_t>(std::min<int64_t>(model->max_samples, nrow));
  if (model->effective_samples < 2) {
    model->effective_samples = 2;
  }
  if (max_depth > 0) {
    model->max_depth = std::min<int32_t>(max_depth, 30);
  } else {
    model->max_depth = std::max<int32_t>(1, static_cast<int32_t>(std::ceil(std::log2(model->effective_samples))));
  }
  model->min_samples_leaf = std::max<int32_t>(1, min_samples_leaf);
  model->split_axis = split_axis;
  model->num_features = ncol;
  model->seed = seed;
  model->device_id = (gpu_device_id >= 0) ? gpu_device_id : 0;
  model->avg_path_length_psi = std::max(1e-12, IsolationAvgPathLength(model->effective_samples));

  if (split_axis == kIsolationSplitSparseOblique) {
    int32_t k = oblique_num_features;
    if (k <= 0) {
      k = static_cast<int32_t>(std::ceil(std::sqrt(static_cast<double>(ncol))));
      k = std::max<int32_t>(2, k);
    }
    k = std::min<int32_t>(k, std::min<int32_t>(ncol, kIsolationMaxObliqueFeatures));
    model->oblique_num_features = std::max<int32_t>(1, k);
  } else {
    model->oblique_num_features = 0;
  }

  const int64_t depth_cap = (model->max_depth < 20)
      ? ((static_cast<int64_t>(1) << (model->max_depth + 1)) - 1)
      : std::numeric_limits<int64_t>::max();
  const int64_t sample_cap = static_cast<int64_t>(2) * model->effective_samples - 1;
  model->stride_nodes = static_cast<int32_t>(std::min<int64_t>(depth_cap, sample_cap));

#ifdef USE_CUDA
  if (use_cuda != 0) {
    if (model->effective_samples > kIsolationMaxSharedSamples) {
      Log::Fatal("CUDA IsolationForest supports max_samples <= %d (got %d); set max_samples <= %d or device_type=cpu.",
                 kIsolationMaxSharedSamples, model->effective_samples, kIsolationMaxSharedSamples);
    }
    FitIsolationForestCUDA(data_row_major, nrow, model.get());
    model->trained_on_cuda = true;
    *out_model = std::move(model);
    return;
  }
#else
  if (use_cuda != 0) {
    Log::Fatal("CUDA IsolationForest requested, but Falcata was built without USE_CUDA.");
  }
#endif  // USE_CUDA

  const size_t total_nodes = static_cast<size_t>(num_trees) * static_cast<size_t>(model->stride_nodes);
  model->left_child.assign(total_nodes, -1);
  model->right_child.assign(total_nodes, -1);
  model->split_feature.assign(total_nodes, 0);
  model->threshold.assign(total_nodes, 0.0f);
  model->leaf_depth.assign(total_nodes, 0.0f);
  model->missing_go_left.assign(total_nodes, 1u);
  if (model->split_axis == kIsolationSplitSparseOblique) {
    const size_t total_proj = total_nodes * static_cast<size_t>(model->oblique_num_features);
    model->proj_cols.assign(total_proj, 0);
    model->proj_weights.assign(total_proj, 0.0f);
    model->proj_impute.assign(total_proj, 0.0f);
  }

  const int nthreads = EffectiveIFThreads(num_threads);
  #pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1)
  for (int32_t t = 0; t < num_trees; ++t) {
    FitSingleTreeCPU(data_row_major, nrow, ncol, t, model.get());
  }
  model->host_synced = true;
  model->trained_on_cuda = false;
  *out_model = std::move(model);
}

void ScoreIsolationForest(const IsolationForestModel& model,
                          const float* data_row_major,
                          int64_t nrow,
                          int32_t ncol,
                          int32_t use_cuda,
                          int32_t num_threads,
                          double* out_scores) {
  CHECK_NOTNULL(data_row_major);
  CHECK_NOTNULL(out_scores);
  if (ncol != model.num_features) {
    Log::Fatal("IsolationForest score feature count mismatch: expected %d, got %d.", model.num_features, ncol);
  }
  if (nrow <= 0) {
    return;
  }

#ifdef USE_CUDA
  if (use_cuda != 0) {
    ScoreIsolationForestCUDA(model, data_row_major, nrow, out_scores);
    return;
  }
  if (!model.host_synced) {
    SyncIsolationForestToHostCUDA(model);
  }
#else
  if (use_cuda != 0) {
    Log::Fatal("CUDA IsolationForest scoring requested, but Falcata was built without USE_CUDA.");
  }
#endif  // USE_CUDA

  const int32_t num_trees = model.num_trees;
  const int32_t stride = model.stride_nodes;
  const int32_t split_axis = model.split_axis;
  const int32_t k_obl = model.oblique_num_features;
  const double inv_norm = -1.0 / (static_cast<double>(num_trees) * model.avg_path_length_psi);
  const int nthreads = EffectiveIFThreads(num_threads);

  #pragma omp parallel for num_threads(nthreads) schedule(static)
  for (int64_t r = 0; r < nrow; ++r) {
    const float* row = data_row_major + static_cast<size_t>(r) * static_cast<size_t>(ncol);
    double sum_depth = 0.0;
    for (int32_t t = 0; t < num_trees; ++t) {
      const size_t base = static_cast<size_t>(t) * static_cast<size_t>(stride);
      int32_t node = 0;
      while (true) {
        const size_t gn = base + static_cast<size_t>(node);
        const int32_t lc = model.left_child[gn];
        if (lc < 0) {
          sum_depth += static_cast<double>(model.leaf_depth[gn]);
          break;
        }
        bool go_left = false;
        if (split_axis == kIsolationSplitAxisAligned) {
          const float v = row[model.split_feature[gn]];
          go_left = std::isfinite(v) ? (v <= model.threshold[gn]) : (model.missing_go_left[gn] != 0u);
        } else {
          const size_t pbase = gn * static_cast<size_t>(k_obl);
          float z = 0.0f;
          for (int32_t j = 0; j < k_obl; ++j) {
            const float v = row[model.proj_cols[pbase + static_cast<size_t>(j)]];
            const float w = model.proj_weights[pbase + static_cast<size_t>(j)];
            z += w * (std::isfinite(v) ? v : model.proj_impute[pbase + static_cast<size_t>(j)]);
          }
          go_left = (z <= model.threshold[gn]);
        }
        node = go_left ? lc : model.right_child[gn];
      }
    }
    out_scores[r] = std::exp2(sum_depth * inv_norm);
  }
}

}  // namespace Falcata
