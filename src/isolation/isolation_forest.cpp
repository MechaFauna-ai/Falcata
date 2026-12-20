/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/isolation_forest.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <unordered_set>
#include <utility>
#include <vector>

#include <Falcata/utils/row_mult.hpp>

namespace Falcata {

IsolationForestModel::~IsolationForestModel() = default;

namespace {

constexpr uint32_t kIFDomainRowSample = 0x49534F53u;
constexpr uint32_t kIFDomainSplit = 0x49534F46u;
constexpr uint32_t kIFDomainNormal = 0x49534F4Eu;
constexpr int32_t kIFMaxAxisRandomTries = 64;
constexpr double kIFInfClamp = 1e30;

inline int EffectiveIFThreads(int num_threads) {
  const int max_t = std::max(1, OMP_NUM_THREADS());
  if (num_threads <= 0) {
    return max_t;
  }
  return std::min(num_threads, max_t);
}

inline size_t CheckedMulSize(size_t a, size_t b, const char* what) {
  if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
    Log::Fatal("IsolationForest size overflow while computing %s.", what);
  }
  return a * b;
}

inline uint32_t IFPhiloxU32(uint32_t key_lo,
                            uint32_t key_hi,
                            uint32_t tree_id,
                            uint32_t step,
                            uint32_t sub,
                            uint32_t domain) {
  const RowMultU32x4 r = RowMultPhilox10Host({tree_id, step, sub, domain}, key_lo, key_hi);
  return r.x;
}

inline uint32_t IFPhiloxBounded(uint32_t key_lo,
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
    const uint32_t r = IFPhiloxU32(key_lo, key_hi, tree_id, (*step)++, sub, domain);
    const uint64_t m = static_cast<uint64_t>(r) * static_cast<uint64_t>(range);
    if (static_cast<uint32_t>(m) >= threshold) {
      return static_cast<uint32_t>(m >> 32);
    }
  }
}

inline double IFPhiloxUniform(uint32_t key_lo,
                              uint32_t key_hi,
                              uint32_t tree_id,
                              uint32_t step,
                              uint32_t sub) {
  return static_cast<double>(IFPhiloxU32(key_lo, key_hi, tree_id, step, sub, kIFDomainSplit) >> 8) *
         5.9604644775390625e-08;
}

inline double IFPhiloxNormal(uint32_t key_lo,
                             uint32_t key_hi,
                             uint32_t tree_id,
                             uint32_t step,
                             uint32_t sub) {
  const RowMultU32x4 r = RowMultPhilox10Host({tree_id, step, sub, kIFDomainNormal}, key_lo, key_hi);
  const double u1 = (static_cast<double>(r.x >> 8) + 0.5) * 5.9604644775390625e-08;
  const double u2 = static_cast<double>(r.y >> 8) * 5.9604644775390625e-08;
  return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
}

inline double ObliqueCenteredDelta(float v, double imp) {
  if (std::isnan(v)) {
    return 0.0;
  }
  if (std::isinf(v)) {
    return (v > 0.0f) ? kIFInfClamp : -kIFInfClamp;
  }
  return static_cast<double>(v) - imp;
}

/*!
 * \brief Sparse Fisher-Yates helper: look up the current element at index \p idx after \p num_swaps swaps.
 */
inline int32_t SparseFYGet(const int32_t* sw_pos, const int32_t* sw_val, int32_t num_swaps, int32_t idx) {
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

/*!
 * \brief Exact deterministic without-replacement sampling (Floyd's algorithm) for all trees.
 *
 * Produces [num_trees * psi] unique row indices in [0, nrow) per tree with zero duplicates
 * and zero modulo bias, shared identically by both CPU and CUDA backends.
 */
void SampleAllTreesRows(int64_t nrow,
                        int32_t num_trees,
                        int32_t psi,
                        uint64_t seed,
                        int num_threads,
                        std::vector<int32_t>* out_rows) {
  const size_t total = CheckedMulSize(static_cast<size_t>(num_trees), static_cast<size_t>(psi), "sample_rows");
  out_rows->resize(total);
  const uint32_t key_lo = static_cast<uint32_t>(seed & 0xFFFFFFFFULL);
  const uint32_t key_hi = static_cast<uint32_t>(seed >> 32);

  [[maybe_unused]] const int nthreads = EffectiveIFThreads(num_threads);
  OMP_INIT_EX();
  #pragma omp parallel for num_threads(nthreads) schedule(static)
  for (int32_t t = 0; t < num_trees; ++t) {
    OMP_LOOP_EX_BEGIN();
    int32_t* dst = out_rows->data() + static_cast<size_t>(t) * static_cast<size_t>(psi);
    if (psi >= nrow) {
      for (int32_t i = 0; i < psi; ++i) {
        dst[i] = i;
      }
    } else {
      std::unordered_set<int32_t> chosen;
      chosen.reserve(static_cast<size_t>(psi) * 2u);
      uint32_t draw_step = 0u;
      const int64_t base_offset = nrow - static_cast<int64_t>(psi);
      for (int32_t k = 0; k < psi; ++k) {
        const uint32_t lim = static_cast<uint32_t>(base_offset + static_cast<int64_t>(k) + 1);
        const int32_t j = static_cast<int32_t>(
            IFPhiloxBounded(key_lo, key_hi, static_cast<uint32_t>(t), &draw_step, 0u, kIFDomainRowSample, lim));
        const int32_t upper = static_cast<int32_t>(base_offset + static_cast<int64_t>(k));
        const int32_t cand = (chosen.find(j) == chosen.end()) ? j : upper;
        chosen.insert(cand);
        dst[k] = cand;
      }
    }
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
}

struct IFStackFrame {
  int32_t node_id;
  int32_t start;
  int32_t count;
  int32_t depth;
};

bool TryAxisFeatureCPU(const float* data,
                       int32_t ncol,
                       const int32_t* rows,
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
  float fin_min = std::numeric_limits<float>::infinity();
  float fin_max = -std::numeric_limits<float>::infinity();
  int32_t fin_cnt = 0;
  int32_t neg_inf_cnt = 0;
  int32_t pos_inf_cnt = 0;
  int32_t nan_cnt = 0;

  for (int32_t i = 0; i < count; ++i) {
    const int32_t row = rows[static_cast<size_t>(start + i)];
    const float v = data[static_cast<size_t>(row) * static_cast<size_t>(ncol) + static_cast<size_t>(f)];
    if (std::isnan(v)) {
      ++nan_cnt;
    } else if (std::isinf(v)) {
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
      const double u = IFPhiloxUniform(key_lo, key_hi, u_tree, (*split_step)++, static_cast<uint32_t>(tt));
      const double lo = static_cast<double>(fin_min);
      const double hi = static_cast<double>(fin_max);
      thresh = lo + u * (hi - lo);
      if (!(thresh < hi)) {
        thresh = std::nextafter(hi, lo);
      }
    } else if (has_fin_inf_split) {
      const double c = static_cast<double>(fin_min);
      thresh = (pos_inf_cnt > 0) ? c : std::nextafter(c, -std::numeric_limits<double>::infinity());
    } else {
      thresh = 0.0;
    }

    int32_t l_non_miss = 0;
    int32_t r_non_miss = 0;
    for (int32_t i = 0; i < count; ++i) {
      const int32_t row = rows[static_cast<size_t>(start + i)];
      const float v = data[static_cast<size_t>(row) * static_cast<size_t>(ncol) + static_cast<size_t>(f)];
      if (!std::isnan(v)) {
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

void FitSingleTreeCPU(const float* data,
                      int32_t ncol,
                      const int32_t* tree_sample_rows,
                      int32_t tree_id,
                      IsolationForestModel* model) {
  const int32_t psi = model->effective_samples;
  const int32_t max_depth = model->max_depth;
  const int32_t min_leaf = model->min_samples_leaf;
  const int32_t stride = model->stride_nodes;
  const int32_t split_axis = model->split_axis;
  const int32_t k_obl = model->oblique_num_features;
  const uint32_t key_lo = static_cast<uint32_t>(model->seed & 0xFFFFFFFFULL);
  const uint32_t key_hi = static_cast<uint32_t>(model->seed >> 32);
  const uint32_t u_tree = static_cast<uint32_t>(tree_id);
  const size_t base_node = static_cast<size_t>(tree_id) * static_cast<size_t>(stride);

  std::vector<int32_t> rows(tree_sample_rows, tree_sample_rows + psi);
  std::vector<int32_t> rows_tmp(static_cast<size_t>(psi));
  std::vector<double> vals(static_cast<size_t>(psi));

  std::vector<IFStackFrame> stack;
  stack.reserve(static_cast<size_t>(max_depth) + 4);
  stack.push_back(IFStackFrame{0, 0, psi, 0});
  int32_t next_node = 1;
  uint32_t split_step = 0u;

  while (!stack.empty()) {
    const IFStackFrame frame = stack.back();
    stack.pop_back();
    const size_t gn = base_node + static_cast<size_t>(frame.node_id);

    if (frame.count / 2 < min_leaf || frame.depth >= max_depth || stride - next_node < 2) {
      model->left_child[gn] = -1;
      model->right_child[gn] = -1;
      model->leaf_depth[gn] = static_cast<double>(frame.depth) + IsolationAvgPathLength(frame.count);
      continue;
    }

    bool split_found = false;
    int32_t chosen_feat = 0;
    double chosen_thresh = 0.0;
    uint8_t chosen_miss_left = 1u;
    int32_t left_cnt = 0;

    if (split_axis == kIsolationSplitAxisAligned) {
      // Phase 1: exact sparse Fisher-Yates without-replacement draw of up to min(ncol, 64) features
      // in uniformly random order.
      const int32_t n_rand = std::min<int32_t>(ncol, kIFMaxAxisRandomTries);
      int32_t picked[kIFMaxAxisRandomTries];
      int32_t sw_a[kIFMaxAxisRandomTries];
      int32_t sw_b[kIFMaxAxisRandomTries];
      int32_t n_swaps = 0;
      for (int32_t k = 0; k < n_rand; ++k) {
        const int32_t r = k + static_cast<int32_t>(IFPhiloxBounded(
            key_lo, key_hi, u_tree, &split_step, static_cast<uint32_t>(k), kIFDomainSplit,
            static_cast<uint32_t>(ncol - k)));
        const int32_t cand = SparseFYGet(sw_a, sw_b, n_swaps, r);
        sw_a[n_swaps] = k;
        sw_b[n_swaps] = r;
        ++n_swaps;
        picked[k] = cand;
        if (TryAxisFeatureCPU(data, ncol, rows.data(), frame.start, frame.count, min_leaf, cand,
                              key_lo, key_hi, u_tree, &split_step, &chosen_thresh, &chosen_miss_left)) {
          chosen_feat = cand;
          split_found = true;
          break;
        }
      }

      // Phase 2: if random subset missed all valid columns (e.g. wide sparse data), scan deterministically.
      if (!split_found && n_rand < ncol) {
        const int32_t start_f = static_cast<int32_t>(
            IFPhiloxBounded(key_lo, key_hi, u_tree, &split_step, 0u, kIFDomainSplit, static_cast<uint32_t>(ncol)));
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
          if (TryAxisFeatureCPU(data, ncol, rows.data(), frame.start, frame.count, min_leaf, cand,
                                key_lo, key_hi, u_tree, &split_step, &chosen_thresh, &chosen_miss_left)) {
            chosen_feat = cand;
            split_found = true;
            break;
          }
        }
      }

      if (split_found) {
        int32_t lpos = 0;
        int32_t rpos = frame.count;
        for (int32_t i = 0; i < frame.count; ++i) {
          const int32_t row = rows[static_cast<size_t>(frame.start + i)];
          const float v = data[static_cast<size_t>(row) * static_cast<size_t>(ncol) + static_cast<size_t>(chosen_feat)];
          const bool go_left = std::isnan(v) ? (chosen_miss_left != 0u) : (static_cast<double>(v) <= chosen_thresh);
          if (go_left) {
            rows_tmp[static_cast<size_t>(lpos++)] = row;
          } else {
            rows_tmp[static_cast<size_t>(--rpos)] = row;
          }
        }
        left_cnt = lpos;
        for (int32_t i = 0; i < frame.count; ++i) {
          rows[static_cast<size_t>(frame.start + i)] = rows_tmp[static_cast<size_t>(i)];
        }
      }
    } else {
      // Sparse-oblique split: exact Floyd without-replacement feature subset, two-pass centered variance,
      // normalized projection vector, centered double projection.
      int32_t cols_buf[kIsolationMaxObliqueFeatures];
      double weights_buf[kIsolationMaxObliqueFeatures];
      double impute_buf[kIsolationMaxObliqueFeatures];

      const int32_t max_tries = 16;
      for (int32_t attempt = 0; attempt < max_tries; ++attempt) {
        int32_t sw_a[kIsolationMaxObliqueFeatures];
        int32_t sw_b[kIsolationMaxObliqueFeatures];
        for (int32_t j = 0; j < k_obl; ++j) {
          const int32_t r = j + static_cast<int32_t>(IFPhiloxBounded(
              key_lo, key_hi, u_tree, &split_step, static_cast<uint32_t>(j), kIFDomainSplit,
              static_cast<uint32_t>(ncol - j)));
          cols_buf[j] = SparseFYGet(sw_a, sw_b, j, r);
          sw_a[j] = j;
          sw_b[j] = r;
        }

        int32_t active_feats = 0;
        double max_abs_w = 0.0;
        for (int32_t j = 0; j < k_obl; ++j) {
          const int32_t f = cols_buf[j];
          double sum = 0.0;
          float fmin = std::numeric_limits<float>::infinity();
          float fmax = -std::numeric_limits<float>::infinity();
          int32_t fcnt = 0;
          for (int32_t i = 0; i < frame.count; ++i) {
            const int32_t row = rows[static_cast<size_t>(frame.start + i)];
            const float v = data[static_cast<size_t>(row) * static_cast<size_t>(ncol) + static_cast<size_t>(f)];
            if (std::isfinite(v)) {
              const double dv = static_cast<double>(v);
              sum += dv;
              if (v < fmin) fmin = v;
              if (v > fmax) fmax = v;
              ++fcnt;
            }
          }
          const double mean = (fcnt > 0) ? (sum / static_cast<double>(fcnt)) : 0.0;
          impute_buf[j] = mean;
          double var = 0.0;
          if (fcnt >= 2 && fmax > fmin) {
            double sse = 0.0;
            for (int32_t i = 0; i < frame.count; ++i) {
              const int32_t row = rows[static_cast<size_t>(frame.start + i)];
              const float v = data[static_cast<size_t>(row) * static_cast<size_t>(ncol) + static_cast<size_t>(f)];
              if (std::isfinite(v)) {
                const double d = static_cast<double>(v) - mean;
                sse += d * d;
              }
            }
            var = sse / static_cast<double>(fcnt);
          }
          const double n_draw = IFPhiloxNormal(key_lo, key_hi, u_tree, split_step++, static_cast<uint32_t>(j));
          if (fcnt >= 2 && fmax > fmin && var > 0.0 && std::isfinite(var)) {
            const double std_v = std::sqrt(var);
            const double w = n_draw / std_v;
            if (std::isfinite(w) && std::abs(w) > 0.0) {
              weights_buf[j] = w;
              if (std::abs(w) > max_abs_w) {
                max_abs_w = std::abs(w);
              }
              ++active_feats;
            } else {
              weights_buf[j] = 0.0;
            }
          } else {
            weights_buf[j] = 0.0;
          }
        }
        if (active_feats == 0 || !(max_abs_w > 0.0) || !std::isfinite(max_abs_w)) {
          continue;
        }
        // Rescale weight vector to unit L-infinity norm for scale invariance from 1e-30 to 1e+30.
        const double inv_scale = 1.0 / max_abs_w;
        for (int32_t j = 0; j < k_obl; ++j) {
          weights_buf[j] *= inv_scale;
        }

        double min_z = std::numeric_limits<double>::infinity();
        double max_z = -std::numeric_limits<double>::infinity();
        for (int32_t i = 0; i < frame.count; ++i) {
          const int32_t row = rows[static_cast<size_t>(frame.start + i)];
          const float* row_ptr = data + static_cast<size_t>(row) * static_cast<size_t>(ncol);
          double z = 0.0;
          for (int32_t j = 0; j < k_obl; ++j) {
            const double w = weights_buf[j];
            if (w != 0.0) {
              z += w * ObliqueCenteredDelta(row_ptr[cols_buf[j]], impute_buf[j]);
            }
          }
          vals[static_cast<size_t>(i)] = z;
          if (z < min_z) min_z = z;
          if (z > max_z) max_z = z;
        }
        if (!std::isfinite(min_z) || !std::isfinite(max_z) || !(max_z > min_z)) {
          continue;
        }

        const int32_t max_thresh_tries = (min_leaf > 1) ? 8 : 1;
        for (int32_t tt = 0; tt < max_thresh_tries; ++tt) {
          const double u = IFPhiloxUniform(key_lo, key_hi, u_tree, split_step++, static_cast<uint32_t>(tt));
          double thresh = min_z + u * (max_z - min_z);
          if (!(thresh < max_z)) {
            thresh = std::nextafter(max_z, min_z);
          }

          int32_t lpos = 0;
          for (int32_t i = 0; i < frame.count; ++i) {
            if (vals[static_cast<size_t>(i)] <= thresh) {
              ++lpos;
            }
          }
          if (lpos >= min_leaf && frame.count - lpos >= min_leaf) {
            int32_t lp = 0;
            int32_t rp = frame.count;
            for (int32_t i = 0; i < frame.count; ++i) {
              const int32_t row = rows[static_cast<size_t>(frame.start + i)];
              if (vals[static_cast<size_t>(i)] <= thresh) {
                rows_tmp[static_cast<size_t>(lp++)] = row;
              } else {
                rows_tmp[static_cast<size_t>(--rp)] = row;
              }
            }
            chosen_thresh = thresh;
            chosen_miss_left = 1u;
            left_cnt = lp;
            for (int32_t i = 0; i < frame.count; ++i) {
              rows[static_cast<size_t>(frame.start + i)] = rows_tmp[static_cast<size_t>(i)];
            }
            const size_t pbase = gn * static_cast<size_t>(k_obl);
            for (int32_t j = 0; j < k_obl; ++j) {
              model->proj_cols[pbase + static_cast<size_t>(j)] = cols_buf[j];
              model->proj_weights[pbase + static_cast<size_t>(j)] = weights_buf[j];
              model->proj_impute[pbase + static_cast<size_t>(j)] = impute_buf[j];
            }
            split_found = true;
            break;
          }
        }
        if (split_found) {
          break;
        }
      }
    }

    if (!split_found) {
      model->left_child[gn] = -1;
      model->right_child[gn] = -1;
      model->leaf_depth[gn] = static_cast<double>(frame.depth) + IsolationAvgPathLength(frame.count);
      continue;
    }

    const int32_t lc = next_node++;
    const int32_t rc = next_node++;
    model->left_child[gn] = lc;
    model->right_child[gn] = rc;
    model->split_feature[gn] = (split_axis == kIsolationSplitAxisAligned) ? chosen_feat : 0;
    model->threshold[gn] = chosen_thresh;
    model->missing_go_left[gn] = chosen_miss_left;

    stack.push_back(IFStackFrame{rc, frame.start + left_cnt, frame.count - left_cnt, frame.depth + 1});
    stack.push_back(IFStackFrame{lc, frame.start, left_cnt, frame.depth + 1});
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
  if (nrow < 2) {
    Log::Fatal("IsolationForest requires nrow >= 2 (got %" PRId64 ").", nrow);
  }
  if (nrow > std::numeric_limits<int32_t>::max()) {
    Log::Fatal("IsolationForest training supports at most %d rows (got %" PRId64 ").",
               std::numeric_limits<int32_t>::max(), nrow);
  }
  if (ncol < 1) {
    Log::Fatal("IsolationForest requires ncol >= 1 (got %d).", ncol);
  }
  (void)CheckedMulSize(static_cast<size_t>(nrow), static_cast<size_t>(ncol), "nrow * ncol");
  if (num_trees < 1) {
    Log::Fatal("IsolationForest requires num_trees >= 1 (got %d).", num_trees);
  }
  if (split_axis != kIsolationSplitAxisAligned && split_axis != kIsolationSplitSparseOblique) {
    Log::Fatal("Unknown IsolationForest split_axis=%d (expected 0=axis_aligned or 1=sparse_oblique).", split_axis);
  }
  if (gpu_device_id < 0) {
    Log::Fatal("IsolationForest requires gpu_device_id >= 0 (got %d).", gpu_device_id);
  }
  if (max_depth > kIsolationMaxDepth) {
    Log::Fatal("IsolationForest supports max_depth <= %d (got %d).", kIsolationMaxDepth, max_depth);
  }
  if (min_samples_leaf < 1) {
    Log::Fatal("IsolationForest requires min_samples_leaf >= 1 (got %d).", min_samples_leaf);
  }
  if (split_axis == kIsolationSplitSparseOblique && oblique_num_features > kIsolationMaxObliqueFeatures) {
    Log::Fatal("IsolationForest supports oblique_num_features <= %d (got %d).",
               kIsolationMaxObliqueFeatures, oblique_num_features);
  }

  auto model = std::make_unique<IsolationForestModel>();
  model->num_trees = num_trees;
  model->max_samples = (max_samples <= 0) ? 256 : max_samples;
  if (model->max_samples < 2) {
    Log::Fatal("IsolationForest requires max_samples >= 2 (got %d).", model->max_samples);
  }
  model->effective_samples = static_cast<int32_t>(std::min<int64_t>(nrow, model->max_samples));
  if (max_depth <= 0) {
    const int32_t auto_depth = static_cast<int32_t>(
        std::ceil(std::log2(static_cast<double>(std::max<int32_t>(2, model->effective_samples)))));
    model->max_depth = std::max<int32_t>(1, std::min<int32_t>(kIsolationMaxDepth, auto_depth));
  } else {
    model->max_depth = max_depth;
  }
  model->min_samples_leaf = min_samples_leaf;
  model->split_axis = split_axis;
  model->num_features = ncol;
  model->device_id = gpu_device_id;
  model->seed = seed;
  model->avg_path_length_psi = IsolationAvgPathLength(model->effective_samples);

  if (split_axis == kIsolationSplitSparseOblique) {
    int32_t k = oblique_num_features;
    if (k <= 0) {
      k = std::max<int32_t>(2, static_cast<int32_t>(std::ceil(std::sqrt(static_cast<double>(ncol)))));
    }
    model->oblique_num_features = std::min<int32_t>(std::min<int32_t>(k, ncol), kIsolationMaxObliqueFeatures);
  } else {
    model->oblique_num_features = 0;
  }

  const int64_t depth_cap = (model->max_depth < 30)
      ? ((static_cast<int64_t>(1) << (model->max_depth + 1)) - 1)
      : std::numeric_limits<int64_t>::max();
  const int64_t sample_cap = static_cast<int64_t>(2) * model->effective_samples - 1;
  const int64_t stride64 = std::min<int64_t>(depth_cap, sample_cap);
  if (stride64 > std::numeric_limits<int32_t>::max()) {
    Log::Fatal("IsolationForest stride_nodes exceeds INT32_MAX (%" PRId64 ").", stride64);
  }
  model->stride_nodes = static_cast<int32_t>(stride64);

  const size_t total_nodes = CheckedMulSize(
      static_cast<size_t>(num_trees), static_cast<size_t>(model->stride_nodes), "total_nodes");
  if (model->split_axis == kIsolationSplitSparseOblique) {
    (void)CheckedMulSize(total_nodes, static_cast<size_t>(model->oblique_num_features), "total_proj");
  }

  // Exact deterministic without-replacement row samples shared by CPU and CUDA.
  std::vector<int32_t> sample_rows;
  SampleAllTreesRows(nrow, num_trees, model->effective_samples, seed, num_threads, &sample_rows);

#ifdef USE_CUDA
  if (use_cuda != 0) {
    if (model->effective_samples > kIsolationMaxSharedSamples) {
      Log::Fatal("CUDA IsolationForest supports max_samples <= %d (got %d); set max_samples <= %d or device_type=cpu.",
                 kIsolationMaxSharedSamples, model->effective_samples, kIsolationMaxSharedSamples);
    }
    FitIsolationForestCUDA(data_row_major, nrow, sample_rows.data(), model.get());
    model->trained_on_cuda = true;
    *out_model = std::move(model);
    return;
  }
#else
  if (use_cuda != 0) {
    Log::Fatal("CUDA IsolationForest requested, but Falcata was built without USE_CUDA.");
  }
#endif  // USE_CUDA

  model->left_child.assign(total_nodes, -1);
  model->right_child.assign(total_nodes, -1);
  model->split_feature.assign(total_nodes, 0);
  model->threshold.assign(total_nodes, 0.0);
  model->leaf_depth.assign(total_nodes, 0.0);
  model->missing_go_left.assign(total_nodes, 1u);
  if (model->split_axis == kIsolationSplitSparseOblique) {
    const size_t total_proj = total_nodes * static_cast<size_t>(model->oblique_num_features);
    model->proj_cols.assign(total_proj, 0);
    model->proj_weights.assign(total_proj, 0.0);
    model->proj_impute.assign(total_proj, 0.0);
  }

  [[maybe_unused]] const int nthreads = EffectiveIFThreads(num_threads);
  OMP_INIT_EX();
  #pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1)
  for (int32_t t = 0; t < num_trees; ++t) {
    OMP_LOOP_EX_BEGIN();
    const int32_t* tree_rows = sample_rows.data() + static_cast<size_t>(t) * static_cast<size_t>(model->effective_samples);
    FitSingleTreeCPU(data_row_major, ncol, tree_rows, t, model.get());
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();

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
  if (ncol != model.num_features) {
    Log::Fatal("IsolationForest score feature count mismatch: expected %d, got %d.", model.num_features, ncol);
  }
  if (nrow < 0) {
    Log::Fatal("IsolationForest score requires nrow >= 0 (got %" PRId64 ").", nrow);
  }
#ifndef USE_CUDA
  if (use_cuda != 0) {
    Log::Fatal("CUDA IsolationForest scoring requested, but Falcata was built without USE_CUDA.");
  }
#endif
  if (nrow == 0) {
    return;
  }
  CHECK_NOTNULL(data_row_major);
  CHECK_NOTNULL(out_scores);
  (void)CheckedMulSize(static_cast<size_t>(nrow), static_cast<size_t>(ncol), "score nrow * ncol");

#ifdef USE_CUDA
  if (use_cuda != 0) {
    ScoreIsolationForestCUDA(model, data_row_major, nrow, out_scores);
    return;
  }
  SyncIsolationForestToHostCUDA(model);
#endif  // USE_CUDA

  const int32_t num_trees = model.num_trees;
  const int32_t stride = model.stride_nodes;
  const int32_t split_axis = model.split_axis;
  const int32_t k_obl = model.oblique_num_features;
  const double inv_num_trees = 1.0 / static_cast<double>(num_trees);
  const double c_psi = model.avg_path_length_psi;
  [[maybe_unused]] const int nthreads = EffectiveIFThreads(num_threads);

  OMP_INIT_EX();
  #pragma omp parallel for num_threads(nthreads) schedule(static)
  for (int64_t r = 0; r < nrow; ++r) {
    OMP_LOOP_EX_BEGIN();
    const float* row = data_row_major + static_cast<size_t>(r) * static_cast<size_t>(ncol);
    double sum_depth = 0.0;
    for (int32_t t = 0; t < num_trees; ++t) {
      const size_t base = static_cast<size_t>(t) * static_cast<size_t>(stride);
      int32_t node = 0;
      while (true) {
        const size_t gn = base + static_cast<size_t>(node);
        const int32_t lc = model.left_child[gn];
        if (lc < 0) {
          sum_depth += model.leaf_depth[gn];
          break;
        }
        bool go_left = false;
        if (split_axis == kIsolationSplitAxisAligned) {
          const float v = row[model.split_feature[gn]];
          go_left = std::isnan(v) ? (model.missing_go_left[gn] != 0u) : (static_cast<double>(v) <= model.threshold[gn]);
        } else {
          const size_t pbase = gn * static_cast<size_t>(k_obl);
          double z = 0.0;
          for (int32_t j = 0; j < k_obl; ++j) {
            const double w = model.proj_weights[pbase + static_cast<size_t>(j)];
            if (w != 0.0) {
              const float v = row[model.proj_cols[pbase + static_cast<size_t>(j)]];
              z += w * ObliqueCenteredDelta(v, model.proj_impute[pbase + static_cast<size_t>(j)]);
            }
          }
          go_left = (z <= model.threshold[gn]);
        }
        node = go_left ? lc : model.right_child[gn];
      }
    }
    const double mean_depth = sum_depth * inv_num_trees;
    out_scores[r] = std::exp2(-(mean_depth / c_psi));
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
}

double ComputeIsolationForestOffset(const double* anomaly_scores,
                                    int64_t nrow,
                                    double contamination) {
  CHECK_NOTNULL(anomaly_scores);
  if (nrow < 1) {
    Log::Fatal("ComputeIsolationForestOffset requires nrow >= 1 (got %" PRId64 ").", nrow);
  }
  if (!std::isfinite(contamination) || !(contamination > 0.0 && contamination <= 0.5)) {
    Log::Fatal("ComputeIsolationForestOffset requires contamination in (0, 0.5] (got %.17g).", contamination);
  }
  std::vector<double> neg_scores(static_cast<size_t>(nrow));
  for (int64_t i = 0; i < nrow; ++i) {
    if (!std::isfinite(anomaly_scores[i])) {
      Log::Fatal("ComputeIsolationForestOffset encountered non-finite anomaly score at index %" PRId64 ".", i);
    }
    neg_scores[static_cast<size_t>(i)] = -anomaly_scores[i];
  }
  std::sort(neg_scores.begin(), neg_scores.end());
  const double pos = contamination * static_cast<double>(nrow - 1);
  const size_t lo = static_cast<size_t>(std::floor(pos));
  const size_t hi = std::min<size_t>(lo + 1, static_cast<size_t>(nrow - 1));
  const double frac = pos - static_cast<double>(lo);
  return neg_scores[lo] + frac * (neg_scores[hi] - neg_scores[lo]);
}

}  // namespace Falcata
