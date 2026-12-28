/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "cat_ctr_transform.hpp"

#include <Falcata/c_api.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

namespace Falcata {

namespace {

inline int EffectiveCTRThreads(int num_threads) {
  const int max_t = std::max(1, OMP_NUM_THREADS());
  if (num_threads <= 0) return max_t;
  return std::min(num_threads, max_t);
}

inline double ReadInputScalar(const void* data, int data_type, int64_t nrow, int32_t ncol,
                              int is_row_major, int64_t row, int32_t col) {
  const size_t idx = (is_row_major != 0)
                         ? (static_cast<size_t>(row) * static_cast<size_t>(ncol) + static_cast<size_t>(col))
                         : (static_cast<size_t>(col) * static_cast<size_t>(nrow) + static_cast<size_t>(row));
  if (data_type == C_API_DTYPE_FLOAT32) {
    return static_cast<double>(reinterpret_cast<const float*>(data)[idx]);
  }
  return reinterpret_cast<const double*>(data)[idx];
}

inline void WriteOutputScalar(void* out, int out_dtype, size_t idx, double val) {
  if (out_dtype == C_API_DTYPE_FLOAT32) {
    reinterpret_cast<float*>(out)[idx] = static_cast<float>(val);
  } else {
    reinterpret_cast<double*>(out)[idx] = val;
  }
}

inline void AddOutputScalar(void* out, int out_dtype, size_t idx, double delta) {
  if (out_dtype == C_API_DTYPE_FLOAT32) {
    reinterpret_cast<float*>(out)[idx] = static_cast<float>(
        static_cast<double>(reinterpret_cast<const float*>(out)[idx]) + delta);
  } else {
    reinterpret_cast<double*>(out)[idx] += delta;
  }
}

struct KeyRow {
  uint64_t key;
  int64_t row;
};

// Compute deterministic permutation using SplitMix64 + Fisher-Yates (cross-platform identical).
inline uint64_t SplitMix64(uint64_t* state) {
  uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

inline uint64_t BoundedUniformU64CTR(uint64_t* state, uint64_t bound) {
  const uint64_t threshold = (-bound) % bound;
  while (true) {
    const uint64_t v = SplitMix64(state);
    if (v >= threshold) return v % bound;
  }
}

// Floyd's algorithm (F2): exact uniform random sample of min(nrow, max_rows) distinct
// row indices in [0, nrow), sorted ascending for cache-friendly reads.
std::vector<int64_t> SampleCTRRowsUniform(int64_t nrow, int64_t max_rows, uint64_t seed) {
  std::vector<int64_t> out;
  if (nrow <= 0 || max_rows <= 0) return out;
  if (nrow <= max_rows) {
    out.resize(static_cast<size_t>(nrow));
    for (int64_t i = 0; i < nrow; ++i) out[static_cast<size_t>(i)] = i;
    return out;
  }
  const size_t k = static_cast<size_t>(max_rows);
  if (k > (std::numeric_limits<size_t>::max() >> 2)) {
    Log::Fatal("SampleCTRRowsUniform: max_rows (%zu) overflows hash table capacity", k);
  }
  size_t cap = 1;
  while (cap < k * 2) cap <<= 1;
  const size_t mask = cap - 1;
  std::vector<int64_t> table(cap, -1);
  auto insert_unique = [&](int64_t val) -> bool {
    uint64_t st = static_cast<uint64_t>(val) ^ seed;
    size_t pos = static_cast<size_t>(SplitMix64(&st)) & mask;
    while (true) {
      if (table[pos] == -1) {
        table[pos] = val;
        return true;
      }
      if (table[pos] == val) return false;
      pos = (pos + 1) & mask;
    }
  };
  out.reserve(k);
  uint64_t rng = seed ^ static_cast<uint64_t>(nrow) ^ (static_cast<uint64_t>(max_rows) << 32);
  SplitMix64(&rng);
  for (int64_t j = nrow - max_rows; j < nrow; ++j) {
    const int64_t t = static_cast<int64_t>(BoundedUniformU64CTR(&rng, static_cast<uint64_t>(j) + 1ULL));
    int64_t picked = t;
    if (!insert_unique(t)) {
      insert_unique(j);
      picked = j;
    }
    out.push_back(picked);
  }
  std::sort(out.begin(), out.end());
  return out;
}

inline std::vector<double> ComputeRSFCQuantileEdges(std::vector<double>* fin_vals, size_t n_bins) {
  std::vector<double> edges;
  if (fin_vals->size() < 32 || n_bins < 2) return edges;
  std::sort(fin_vals->begin(), fin_vals->end());
  if (fin_vals->front() == fin_vals->back()) return edges;
  edges.reserve(n_bins - 1);
  for (size_t b = 1; b < n_bins; ++b) {
    const size_t pos = (b * fin_vals->size()) / n_bins;
    const double e = static_cast<double>(static_cast<float>((*fin_vals)[std::min(pos, fin_vals->size() - 1)]));
    if (std::isfinite(e) && (edges.empty() || e > edges.back())) {
      edges.push_back(e);
    }
  }
  return edges;
}

// Classify a numeric column from its finite positive-weight values into either exact small non-negative
// integer codes (card in [2, 8], values in [0, 1000]) or 4-bin equal-frequency quantile bins.
inline bool ClassifyAndBinRSFCCol(std::vector<double>* fin_vals,
                                  size_t n_bins,
                                  bool* out_is_binned,
                                  std::vector<double>* out_edges) {
  *out_is_binned = false;
  out_edges->clear();
  if (fin_vals->size() < 32) {
    *out_is_binned = true;
    return false;
  }
  bool all_small_int = true;
  for (double v : *fin_vals) {
    if (v < 0.0 || v > 1000.0 || std::trunc(v) != v) {
      all_small_int = false;
      break;
    }
  }
  std::sort(fin_vals->begin(), fin_vals->end());
  if (fin_vals->front() == fin_vals->back()) {
    *out_is_binned = true;
    return false;
  }
  if (all_small_int) {
    size_t n_uniq = 1;
    for (size_t i = 1; i < fin_vals->size(); ++i) {
      if ((*fin_vals)[i] != (*fin_vals)[i - 1]) {
        if (++n_uniq > 8) break;
      }
    }
    if (n_uniq >= 2 && n_uniq <= 8) {
      *out_is_binned = false;
      return true;
    }
  }
  *out_is_binned = true;
  *out_edges = ComputeRSFCQuantileEdges(fin_vals, n_bins);
  return !out_edges->empty();
}

inline uint32_t EncodeRSFCValWithEdges(double v, bool is_binned, const std::vector<double>& edges) {
  if (!is_binned) {
    return EmbeddedCatCTRPool::EncodeCatCode(v);
  }
  if (!std::isfinite(v)) {
    return 0u;
  }
  const double qv = static_cast<double>(static_cast<float>(v));
  if (!std::isfinite(qv)) {
    return 0u;
  }
  if (edges.empty()) {
    // Degenerate sparse fold-complement fallback: constant finite bin (never fall back to raw codes).
    return 1u;
  }
  const auto it = std::lower_bound(edges.begin(), edges.end(), qv);
  return static_cast<uint32_t>((it - edges.begin()) + 1);
}

// Evaluate 2-fold out-of-sample CTR validation score in [0, 1] and seen-key support rate
// for a 64-bit discrete key vector on a randomized positive-weight subsample.
// Returns 0.0 on noise (zero null inflation).
double ScoreKeyVec2FoldCV(const std::vector<uint64_t>& keys,
                          const std::vector<double>& y_sub,
                          const std::vector<int32_t>& cls_sub,
                          const std::vector<double>& w_sub,
                          int32_t nt,
                          bool is_multiclass,
                          bool is_binary_y,
                          double* out_seen_rate) {
  const size_t n = keys.size();
  if (out_seen_rate != nullptr) *out_seen_rate = 0.0;
  if (n < 128) return 0.0;
  constexpr double kPrior = 20.0;

  double seen_sum = 0.0;
  double r_sum = 0.0;
  int valid_halves = 0;
  auto eval_half = [&](int va_parity) -> void {
    std::vector<std::pair<uint64_t, size_t>> tr;
    tr.reserve(n / 2 + 2);
    double tr_w = 0.0;
    std::vector<double> tr_wy(static_cast<size_t>(nt), 0.0);
    for (size_t i = 0; i < n; ++i) {
      if (static_cast<int>(i & 1u) == va_parity) continue;
      const double wi = w_sub[i];
      if (!(wi > 0.0)) continue;
      tr.emplace_back(keys[i], i);
      tr_w += wi;
      if (is_multiclass) {
        tr_wy[static_cast<size_t>(cls_sub[i])] += wi;
      } else {
        tr_wy[0] += wi * y_sub[i];
      }
    }
    if (!(tr_w > 0.0) || tr.size() < 64) return;
    std::vector<double> gp(static_cast<size_t>(nt), 0.0);
    double sum_gp2 = 0.0;
    for (int32_t t = 0; t < nt; ++t) {
      gp[static_cast<size_t>(t)] = tr_wy[static_cast<size_t>(t)] / tr_w;
      sum_gp2 += gp[static_cast<size_t>(t)] * gp[static_cast<size_t>(t)];
    }
    if (is_binary_y && (gp[0] <= 1e-6 || gp[0] >= 1.0 - 1e-6)) return;

    std::sort(tr.begin(), tr.end(),
              [](const std::pair<uint64_t, size_t>& a, const std::pair<uint64_t, size_t>& b) {
                return a.first < b.first;
              });
    std::vector<uint64_t> ukeys;
    std::vector<double> ucnt;
    std::vector<int64_t> uraw_cnt;
    std::vector<double> usum;
    ukeys.reserve(tr.size());
    ucnt.reserve(tr.size());
    uraw_cnt.reserve(tr.size());
    usum.reserve(tr.size() * static_cast<size_t>(nt));
    std::vector<double> acc(static_cast<size_t>(nt), 0.0);
    for (size_t i = 0; i < tr.size();) {
      const uint64_t k = tr[i].first;
      double cw = 0.0;
      int64_t raw_c = 0;
      std::fill(acc.begin(), acc.end(), 0.0);
      while (i < tr.size() && tr[i].first == k) {
        const size_t r = tr[i].second;
        const double wi = w_sub[r];
        if (wi > 0.0) {
          cw += wi;
          ++raw_c;
          if (is_multiclass) {
            acc[static_cast<size_t>(cls_sub[r])] += wi;
          } else {
            acc[0] += wi * y_sub[r];
          }
        }
        ++i;
      }
      ukeys.push_back(k);
      ucnt.push_back(cw);
      uraw_cnt.push_back(raw_c);
      for (int32_t t = 0; t < nt; ++t) usum.push_back(acc[static_cast<size_t>(t)]);
    }

    double va_seen = 0.0;
    double va_tot = 0.0;
    double loss_val = 0.0;
    double loss_null = 0.0;
    const double p0 = is_binary_y ? std::max(1e-6, std::min(1.0 - 1e-6, gp[0])) : 0.5;
    const double log_p0 = is_binary_y ? std::log(p0) : 0.0;
    const double log_1mp0 = is_binary_y ? std::log(1.0 - p0) : 0.0;
    for (size_t i = 0; i < n; ++i) {
      if (static_cast<int>(i & 1u) != va_parity) continue;
      const double wi = w_sub[i];
      if (!(wi > 0.0)) continue;
      va_tot += 1.0;
      const uint64_t k = keys[i];
      const auto it = std::lower_bound(ukeys.begin(), ukeys.end(), k);
      const bool found = (it != ukeys.end() && *it == k);
      const size_t pos = found ? static_cast<size_t>(it - ukeys.begin()) : 0u;
      if (found && uraw_cnt[pos] >= 3) {
        va_seen += 1.0;
      }
      const double cw = found ? ucnt[pos] : 0.0;
      if (is_multiclass) {
        const int32_t cls = cls_sub[i];
        double sq = 0.0;
        double p_cls = 0.0;
        const size_t sb = found ? (pos * static_cast<size_t>(nt)) : 0u;
        for (int32_t t = 0; t < nt; ++t) {
          const double sw = found ? usum[sb + static_cast<size_t>(t)] : 0.0;
          const double pt = (sw + kPrior * gp[static_cast<size_t>(t)]) / (cw + kPrior);
          sq += pt * pt;
          if (t == cls) p_cls = pt;
        }
        loss_val += wi * (1.0 - 2.0 * p_cls + sq);
        loss_null += wi * (1.0 - 2.0 * gp[static_cast<size_t>(cls)] + sum_gp2);
      } else if (is_binary_y) {
        const double sw = found ? usum[pos] : 0.0;
        const double pred = std::max(1e-6, std::min(1.0 - 1e-6, (sw + kPrior * p0) / (cw + kPrior)));
        if (y_sub[i] > 0.5) {
          loss_val -= wi * std::log(pred);
          loss_null -= wi * log_p0;
        } else {
          loss_val -= wi * std::log(1.0 - pred);
          loss_null -= wi * log_1mp0;
        }
      } else {
        const double sw = found ? usum[pos] : 0.0;
        const double pred = (sw + kPrior * gp[0]) / (cw + kPrior);
        const double dp = y_sub[i] - pred;
        const double dn = y_sub[i] - gp[0];
        loss_val += wi * dp * dp;
        loss_null += wi * dn * dn;
      }
    }
    if (!(va_tot > 0.0) || !(loss_null > 1e-12)) return;
    seen_sum += va_seen / va_tot;
    r_sum += 1.0 - (loss_val / loss_null);
    ++valid_halves;
  };

  eval_half(1);
  eval_half(0);
  if (valid_halves == 0) return 0.0;
  const double inv_h = 1.0 / static_cast<double>(valid_halves);
  if (out_seen_rate != nullptr) {
    *out_seen_rate = seen_sum * inv_h;
  }
  const double r_cv = r_sum * inv_h;
  return (r_cv > 0.0) ? std::sqrt(std::min(1.0, r_cv)) : 0.0;
}

}  // namespace

void FitCatCTRInternal(const void* data,
                       int data_type,
                       int64_t nrow,
                       int32_t ncol,
                       int is_row_major,
                       const int32_t* cat_cols,
                       int32_t num_cat_cols,
                       const double* y,
                       const double* sample_weight,
                       const uint8_t* fold_ids,
                       int max_order,
                       int max_pairs,
                       const double* priors,
                       int num_priors,
                       int n_perms,
                       uint64_t seed,
                       int num_threads,
                       int out_dtype,
                       int copy_orig,
                       void* const* out_perms,
                       int32_t num_out_perms,
                       bool separate_perms,
                       int64_t out_ctr_len,
                       int32_t* out_num_cols,
                       std::unique_ptr<EmbeddedCatCTRPool>* out_pool,
                       int32_t num_classes,
                       const int32_t* num_cols,
                       int32_t num_num_cols,
                       int32_t max_rsfc_specs,
                       double rsfc_min_gain,
                       int use_cuda,
                       int gpu_device_id,
                       int pair_selection_mode = 0) {
  void* const out_ctr = (out_perms != nullptr && num_out_perms > 0) ? out_perms[0] : nullptr;
  CHECK_NOTNULL(data);
  CHECK_NOTNULL(y);
  CHECK_NOTNULL(out_pool);
  *out_pool = nullptr;
  if (use_cuda != 0) {
#ifdef USE_CUDA
    ValidateCatCTRCUDADevice(gpu_device_id);
#else
    (void)gpu_device_id;
    Log::Fatal("GPU CatCTRPool fit requires a CUDA-enabled Falcata build.");
#endif  // USE_CUDA
  }
  if (pair_selection_mode != 0 && pair_selection_mode != 1) {
    Log::Fatal("FLC_CatCTRFitTransform: pair_selection_mode (%d) must be 0 (supervised) or 1 (unsupervised)",
               pair_selection_mode);
  }
  if (data_type != C_API_DTYPE_FLOAT32 && data_type != C_API_DTYPE_FLOAT64) {
    Log::Fatal("FLC_CatCTRFitTransform: data_type must be float32 or float64, got %d", data_type);
  }
  if (out_dtype != C_API_DTYPE_FLOAT32 && out_dtype != C_API_DTYPE_FLOAT64) {
    Log::Fatal("FLC_CatCTRFitTransform: out_dtype must be float32 or float64, got %d", out_dtype);
  }
  if (nrow <= 0 || ncol <= 0) {
    Log::Fatal("FLC_CatCTRFitTransform: nrow (%" PRId64 ") and ncol (%d) must be > 0", nrow, ncol);
  }
  if (num_cat_cols < 0 || num_num_cols < 0 || max_rsfc_specs < 0) {
    Log::Fatal("FLC_CatCTRFitTransform: num_cat_cols (%d), num_num_cols (%d), and max_rsfc_specs (%d) must be >= 0",
               num_cat_cols, num_num_cols, max_rsfc_specs);
  }
  if (num_cat_cols == 0 && max_rsfc_specs == 0) {
    Log::Fatal("FLC_CatCTRFitTransform: num_cat_cols (%d) must be > 0 when max_rsfc_specs == 0", num_cat_cols);
  }
  if (num_cat_cols > 0) CHECK_NOTNULL(cat_cols);
  if (num_num_cols > 0) CHECK_NOTNULL(num_cols);
  if (!std::isfinite(rsfc_min_gain) || rsfc_min_gain < 0.0) {
    Log::Fatal("FLC_CatCTRFitTransform: rsfc_min_gain (%g) must be finite and >= 0", rsfc_min_gain);
  }
  if (max_order < -1 || max_order > 2) {
    Log::Fatal("FLC_CatCTRFitTransform: max_order (%d) must be -1 (RSFC-only), 0 (auto), 1, or 2", max_order);
  }
  if (max_order == -1 && max_rsfc_specs == 0) {
    Log::Fatal("FLC_CatCTRFitTransform: max_order == -1 requires max_rsfc_specs > 0");
  }
  if (num_classes < 1 || num_classes > EmbeddedCatCTRPool::kMaxTargets) {
    Log::Fatal("FLC_CatCTRFitTransform: num_classes (%d) must lie in [1, %d]",
               num_classes, EmbeddedCatCTRPool::kMaxTargets);
  }
  const bool is_multiclass = (num_classes >= 2);
  const int32_t nt = is_multiclass ? num_classes : 1;

  std::vector<int32_t> clean_cats;
  clean_cats.reserve(static_cast<size_t>(num_cat_cols));
  for (int32_t c = 0; c < num_cat_cols; ++c) {
    if (cat_cols[c] < 0 || cat_cols[c] >= ncol) {
      Log::Fatal("FLC_CatCTRFitTransform: cat_cols[%d]=%d out of range [0, %d)", c, cat_cols[c], ncol);
    }
    clean_cats.push_back(cat_cols[c]);
  }
  std::sort(clean_cats.begin(), clean_cats.end());
  clean_cats.erase(std::unique(clean_cats.begin(), clean_cats.end()), clean_cats.end());
  const int32_t C = static_cast<int32_t>(clean_cats.size());

  std::vector<int32_t> clean_nums;
  clean_nums.reserve(static_cast<size_t>(num_num_cols));
  for (int32_t c = 0; c < num_num_cols; ++c) {
    if (num_cols[c] < 0 || num_cols[c] >= ncol) {
      Log::Fatal("FLC_CatCTRFitTransform: num_cols[%d]=%d out of range [0, %d)", c, num_cols[c], ncol);
    }
    if (!std::binary_search(clean_cats.begin(), clean_cats.end(), num_cols[c])) {
      clean_nums.push_back(num_cols[c]);
    }
  }
  std::sort(clean_nums.begin(), clean_nums.end());
  clean_nums.erase(std::unique(clean_nums.begin(), clean_nums.end()), clean_nums.end());

  const int32_t n_orig_num = ncol - C;
  const int eff_perms = (n_perms > 0) ? n_perms : 1;
  const int nthreads = EffectiveCTRThreads(num_threads);

  // Validate y & sample_weight, compute global prior(s), binary minority rate, and optional per-fold stats.
  double total_w = 0.0;
  std::vector<double> total_wy_vec(static_cast<size_t>(nt), 0.0);
  std::vector<int32_t> y_cls;
  if (is_multiclass) {
    y_cls.resize(static_cast<size_t>(nrow), 0);
  }
  double w_pos = 0.0;
  double w_neg = 0.0;
  bool is_binary_y = !is_multiclass;
  bool fold_seen[256] = {};
  double fold_w[256] = {};
  std::vector<double> fold_wy_vec(static_cast<size_t>(256) * static_cast<size_t>(nt), 0.0);
  for (int64_t i = 0; i < nrow; ++i) {
    if (!std::isfinite(y[i])) {
      Log::Fatal("FLC_CatCTRFitTransform: y[%" PRId64 "] must be finite, got %g", i, y[i]);
    }
    const double wi = (sample_weight != nullptr) ? sample_weight[i] : 1.0;
    if (!std::isfinite(wi) || wi < 0.0) {
      Log::Fatal("FLC_CatCTRFitTransform: sample_weight[%" PRId64 "] must be finite and >= 0, got %g", i, wi);
    }
    total_w += wi;
    if (is_multiclass) {
      if (std::trunc(y[i]) != y[i] || y[i] < 0.0 || y[i] >= static_cast<double>(num_classes)) {
        Log::Fatal("FLC_CatCTRFitTransform: multiclass y[%" PRId64 "]=%g must be an exact integer in [0, %d)",
                   i, y[i], num_classes);
      }
      const int32_t cls = static_cast<int32_t>(y[i]);
      y_cls[static_cast<size_t>(i)] = cls;
      total_wy_vec[static_cast<size_t>(cls)] += wi;
      if (fold_ids != nullptr) {
        const uint8_t f = fold_ids[i];
        fold_seen[f] = true;
        fold_w[f] += wi;
        fold_wy_vec[static_cast<size_t>(f) * static_cast<size_t>(nt) + static_cast<size_t>(cls)] += wi;
      }
    } else {
      total_wy_vec[0] += wi * y[i];
      if (is_binary_y) {
        if (std::fabs(y[i] - 1.0) <= 1e-6) {
          w_pos += wi;
        } else if (std::fabs(y[i]) <= 1e-6) {
          w_neg += wi;
        } else {
          is_binary_y = false;
        }
      }
      if (fold_ids != nullptr) {
        const uint8_t f = fold_ids[i];
        fold_seen[f] = true;
        fold_w[f] += wi;
        fold_wy_vec[static_cast<size_t>(f)] += wi * y[i];
      }
    }
  }
  if (!std::isfinite(total_w) || !(total_w > 0.0)) {
    Log::Fatal("FLC_CatCTRFitTransform: total sample weight must be finite and > 0");
  }
  std::vector<double> global_priors(static_cast<size_t>(nt), 0.0);
  for (int32_t t = 0; t < nt; ++t) {
    global_priors[static_cast<size_t>(t)] = total_wy_vec[static_cast<size_t>(t)] / total_w;
  }
  const double global_prior = global_priors[0];
  const double minority_rate =
      (is_binary_y && w_pos > 0.0 && w_neg > 0.0) ? (std::min(w_pos, w_neg) / total_w) : 0.0;
  const bool is_rare_binary = (minority_rate > 0.0 && minority_rate < 0.05);

  const int eff_max_order =
      (max_order < 0)
          ? -1
          : ((max_order == 0)
                 ? (is_multiclass
                        ? ((num_classes <= 6) ? 2 : 1)
                        : ((pair_selection_mode == 0 && is_rare_binary && n_orig_num >= 10) ? 1 : 2))
                 : max_order);
  const int eff_max_pairs =
      (max_pairs >= 0) ? max_pairs
                       : (is_multiclass ? ((max_order == 0) ? 10 : 45) : ((max_order == 0 && n_orig_num >= 2) ? 15 : 45));

  // Extract encoded uint32 categorical columns ONCE in parallel using compact 4-byte sort keys.
  std::vector<std::vector<uint32_t>> encoded_cols;
  std::vector<size_t> col_cards;
  size_t max_cat_card = 0;
  if (C > 0) {
    encoded_cols.assign(static_cast<size_t>(C), std::vector<uint32_t>(static_cast<size_t>(nrow), 0u));
    col_cards.assign(static_cast<size_t>(C), 0);
    const size_t col_ws_bytes = static_cast<size_t>(nrow) * sizeof(uint32_t);
    constexpr size_t kMaxColWsBytes = size_t(512) << 20;
    const int mem_c_threads =
        (col_ws_bytes > 0) ? std::max(1, static_cast<int>(kMaxColWsBytes / col_ws_bytes)) : nthreads;
    const int c_threads = std::min<int>(std::min<int>(nthreads, C), mem_c_threads);
    (void)c_threads;
    OMP_INIT_EX();
    #pragma omp parallel for num_threads(c_threads) schedule(static)
    for (int32_t ci = 0; ci < C; ++ci) {
      OMP_LOOP_EX_BEGIN();
      const int32_t col = clean_cats[static_cast<size_t>(ci)];
      uint32_t* dst = encoded_cols[static_cast<size_t>(ci)].data();
      std::vector<uint32_t> tmp(static_cast<size_t>(nrow));
      for (int64_t i = 0; i < nrow; ++i) {
        const double v = ReadInputScalar(data, data_type, nrow, ncol, is_row_major, i, col);
        const uint32_t code = EmbeddedCatCTRPool::EncodeCatCode(v);
        dst[static_cast<size_t>(i)] = code;
        tmp[static_cast<size_t>(i)] = code;
      }
      std::sort(tmp.begin(), tmp.end());
      col_cards[static_cast<size_t>(ci)] =
          static_cast<size_t>(std::unique(tmp.begin(), tmp.end()) - tmp.begin());
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
    for (size_t ccard : col_cards) {
      if (ccard > max_cat_card) max_cat_card = ccard;
    }
  }

  std::vector<double> eff_priors;
  if (priors != nullptr && num_priors > 0) {
    eff_priors.assign(priors, priors + num_priors);
    for (size_t i = 0; i < eff_priors.size(); ++i) {
      if (!std::isfinite(eff_priors[i]) || eff_priors[i] <= 0.0) {
        Log::Fatal("FLC_CatCTRFitTransform: priors[%zu] must be finite and > 0, got %g", i, eff_priors[i]);
      }
    }
  } else if (num_priors < 0 && is_multiclass) {
    eff_priors = {10.0};
  } else if (num_priors < 0 && pair_selection_mode == 1) {
    // Strictly label-independent automatic priors in unsupervised mode.
    if (max_cat_card >= 128 && nrow >= 2000) {
      eff_priors = {1.0, 10.0, 50.0};
    } else {
      eff_priors = {1.0, 10.0};
    }
  } else if (num_priors < 0 && is_rare_binary && n_orig_num >= 10) {
    const double a_imb = std::round(std::min(200.0, std::max(60.0, 1.8 / std::max(minority_rate, 0.005))));
    eff_priors = {20.0, a_imb};
  } else if (num_priors < 0 && is_rare_binary) {
    const double a_imb = std::round(std::min(200.0, std::max(30.0, 1.0 / std::max(minority_rate, 0.005))));
    eff_priors = {1.0, 10.0, a_imb};
  } else if (num_priors < 0 && is_binary_y && max_cat_card >= 128 && nrow >= 2000) {
    eff_priors = {1.0, 10.0, 50.0};
  } else {
    eff_priors = {1.0, 10.0};
  }

  // Map active fold IDs to dense [0, F) when fold_ids has >= 2 unique folds.
  int fold_to_idx[256];
  std::fill(std::begin(fold_to_idx), std::end(fold_to_idx), -1);
  std::vector<double> fold_prior_other;
  std::vector<double> fold_count_scale;
  int F = 0;
  if (fold_ids != nullptr) {
    std::vector<int> active_folds;
    for (int f = 0; f < 256; ++f) {
      if (fold_seen[f]) {
        fold_to_idx[f] = F++;
        active_folds.push_back(f);
      }
    }
    const double uniform_fallback = is_multiclass ? (1.0 / static_cast<double>(nt)) : 0.0;
    for (int f : active_folds) {
      double w_other = 0.0;
      for (int g : active_folds) {
        if (g != f) w_other += fold_w[g];
      }
      for (int32_t t = 0; t < nt; ++t) {
        double wy_other = 0.0;
        for (int g : active_folds) {
          if (g != f) {
            wy_other += fold_wy_vec[static_cast<size_t>(g) * static_cast<size_t>(nt) + static_cast<size_t>(t)];
          }
        }
        fold_prior_other.push_back((w_other > 0.0) ? (wy_other / w_other) : uniform_fallback);
      }
      fold_count_scale.push_back((w_other > 0.0) ? (total_w / w_other) : 1.0);
    }
  }
  const bool use_fold_oof = (F >= 2);

  // Build 1-way + 2-way categorical spec list (skipped when eff_max_order < 0 for RSFC-only categorical hashing).
  std::vector<std::pair<int32_t, int32_t>> spec_local_pairs;
  if (eff_max_order >= 1) {
    for (int32_t ci = 0; ci < C; ++ci) {
      spec_local_pairs.emplace_back(ci, -1);
    }
  }
  if (eff_max_order >= 2 && C >= 2 && eff_max_pairs > 0) {
    std::vector<int32_t> active_cats;
    active_cats.reserve(static_cast<size_t>(C));
    for (int32_t ci = 0; ci < C; ++ci) {
      if (col_cards[static_cast<size_t>(ci)] >= 2) {
        active_cats.push_back(ci);
      }
    }
    const int64_t n_act = static_cast<int64_t>(active_cats.size());
    const int64_t total_pairs = (n_act >= 2) ? (n_act * (n_act - 1) / 2) : 0;
    if (total_pairs > 0 && total_pairs <= static_cast<int64_t>(eff_max_pairs)) {
      for (size_t i = 0; i < active_cats.size(); ++i) {
        for (size_t j = i + 1; j < active_cats.size(); ++j) {
          spec_local_pairs.emplace_back(active_cats[i], active_cats[j]);
        }
      }
    } else if (total_pairs > static_cast<int64_t>(eff_max_pairs)) {
      constexpr int64_t kMaxScoreRows = 50000;
      const uint64_t sub_seed = 0x517cc1b727220a95ULL ^ seed;
      const std::vector<int64_t> sub_rows = SampleCTRRowsUniform(nrow, kMaxScoreRows, sub_seed);
      const int64_t n_sub = static_cast<int64_t>(sub_rows.size());
      double sub_w = 0.0;
      std::vector<double> sub_wy(static_cast<size_t>(nt), 0.0);
      for (int64_t si = 0; si < n_sub; ++si) {
        const int64_t r = sub_rows[static_cast<size_t>(si)];
        const double wi = (sample_weight != nullptr) ? sample_weight[r] : 1.0;
        sub_w += wi;
        if (pair_selection_mode == 0) {
          if (is_multiclass) {
            sub_wy[static_cast<size_t>(y_cls[static_cast<size_t>(r)])] += wi;
          } else {
            sub_wy[0] += wi * y[r];
          }
        }
      }
      struct CandPair {
        int32_t a;
        int32_t b;
        double score;
      };
      std::vector<CandPair> cands;

      if (pair_selection_mode == 1) {
        // Strictly unsupervised (label-independent) pair selection via Shannon entropy,
        // non-redundant joint entropy gain H(a,b) - max(H(a), H(b)), cell support (>= 3),
        // and normalized mutual information. Never inspects y or y_cls.
        std::vector<double> col_entropy(static_cast<size_t>(C), 0.0);
        {
          const int h1_threads = std::min<int>(nthreads, static_cast<int>(active_cats.size()));
          (void)h1_threads;
          const int64_t n_active = static_cast<int64_t>(active_cats.size());
          OMP_INIT_EX();
          #pragma omp parallel for num_threads(h1_threads) schedule(static)
          for (int64_t ai = 0; ai < n_active; ++ai) {
            OMP_LOOP_EX_BEGIN();
            const int32_t ci = active_cats[static_cast<size_t>(ai)];
            const uint32_t* col_ptr = encoded_cols[static_cast<size_t>(ci)].data();
            std::vector<KeyRow> kr(static_cast<size_t>(n_sub));
            for (int64_t si = 0; si < n_sub; ++si) {
              const int64_t r = sub_rows[static_cast<size_t>(si)];
              kr[static_cast<size_t>(si)] = KeyRow{static_cast<uint64_t>(col_ptr[static_cast<size_t>(r)]), r};
            }
            std::sort(kr.begin(), kr.end(), [](const KeyRow& lhs, const KeyRow& rhs) { return lhs.key < rhs.key; });
            double h_val = 0.0;
            if (sub_w > 0.0) {
              for (int64_t i = 0; i < n_sub;) {
                const uint64_t k = kr[static_cast<size_t>(i)].key;
                double wc = 0.0;
                while (i < n_sub && kr[static_cast<size_t>(i)].key == k) {
                  const int64_t r = kr[static_cast<size_t>(i)].row;
                  wc += (sample_weight != nullptr) ? sample_weight[r] : 1.0;
                  ++i;
                }
                if (wc > 0.0) {
                  const double p = wc / sub_w;
                  if (p > 0.0 && p <= 1.0 && std::isfinite(p)) {
                    h_val -= p * std::log(p);
                  }
                }
              }
            }
            col_entropy[static_cast<size_t>(ci)] = h_val;
            OMP_LOOP_EX_END();
          }
          OMP_THROW_EX();
        }
        auto unsup_desirability = [&](int32_t ci) -> double {
          const double card = static_cast<double>(col_cards[static_cast<size_t>(ci)]);
          const double id_pen = (card > 0.35 * static_cast<double>(nrow)) ? 0.05 : 1.0;
          return (col_entropy[static_cast<size_t>(ci)] + 1e-9) * id_pen;
        };
        std::sort(active_cats.begin(), active_cats.end(), [&](int32_t a, int32_t b) {
          const double sa = unsup_desirability(a);
          const double sb = unsup_desirability(b);
          if (sa != sb) return sa > sb;
          if (col_cards[static_cast<size_t>(a)] != col_cards[static_cast<size_t>(b)]) {
            return col_cards[static_cast<size_t>(a)] > col_cards[static_cast<size_t>(b)];
          }
          return a < b;
        });
        const size_t k_top = std::min<size_t>(20, active_cats.size());
        if (active_cats.size() > k_top) {
          active_cats.resize(k_top);
        }
        cands.reserve(active_cats.size() * (active_cats.size() - 1) / 2);
        for (size_t i = 0; i < active_cats.size(); ++i) {
          for (size_t j = i + 1; j < active_cats.size(); ++j) {
            cands.push_back(CandPair{std::min(active_cats[i], active_cats[j]),
                                     std::max(active_cats[i], active_cats[j]), 0.0});
          }
        }
        const int p_threads = std::min<int>(nthreads, static_cast<int>(cands.size()));
        (void)p_threads;
        const int64_t n_cands = static_cast<int64_t>(cands.size());
        OMP_INIT_EX();
        #pragma omp parallel for num_threads(p_threads) schedule(dynamic, 1)
        for (int64_t pi = 0; pi < n_cands; ++pi) {
          OMP_LOOP_EX_BEGIN();
          const int32_t a = cands[static_cast<size_t>(pi)].a;
          const int32_t b = cands[static_cast<size_t>(pi)].b;
          const uint32_t* col_a = encoded_cols[static_cast<size_t>(a)].data();
          const uint32_t* col_b = encoded_cols[static_cast<size_t>(b)].data();
          std::vector<KeyRow> pkr(static_cast<size_t>(n_sub));
          for (int64_t si = 0; si < n_sub; ++si) {
            const int64_t r = sub_rows[static_cast<size_t>(si)];
            pkr[static_cast<size_t>(si)] = KeyRow{
                EmbeddedCatCTRPool::PackKey(col_a[static_cast<size_t>(r)], col_b[static_cast<size_t>(r)], true), r};
          }
          std::sort(pkr.begin(), pkr.end(), [](const KeyRow& lhs, const KeyRow& rhs) { return lhs.key < rhs.key; });
          double h_joint = 0.0;
          double support_w = 0.0;
          if (sub_w > 0.0) {
            for (int64_t i = 0; i < n_sub;) {
              const uint64_t k = pkr[static_cast<size_t>(i)].key;
              double wc = 0.0;
              int64_t cell_cnt = 0;
              while (i < n_sub && pkr[static_cast<size_t>(i)].key == k) {
                const int64_t r = pkr[static_cast<size_t>(i)].row;
                const double wi = (sample_weight != nullptr) ? sample_weight[r] : 1.0;
                if (wi > 0.0) {
                  wc += wi;
                  ++cell_cnt;
                }
                ++i;
              }
              if (wc > 0.0) {
                const double p = wc / sub_w;
                if (p > 0.0 && p <= 1.0 && std::isfinite(p)) {
                  h_joint -= p * std::log(p);
                }
                if (cell_cnt >= 3) {
                  support_w += wc;
                }
              }
            }
          }
          const double ha = col_entropy[static_cast<size_t>(a)];
          const double hb = col_entropy[static_cast<size_t>(b)];
          const double raw_h_extra = h_joint - std::max(ha, hb);
          const double h_extra = (raw_h_extra > 1e-12) ? raw_h_extra : 0.0;
          const double mi = std::max(0.0, ha + hb - h_joint);
          const double min_h = std::min(ha, hb);
          const double nmi = (min_h > 1e-9) ? std::min(1.0, mi / min_h) : 0.0;
          const double support_frac = (sub_w > 0.0) ? (support_w / sub_w) : 0.0;
          const double pen_a =
              (static_cast<double>(col_cards[static_cast<size_t>(a)]) > 0.35 * static_cast<double>(nrow)) ? 0.5 : 1.0;
          const double pen_b =
              (static_cast<double>(col_cards[static_cast<size_t>(b)]) > 0.35 * static_cast<double>(nrow)) ? 0.5 : 1.0;
          // Reward well-supported non-redundant joint entropy gain (h_extra * support_frac),
          // boosted by normalized mutual information (0.25 + nmi) so coupled domain pairs
          // outrank unrelated Cartesian products while exact bijections (h_extra == 0) score 0.
          const double raw_score = (h_extra * support_frac) * (0.25 + nmi) * pen_a * pen_b;
          cands[static_cast<size_t>(pi)].score = std::isfinite(raw_score) ? raw_score : 0.0;
          OMP_LOOP_EX_END();
        }
        OMP_THROW_EX();
      } else {
        std::vector<double> sub_priors(static_cast<size_t>(nt), 0.0);
        for (int32_t t = 0; t < nt; ++t) {
          sub_priors[static_cast<size_t>(t)] =
              (sub_w > 0.0) ? (sub_wy[static_cast<size_t>(t)] / sub_w) : global_priors[static_cast<size_t>(t)];
        }
        constexpr double kPairSelectPrior = 50.0;

        std::vector<double> col_var_1way(static_cast<size_t>(C), 0.0);
        {
          const int v1_threads = std::min<int>(nthreads, static_cast<int>(active_cats.size()));
          (void)v1_threads;
          const int64_t n_active = static_cast<int64_t>(active_cats.size());
          OMP_INIT_EX();
          #pragma omp parallel for num_threads(v1_threads) schedule(static)
          for (int64_t ai = 0; ai < n_active; ++ai) {
            OMP_LOOP_EX_BEGIN();
            const int32_t ci = active_cats[static_cast<size_t>(ai)];
            const uint32_t* col_ptr = encoded_cols[static_cast<size_t>(ci)].data();
            std::vector<KeyRow> kr(static_cast<size_t>(n_sub));
            for (int64_t si = 0; si < n_sub; ++si) {
              const int64_t r = sub_rows[static_cast<size_t>(si)];
              kr[static_cast<size_t>(si)] = KeyRow{static_cast<uint64_t>(col_ptr[static_cast<size_t>(r)]), r};
            }
            std::sort(kr.begin(), kr.end(), [](const KeyRow& lhs, const KeyRow& rhs) { return lhs.key < rhs.key; });
            double var_1w = 0.0;
            std::vector<double> ws(static_cast<size_t>(nt), 0.0);
            for (int64_t i = 0; i < n_sub;) {
              const uint64_t k = kr[static_cast<size_t>(i)].key;
              double wc = 0.0;
              std::fill(ws.begin(), ws.end(), 0.0);
              int64_t cell_cnt = 0;
              while (i < n_sub && kr[static_cast<size_t>(i)].key == k) {
                const int64_t r = kr[static_cast<size_t>(i)].row;
                const double wi = (sample_weight != nullptr) ? sample_weight[r] : 1.0;
                wc += wi;
                if (is_multiclass) {
                  ws[static_cast<size_t>(y_cls[static_cast<size_t>(r)])] += wi;
                } else {
                  ws[0] += wi * y[r];
                }
                ++cell_cnt;
                ++i;
              }
              if (cell_cnt >= 3 && wc > 0.0) {
                double sq = 0.0;
                for (int32_t t = 0; t < nt; ++t) {
                  const double sp_t = sub_priors[static_cast<size_t>(t)];
                  const double mu = (ws[static_cast<size_t>(t)] + kPairSelectPrior * sp_t) / (wc + kPairSelectPrior);
                  const double d = mu - sp_t;
                  sq += d * d;
                }
                var_1w += wc * sq;
              }
            }
            col_var_1way[static_cast<size_t>(ci)] = (sub_w > 0.0) ? (var_1w / sub_w) : 0.0;
            OMP_LOOP_EX_END();
          }
          OMP_THROW_EX();
        }

        auto col_desirability = [&](int32_t ci) -> double {
          const double card = static_cast<double>(col_cards[static_cast<size_t>(ci)]);
          const double id_pen = (card > 0.35 * static_cast<double>(nrow)) ? 0.05 : 1.0;
          return (col_var_1way[static_cast<size_t>(ci)] + 1e-9) * id_pen;
        };
        std::sort(active_cats.begin(), active_cats.end(), [&](int32_t a, int32_t b) {
          const double sa = col_desirability(a);
          const double sb = col_desirability(b);
          if (sa != sb) return sa > sb;
          if (col_cards[static_cast<size_t>(a)] != col_cards[static_cast<size_t>(b)]) {
            return col_cards[static_cast<size_t>(a)] > col_cards[static_cast<size_t>(b)];
          }
          return a < b;
        });
        const size_t k_top = std::min<size_t>(20, active_cats.size());
        if (active_cats.size() > k_top) {
          active_cats.resize(k_top);
        }
        cands.reserve(active_cats.size() * (active_cats.size() - 1) / 2);
        for (size_t i = 0; i < active_cats.size(); ++i) {
          for (size_t j = i + 1; j < active_cats.size(); ++j) {
            const int32_t ca = std::min(active_cats[i], active_cats[j]);
            const int32_t cb = std::max(active_cats[i], active_cats[j]);
            cands.push_back(CandPair{ca, cb, 0.0});
          }
        }
        const int p_threads = std::min<int>(nthreads, static_cast<int>(cands.size()));
        (void)p_threads;
        const int64_t n_cands = static_cast<int64_t>(cands.size());
        OMP_INIT_EX();
        #pragma omp parallel for num_threads(p_threads) schedule(dynamic, 1)
        for (int64_t pi = 0; pi < n_cands; ++pi) {
          OMP_LOOP_EX_BEGIN();
          const int32_t a = cands[static_cast<size_t>(pi)].a;
          const int32_t b = cands[static_cast<size_t>(pi)].b;
          const uint32_t* col_a = encoded_cols[static_cast<size_t>(a)].data();
          const uint32_t* col_b = encoded_cols[static_cast<size_t>(b)].data();
          std::vector<KeyRow> pkr(static_cast<size_t>(n_sub));
          for (int64_t si = 0; si < n_sub; ++si) {
            const int64_t r = sub_rows[static_cast<size_t>(si)];
            pkr[static_cast<size_t>(si)] = KeyRow{
                EmbeddedCatCTRPool::PackKey(col_a[static_cast<size_t>(r)], col_b[static_cast<size_t>(r)], true), r};
          }
          std::sort(pkr.begin(), pkr.end(), [](const KeyRow& lhs, const KeyRow& rhs) { return lhs.key < rhs.key; });
          double var_2w = 0.0;
          std::vector<double> ws(static_cast<size_t>(nt), 0.0);
          for (int64_t i = 0; i < n_sub;) {
            const uint64_t k = pkr[static_cast<size_t>(i)].key;
            double wc = 0.0;
            std::fill(ws.begin(), ws.end(), 0.0);
            int64_t cell_cnt = 0;
            while (i < n_sub && pkr[static_cast<size_t>(i)].key == k) {
              const int64_t r = pkr[static_cast<size_t>(i)].row;
              const double wi = (sample_weight != nullptr) ? sample_weight[r] : 1.0;
              wc += wi;
              if (is_multiclass) {
                ws[static_cast<size_t>(y_cls[static_cast<size_t>(r)])] += wi;
              } else {
                ws[0] += wi * y[r];
              }
              ++cell_cnt;
              ++i;
            }
            if (cell_cnt >= 3 && wc > 0.0) {
              double sq = 0.0;
              for (int32_t t = 0; t < nt; ++t) {
                const double sp_t = sub_priors[static_cast<size_t>(t)];
                const double mu = (ws[static_cast<size_t>(t)] + kPairSelectPrior * sp_t) / (wc + kPairSelectPrior);
                const double d = mu - sp_t;
                sq += d * d;
              }
              var_2w += wc * sq;
            }
          }
          const double v2 = (sub_w > 0.0) ? (var_2w / sub_w) : 0.0;
          const double base_v = std::max(col_var_1way[static_cast<size_t>(a)], col_var_1way[static_cast<size_t>(b)]);
          const double gain = std::max(0.0, v2 - base_v);
          const double pen_a =
              (static_cast<double>(col_cards[static_cast<size_t>(a)]) > 0.35 * static_cast<double>(nrow)) ? 0.5 : 1.0;
          const double pen_b =
              (static_cast<double>(col_cards[static_cast<size_t>(b)]) > 0.35 * static_cast<double>(nrow)) ? 0.5 : 1.0;
          cands[static_cast<size_t>(pi)].score = (gain + 0.1 * v2) * pen_a * pen_b;
          OMP_LOOP_EX_END();
        }
        OMP_THROW_EX();
      }

      if (pair_selection_mode == 1) {
        cands.erase(
            std::remove_if(cands.begin(), cands.end(), [](const CandPair& cp) { return !(cp.score > 0.0); }),
            cands.end());
      }
      std::stable_sort(cands.begin(), cands.end(), [](const CandPair& lhs, const CandPair& rhs) {
        if (lhs.score != rhs.score) return lhs.score > rhs.score;
        if (lhs.a != rhs.a) return lhs.a < rhs.a;
        return lhs.b < rhs.b;
      });
      if (static_cast<int>(cands.size()) > eff_max_pairs) {
        cands.resize(static_cast<size_t>(eff_max_pairs));
      }
      std::sort(cands.begin(), cands.end(), [](const CandPair& lhs, const CandPair& rhs) {
        return (lhs.a != rhs.a) ? (lhs.a < rhs.a) : (lhs.b < rhs.b);
      });
      for (const auto& cp : cands) {
        spec_local_pairs.emplace_back(cp.a, cp.b);
      }
    }
  }

  // Optional v3 RSFC: screen seeded k-way (k = 3..5) mixed categorical + 4-bin quantile numeric subsets
  // via 2-fold out-of-sample CTR validation gain above constituents.
  struct RSFCSpec {
    std::vector<int32_t> raw_cols;
    double gain = 0.0;
  };
  std::vector<RSFCSpec> selected_rsfc;
  std::vector<std::vector<double>> col_bin_edges_by_raw(static_cast<size_t>(ncol));
  std::vector<uint8_t> col_is_binned_full(static_cast<size_t>(ncol), 0);
  std::vector<uint8_t> col_is_num_rsfc(static_cast<size_t>(ncol), 0);
  for (int32_t rc : clean_nums) {
    col_is_num_rsfc[static_cast<size_t>(rc)] = 1;
  }
  constexpr size_t kRSFCBins = 4;

  if (max_rsfc_specs > 0 && nrow >= 128 && (C + static_cast<int32_t>(clean_nums.size())) >= 3) {
#ifdef USE_CUDA
    if (use_cuda != 0) {
      Log::Warning("GPU CatCTRPool fit: RSFC subset screening (on a subsample) and the full-data numeric bin edges "
                   "are computed on CPU; full table building and OOF/OTS encoding run on CUDA.");
    }
#endif  // USE_CUDA
    constexpr int64_t kMaxRSFCRows = 16384;
    // Build a deterministic seeded random subsample of positive-weight rows so periodic/alternating
    // row orders, adjacent duplicates, and zero-weight rows cannot distort 2-fold CV screening.
    std::vector<int64_t> pos_rows;
    pos_rows.reserve(static_cast<size_t>(nrow));
    for (int64_t r = 0; r < nrow; ++r) {
      if (sample_weight == nullptr || sample_weight[r] > 0.0) {
        pos_rows.push_back(r);
      }
    }
    const int64_t n_pos = static_cast<int64_t>(pos_rows.size());
    const int64_t r_sub = std::min<int64_t>(n_pos, kMaxRSFCRows);
    if (r_sub >= 128) {
      uint64_t sub_rng = seed ^ 0x243f6a8885a308d3ULL;
      for (int64_t i = 0; i < r_sub; ++i) {
        const int64_t j = i + static_cast<int64_t>(SplitMix64(&sub_rng) % static_cast<uint64_t>(n_pos - i));
        std::swap(pos_rows[static_cast<size_t>(i)], pos_rows[static_cast<size_t>(j)]);
      }
      pos_rows.resize(static_cast<size_t>(r_sub));

      std::vector<double> y_sub(static_cast<size_t>(r_sub), 0.0);
      std::vector<int32_t> cls_sub(is_multiclass ? static_cast<size_t>(r_sub) : 0, 0);
      std::vector<double> w_sub(static_cast<size_t>(r_sub), 1.0);
      for (int64_t si = 0; si < r_sub; ++si) {
        const int64_t r = pos_rows[static_cast<size_t>(si)];
        y_sub[static_cast<size_t>(si)] = y[r];
        if (is_multiclass) cls_sub[static_cast<size_t>(si)] = y_cls[static_cast<size_t>(r)];
        w_sub[static_cast<size_t>(si)] = (sample_weight != nullptr) ? sample_weight[r] : 1.0;
      }

      struct RSFCColCand {
        int32_t raw_col = -1;
        bool is_binned = false;
        std::vector<double> bin_edges;
        std::vector<uint32_t> sub_codes;
        double cv_score = 0.0;
      };
      std::vector<RSFCColCand> col_cands;
      // 1) Informative moderate-cardinality categoricals (card in [2, 256]).
      for (int32_t ci = 0; ci < C; ++ci) {
        if (col_cards[static_cast<size_t>(ci)] >= 2 && col_cards[static_cast<size_t>(ci)] <= 256) {
          RSFCColCand cc;
          cc.raw_col = clean_cats[static_cast<size_t>(ci)];
          cc.is_binned = false;
          cc.sub_codes.resize(static_cast<size_t>(r_sub));
          for (int64_t si = 0; si < r_sub; ++si) {
            cc.sub_codes[static_cast<size_t>(si)] =
                encoded_cols[static_cast<size_t>(ci)][static_cast<size_t>(pos_rows[static_cast<size_t>(si)])];
          }
          col_cands.push_back(std::move(cc));
        }
      }
      // 2) Eligible numeric / binary columns (encoded directly if small non-negative integer card <= 8,
      //    else quantized into 4 equal-frequency quantile bins).
      const size_t n_num_cands = clean_nums.size();
      std::vector<RSFCColCand> num_cands_tmp(n_num_cands);
      std::vector<uint8_t> num_cand_ok(n_num_cands, 0);
      if (n_num_cands > 0) {
        const int nc_threads = std::min<int>(nthreads, static_cast<int>(n_num_cands));
        (void)nc_threads;
        OMP_INIT_EX();
        #pragma omp parallel for num_threads(nc_threads) schedule(static)
        for (int64_t ni = 0; ni < static_cast<int64_t>(n_num_cands); ++ni) {
          OMP_LOOP_EX_BEGIN();
          const int32_t raw_c = clean_nums[static_cast<size_t>(ni)];
          std::vector<double> vals(static_cast<size_t>(r_sub));
          std::vector<double> fin;
          fin.reserve(static_cast<size_t>(r_sub));
          for (int64_t si = 0; si < r_sub; ++si) {
            const double v = ReadInputScalar(data, data_type, nrow, ncol, is_row_major,
                                             pos_rows[static_cast<size_t>(si)], raw_c);
            vals[static_cast<size_t>(si)] = v;
            if (std::isfinite(v)) fin.push_back(v);
          }
          bool is_binned = false;
          std::vector<double> edges;
          if (ClassifyAndBinRSFCCol(&fin, kRSFCBins, &is_binned, &edges)) {
            RSFCColCand cc;
            cc.raw_col = raw_c;
            cc.is_binned = is_binned;
            cc.sub_codes.resize(static_cast<size_t>(r_sub));
            for (int64_t si = 0; si < r_sub; ++si) {
              cc.sub_codes[static_cast<size_t>(si)] =
                  EncodeRSFCValWithEdges(vals[static_cast<size_t>(si)], is_binned, edges);
            }
            cc.bin_edges = std::move(edges);
            num_cands_tmp[static_cast<size_t>(ni)] = std::move(cc);
            num_cand_ok[static_cast<size_t>(ni)] = 1;
          }
          OMP_LOOP_EX_END();
        }
        OMP_THROW_EX();
        for (size_t ni = 0; ni < n_num_cands; ++ni) {
          if (num_cand_ok[ni]) col_cands.push_back(std::move(num_cands_tmp[ni]));
        }
      }

      // Score each candidate column with 2-fold out-of-sample CTR validation gain.
      if (col_cands.size() >= 3) {
        const int sc_threads = std::min<int>(nthreads, static_cast<int>(col_cands.size()));
        (void)sc_threads;
        OMP_INIT_EX();
        #pragma omp parallel for num_threads(sc_threads) schedule(static)
        for (int64_t ci = 0; ci < static_cast<int64_t>(col_cands.size()); ++ci) {
          OMP_LOOP_EX_BEGIN();
          std::vector<uint64_t> kvec(static_cast<size_t>(r_sub));
          for (int64_t r = 0; r < r_sub; ++r) {
            kvec[static_cast<size_t>(r)] =
                static_cast<uint64_t>(col_cands[static_cast<size_t>(ci)].sub_codes[static_cast<size_t>(r)]);
          }
          col_cands[static_cast<size_t>(ci)].cv_score =
              ScoreKeyVec2FoldCV(kvec, y_sub, cls_sub, w_sub, nt, is_multiclass, is_binary_y, nullptr);
          OMP_LOOP_EX_END();
        }
        OMP_THROW_EX();

        std::stable_sort(col_cands.begin(), col_cands.end(), [](const RSFCColCand& a, const RSFCColCand& b) {
          if (a.cv_score != b.cv_score) return a.cv_score > b.cv_score;
          return a.raw_col < b.raw_col;
        });
        if (col_cands.size() > 24) {
          col_cands.resize(24);
        }

        // Generate up to 96 deterministic seeded k-way subsets (k in {3, 4} or {3, 4, 5}).
        const size_t M = col_cands.size();
        const int max_k = (nrow >= 5000 && M >= 5) ? 5 : ((M >= 4) ? 4 : 3);
        std::vector<std::vector<size_t>> subset_pool;
        subset_pool.reserve(96);
        uint64_t rng = seed ^ 0x6a09e667f3bcc908ULL;
        std::vector<size_t> perm_idx(M);
        for (int attempt = 0; attempt < 256 && subset_pool.size() < 96; ++attempt) {
          std::iota(perm_idx.begin(), perm_idx.end(), 0);
          const int k_span = max_k - 3 + 1;
          const int k_use = 3 + static_cast<int>(SplitMix64(&rng) % static_cast<uint64_t>(k_span));
          // Bias sampling toward top-ranked columns on half the attempts so strong signals combine cleanly.
          const size_t pool_m = ((attempt & 1) == 0 && M > 10) ? std::min<size_t>(12, M) : M;
          for (int j = 0; j < k_use; ++j) {
            const size_t pick = static_cast<size_t>(j) +
                                static_cast<size_t>(SplitMix64(&rng) % static_cast<uint64_t>(pool_m - static_cast<size_t>(j)));
            std::swap(perm_idx[static_cast<size_t>(j)], perm_idx[pick]);
          }
          std::vector<size_t> sub(perm_idx.begin(), perm_idx.begin() + k_use);
          std::sort(sub.begin(), sub.end(), [&](size_t a, size_t b) {
            return col_cands[a].raw_col < col_cands[b].raw_col;
          });
          if (std::find(subset_pool.begin(), subset_pool.end(), sub) == subset_pool.end()) {
            subset_pool.push_back(std::move(sub));
          }
        }

        // Score all candidate k-way subsets in parallel with 2-fold out-of-sample CTR validation gain.
        // Every subset must clear the super-additive independent baseline sqrt(1 - prod(1 - sc_m^2))
        // so additive combinations (which trees and 1-way/2-way CTR already model cleanly) do not
        // flood the feature matrix with redundant high-variance cells, while genuine nonlinear/XOR
        // interactions and multi-way combinatorial conjunctions pass cleanly.
        const int64_t n_subs = static_cast<int64_t>(subset_pool.size());
        std::vector<double> sub_gains(static_cast<size_t>(n_subs), -1.0);
        if (n_subs > 0) {
          const int rs_threads = std::min<int>(nthreads, static_cast<int>(n_subs));
          (void)rs_threads;
          OMP_INIT_EX();
          #pragma omp parallel for num_threads(rs_threads) schedule(dynamic, 1)
          for (int64_t si = 0; si < n_subs; ++si) {
            OMP_LOOP_EX_BEGIN();
            const auto& sub = subset_pool[static_cast<size_t>(si)];
            const size_t k = sub.size();
            double max_sc = 0.0;
            double prod_rem = 1.0;
            for (size_t idx : sub) {
              const double s_m = col_cands[idx].cv_score;
              if (s_m > max_sc) max_sc = s_m;
              prod_rem *= (1.0 - std::min(1.0, s_m * s_m));
            }
            const double add_sc = std::sqrt(std::max(0.0, 1.0 - prod_rem));
            const double base_sc = std::max(max_sc, add_sc);
            std::vector<uint64_t> hkeys(static_cast<size_t>(r_sub));
            for (int64_t r = 0; r < r_sub; ++r) {
              uint64_t h = EmbeddedCatCTRPool::RSFCInitHash(static_cast<int64_t>(k));
              for (size_t m = 0; m < k; ++m) {
                h = EmbeddedCatCTRPool::MixRSFC(h, col_cands[sub[m]].sub_codes[static_cast<size_t>(r)]);
              }
              hkeys[static_cast<size_t>(r)] = h;
            }
            double seen_rate = 0.0;
            const double sc =
                ScoreKeyVec2FoldCV(hkeys, y_sub, cls_sub, w_sub, nt, is_multiclass, is_binary_y, &seen_rate);
            const double gain = sc - base_sc;
            if (seen_rate >= 0.25 && gain >= rsfc_min_gain) {
              sub_gains[static_cast<size_t>(si)] = gain;
            }
            OMP_LOOP_EX_END();
          }
          OMP_THROW_EX();

          for (int64_t si = 0; si < n_subs; ++si) {
            if (sub_gains[static_cast<size_t>(si)] >= rsfc_min_gain) {
              RSFCSpec sp;
              sp.gain = sub_gains[static_cast<size_t>(si)];
              for (size_t idx : subset_pool[static_cast<size_t>(si)]) {
                sp.raw_cols.push_back(col_cands[idx].raw_col);
              }
              selected_rsfc.push_back(std::move(sp));
            }
          }
          std::stable_sort(selected_rsfc.begin(), selected_rsfc.end(), [](const RSFCSpec& a, const RSFCSpec& b) {
            if (a.gain != b.gain) return a.gain > b.gain;
            return a.raw_cols < b.raw_cols;
          });
          if (static_cast<int32_t>(selected_rsfc.size()) > max_rsfc_specs) {
            selected_rsfc.resize(static_cast<size_t>(max_rsfc_specs));
          }
          std::sort(selected_rsfc.begin(), selected_rsfc.end(),
                    [](const RSFCSpec& a, const RSFCSpec& b) { return a.raw_cols < b.raw_cols; });

          // Compute full-training-data discrete/binned classification & quantile edges ONLY for
          // positive-weight rows of numeric columns referenced by selected RSFC specs.
          std::vector<uint8_t> col_used_rsfc(static_cast<size_t>(ncol), 0);
          for (const auto& sp : selected_rsfc) {
            for (int32_t rc : sp.raw_cols) col_used_rsfc[static_cast<size_t>(rc)] = 1;
          }
          for (int32_t rc = 0; rc < ncol; ++rc) {
            if (col_is_num_rsfc[static_cast<size_t>(rc)] && col_used_rsfc[static_cast<size_t>(rc)]) {
              std::vector<double> fin;
              fin.reserve(static_cast<size_t>(nrow));
              for (int64_t r = 0; r < nrow; ++r) {
                if (sample_weight != nullptr && !(sample_weight[r] > 0.0)) continue;
                const double v = ReadInputScalar(data, data_type, nrow, ncol, is_row_major, r, rc);
                if (std::isfinite(v)) fin.push_back(v);
              }
              bool is_binned = false;
              std::vector<double> edges;
              ClassifyAndBinRSFCCol(&fin, kRSFCBins, &is_binned, &edges);
              if (is_binned && !edges.empty()) {
                col_is_binned_full[static_cast<size_t>(rc)] = 1;
                col_bin_edges_by_raw[static_cast<size_t>(rc)] = std::move(edges);
              }
            }
          }
        }
      }
    }
  }

  auto check_out_capacity = [&](int64_t out_w_i64) {
    if (out_ctr != nullptr) {
      if (out_w_i64 > 0 && nrow > std::numeric_limits<int64_t>::max() / out_w_i64) {
        Log::Fatal("FLC_CatCTRFitTransform: output element count overflows int64");
      }
      const int64_t required_elems = nrow * out_w_i64;
      if (out_ctr_len < required_elems) {
        Log::Fatal("FLC_CatCTRFitTransform: out_ctr_len (%" PRId64 ") < required elements (%" PRId64 " = %" PRId64
                   " * %" PRId64 ")",
                   out_ctr_len, required_elems, nrow, out_w_i64);
      }
    }
  };

  const int32_t num_cat_specs = static_cast<int32_t>(spec_local_pairs.size());
  const int32_t num_rsfc_specs = static_cast<int32_t>(selected_rsfc.size());
  const int64_t num_specs_i64 = static_cast<int64_t>(num_cat_specs) + static_cast<int64_t>(num_rsfc_specs);

  // Clean early exit when RSFC-only (num_cat_cols == 0 or max_order == -1) selected zero subsets.
  if (num_specs_i64 == 0) {
    const int32_t out_w = (copy_orig != 0) ? ncol : 0;
    if (out_num_cols != nullptr) *out_num_cols = out_w;
    check_out_capacity(static_cast<int64_t>(out_w));
    if (out_ctr != nullptr && copy_orig != 0) {
      const int cp_threads = (nrow >= 2048) ? nthreads : 1;
      (void)cp_threads;
      #pragma omp parallel for num_threads(cp_threads) schedule(static)
      for (int64_t i = 0; i < nrow; ++i) {
        const size_t row_off = static_cast<size_t>(i) * static_cast<size_t>(out_w);
        for (int32_t c = 0; c < ncol; ++c) {
          WriteOutputScalar(out_ctr, out_dtype, row_off + static_cast<size_t>(c),
                            ReadInputScalar(data, data_type, nrow, ncol, is_row_major, i, c));
        }
      }
    }
    return;
  }

  const int64_t n_priors_i64 = static_cast<int64_t>(eff_priors.size());
  if (n_priors_i64 > (std::numeric_limits<int32_t>::max() - 1) / static_cast<int64_t>(nt)) {
    Log::Fatal("FLC_CatCTRFitTransform: features per spec overflows int32");
  }
  const int64_t feats_per_spec_i64 = 1 + static_cast<int64_t>(nt) * n_priors_i64;
  if (num_specs_i64 > std::numeric_limits<int32_t>::max() ||
      feats_per_spec_i64 > std::numeric_limits<int32_t>::max() ||
      num_specs_i64 > std::numeric_limits<int32_t>::max() / feats_per_spec_i64) {
    Log::Fatal("FLC_CatCTRFitTransform: num_ctr_features overflows int32");
  }
  const int32_t num_specs = static_cast<int32_t>(num_specs_i64);
  const int32_t n_priors = static_cast<int32_t>(n_priors_i64);
  const int32_t feats_per_spec = static_cast<int32_t>(feats_per_spec_i64);
  const int32_t num_ctr_feats = static_cast<int32_t>(num_specs_i64 * feats_per_spec_i64);
  const int64_t out_width_i64 =
      static_cast<int64_t>(copy_orig != 0 ? ncol : 0) + static_cast<int64_t>(num_ctr_feats);
  if (static_cast<int64_t>(ncol) + static_cast<int64_t>(num_ctr_feats) > std::numeric_limits<int32_t>::max()) {
    Log::Fatal("FLC_CatCTRFitTransform: ncol + num_ctr_features overflows int32");
  }
  const int32_t out_width = static_cast<int32_t>(out_width_i64);
  const int32_t ctr_col_offset = (copy_orig != 0) ? ncol : 0;
  if (out_num_cols != nullptr) {
    *out_num_cols = out_width;
  }
  check_out_capacity(out_width_i64);

  // Optionally copy raw features into output buffer(s)[0..ncol) once in parallel.
  if (out_ctr != nullptr && copy_orig != 0) {
    const int32_t n_dst = separate_perms ? num_out_perms : 1;
    for (int32_t d = 0; d < n_dst; ++d) {
      CHECK_NOTNULL(out_perms[d]);
    }
    const int cp_threads = (nrow >= 2048) ? nthreads : 1;
    (void)cp_threads;
    #pragma omp parallel for num_threads(cp_threads) schedule(static)
    for (int64_t i = 0; i < nrow; ++i) {
      const size_t row_off = static_cast<size_t>(i) * static_cast<size_t>(out_width);
      for (int32_t c = 0; c < ncol; ++c) {
        const double v = ReadInputScalar(data, data_type, nrow, ncol, is_row_major, i, c);
        for (int32_t d = 0; d < n_dst; ++d) {
          WriteOutputScalar(out_perms[d], out_dtype, row_off + static_cast<size_t>(c), v);
        }
      }
    }
  }

  std::vector<std::vector<uint64_t>> spec_keys(static_cast<size_t>(num_specs));
  std::vector<std::vector<float>> spec_counts(static_cast<size_t>(num_specs));
  std::vector<std::vector<float>> spec_sums(static_cast<size_t>(num_specs));

  std::vector<std::vector<int64_t>> perms;
  if (!use_fold_oof && out_ctr != nullptr) {
    perms.resize(static_cast<size_t>(eff_perms));
    uint64_t rng_state = seed ^ 0x517cc1b727220a95ULL;
    for (int p = 0; p < eff_perms; ++p) {
      auto& perm = perms[static_cast<size_t>(p)];
      perm.resize(static_cast<size_t>(nrow));
      std::iota(perm.begin(), perm.end(), 0);
      for (int64_t i = nrow - 1; i > 0; --i) {
        const int64_t j = static_cast<int64_t>(SplitMix64(&rng_state) % static_cast<uint64_t>(i + 1));
        std::swap(perm[static_cast<size_t>(i)], perm[static_cast<size_t>(j)]);
      }
    }
  }

  const bool run_cuda_fit = (use_cuda != 0);
  if (run_cuda_fit) {
#ifdef USE_CUDA
    if (separate_perms && out_ctr != nullptr) {
      CHECK_EQ(num_out_perms, eff_perms);
      for (int p = 0; p < eff_perms; ++p) {
        CHECK_NOTNULL(out_perms[p]);
      }
    }
    std::vector<std::vector<int32_t>> rsfc_raw_cols;
    rsfc_raw_cols.reserve(static_cast<size_t>(num_rsfc_specs));
    for (const auto& sp : selected_rsfc) {
      rsfc_raw_cols.push_back(sp.raw_cols);
    }
    FitCatCTRCUDA(
        data, data_type, nrow, ncol, is_row_major,
        encoded_cols, spec_local_pairs, rsfc_raw_cols,
        col_is_num_rsfc, col_is_binned_full, col_bin_edges_by_raw,
        nt, is_multiclass, y, y_cls, sample_weight,
        global_priors, eff_priors,
        use_fold_oof, F, fold_ids, fold_to_idx, fold_prior_other, fold_count_scale,
        perms, gpu_device_id, nthreads, out_dtype, out_width,
        ctr_col_offset, !separate_perms, (out_ctr != nullptr) ? out_perms : nullptr,
        &spec_keys, &spec_counts, &spec_sums);
#else
    (void)gpu_device_id;
    Log::Fatal("GPU CatCTRPool fit requires a CUDA-enabled Falcata build.");
#endif  // USE_CUDA
  } else {
    const size_t ots_per_row =
        (!use_fold_oof && out_ctr != nullptr)
            ? (sizeof(int64_t) + sizeof(double) * static_cast<size_t>(nt + 1))
            : size_t(0);
    const size_t rsfc_oof_per_row =
        (use_fold_oof && out_ctr != nullptr && num_rsfc_specs > 0)
            ? (sizeof(double) + sizeof(KeyRow) + sizeof(uint64_t) + sizeof(double) * static_cast<size_t>(nt + 1))
            : size_t(0);
    const size_t per_thread_bytes = static_cast<size_t>(nrow) * (sizeof(KeyRow) + ots_per_row + rsfc_oof_per_row);
    constexpr size_t kMaxWorkspaceBytes = size_t(512) << 20;
    const int mem_threads =
        (per_thread_bytes > 0) ? std::max(1, static_cast<int>(kMaxWorkspaceBytes / per_thread_bytes)) : nthreads;
    const int s_threads = std::min<int>(std::min<int>(nthreads, num_specs), mem_threads);
    (void)s_threads;
    OMP_INIT_EX();
    #pragma omp parallel for num_threads(s_threads) schedule(dynamic, 1)
    for (int32_t s = 0; s < num_specs; ++s) {
      OMP_LOOP_EX_BEGIN();
      const bool is_rsfc = (s >= num_cat_specs);
      std::vector<KeyRow> kr(static_cast<size_t>(nrow));
      bool rsfc_has_num_col = false;

      if (!is_rsfc) {
        const int32_t la = spec_local_pairs[static_cast<size_t>(s)].first;
        const int32_t lb = spec_local_pairs[static_cast<size_t>(s)].second;
        const bool is_pair = (lb >= 0);
        const uint32_t* col_a = encoded_cols[static_cast<size_t>(la)].data();
        const uint32_t* col_b = is_pair ? encoded_cols[static_cast<size_t>(lb)].data() : nullptr;
        for (int64_t i = 0; i < nrow; ++i) {
          const uint64_t k = EmbeddedCatCTRPool::PackKey(
              col_a[static_cast<size_t>(i)], is_pair ? col_b[static_cast<size_t>(i)] : 0u, is_pair);
          kr[static_cast<size_t>(i)] = KeyRow{k, i};
        }
      } else {
        const auto& rcols = selected_rsfc[static_cast<size_t>(s - num_cat_specs)].raw_cols;
        const size_t k = rcols.size();
        for (int32_t rc : rcols) {
          if (col_is_num_rsfc[static_cast<size_t>(rc)] != 0) {
            rsfc_has_num_col = true;
            break;
          }
        }
        for (int64_t i = 0; i < nrow; ++i) {
          uint64_t h = EmbeddedCatCTRPool::RSFCInitHash(static_cast<int64_t>(k));
          for (size_t m = 0; m < k; ++m) {
            const int32_t rc = rcols[m];
            const double v = ReadInputScalar(data, data_type, nrow, ncol, is_row_major, i, rc);
            h = EmbeddedCatCTRPool::MixRSFC(
                h, EncodeRSFCValWithEdges(v, col_is_binned_full[static_cast<size_t>(rc)] != 0,
                                          col_bin_edges_by_raw[static_cast<size_t>(rc)]));
          }
          kr[static_cast<size_t>(i)] = KeyRow{h, i};
        }
      }

      std::sort(kr.begin(), kr.end(), [](const KeyRow& a, const KeyRow& b) {
        return (a.key != b.key) ? (a.key < b.key) : (a.row < b.row);
      });

      auto& out_k = spec_keys[static_cast<size_t>(s)];
      auto& out_c = spec_counts[static_cast<size_t>(s)];
      auto& out_s = spec_sums[static_cast<size_t>(s)];

      size_t n_uniq = 0;
      for (int64_t i = 0; i < nrow;) {
        const uint64_t k = kr[static_cast<size_t>(i)].key;
        ++n_uniq;
        while (i < nrow && kr[static_cast<size_t>(i)].key == k) ++i;
      }
      out_k.reserve(n_uniq);
      out_c.reserve(n_uniq);
      out_s.reserve(n_uniq * static_cast<size_t>(nt));

      const bool use_rsfc_fold_comp_oof = (is_rsfc && rsfc_has_num_col && use_fold_oof && out_ctr != nullptr);
      std::vector<int64_t> row_uid;
      if (!use_fold_oof && out_ctr != nullptr) {
        row_uid.resize(static_cast<size_t>(nrow));
      }

      std::vector<double> tot_s_vec(static_cast<size_t>(nt), 0.0);
      std::vector<double> f_cnt((use_fold_oof && !use_rsfc_fold_comp_oof) ? static_cast<size_t>(F) : 0, 0.0);
      std::vector<double> f_sum(
          (use_fold_oof && !use_rsfc_fold_comp_oof) ? static_cast<size_t>(F) * static_cast<size_t>(nt) : 0, 0.0);
      const int64_t col_base =
          static_cast<int64_t>(ctr_col_offset) + static_cast<int64_t>(s) * static_cast<int64_t>(feats_per_spec);

      // Strictly fold-clean OOF for RSFC specs referencing any numeric column:
      // recompute discrete-vs-binned classification AND 4-bin quantile edges on each fold's
      // positive-weight complement so held-out rows never influence their own encoding or bin edges.
      if (use_rsfc_fold_comp_oof) {
        const auto& rcols = selected_rsfc[static_cast<size_t>(s - num_cat_specs)].raw_cols;
        const size_t k = rcols.size();
        std::vector<uint8_t> f_is_binned(k, 0);
        std::vector<std::vector<double>> f_edges(k);
        std::vector<double> fin_buf;
        fin_buf.reserve(static_cast<size_t>(nrow));
        std::vector<KeyRow> comp_kr;
        comp_kr.reserve(static_cast<size_t>(nrow));
        std::vector<uint64_t> c_keys;
        std::vector<double> c_cnt;
        std::vector<double> c_sum;
        std::vector<double> acc(static_cast<size_t>(nt), 0.0);

        for (int fi = 0; fi < F; ++fi) {
          for (size_t m = 0; m < k; ++m) {
            const int32_t rc = rcols[m];
            if (col_is_num_rsfc[static_cast<size_t>(rc)] == 0) {
              f_is_binned[m] = 0;
              f_edges[m].clear();
            } else {
              fin_buf.clear();
              for (int64_t r = 0; r < nrow; ++r) {
                if (fold_to_idx[fold_ids[r]] == fi) continue;
                if (sample_weight != nullptr && !(sample_weight[r] > 0.0)) continue;
                const double v = ReadInputScalar(data, data_type, nrow, ncol, is_row_major, r, rc);
                if (std::isfinite(v)) fin_buf.push_back(v);
              }
              bool col_binned = false;
              ClassifyAndBinRSFCCol(&fin_buf, kRSFCBins, &col_binned, &f_edges[m]);
              f_is_binned[m] = col_binned ? 1 : 0;
            }
          }
          comp_kr.clear();
          for (int64_t r = 0; r < nrow; ++r) {
            if (fold_to_idx[fold_ids[r]] == fi) continue;
            uint64_t h = EmbeddedCatCTRPool::RSFCInitHash(static_cast<int64_t>(k));
            for (size_t m = 0; m < k; ++m) {
              const double v = ReadInputScalar(data, data_type, nrow, ncol, is_row_major, r, rcols[m]);
              h = EmbeddedCatCTRPool::MixRSFC(h, EncodeRSFCValWithEdges(v, f_is_binned[m] != 0, f_edges[m]));
            }
            comp_kr.push_back(KeyRow{h, r});
          }
          std::sort(comp_kr.begin(), comp_kr.end(),
                    [](const KeyRow& a, const KeyRow& b) { return a.key < b.key; });
          c_keys.clear();
          c_cnt.clear();
          c_sum.clear();
          for (size_t i = 0; i < comp_kr.size();) {
            const uint64_t key = comp_kr[i].key;
            double wc = 0.0;
            std::fill(acc.begin(), acc.end(), 0.0);
            while (i < comp_kr.size() && comp_kr[i].key == key) {
              const int64_t r = comp_kr[i].row;
              const double wi = (sample_weight != nullptr) ? sample_weight[r] : 1.0;
              wc += wi;
              if (is_multiclass) {
                acc[static_cast<size_t>(y_cls[static_cast<size_t>(r)])] += wi;
              } else {
                acc[0] += wi * y[r];
              }
              ++i;
            }
            c_keys.push_back(key);
            c_cnt.push_back(wc);
            for (int32_t t = 0; t < nt; ++t) c_sum.push_back(acc[static_cast<size_t>(t)]);
          }

          const double scale = fold_count_scale[static_cast<size_t>(fi)];
          const size_t fold_t_base = static_cast<size_t>(fi) * static_cast<size_t>(nt);
          for (int64_t r = 0; r < nrow; ++r) {
            if (fold_to_idx[fold_ids[r]] != fi) continue;
            uint64_t h = EmbeddedCatCTRPool::RSFCInitHash(static_cast<int64_t>(k));
            for (size_t m = 0; m < k; ++m) {
              const double v = ReadInputScalar(data, data_type, nrow, ncol, is_row_major, r, rcols[m]);
              h = EmbeddedCatCTRPool::MixRSFC(h, EncodeRSFCValWithEdges(v, f_is_binned[m] != 0, f_edges[m]));
            }
            const auto it = std::lower_bound(c_keys.begin(), c_keys.end(), h);
            const bool found = (it != c_keys.end() && *it == h);
            const size_t pos = found ? static_cast<size_t>(it - c_keys.begin()) : 0u;
            const double tr_c = found ? c_cnt[pos] : 0.0;
            const size_t base_idx = static_cast<size_t>(r) * static_cast<size_t>(out_width) +
                                    static_cast<size_t>(col_base);
            WriteOutputScalar(out_ctr, out_dtype, base_idx, std::log1p(tr_c * scale));
            size_t out_off = 1;
            const size_t sb = found ? (pos * static_cast<size_t>(nt)) : 0u;
            for (int32_t t = 0; t < nt; ++t) {
              const double tr_s = found ? c_sum[sb + static_cast<size_t>(t)] : 0.0;
              const double pf = fold_prior_other[fold_t_base + static_cast<size_t>(t)];
              for (int32_t pi = 0; pi < n_priors; ++pi) {
                const double a = eff_priors[static_cast<size_t>(pi)];
                WriteOutputScalar(out_ctr, out_dtype, base_idx + out_off++,
                                  EmbeddedCatCTRPool::ComputeSmoothedCTR(tr_s, tr_c, a, pf));
              }
            }
          }
        }
      }

      int64_t uid = 0;
      for (int64_t i = 0; i < nrow;) {
        int64_t j = i;
        const uint64_t k = kr[static_cast<size_t>(i)].key;
        double tot_c = 0.0;
        std::fill(tot_s_vec.begin(), tot_s_vec.end(), 0.0);
        if (use_fold_oof && !use_rsfc_fold_comp_oof) {
          std::fill(f_cnt.begin(), f_cnt.end(), 0.0);
          std::fill(f_sum.begin(), f_sum.end(), 0.0);
        }
        while (j < nrow && kr[static_cast<size_t>(j)].key == k) {
          const int64_t r = kr[static_cast<size_t>(j)].row;
          const double wi = (sample_weight != nullptr) ? sample_weight[r] : 1.0;
          tot_c += wi;
          if (is_multiclass) {
            const int32_t cls = y_cls[static_cast<size_t>(r)];
            tot_s_vec[static_cast<size_t>(cls)] += wi;
            if (use_fold_oof && !use_rsfc_fold_comp_oof) {
              const int fi = fold_to_idx[fold_ids[r]];
              f_cnt[static_cast<size_t>(fi)] += wi;
              f_sum[static_cast<size_t>(fi) * static_cast<size_t>(nt) + static_cast<size_t>(cls)] += wi;
            } else if (!use_fold_oof && out_ctr != nullptr) {
              row_uid[static_cast<size_t>(r)] = uid;
            }
          } else {
            const double wy = wi * y[r];
            tot_s_vec[0] += wy;
            if (use_fold_oof && !use_rsfc_fold_comp_oof) {
              const int fi = fold_to_idx[fold_ids[r]];
              f_cnt[static_cast<size_t>(fi)] += wi;
              f_sum[static_cast<size_t>(fi)] += wy;
            } else if (!use_fold_oof && out_ctr != nullptr) {
              row_uid[static_cast<size_t>(r)] = uid;
            }
          }
          ++j;
        }
        out_k.push_back(k);
        out_c.push_back(static_cast<float>(tot_c));
        for (int32_t t = 0; t < nt; ++t) {
          out_s.push_back(static_cast<float>(tot_s_vec[static_cast<size_t>(t)]));
        }

        if (out_ctr != nullptr && use_fold_oof && !use_rsfc_fold_comp_oof) {
          std::vector<double> other_c(static_cast<size_t>(F), 0.0);
          std::vector<double> other_s(static_cast<size_t>(F) * static_cast<size_t>(nt), 0.0);
          for (int fi = 0; fi < F; ++fi) {
            double oc = 0.0;
            for (int g = 0; g < F; ++g) {
              if (g != fi) oc += f_cnt[static_cast<size_t>(g)];
            }
            other_c[static_cast<size_t>(fi)] = oc;
            const size_t fi_base = static_cast<size_t>(fi) * static_cast<size_t>(nt);
            for (int32_t t = 0; t < nt; ++t) {
              double os = 0.0;
              for (int g = 0; g < F; ++g) {
                if (g != fi) {
                  os += f_sum[static_cast<size_t>(g) * static_cast<size_t>(nt) + static_cast<size_t>(t)];
                }
              }
              other_s[fi_base + static_cast<size_t>(t)] = os;
            }
          }
          for (int64_t q = i; q < j; ++q) {
            const int64_t r = kr[static_cast<size_t>(q)].row;
            const int fi = fold_to_idx[fold_ids[r]];
            const double tr_c = other_c[static_cast<size_t>(fi)];
            const double scale = fold_count_scale[static_cast<size_t>(fi)];
            const size_t base_idx = static_cast<size_t>(r) * static_cast<size_t>(out_width) +
                                    static_cast<size_t>(col_base);
            WriteOutputScalar(out_ctr, out_dtype, base_idx, std::log1p(tr_c * scale));
            size_t out_off = 1;
            const size_t fold_t_base = static_cast<size_t>(fi) * static_cast<size_t>(nt);
            for (int32_t t = 0; t < nt; ++t) {
              const double tr_s = other_s[fold_t_base + static_cast<size_t>(t)];
              const double pf = fold_prior_other[fold_t_base + static_cast<size_t>(t)];
              for (int32_t pi = 0; pi < n_priors; ++pi) {
                const double a = eff_priors[static_cast<size_t>(pi)];
                WriteOutputScalar(out_ctr, out_dtype, base_idx + out_off++,
                                  EmbeddedCatCTRPool::ComputeSmoothedCTR(tr_s, tr_c, a, pf));
              }
            }
          }
        }
        ++uid;
        i = j;
      }

      if (out_ctr != nullptr && !use_fold_oof) {
        std::vector<double> run_c(n_uniq, 0.0);
        std::vector<double> run_s(n_uniq * static_cast<size_t>(nt), 0.0);
        std::vector<double> run_global_s(static_cast<size_t>(nt), 0.0);
        const double inv_perms = separate_perms ? 1.0 : (1.0 / static_cast<double>(eff_perms));
        const size_t n_val_feats = static_cast<size_t>(nt) * static_cast<size_t>(n_priors);
        const size_t acc_elems = static_cast<size_t>(nrow) * n_val_feats;
        const bool use_f64_acc = (!separate_perms && eff_perms > 1 && out_dtype == C_API_DTYPE_FLOAT32 &&
                                  acc_elems <= (size_t(64) << 20) / sizeof(double));
        std::vector<double> spec_acc(use_f64_acc ? acc_elems : size_t(0), 0.0);
        for (int p = 0; p < eff_perms; ++p) {
          void* dst_p = separate_perms ? out_perms[p] : out_ctr;
          CHECK_NOTNULL(dst_p);
          std::fill(run_c.begin(), run_c.end(), 0.0);
          std::fill(run_s.begin(), run_s.end(), 0.0);
          std::fill(run_global_s.begin(), run_global_s.end(), 0.0);
          double run_global_w = 0.0;
          const auto& perm = perms[static_cast<size_t>(p)];
          for (int64_t pos = 0; pos < nrow; ++pos) {
            const int64_t r = perm[static_cast<size_t>(pos)];
            const int64_t u = row_uid[static_cast<size_t>(r)];
            const double pc = run_c[static_cast<size_t>(u)];
            const size_t rs_base = static_cast<size_t>(u) * static_cast<size_t>(nt);
            const size_t base_idx = static_cast<size_t>(r) * static_cast<size_t>(out_width) +
                                    static_cast<size_t>(col_base);
            if (separate_perms || p == 0) {
              WriteOutputScalar(dst_p, out_dtype, base_idx,
                                std::log1p(static_cast<double>(out_c[static_cast<size_t>(u)])));
            }
            size_t out_off = 1;
            const size_t acc_base = use_f64_acc ? (static_cast<size_t>(r) * n_val_feats) : size_t(0);
            const double causal_denom = run_global_w + static_cast<double>(nt);
            for (int32_t t = 0; t < nt; ++t) {
              const double ps = run_s[rs_base + static_cast<size_t>(t)];
              const double gp = is_multiclass
                                    ? ((run_global_s[static_cast<size_t>(t)] + 1.0) / causal_denom)
                                    : global_priors[static_cast<size_t>(t)];
              for (int32_t pi = 0; pi < n_priors; ++pi) {
                const double a = eff_priors[static_cast<size_t>(pi)];
                if (use_f64_acc) {
                  const double val = EmbeddedCatCTRPool::ComputeSmoothedCTR(ps, pc, a, gp);
                  spec_acc[acc_base + (out_off - 1)] += val;
                  ++out_off;
                } else {
                  const double contrib = EmbeddedCatCTRPool::ComputeSmoothedCTR(ps, pc, a, gp) * inv_perms;
                  if (separate_perms || p == 0) {
                    WriteOutputScalar(dst_p, out_dtype, base_idx + out_off++, contrib);
                  } else {
                    AddOutputScalar(dst_p, out_dtype, base_idx + out_off++, contrib);
                  }
                }
              }
            }
            const double wi = (sample_weight != nullptr) ? sample_weight[r] : 1.0;
            run_c[static_cast<size_t>(u)] = pc + wi;
            run_global_w += wi;
            if (is_multiclass) {
              const int32_t cls = y_cls[static_cast<size_t>(r)];
              run_s[rs_base + static_cast<size_t>(cls)] += wi;
              run_global_s[static_cast<size_t>(cls)] += wi;
            } else {
              run_s[rs_base] += wi * y[r];
            }
          }
        }
        if (use_f64_acc) {
          for (int64_t r = 0; r < nrow; ++r) {
            const size_t base_idx = static_cast<size_t>(r) * static_cast<size_t>(out_width) +
                                    static_cast<size_t>(col_base);
            const size_t acc_base = static_cast<size_t>(r) * n_val_feats;
            for (size_t fi = 0; fi < n_val_feats; ++fi) {
              WriteOutputScalar(out_ctr, out_dtype, base_idx + 1 + fi, spec_acc[acc_base + fi] * inv_perms);
            }
          }
        }
      }
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
  }

  // Assemble final compact CSR EmbeddedCatCTRPool (v1/v2 if num_rsfc_specs == 0, else v3).
  auto pool = std::unique_ptr<EmbeddedCatCTRPool>(new EmbeddedCatCTRPool());
  pool->num_raw_features = ncol;
  pool->num_targets = nt;
  pool->global_prior = global_prior;
  pool->global_priors = global_priors;
  pool->priors = eff_priors;
  pool->num_specs = num_specs;
  pool->spec_col0.resize(static_cast<size_t>(num_specs), -1);
  pool->spec_col1.resize(static_cast<size_t>(num_specs), -1);
  pool->table_offsets.resize(static_cast<size_t>(num_specs) + 1, 0);

  if (num_rsfc_specs > 0) {
    pool->rsfc_spec_offsets.resize(static_cast<size_t>(num_specs) + 1, 0);
    pool->col_bin_offsets.resize(static_cast<size_t>(ncol) + 1, 0);
    int64_t tot_be = 0;
    for (int32_t c = 0; c < ncol; ++c) {
      tot_be += static_cast<int64_t>(col_bin_edges_by_raw[static_cast<size_t>(c)].size());
      pool->col_bin_offsets[static_cast<size_t>(c + 1)] = tot_be;
    }
    pool->col_bin_edges.reserve(static_cast<size_t>(tot_be));
    for (int32_t c = 0; c < ncol; ++c) {
      const auto& be = col_bin_edges_by_raw[static_cast<size_t>(c)];
      pool->col_bin_edges.insert(pool->col_bin_edges.end(), be.begin(), be.end());
    }
  }

  int64_t total_entries = 0;
  int64_t total_rsfc_cols = 0;
  for (int32_t s = 0; s < num_specs; ++s) {
    if (s < num_cat_specs) {
      const int32_t la = spec_local_pairs[static_cast<size_t>(s)].first;
      const int32_t lb = spec_local_pairs[static_cast<size_t>(s)].second;
      pool->spec_col0[static_cast<size_t>(s)] = clean_cats[static_cast<size_t>(la)];
      pool->spec_col1[static_cast<size_t>(s)] = (lb >= 0) ? clean_cats[static_cast<size_t>(lb)] : -1;
    } else {
      const auto& rcols = selected_rsfc[static_cast<size_t>(s - num_cat_specs)].raw_cols;
      total_rsfc_cols += static_cast<int64_t>(rcols.size());
      pool->rsfc_spec_cols.insert(pool->rsfc_spec_cols.end(), rcols.begin(), rcols.end());
    }
    if (num_rsfc_specs > 0) {
      pool->rsfc_spec_offsets[static_cast<size_t>(s + 1)] = total_rsfc_cols;
    }
    total_entries += static_cast<int64_t>(spec_keys[static_cast<size_t>(s)].size());
    pool->table_offsets[static_cast<size_t>(s + 1)] = total_entries;
  }
  pool->table_keys.reserve(static_cast<size_t>(total_entries));
  pool->table_counts.reserve(static_cast<size_t>(total_entries));
  pool->table_sums.reserve(static_cast<size_t>(total_entries) * static_cast<size_t>(nt));
  for (int32_t s = 0; s < num_specs; ++s) {
    const auto& k = spec_keys[static_cast<size_t>(s)];
    const auto& c = spec_counts[static_cast<size_t>(s)];
    const auto& sm = spec_sums[static_cast<size_t>(s)];
    pool->table_keys.insert(pool->table_keys.end(), k.begin(), k.end());
    pool->table_counts.insert(pool->table_counts.end(), c.begin(), c.end());
    pool->table_sums.insert(pool->table_sums.end(), sm.begin(), sm.end());
  }
  pool->ValidateAndPrepare(-1);
  *out_pool = std::move(pool);
}

int32_t EstimateMaxCatCTRAugCols(int32_t raw_ncol,
                                 int32_t num_clean_cats,
                                 int max_order,
                                 int max_pairs,
                                 int num_priors,
                                 int32_t num_classes) {
  if (raw_ncol <= 0 || num_clean_cats < 0) {
    Log::Fatal("EstimateMaxCatCTRAugCols: raw_ncol (%d) must be > 0 and num_clean_cats (%d) >= 0",
               raw_ncol, num_clean_cats);
  }
  if (num_classes < 1 || num_classes > EmbeddedCatCTRPool::kMaxTargets) {
    Log::Fatal("EstimateMaxCatCTRAugCols: num_classes (%d) must lie in [1, %d]",
               num_classes, EmbeddedCatCTRPool::kMaxTargets);
  }
  const int32_t nt = (num_classes >= 2) ? num_classes : 1;
  // Mirrors eff_priors rules in FitCatCTRInternal: explicit > 0, auto (< 0: 1 for multiclass, <= 3 for scalar), default (0: 2).
  const int32_t max_priors_alloc = (num_priors > 0) ? num_priors : ((num_priors < 0) ? ((nt > 1) ? 1 : 3) : 2);
  const int32_t n_cats_1w = (max_order < 0) ? 0 : num_clean_cats;
  int32_t alloc_max_pairs = 0;
  if (max_order >= 2 || (max_order == 0 && (nt == 1 || nt <= 6))) {
    if (max_pairs >= 0) {
      alloc_max_pairs = max_pairs;
    } else if (nt > 1 && max_order == 0) {
      alloc_max_pairs = (nt <= 6) ? 10 : 0;
    } else {
      alloc_max_pairs = 45;
    }
  }
  const int64_t all_pairs =
      static_cast<int64_t>(n_cats_1w) * static_cast<int64_t>(std::max<int32_t>(0, n_cats_1w - 1)) / 2;
  const int64_t n_pairs = std::min<int64_t>(static_cast<int64_t>(alloc_max_pairs), all_pairs);
  const int64_t n_specs = static_cast<int64_t>(n_cats_1w) + n_pairs;
  const int64_t max_i32 = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
  if (static_cast<int64_t>(max_priors_alloc) > (max_i32 - 1) / static_cast<int64_t>(nt)) {
    Log::Fatal("EstimateMaxCatCTRAugCols: feats_per_spec overflows int32");
  }
  const int64_t fps = 1 + static_cast<int64_t>(nt) * static_cast<int64_t>(max_priors_alloc);
  if (n_specs > 0 && n_specs > (max_i32 - static_cast<int64_t>(raw_ncol)) / fps) {
    Log::Fatal("EstimateMaxCatCTRAugCols: estimated augmented column count overflows int32");
  }
  return static_cast<int32_t>(static_cast<int64_t>(raw_ncol) + n_specs * fps);
}

void FitCatCTRPoolAndTransform(const void* data,
                               int data_type,
                               int64_t nrow,
                               int32_t ncol,
                               int is_row_major,
                               const int32_t* cat_cols,
                               int32_t num_cat_cols,
                               const double* y,
                               const double* sample_weight,
                               const uint8_t* fold_ids,
                               int max_order,
                               int max_pairs,
                               const double* priors,
                               int num_priors,
                               int n_perms,
                               uint64_t seed,
                               int num_threads,
                               int out_dtype,
                               int copy_orig,
                               void* out_ctr,
                               int64_t out_ctr_len,
                               int32_t* out_num_cols,
                               std::unique_ptr<EmbeddedCatCTRPool>* out_pool,
                               int32_t num_classes,
                               const int32_t* num_cols,
                               int32_t num_num_cols,
                               int32_t max_rsfc_specs,
                               double rsfc_min_gain,
                               int use_cuda,
                               int gpu_device_id,
                               int pair_selection_mode) {
  void* single_out[1] = {out_ctr};
  FitCatCTRInternal(data, data_type, nrow, ncol, is_row_major, cat_cols, num_cat_cols,
                    y, sample_weight, fold_ids, max_order, max_pairs, priors, num_priors,
                    n_perms, seed, num_threads, out_dtype, copy_orig,
                    (out_ctr != nullptr) ? single_out : nullptr, (out_ctr != nullptr) ? 1 : 0,
                    false, out_ctr_len, out_num_cols, out_pool, num_classes,
                    num_cols, num_num_cols, max_rsfc_specs, rsfc_min_gain, use_cuda, gpu_device_id,
                    pair_selection_mode);
}

void FitCatCTROrderedPerms(const void* data,
                           int data_type,
                           int64_t nrow,
                           int32_t ncol,
                           int is_row_major,
                           const int32_t* cat_cols,
                           int32_t num_cat_cols,
                           const double* y,
                           int32_t num_classes,
                           const double* sample_weight,
                           int max_order,
                           int max_pairs,
                           const double* priors,
                           int num_priors,
                           int n_perms,
                           uint64_t seed,
                           int num_threads,
                           int use_cuda,
                           int gpu_device_id,
                           int out_dtype,
                           int copy_orig,
                           void* const* out_perms,
                           int64_t out_perm_len,
                           int32_t* out_num_cols,
                           std::unique_ptr<EmbeddedCatCTRPool>* out_pool,
                           int pair_selection_mode) {
  if (n_perms < 1) {
    Log::Fatal("FLC_CatCTRFitOrderedPerms: n_perms (%d) must be >= 1", n_perms);
  }
  if (max_order < 0) {
    Log::Fatal("FLC_CatCTRFitOrderedPerms: max_order (%d) must be >= 0", max_order);
  }
  if (num_cat_cols <= 0) {
    Log::Fatal("FLC_CatCTRFitOrderedPerms: num_cat_cols (%d) must be > 0", num_cat_cols);
  }
  FitCatCTRInternal(data, data_type, nrow, ncol, is_row_major, cat_cols, num_cat_cols,
                    y, sample_weight, nullptr, max_order, max_pairs, priors, num_priors,
                    n_perms, seed, num_threads, out_dtype, copy_orig,
                    out_perms, (out_perms != nullptr) ? n_perms : 0,
                    true, out_perm_len, out_num_cols, out_pool, num_classes,
                    nullptr, 0, 0, 0.015, use_cuda, gpu_device_id, pair_selection_mode);
}

void TransformCatCTRPoolCPU(const EmbeddedCatCTRPool& pool,
                            const void* data,
                            int data_type,
                            int64_t nrow,
                            int32_t ncol,
                            int is_row_major,
                            int copy_orig,
                            int out_dtype,
                            void* out,
                            int num_threads) {
  if (data_type != C_API_DTYPE_FLOAT32 && data_type != C_API_DTYPE_FLOAT64) {
    Log::Fatal("FLC_CatCTRTransform: data_type must be float32 or float64, got %d", data_type);
  }
  if (out_dtype != C_API_DTYPE_FLOAT32 && out_dtype != C_API_DTYPE_FLOAT64) {
    Log::Fatal("FLC_CatCTRTransform: out_dtype must be float32 or float64, got %d", out_dtype);
  }
  if (nrow <= 0) {
    return;
  }
  CHECK_NOTNULL(data);
  CHECK_NOTNULL(out);
  if (ncol < pool.num_raw_features) {
    Log::Fatal("FLC_CatCTRTransform: ncol (%d) < pool.num_raw_features (%d)", ncol, pool.num_raw_features);
  }
  const int32_t out_width = (copy_orig != 0 ? pool.num_raw_features : 0) + pool.num_ctr_features;
  const int32_t ctr_off = (copy_orig != 0) ? pool.num_raw_features : 0;
  const int nthreads = (nrow >= 512) ? EffectiveCTRThreads(num_threads) : 1;
  (void)nthreads;

  OMP_INIT_EX();
  #pragma omp parallel num_threads(nthreads)
  {
    std::vector<double> raw_row(static_cast<size_t>(pool.num_raw_features));
    std::vector<double> ctr_row(static_cast<size_t>(pool.num_ctr_features));
    #pragma omp for schedule(static)
    for (int64_t i = 0; i < nrow; ++i) {
      OMP_LOOP_EX_BEGIN();
      for (int32_t c = 0; c < pool.num_raw_features; ++c) {
        raw_row[static_cast<size_t>(c)] = ReadInputScalar(data, data_type, nrow, ncol, is_row_major, i, c);
      }
      pool.ComputeCTRRow(raw_row.data(), ctr_row.data());
      const size_t base = static_cast<size_t>(i) * static_cast<size_t>(out_width);
      if (copy_orig != 0) {
        for (int32_t c = 0; c < pool.num_raw_features; ++c) {
          WriteOutputScalar(out, out_dtype, base + static_cast<size_t>(c), raw_row[static_cast<size_t>(c)]);
        }
      }
      for (int32_t j = 0; j < pool.num_ctr_features; ++j) {
        WriteOutputScalar(out, out_dtype, base + static_cast<size_t>(ctr_off + j), ctr_row[static_cast<size_t>(j)]);
      }
      OMP_LOOP_EX_END();
    }
  }
  OMP_THROW_EX();
}

void FitNestedCatCTRFold(const EmbeddedCatCTRPool& schema_pool,
                         const void* data,
                         int data_type,
                         int64_t nrow,
                         int32_t ncol,
                         int is_row_major,
                         const double* y,
                         const double* sample_weight,
                         const uint8_t* outer_fold_ids,
                         int target_fold,
                         int inner_nfold,
                         uint64_t seed,
                         int num_threads,
                         int out_dtype,
                         int copy_orig,
                         void* out_ctr,
                         int64_t out_ctr_len) {
  if (data_type != C_API_DTYPE_FLOAT32 && data_type != C_API_DTYPE_FLOAT64) {
    Log::Fatal("FLC_CatCTRFitNestedFold: data_type must be float32 or float64, got %d", data_type);
  }
  if (out_dtype != C_API_DTYPE_FLOAT32 && out_dtype != C_API_DTYPE_FLOAT64) {
    Log::Fatal("FLC_CatCTRFitNestedFold: out_dtype must be float32 or float64, got %d", out_dtype);
  }
  if (nrow < 2) {
    Log::Fatal("FLC_CatCTRFitNestedFold: nrow (%" PRId64 ") must be >= 2", nrow);
  }
  if (ncol < schema_pool.num_raw_features) {
    Log::Fatal("FLC_CatCTRFitNestedFold: ncol (%d) < schema_pool.num_raw_features (%d)",
               ncol, schema_pool.num_raw_features);
  }
  if (target_fold < 0 || target_fold > 255) {
    Log::Fatal("FLC_CatCTRFitNestedFold: target_fold (%d) must lie in [0, 255]", target_fold);
  }
  if (inner_nfold < 2 || inner_nfold > 64) {
    Log::Fatal("FLC_CatCTRFitNestedFold: inner_nfold (%d) must lie in [2, 64]", inner_nfold);
  }
  CHECK_NOTNULL(data);
  CHECK_NOTNULL(y);
  CHECK_NOTNULL(outer_fold_ids);
  CHECK_NOTNULL(out_ctr);

  const int32_t n_raw = schema_pool.num_raw_features;
  const int32_t n_ctr = schema_pool.num_ctr_features;
  const int32_t nt = schema_pool.num_targets;
  const int32_t num_specs = schema_pool.num_specs;
  const int32_t num_priors = static_cast<int32_t>(schema_pool.priors.size());
  if (n_raw <= 0 || n_ctr <= 0 || num_specs <= 0 || nt < 1 || nt > EmbeddedCatCTRPool::kMaxTargets || num_priors <= 0) {
    Log::Fatal("FLC_CatCTRFitNestedFold: schema_pool is empty or invalid");
  }
  const int32_t feats_per_spec = schema_pool.FeaturesPerSpec();
  const int32_t ctr_off = (copy_orig != 0) ? n_raw : 0;
  const int32_t out_width = ctr_off + n_ctr;
  if (nrow > std::numeric_limits<int64_t>::max() / static_cast<int64_t>(out_width)) {
    Log::Fatal("FLC_CatCTRFitNestedFold: output matrix element count overflows int64");
  }
  const int64_t req_len = nrow * static_cast<int64_t>(out_width);
  if (out_ctr_len < req_len) {
    Log::Fatal("FLC_CatCTRFitNestedFold: out_ctr_len (%" PRId64 ") < required (%" PRId64 ")", out_ctr_len, req_len);
  }

  const bool is_multiclass = (nt > 1);
  std::vector<int64_t> tr_rows;
  std::vector<int64_t> va_rows;
  tr_rows.reserve(static_cast<size_t>(nrow));
  va_rows.reserve(static_cast<size_t>(nrow / 4 + 1));

  double total_tr_w = 0.0;
  std::vector<double> total_tr_wy(static_cast<size_t>(nt), 0.0);
  std::vector<int32_t> y_cls(is_multiclass ? static_cast<size_t>(nrow) : 0, 0);
  bool is_binary_y = !is_multiclass;

  for (int64_t r = 0; r < nrow; ++r) {
    if (static_cast<int>(outer_fold_ids[r]) == target_fold) {
      va_rows.push_back(r);
      // Never read y[r] or sample_weight[r] on target_fold validation rows!
    } else {
      const double wi = (sample_weight != nullptr) ? sample_weight[r] : 1.0;
      if (!std::isfinite(wi) || wi < 0.0) {
        Log::Fatal("FLC_CatCTRFitNestedFold: sample_weight[%" PRId64 "] must be finite and >= 0, got %g", r, wi);
      }
      const double yv = y[r];
      if (!std::isfinite(yv)) {
        Log::Fatal("FLC_CatCTRFitNestedFold: non-finite y[%" PRId64 "]", r);
      }
      if (is_multiclass) {
        if (std::trunc(yv) != yv || yv < 0.0 || yv >= static_cast<double>(nt)) {
          Log::Fatal("FLC_CatCTRFitNestedFold: invalid multiclass label y[%" PRId64 "]=%g (num_targets=%d)",
                     r, yv, nt);
        }
        const int32_t c = static_cast<int32_t>(yv);
        y_cls[static_cast<size_t>(r)] = c;
        total_tr_wy[static_cast<size_t>(c)] += wi;
      } else {
        if (yv != 0.0 && yv != 1.0) {
          is_binary_y = false;
        }
        total_tr_wy[0] += wi * yv;
      }
      total_tr_w += wi;
      tr_rows.push_back(r);
    }
  }
  if (!std::isfinite(total_tr_w)) {
    Log::Fatal("FLC_CatCTRFitNestedFold: aggregate training sample_weight overflowed to non-finite");
  }
  for (int32_t t = 0; t < nt; ++t) {
    if (!std::isfinite(total_tr_wy[static_cast<size_t>(t)])) {
      Log::Fatal("FLC_CatCTRFitNestedFold: aggregate weighted target overflowed to non-finite");
    }
  }
  const int64_t n_tr = static_cast<int64_t>(tr_rows.size());
  const int64_t n_va = static_cast<int64_t>(va_rows.size());
  if (n_tr < inner_nfold || n_va == 0) {
    Log::Fatal("FLC_CatCTRFitNestedFold: target_fold=%d has n_tr=%" PRId64 " (need >= %d), n_va=%" PRId64 " (need > 0)",
               target_fold, n_tr, inner_nfold, n_va);
  }

  // Build deterministic stratified (binary/multiclass) or shuffled K-fold inner split strictly on tr_rows.
  std::vector<int8_t> inner_fold_of_row(static_cast<size_t>(nrow), -1);
  {
    uint64_t rng = seed ^ (static_cast<uint64_t>(target_fold + 1) * 0x9e3779b97f4a7c15ULL);
    std::vector<int64_t> perm(static_cast<size_t>(n_tr));
    std::iota(perm.begin(), perm.end(), int64_t{0});
    for (int64_t i = n_tr - 1; i > 0; --i) {
      const int64_t j = static_cast<int64_t>(SplitMix64(&rng) % static_cast<uint64_t>(i + 1));
      std::swap(perm[static_cast<size_t>(i)], perm[static_cast<size_t>(j)]);
    }
    if (is_multiclass || is_binary_y) {
      const int strata = is_multiclass ? nt : 2;
      std::vector<std::vector<int64_t>> buckets(static_cast<size_t>(strata));
      for (int64_t idx = 0; idx < n_tr; ++idx) {
        const int64_t r = tr_rows[static_cast<size_t>(perm[static_cast<size_t>(idx)])];
        const int cls = is_multiclass ? y_cls[static_cast<size_t>(r)] : ((y[r] > 0.5) ? 1 : 0);
        buckets[static_cast<size_t>(cls)].push_back(r);
      }
      int64_t cursor = 0;
      for (int c = 0; c < strata; ++c) {
        for (int64_t r : buckets[static_cast<size_t>(c)]) {
          inner_fold_of_row[static_cast<size_t>(r)] = static_cast<int8_t>((cursor++) % inner_nfold);
        }
      }
    } else {
      for (int64_t idx = 0; idx < n_tr; ++idx) {
        const int64_t r = tr_rows[static_cast<size_t>(perm[static_cast<size_t>(idx)])];
        inner_fold_of_row[static_cast<size_t>(r)] = static_cast<int8_t>(idx % inner_nfold);
      }
    }
  }

  // Per-inner-fold weights & sums for exact complement priors and count scaling to full-dataset scale.
  std::vector<double> if_w(static_cast<size_t>(inner_nfold), 0.0);
  std::vector<double> if_wy(static_cast<size_t>(inner_nfold) * static_cast<size_t>(nt), 0.0);
  for (int64_t r : tr_rows) {
    const int fi = static_cast<int>(inner_fold_of_row[static_cast<size_t>(r)]);
    const double wi = (sample_weight != nullptr) ? sample_weight[r] : 1.0;
    if_w[static_cast<size_t>(fi)] += wi;
    if (is_multiclass) {
      if_wy[static_cast<size_t>(fi) * static_cast<size_t>(nt) + static_cast<size_t>(y_cls[static_cast<size_t>(r)])] += wi;
    } else {
      if_wy[static_cast<size_t>(fi) * static_cast<size_t>(nt)] += wi * y[r];
    }
  }

  const double fallback_prior = is_multiclass ? (1.0 / static_cast<double>(nt)) : 0.0;
  std::vector<double> tr_priors(static_cast<size_t>(nt), fallback_prior);
  if (total_tr_w > 0.0) {
    for (int32_t t = 0; t < nt; ++t) {
      tr_priors[static_cast<size_t>(t)] = total_tr_wy[static_cast<size_t>(t)] / total_tr_w;
    }
  }
  // Normalize counts to full-dataset row scale without reading validation-fold sample weights.
  const double va_count_scale = static_cast<double>(nrow) / static_cast<double>(n_tr);

  std::vector<double> inner_prior(static_cast<size_t>(inner_nfold) * static_cast<size_t>(nt), fallback_prior);
  std::vector<double> inner_count_scale(static_cast<size_t>(inner_nfold), va_count_scale);
  for (int fi = 0; fi < inner_nfold; ++fi) {
    double w_other = 0.0;
    for (int gi = 0; gi < inner_nfold; ++gi) {
      if (gi != fi) w_other += if_w[static_cast<size_t>(gi)];
    }
    inner_count_scale[static_cast<size_t>(fi)] =
        (w_other > 0.0 && total_tr_w > 0.0) ? (va_count_scale * (total_tr_w / w_other)) : va_count_scale;
    for (int32_t t = 0; t < nt; ++t) {
      double wy_other = 0.0;
      for (int gi = 0; gi < inner_nfold; ++gi) {
        if (gi != fi) wy_other += if_wy[static_cast<size_t>(gi) * static_cast<size_t>(nt) + static_cast<size_t>(t)];
      }
      // Label-independent fallback when an inner complement has zero positive weight (prevents self-leakage).
      inner_prior[static_cast<size_t>(fi) * static_cast<size_t>(nt) + static_cast<size_t>(t)] =
          (w_other > 0.0) ? (wy_other / w_other) : fallback_prior;
    }
  }

  const int nthreads = EffectiveCTRThreads(num_threads);
  if (copy_orig != 0) {
    OMP_INIT_EX();
    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int64_t r = 0; r < nrow; ++r) {
      OMP_LOOP_EX_BEGIN();
      const size_t base = static_cast<size_t>(r) * static_cast<size_t>(out_width);
      for (int32_t c = 0; c < n_raw; ++c) {
        WriteOutputScalar(out_ctr, out_dtype, base + static_cast<size_t>(c),
                          ReadInputScalar(data, data_type, nrow, ncol, is_row_major, r, c));
      }
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
  }

  auto compute_row_spec_key = [&](int32_t s, int64_t r) -> uint64_t {
    if (!schema_pool.rsfc_spec_offsets.empty()) {
      const int64_t lo = schema_pool.rsfc_spec_offsets[static_cast<size_t>(s)];
      const int64_t hi = schema_pool.rsfc_spec_offsets[static_cast<size_t>(s + 1)];
      if (hi > lo) {
        uint64_t h = EmbeddedCatCTRPool::RSFCInitHash(hi - lo);
        for (int64_t p = lo; p < hi; ++p) {
          const int32_t c = schema_pool.rsfc_spec_cols[static_cast<size_t>(p)];
          const double v = ReadInputScalar(data, data_type, nrow, ncol, is_row_major, r, c);
          h = EmbeddedCatCTRPool::MixRSFC(h, schema_pool.EncodeRSFCColCode(c, v));
        }
        return h;
      }
    }
    const int32_t c0 = schema_pool.spec_col0[static_cast<size_t>(s)];
    const int32_t c1 = schema_pool.spec_col1[static_cast<size_t>(s)];
    const uint32_t k0 =
        EmbeddedCatCTRPool::EncodeCatCode(ReadInputScalar(data, data_type, nrow, ncol, is_row_major, r, c0));
    const uint32_t k1 =
        (c1 >= 0) ? EmbeddedCatCTRPool::EncodeCatCode(ReadInputScalar(data, data_type, nrow, ncol, is_row_major, r, c1))
                  : 0u;
    return EmbeddedCatCTRPool::PackKey(k0, k1, c1 >= 0);
  };

  const size_t per_thread_bytes =
      static_cast<size_t>(n_tr) * (sizeof(KeyRow) + sizeof(uint64_t) + sizeof(double) * static_cast<size_t>(nt + 1));
  constexpr size_t kMaxWorkspaceBytes = size_t(512) << 20;
  const int mem_threads =
      (per_thread_bytes > 0) ? std::max(1, static_cast<int>(kMaxWorkspaceBytes / per_thread_bytes)) : nthreads;
  const int s_threads = std::min<int>(std::min<int>(nthreads, num_specs), mem_threads);
  (void)s_threads;
  OMP_INIT_EX();
  #pragma omp parallel for num_threads(s_threads) schedule(dynamic, 1)
  for (int32_t s = 0; s < num_specs; ++s) {
    OMP_LOOP_EX_BEGIN();
    std::vector<KeyRow> kr(static_cast<size_t>(n_tr));
    for (int64_t i = 0; i < n_tr; ++i) {
      const int64_t r = tr_rows[static_cast<size_t>(i)];
      kr[static_cast<size_t>(i)] = KeyRow{compute_row_spec_key(s, r), r};
    }
    std::sort(kr.begin(), kr.end(), [](const KeyRow& a, const KeyRow& b) {
      return (a.key != b.key) ? (a.key < b.key) : (a.row < b.row);
    });

    const int64_t col_base =
        static_cast<int64_t>(ctr_off) + static_cast<int64_t>(s) * static_cast<int64_t>(feats_per_spec);

    std::vector<uint64_t> ukeys;
    std::vector<double> ucnt;
    std::vector<double> usum;
    ukeys.reserve(static_cast<size_t>(n_tr));
    ucnt.reserve(static_cast<size_t>(n_tr));
    usum.reserve(static_cast<size_t>(n_tr) * static_cast<size_t>(nt));

    std::vector<double> tot_s(static_cast<size_t>(nt), 0.0);
    std::vector<double> f_cnt(static_cast<size_t>(inner_nfold), 0.0);
    std::vector<double> f_sum(static_cast<size_t>(inner_nfold) * static_cast<size_t>(nt), 0.0);

    for (int64_t i = 0; i < n_tr;) {
      const uint64_t key = kr[static_cast<size_t>(i)].key;
      int64_t j = i;
      double tot_c = 0.0;
      std::fill(tot_s.begin(), tot_s.end(), 0.0);
      std::fill(f_cnt.begin(), f_cnt.end(), 0.0);
      std::fill(f_sum.begin(), f_sum.end(), 0.0);

      while (j < n_tr && kr[static_cast<size_t>(j)].key == key) {
        const int64_t r = kr[static_cast<size_t>(j)].row;
        const int fi = static_cast<int>(inner_fold_of_row[static_cast<size_t>(r)]);
        const double wi = (sample_weight != nullptr) ? sample_weight[r] : 1.0;
        tot_c += wi;
        f_cnt[static_cast<size_t>(fi)] += wi;
        if (is_multiclass) {
          const int32_t c = y_cls[static_cast<size_t>(r)];
          tot_s[static_cast<size_t>(c)] += wi;
          f_sum[static_cast<size_t>(fi) * static_cast<size_t>(nt) + static_cast<size_t>(c)] += wi;
        } else {
          const double wy = wi * y[r];
          tot_s[0] += wy;
          f_sum[static_cast<size_t>(fi) * static_cast<size_t>(nt)] += wy;
        }
        ++j;
      }

      ukeys.push_back(key);
      ucnt.push_back(tot_c);
      for (int32_t t = 0; t < nt; ++t) usum.push_back(tot_s[static_cast<size_t>(t)]);

      // Emit leak-free inner-fold OOF CTRs for every training row in this key group.
      // Sum complementary inner folds directly (zero subtraction cancellation even at 1e18!).
      for (int64_t q = i; q < j; ++q) {
        const int64_t r = kr[static_cast<size_t>(q)].row;
        const int fi = static_cast<int>(inner_fold_of_row[static_cast<size_t>(r)]);
        double c_other = 0.0;
        for (int gi = 0; gi < inner_nfold; ++gi) {
          if (gi != fi) c_other += f_cnt[static_cast<size_t>(gi)];
        }
        const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(out_width) + static_cast<size_t>(col_base);
        WriteOutputScalar(out_ctr, out_dtype, row_off,
                          std::log1p(c_other * inner_count_scale[static_cast<size_t>(fi)]));
        size_t pos = 1;
        for (int32_t t = 0; t < nt; ++t) {
          double s_other = 0.0;
          for (int gi = 0; gi < inner_nfold; ++gi) {
            if (gi != fi) s_other += f_sum[static_cast<size_t>(gi) * static_cast<size_t>(nt) + static_cast<size_t>(t)];
          }
          const double pr_t = inner_prior[static_cast<size_t>(fi) * static_cast<size_t>(nt) + static_cast<size_t>(t)];
          for (int32_t p = 0; p < num_priors; ++p) {
            const double prior_p = schema_pool.priors[static_cast<size_t>(p)];
            const double ctr_val = EmbeddedCatCTRPool::ComputeSmoothedCTR(s_other, c_other, prior_p, pr_t);
            WriteOutputScalar(out_ctr, out_dtype, row_off + pos, ctr_val);
            ++pos;
          }
        }
      }
      i = j;
    }

    // Emit full outer-training CTRs for every validation row in target_fold.
    for (int64_t r : va_rows) {
      const uint64_t key = compute_row_spec_key(s, r);
      const auto it = std::lower_bound(ukeys.begin(), ukeys.end(), key);
      const bool found = (it != ukeys.end() && *it == key);
      const size_t uid = found ? static_cast<size_t>(it - ukeys.begin()) : 0u;
      const double c_tr = found ? ucnt[uid] : 0.0;
      const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(out_width) + static_cast<size_t>(col_base);
      WriteOutputScalar(out_ctr, out_dtype, row_off, std::log1p(c_tr * va_count_scale));
      size_t pos = 1;
      for (int32_t t = 0; t < nt; ++t) {
        const double s_tr = found ? usum[uid * static_cast<size_t>(nt) + static_cast<size_t>(t)] : 0.0;
        const double pr_t = tr_priors[static_cast<size_t>(t)];
        for (int32_t p = 0; p < num_priors; ++p) {
          const double prior_p = schema_pool.priors[static_cast<size_t>(p)];
          const double ctr_val = EmbeddedCatCTRPool::ComputeSmoothedCTR(s_tr, c_tr, prior_p, pr_t);
          WriteOutputScalar(out_ctr, out_dtype, row_off + pos, ctr_val);
          ++pos;
        }
      }
    }
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
}

}  // namespace Falcata
