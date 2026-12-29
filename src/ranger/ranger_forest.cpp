/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#include <Falcata/meta.h>
#include <Falcata/ranger_forest.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

#include "geurts_math.hpp"
#include "ranger_internal.hpp"
#include "ranger_math.hpp"
#ifdef USE_CUDA
#include "cuda/cuda_ranger_device_ops.hpp"
#endif
#ifdef USE_METAL
#include "../metal/metal_context.hpp"
#endif

namespace Falcata {

namespace {

inline uint8_t LookupNumBin(double val, const double* bounds, int32_t n_bounds) {
  if (!std::isfinite(val)) return kRangerMissingBin;
  if (n_bounds <= 0) return 0u;
  int32_t lo = 0;
  int32_t hi = n_bounds;
  while (lo < hi) {
    const int32_t mid = lo + ((hi - lo) >> 1);
    if (val <= bounds[mid]) {
      hi = mid;
    } else {
      lo = mid + 1;
    }
  }
  return static_cast<uint8_t>(lo);
}

// Whether one value holds more rows than a bin of an equal split. Row quantiles would then repeat that value and leave
// most bins unused, as in a column that is mostly zero. Both arrays are sorted.
bool HasHeavyValue(const std::vector<double>& vals, const std::vector<double>& uniq, int32_t max_bin) {
  size_t start = 0;
  for (const double u : uniq) {
    const size_t end = static_cast<size_t>(std::upper_bound(vals.begin() + start, vals.end(), u) - vals.begin());
    if ((end - start) * static_cast<size_t>(max_bin) > vals.size()) return true;
    start = end;
  }
  return false;
}

// Bin bounds for more than max_bin distinct values: a value with at least the rows of an average bin gets a bin of its
// own, and the other rows share the remaining bins about equally.
std::vector<double> BoundsAroundHeavyValues(const std::vector<double>& vals, const std::vector<double>& uniq,
                                            int32_t max_bin) {
  const size_t n = uniq.size();
  std::vector<size_t> count(n);
  size_t start = 0;
  for (size_t i = 0; i < n; ++i) {
    const size_t end = static_cast<size_t>(std::upper_bound(vals.begin() + start, vals.end(), uniq[i]) - vals.begin());
    count[i] = end - start;
    start = end;
  }
  // Setting heavy values aside lowers the average of the rest, which can make more values heavy. The rest always holds
  // more distinct values than bins, so at least one bin stays for it.
  std::vector<uint8_t> heavy(n, 0u);
  size_t rest_rows = vals.size();
  size_t rest_bins = static_cast<size_t>(max_bin);
  for (bool changed = true; changed;) {
    changed = false;
    const size_t rows = rest_rows;
    const size_t bins = rest_bins;
    for (size_t i = 0; i < n; ++i) {
      if (heavy[i] != 0u || count[i] * bins < rows) continue;
      heavy[i] = 1u;
      rest_rows -= count[i];
      --rest_bins;
      changed = true;
    }
  }
  std::vector<double> bounds;
  bounds.reserve(static_cast<size_t>(max_bin - 1));
  size_t in_bin = 0;
  for (size_t i = 0; i + 1 < n && bounds.size() + 1 < static_cast<size_t>(max_bin); ++i) {
    bool close = heavy[i] != 0u;
    if (!close) {
      in_bin += count[i];
      // Before a heavy value, a bin may close at half its size. A smaller one joins the heavy value: there can be more
      // gaps between heavy values than bins.
      const size_t need = heavy[i + 1] != 0u ? 2 : 1;
      close = rest_bins > 0 && need * in_bin * rest_bins >= rest_rows;
      if (close) {
        rest_rows -= in_bin;
        --rest_bins;
      }
    } else {
      rest_rows -= in_bin;  // light rows that joined the heavy value
    }
    if (!close) continue;
    bounds.push_back(0.5 * (uniq[i] + uniq[i + 1]));
    in_bin = 0;
  }
  return bounds;
}

inline uint8_t LookupCatBin(double val, const double* cats, int32_t n_cats) {
  if (!std::isfinite(val) || n_cats <= 0) return kRangerMissingBin;
  const double rounded = std::floor(val + 0.5);
  // Fast O(1) bounds and dense-index path for strictly sorted category codes:
  // rejects out-of-range / dropped (>max_bin) categories immediately and resolves
  // contiguous codes (e.g. 0..K-1) in a single lookup before falling back to binary search.
  if (rounded < cats[0] || rounded > cats[n_cats - 1]) return kRangerMissingBin;
  const double idx_d = rounded - cats[0];
  if (idx_d >= 0.0 && idx_d < static_cast<double>(n_cats)) {
    const int32_t idx = static_cast<int32_t>(idx_d);
    if (idx < static_cast<int32_t>(kRangerMissingBin) && cats[idx] == rounded) {
      return static_cast<uint8_t>(idx);
    }
  }
  int32_t lo = 0;
  int32_t hi = n_cats;
  while (lo < hi) {
    const int32_t mid = lo + ((hi - lo) >> 1);
    if (cats[mid] < rounded) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  if (lo < n_cats && lo < static_cast<int32_t>(kRangerMissingBin) && cats[lo] == rounded) {
    return static_cast<uint8_t>(lo);
  }
  return kRangerMissingBin;
}

inline bool CatBitsetTest(const uint64_t* words, uint8_t b) {
  return ((words[b >> 6] >> (b & 63)) & 1ULL) != 0ULL;
}

inline void CatBitsetSet(uint64_t* words, uint8_t b) {
  words[b >> 6] |= (1ULL << (b & 63));
}

}  // namespace

namespace ranger_detail {

BinnedRangerData BinRangerFeatures(const RangerFitInput& input, int32_t max_bin, int32_t n_threads,
                                   const uint8_t* fit_rows) {
  BinnedRangerData out;
  out.n_rows = input.n_rows;
  out.n_features = input.n_features;
  out.bins.resize(static_cast<size_t>(input.n_features) * static_cast<size_t>(input.n_rows), 0u);
  out.num_bins.assign(static_cast<size_t>(input.n_features), 1);
  out.is_categorical.assign(static_cast<size_t>(input.n_features), 0u);
  if (input.is_categorical != nullptr) {
    std::memcpy(out.is_categorical.data(), input.is_categorical, static_cast<size_t>(input.n_features));
  }
  const int32_t eff_max_bin = std::max(2, std::min(max_bin, 254));
  std::vector<std::vector<double>> per_feat_bounds(static_cast<size_t>(input.n_features));

  #pragma omp parallel for num_threads(n_threads) schedule(static)
  for (int32_t f = 0; f < input.n_features; ++f) {
    std::vector<double> vals;
    vals.reserve(static_cast<size_t>(input.n_rows));
    for (int32_t r = 0; r < input.n_rows; ++r) {
      if (fit_rows != nullptr && fit_rows[r] == 0u) continue;
      const float v = input.x[static_cast<size_t>(r) * static_cast<size_t>(input.n_features) + static_cast<size_t>(f)];
      if (std::isfinite(v)) {
        vals.push_back(out.is_categorical[static_cast<size_t>(f)] ? std::floor(static_cast<double>(v) + 0.5)
                                                                   : static_cast<double>(v));
      }
    }
    uint8_t* dst = out.bins.data() + static_cast<size_t>(f) * static_cast<size_t>(input.n_rows);
    if (vals.empty()) {
      std::fill(dst, dst + input.n_rows, kRangerMissingBin);
      out.num_bins[static_cast<size_t>(f)] = 1;
      continue;
    }
    std::sort(vals.begin(), vals.end());
    if (out.is_categorical[static_cast<size_t>(f)]) {
      vals.erase(std::unique(vals.begin(), vals.end()), vals.end());
      if (static_cast<int32_t>(vals.size()) > eff_max_bin) {
        vals.resize(static_cast<size_t>(eff_max_bin));
      }
      per_feat_bounds[static_cast<size_t>(f)] = vals;
      out.num_bins[static_cast<size_t>(f)] = static_cast<int32_t>(vals.size());
      for (int32_t r = 0; r < input.n_rows; ++r) {
        const float v = input.x[static_cast<size_t>(r) * static_cast<size_t>(input.n_features) + static_cast<size_t>(f)];
        dst[r] = LookupCatBin(static_cast<double>(v), vals.data(), static_cast<int32_t>(vals.size()));
      }
    } else {
      std::vector<double> uniq = vals;
      uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
      std::vector<double> bounds;
      if (uniq.size() <= 1) {
        // Constant feature.
      } else if (static_cast<int32_t>(uniq.size()) <= eff_max_bin) {
        bounds.reserve(uniq.size() - 1);
        for (size_t i = 0; i + 1 < uniq.size(); ++i) {
          bounds.push_back(0.5 * (uniq[i] + uniq[i + 1]));
        }
      } else if (HasHeavyValue(vals, uniq, eff_max_bin)) {
        bounds = BoundsAroundHeavyValues(vals, uniq, eff_max_bin);
      } else {
        bounds.reserve(static_cast<size_t>(eff_max_bin - 1));
        const size_t nv = vals.size();
        for (int32_t b = 1; b < eff_max_bin; ++b) {
          const size_t idx = (static_cast<size_t>(b) * nv) / static_cast<size_t>(eff_max_bin);
          const double cand = vals[std::min(idx, nv - 1)];
          if (bounds.empty() || cand > bounds.back()) {
            bounds.push_back(cand);
          }
        }
      }
      per_feat_bounds[static_cast<size_t>(f)] = bounds;
      out.num_bins[static_cast<size_t>(f)] = static_cast<int32_t>(bounds.size()) + 1;
      for (int32_t r = 0; r < input.n_rows; ++r) {
        const float v = input.x[static_cast<size_t>(r) * static_cast<size_t>(input.n_features) + static_cast<size_t>(f)];
        dst[r] = LookupNumBin(static_cast<double>(v), bounds.data(), static_cast<int32_t>(bounds.size()));
      }
    }
  }

  out.bin_offsets.assign(static_cast<size_t>(input.n_features) + 1, 0);
  for (int32_t f = 0; f < input.n_features; ++f) {
    out.bin_offsets[static_cast<size_t>(f) + 1] =
        out.bin_offsets[static_cast<size_t>(f)] + static_cast<int32_t>(per_feat_bounds[static_cast<size_t>(f)].size());
  }
  out.bin_bounds.reserve(static_cast<size_t>(out.bin_offsets.back()));
  for (int32_t f = 0; f < input.n_features; ++f) {
    out.bin_bounds.insert(out.bin_bounds.end(),
                          per_feat_bounds[static_cast<size_t>(f)].begin(),
                          per_feat_bounds[static_cast<size_t>(f)].end());
  }
  return out;
}

void ComputeBinValueRanges(const RangerFitInput& input, int32_t n_threads, const uint8_t* fit_rows,
                           BinnedRangerData* binned) {
  const size_t n = static_cast<size_t>(input.n_rows);
  const size_t p = static_cast<size_t>(input.n_features);
  std::vector<int32_t>& offsets = binned->value_offsets;
  offsets.assign(p + 1, 0);
  for (size_t f = 0; f < p; ++f) offsets[f + 1] = offsets[f] + binned->num_bins[f];
  binned->value_lo.assign(static_cast<size_t>(offsets[p]), std::numeric_limits<float>::infinity());
  binned->value_hi.assign(static_cast<size_t>(offsets[p]), -std::numeric_limits<float>::infinity());
  #pragma omp parallel for num_threads(n_threads) schedule(static)
  for (int32_t f = 0; f < input.n_features; ++f) {
    const size_t sf = static_cast<size_t>(f);
    float* lo = binned->value_lo.data() + offsets[sf];
    float* hi = binned->value_hi.data() + offsets[sf];
    for (size_t r = 0; r < n; ++r) {
      const uint8_t b = binned->bins[sf * n + r];
      if (b == kRangerMissingBin || (fit_rows != nullptr && fit_rows[r] == 0u)) continue;
      const float v = input.x[r * p + sf];
      lo[b] = std::min(lo[b], v);
      hi[b] = std::max(hi[b], v);
    }
  }
}

bool CanDraw(const RangerFitInput& input, const RangerParams& params, int32_t row) {
  if (input.case_weights != nullptr && !(input.case_weights[row] > 0.0f)) return false;
  if (!std::isfinite(input.y[row])) return false;
  if (params.sklearn_rules == 0 || input.class_weights == nullptr || params.task_type == kRangerTaskRegression) {
    return true;
  }
  const int32_t c = static_cast<int32_t>(input.y[row]);
  return c >= 0 && c < input.num_classes && input.class_weights[c] > 0.0;
}

BinnedRangerData BinForForest(const RangerFitInput& input, const RangerParams& params, int32_t n_threads) {
  if (params.sklearn_rules == 0) return BinRangerFeatures(input, params.max_bin, n_threads);
  std::vector<uint8_t> fit_rows(static_cast<size_t>(input.n_rows));
  for (int32_t r = 0; r < input.n_rows; ++r) fit_rows[static_cast<size_t>(r)] = CanDraw(input, params, r) ? 1u : 0u;
  BinnedRangerData binned = BinRangerFeatures(input, params.max_bin, n_threads, fit_rows.data());
  ComputeBinValueRanges(input, n_threads, fit_rows.data(), &binned);
  return binned;
}

// Deterministic per-tree row sampling supporting replace=True/False, case_weights,
// per_class_sample_frac, and holdout mode (case_weights == 0 held out as OOB).
void SampleTreeRows(const RangerFitInput& input,
                    const RangerParams& params,
                    int32_t tree_id,
                    std::vector<uint16_t>* out_inbag,
                    std::vector<int32_t>* out_active_rows) {
  const int32_t n = input.n_rows;
  out_inbag->assign(static_cast<size_t>(n), 0u);
  out_active_rows->clear();

  const bool is_clf = (params.task_type != kRangerTaskRegression);
  const int32_t n_cls = is_clf ? input.num_classes : 1;
  const bool use_per_class = (is_clf && input.per_class_sample_frac != nullptr);

  auto draw_from_pool = [&](const std::vector<int32_t>& pool,
                            const std::vector<double>& pool_w,
                            int32_t k_draw,
                            uint32_t stream_tag) {
    if (pool.empty() || k_draw <= 0) return;
    const int32_t m = static_cast<int32_t>(pool.size());
    bool uniform_w = pool_w.empty();
    if (!uniform_w) {
      double first = pool_w[0];
      uniform_w = true;
      const bool relative = params.sklearn_rules != 0 || params.split_rule == kRangerSplitGeurts;
      const double tolerance = relative ? 1e-12 * first : 1e-12;
      for (double v : pool_w) {
        if (std::fabs(v - first) > tolerance) {
          uniform_w = false;
          break;
        }
      }
    }
    if (params.replace != 0) {
      if (uniform_w) {
        for (int32_t i = 0; i < k_draw; ++i) {
          const RFUint4 u = RFPhilox4x32_10(static_cast<uint32_t>(i), static_cast<uint32_t>(tree_id),
                                            stream_tag, 0xB00757A9u, params.seed, 0x517CC1B7u);
          const int32_t pick = static_cast<int32_t>(static_cast<uint64_t>(u.x) * static_cast<uint64_t>(m) >> 32);
          (*out_inbag)[static_cast<size_t>(pool[static_cast<size_t>(pick)])] += 1u;
        }
      } else {
        std::vector<double> cdf(static_cast<size_t>(m));
        double acc = 0.0;
        for (int32_t i = 0; i < m; ++i) {
          acc += pool_w[static_cast<size_t>(i)];
          cdf[static_cast<size_t>(i)] = acc;
        }
        if (!(acc > 0.0)) return;
        for (int32_t i = 0; i < k_draw; ++i) {
          const RFUint4 u = RFPhilox4x32_10(static_cast<uint32_t>(i), static_cast<uint32_t>(tree_id),
                                            stream_tag, 0xB00757A9u, params.seed, 0x517CC1B7u);
          const double target = RFUint32ToUniform01(u.x) * acc;
          auto it = std::lower_bound(cdf.begin(), cdf.end(), target);
          int32_t pick = static_cast<int32_t>(it - cdf.begin());
          if (pick >= m) pick = m - 1;
          (*out_inbag)[static_cast<size_t>(pool[static_cast<size_t>(pick)])] += 1u;
        }
      }
    } else {
      const int32_t k_eff = std::min(k_draw, m);
      if (k_eff >= m) {
        for (int32_t idx : pool) (*out_inbag)[static_cast<size_t>(idx)] = 1u;
      } else if (uniform_w) {
        // Partial Fisher-Yates using Philox.
        std::vector<int32_t> tmp = pool;
        for (int32_t i = 0; i < k_eff; ++i) {
          const RFUint4 u = RFPhilox4x32_10(static_cast<uint32_t>(i), static_cast<uint32_t>(tree_id),
                                            stream_tag, 0x50B5A11u, params.seed, 0x9E3779B9u);
          const int32_t j = i + static_cast<int32_t>(static_cast<uint64_t>(u.x) * static_cast<uint64_t>(m - i) >> 32);
          std::swap(tmp[static_cast<size_t>(i)], tmp[static_cast<size_t>(j)]);
          (*out_inbag)[static_cast<size_t>(tmp[static_cast<size_t>(i)])] = 1u;
        }
      } else {
        // Weighted without-replacement sampling via Efraimidis-Spirakis keys: log(u) / w.
        std::vector<std::pair<double, int32_t>> keys;
        keys.reserve(static_cast<size_t>(m));
        for (int32_t i = 0; i < m; ++i) {
          const RFUint4 u = RFPhilox4x32_10(static_cast<uint32_t>(i), static_cast<uint32_t>(tree_id),
                                            stream_tag, 0x50B5A11u, params.seed, 0x9E3779B9u);
          const double uv = RFUint32ToUniform01(u.x);
          const double key = std::log(uv) / std::max(pool_w[static_cast<size_t>(i)], 1e-30);
          keys.emplace_back(key, pool[static_cast<size_t>(i)]);
        }
        std::nth_element(keys.begin(), keys.begin() + k_eff, keys.end(),
                         [](const auto& a, const auto& b) {
                           return a.first > b.first || (a.first == b.first && a.second < b.second);
                         });
        for (int32_t i = 0; i < k_eff; ++i) {
          (*out_inbag)[static_cast<size_t>(keys[static_cast<size_t>(i)].second)] = 1u;
        }
      }
    }
  };

  if (use_per_class) {
    std::vector<std::vector<int32_t>> cls_pool(static_cast<size_t>(n_cls));
    std::vector<std::vector<double>> cls_w(static_cast<size_t>(n_cls));
    for (int32_t r = 0; r < n; ++r) {
      const double w = (input.case_weights != nullptr) ? static_cast<double>(input.case_weights[r]) : 1.0;
      if (!CanDraw(input, params, r)) continue;
      const int32_t c = static_cast<int32_t>(input.y[r]);
      if (c >= 0 && c < n_cls) {
        cls_pool[static_cast<size_t>(c)].push_back(r);
        if (input.case_weights != nullptr) cls_w[static_cast<size_t>(c)].push_back(w);
      }
    }
    for (int32_t c = 0; c < n_cls; ++c) {
      const double frac = input.per_class_sample_frac[c];
      const int32_t k = std::max<int32_t>(
          1, static_cast<int32_t>(std::floor(frac * static_cast<double>(cls_pool[static_cast<size_t>(c)].size()) + 0.5)));
      draw_from_pool(cls_pool[static_cast<size_t>(c)], cls_w[static_cast<size_t>(c)], k, static_cast<uint32_t>(c + 1));
    }
  } else {
    std::vector<int32_t> pool;
    std::vector<double> pool_w;
    pool.reserve(static_cast<size_t>(n));
    if (input.case_weights != nullptr) pool_w.reserve(static_cast<size_t>(n));
    for (int32_t r = 0; r < n; ++r) {
      const double w = (input.case_weights != nullptr) ? static_cast<double>(input.case_weights[r]) : 1.0;
      if (!CanDraw(input, params, r)) continue;
      pool.push_back(r);
      if (input.case_weights != nullptr) pool_w.push_back(w);
    }
    const int32_t k = std::max<int32_t>(
        1, static_cast<int32_t>(std::floor(params.sample_fraction * static_cast<double>(pool.size()) + 0.5)));
    draw_from_pool(pool, pool_w, k, 0u);
  }

  out_active_rows->reserve(static_cast<size_t>(n));
  for (int32_t r = 0; r < n; ++r) {
    if ((*out_inbag)[static_cast<size_t>(r)] > 0u) {
      out_active_rows->push_back(r);
    }
  }
}

void SampleCandidateFeatures(const RangerFitInput& input,
                             const RangerParams& params,
                             int32_t tree_id,
                             uint64_t node_key,
                             int32_t mtry,
                             bool air_mode,
                             const std::vector<uint8_t>& always_mask,
                             const std::vector<int32_t>& always_list,
                             const std::vector<int32_t>& non_always_pool,
                             std::vector<int32_t>* out_cands,
                             int32_t skip) {
  out_cands->clear();
  const int32_t P = input.n_features;
  // Always include always_split_variables (and their shadow copies in AIR mode).
  if (skip == 0) {
    for (int32_t f : always_list) {
      out_cands->push_back(f);
      if (air_mode) out_cands->push_back(f + P);
    }
  }
  const int32_t pool_n = static_cast<int32_t>(non_always_pool.size());
  if (pool_n <= 0 || mtry <= 0) return;

  const double* sw = nullptr;
  if (input.split_select_weights != nullptr) {
    sw = input.split_select_weights_per_tree
             ? (input.split_select_weights + static_cast<size_t>(tree_id) * static_cast<size_t>(P))
             : input.split_select_weights;
  }

  const int32_t total_pool = air_mode ? (2 * pool_n) : pool_n;
  if (skip >= total_pool) return;
  const int32_t k_draw = std::min(mtry, total_pool - skip);

  if (sw == nullptr) {
    if (k_draw >= total_pool) {
      for (int32_t f : non_always_pool) {
        out_cands->push_back(f);
        if (air_mode) out_cands->push_back(f + P);
      }
    } else {
      // Uniform zero-allocation selection without replacement via GeurtsFeature
      // (exact Fisher-Yates for <= 32 features; 12-round Feistel + random rotation above 32).
      const int32_t bits = RFComputeFeistelBits(total_pool);
      const uint64_t draw_key =
          params.sklearn_rules != 0
              ? node_key
              : GeurtsMix(GeurtsRootKey(params.seed, tree_id) ^
                          ((node_key + 1ull) * 0x9FB21C651E98DF25ull));
      for (int32_t k = skip; k < skip + k_draw; ++k) {
        const int32_t slot = GeurtsFeature(draw_key, k, total_pool, bits);
        if (slot < pool_n) {
          out_cands->push_back(non_always_pool[static_cast<size_t>(slot)]);
        } else {
          out_cands->push_back(non_always_pool[static_cast<size_t>(slot - pool_n)] + P);
        }
      }
    }
  } else {
    // Weighted sampling without replacement via Efraimidis-Spirakis (excludes zero-weight features).
    std::vector<std::pair<double, int32_t>> keys;
    keys.reserve(static_cast<size_t>(total_pool));
    for (int32_t i = 0; i < total_pool; ++i) {
      const int32_t feat_id = (i < pool_n) ? non_always_pool[static_cast<size_t>(i)]
                                           : (non_always_pool[static_cast<size_t>(i - pool_n)] + P);
      const int32_t real_f = (feat_id >= P) ? (feat_id - P) : feat_id;
      const double w = sw[real_f];
      if (!(w > 0.0)) continue;
      double u;
      if (params.sklearn_rules != 0) {
        u = GeurtsUniform(node_key, feat_id);
      } else {
        u = RFUint32ToUniform01(RFPhilox4x32_10(static_cast<uint32_t>(feat_id), static_cast<uint32_t>(node_key),
                                                static_cast<uint32_t>(tree_id), 0x71E1D5u, params.seed, 0xC2B2AE35u).x);
      }
      keys.emplace_back(std::log(u) / w, feat_id);
    }
    if (params.sklearn_rules != 0) {
      std::sort(keys.begin(), keys.end(),
                [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
      for (int32_t k = skip; k < std::min<int32_t>(skip + k_draw, static_cast<int32_t>(keys.size())); ++k) {
        out_cands->push_back(keys[static_cast<size_t>(k)].second);
      }
      return;
    }
    const int32_t k_eff = std::min<int32_t>(k_draw, static_cast<int32_t>(keys.size()));
    if (k_eff > 0) {
      std::nth_element(keys.begin(), keys.begin() + k_eff, keys.end(),
                       [](const auto& a, const auto& b) { return a.first > b.first; });
      for (int32_t i = 0; i < k_eff; ++i) {
        out_cands->push_back(keys[static_cast<size_t>(i)].second);
      }
    }
  }
  (void)always_mask;
}

RangerParams ResolveRangerParams(const RangerFitInput& input, const RangerParams& params) {
  if (input.sample_weights != nullptr) {
    Log::Fatal("FitRangerForest: sample_weights need split_rule=geurts.");
  }
  if (params.sklearn_rules == 0) {
    if (params.min_bucket > 1 || params.min_weight_fraction != 0.0 || params.num_draws != 0) {
      Log::Fatal("FitRangerForest: min_bucket, min_weight_fraction and num_draws need sklearn_rules or split_rule=geurts.");
    }
    return params;
  }
  if (params.sklearn_rules != 0 && input.per_class_sample_frac != nullptr) {
    Log::Fatal("FitRangerForest: a sample fraction per class cannot be combined with sklearn_rules.");
  }
  if (!(params.min_weight_fraction >= 0.0 && params.min_weight_fraction <= 0.5)) {
    Log::Fatal("min_weight_fraction must be in [0, 0.5], got %g.", params.min_weight_fraction);
  }
  if (params.num_draws > 0 && params.replace == 0) Log::Fatal("num_draws needs sampling with replacement.");
  RangerParams out = params;
  double pool = 0.0;
  for (int32_t r = 0; r < input.n_rows; ++r) {
    pool += CanDraw(input, params, r) ? 1.0 : 0.0;
  }
  if (pool == 0.0) Log::Fatal("FitRangerForest: no training row has a positive weight and a finite target.");
  if (params.replace != 0) {
    const double draws = params.num_draws > 0 ? static_cast<double>(params.num_draws)
                                              : std::max(1.0, std::floor(params.sample_fraction * pool + 1e-9));
    out.sample_fraction = draws / pool;
    // The in-bag count of a row has 16 bits.
    double sum = 0.0;
    double largest = 0.0;
    for (int32_t r = 0; r < input.n_rows; ++r) {
      if (!CanDraw(input, params, r)) continue;
      const double w = input.case_weights == nullptr ? 1.0 : static_cast<double>(input.case_weights[r]);
      sum += w;
      largest = std::max(largest, w);
    }
    if (draws * (largest / sum) > 60000.0) {
      Log::Fatal("FitRangerForest: a single row would be drawn about %.0f times per tree; the limit is 60000.",
                 draws * (largest / sum));
    }
  }
  return out;
}

void AverageTreeImportances(const std::vector<std::vector<double>>& tree_importance, std::vector<double>* normalized) {
  std::fill(normalized->begin(), normalized->end(), 0.0);
  double total = 0.0;
  for (const auto& tree : tree_importance) {
    double tree_total = 0.0;
    for (const double v : tree) tree_total += v;
    if (!(tree_total > 0.0)) continue;
    for (size_t f = 0; f < tree.size(); ++f) (*normalized)[f] += tree[f] / tree_total;
  }
  for (const double v : *normalized) total += v;
  if (total > 0.0) {
    for (double& v : *normalized) v /= total;
  }
}

}  // namespace ranger_detail

namespace {

using ranger_detail::AverageTreeImportances;
using ranger_detail::BinnedRangerData;
using ranger_detail::BinForForest;
using ranger_detail::ComputeOOBAndPermImportance;
using ranger_detail::kMaxDepthCap;
using ranger_detail::ResolveRangerParams;
using ranger_detail::SampleCandidateFeatures;
using ranger_detail::SampleTreeRows;

struct NodeSplitResult {
  double score = -1e300;
  double imp_gain = 0.0;
  int32_t feat_id = -1;     // in [0, 2P) when AIR enabled
  uint8_t bin_thr = 0u;
  uint8_t next_bin = kRangerMissingBin;  // next occupied bin of the node, or missing
  uint8_t default_left = 1u;
  uint8_t is_cat = 0u;
  uint8_t child_const = 0u;  // bit 0: feat_id constant in left child; bit 1: in right child
  uint64_t cat_mask[4] = {0, 0, 0, 0};
};

// Traverse a single tree for one pre-binned row (or raw float row), returning terminal node ID.
inline int32_t TraverseTreeBinned(const RangerTree& tree,
                                  const BinnedRangerData& binned,
                                  int32_t row,
                                  int32_t perm_feat,
                                  int32_t perm_src_row) {
  int32_t nid = 0;
  while (tree.left_child[static_cast<size_t>(nid)] >= 0) {
    const int32_t f = tree.split_feature[static_cast<size_t>(nid)];
    const int32_t src_r = (f == perm_feat) ? perm_src_row : row;
    const uint8_t b = binned.bins[static_cast<size_t>(f) * static_cast<size_t>(binned.n_rows) + static_cast<size_t>(src_r)];
    bool go_left = false;
    if (b == kRangerMissingBin) {
      go_left = (tree.default_left[static_cast<size_t>(nid)] != 0u);
    } else if (tree.is_cat_split[static_cast<size_t>(nid)] != 0u) {
      const uint64_t* mask = tree.cat_bitsets.data() + tree.cat_mask_offset[static_cast<size_t>(nid)];
      go_left = CatBitsetTest(mask, b);
    } else {
      go_left = (b <= tree.split_bin[static_cast<size_t>(nid)]);
    }
    nid = go_left ? tree.left_child[static_cast<size_t>(nid)] : tree.right_child[static_cast<size_t>(nid)];
  }
  return nid;
}

inline int32_t TraverseTreeRaw(const RangerTree& tree,
                               const RangerForestModel& model,
                               const float* x_row,
                               int32_t perm_feat = -1,
                               const float* perm_row = nullptr,
                               const uint8_t* row_cat_bins = nullptr) {
  const int32_t* left_child = tree.left_child.data();
  const int32_t* right_child = tree.right_child.data();
  const int32_t* split_feature = tree.split_feature.data();
  const double* split_threshold = tree.split_threshold.data();
  const uint8_t* split_bin = tree.split_bin.data();
  const uint8_t* default_left = tree.default_left.data();
  const uint8_t* is_cat_split = tree.is_cat_split.data();
  const uint8_t* feat_is_cat = model.is_categorical.data();
  const int32_t* bin_offsets = model.bin_offsets.data();
  const double* bin_bounds = model.bin_bounds.data();
  int32_t nid = 0;
  while (left_child[nid] >= 0) {
    const int32_t f = split_feature[nid];
    bool go_left = false;
    if (is_cat_split[nid] != 0u || feat_is_cat[f] != 0u) {
      uint8_t b;
      if (row_cat_bins != nullptr && feat_is_cat[f] != 0u && f != perm_feat) {
        b = row_cat_bins[f];
      } else {
        const float val = (f == perm_feat) ? perm_row[f] : x_row[f];
        const int32_t off = bin_offsets[f];
        const int32_t n_cats = bin_offsets[f + 1] - off;
        b = LookupCatBin(static_cast<double>(val), bin_bounds + off, n_cats);
      }
      if (b == kRangerMissingBin) {
        go_left = (default_left[nid] != 0u);
      } else if (is_cat_split[nid] != 0u) {
        const uint64_t* mask = tree.cat_bitsets.data() + tree.cat_mask_offset[static_cast<size_t>(nid)];
        go_left = CatBitsetTest(mask, b);
      } else {
        go_left = (b <= split_bin[nid]);
      }
    } else {
      const float val = (f == perm_feat) ? perm_row[f] : x_row[f];
      if (!std::isfinite(val)) {
        go_left = (default_left[nid] != 0u);
      } else {
        go_left = (static_cast<double>(val) <= split_threshold[nid]);
      }
    }
    nid = go_left ? left_child[nid] : right_child[nid];
  }
  return nid;
}

inline std::vector<int32_t> CollectPrecomputeCatFeats(const RangerForestModel& model, int32_t n_trees) {
  std::vector<int32_t> cat_feats;
  for (int32_t f = 0; f < model.n_features; ++f) {
    if (model.is_categorical[static_cast<size_t>(f)] != 0u) {
      cat_feats.push_back(f);
    }
  }
  // Precompute per-row category bins only when amortized across trees (avoid scanning huge feature sets for 1 tree).
  if (cat_feats.size() > static_cast<size_t>(n_trees) * 2u) {
    cat_feats.clear();
  }
  return cat_feats;
}

inline int32_t CurrentOmpNumThreads() {
#ifdef _OPENMP
  return omp_get_num_threads();
#else
  return 1;
#endif
}

// Non-zero subnormal-magnitude thresholds (0 < |t| < FLT_MIN) could be flushed under x86 FTZ/DAZ
// modes if converted to float32, so trees containing them retain exact double comparison.
inline bool IsSubnormalFloatThreshold(double t) {
  return t != 0.0 && std::fabs(t) < static_cast<double>(std::numeric_limits<float>::min());
}

// Exact float threshold t_f for normal-range doubles (t == 0, |t| >= FLT_MIN, +-inf, or NaN)
// such that for every finite float v, (v <= t_f) is equivalent to (static_cast<double>(v) <= t).
inline float DoubleThresholdToFloatFloor(double t) {
  if (std::isnan(t)) return std::numeric_limits<float>::quiet_NaN();
  if (t >= static_cast<double>(std::numeric_limits<float>::max())) {
    return std::numeric_limits<float>::infinity();
  }
  if (t < static_cast<double>(-std::numeric_limits<float>::max())) {
    return -std::numeric_limits<float>::infinity();
  }
  if (t == 0.0) return 0.0f;
  float f = static_cast<float>(t);
  if (static_cast<double>(f) > t) {
    // |t| >= FLT_MIN guarantees f is a normal float, so stepping 1 ULP toward -inf is exact and O(1).
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(uint32_t));
    bits = (f > 0.0f) ? (bits - 1u) : (bits + 1u);
    std::memcpy(&f, &bits, sizeof(float));
  }
  return f;
}

// Strict-aliasing-safe IEEE-754 finite check over a contiguous float buffer.
inline bool IsAllFinite(const float* data, size_t count) {
  uint32_t non_finite = 0u;
  for (size_t i = 0; i < count; ++i) {
    uint32_t bits = 0u;
    std::memcpy(&bits, data + i, sizeof(uint32_t));
    non_finite |= ((bits & 0x7F800000u) == 0x7F800000u) ? 1u : 0u;
  }
  return non_finite == 0u;
}

constexpr uint32_t kCompactImpureLeaf = 0xFFFFFFFFu;
constexpr uint32_t kCatFeatFlag = 1u << 29;
constexpr uint32_t kCatBitsetFlag = 1u << 30;
constexpr uint32_t kDefaultLeftFlag = 1u << 31;
constexpr uint32_t kCatFeatMask = (1u << 29) - 1u;
constexpr uint32_t kNumFeatMask = 0x7FFFFFFFu;

// 16-byte cache-packed node for purely numeric trees (4 nodes per 64-byte cache line).
struct alignas(16) CompactNumNode {
  int32_t left;   // >= 0: left child compact index; < 0: leaf (-(impure_idx + 1) or -1)
  int32_t right;  // internal: right child compact index; leaf: original node_id in RangerTree
  union {
    struct {
      uint32_t feat_dl;  // internal: feature | (default_left << 31);
                         // leaf (prob): pure class id or kCompactImpureLeaf;
                         // leaf (hard-vote cls): winning class id
      float threshold;   // internal: DoubleThresholdToFloatFloor(split_threshold)
    } split;
    double leaf_val;     // leaf (regression): node_values[orig_nid]
  };
};
static_assert(sizeof(CompactNumNode) == 16, "CompactNumNode must be 16 bytes");

// 16-byte cache-packed node for trees containing at least one categorical split.
struct alignas(16) CompactCatNode {
  int32_t left;         // >= 0: left child compact index; < 0: leaf (-(leaf_idx + 1) or -1)
  int32_t right;        // internal: right child compact index; leaf: original node_id in RangerTree
  uint32_t feat_flags;  // internal: feature | kCatFeatFlag | kCatBitsetFlag | kDefaultLeftFlag;
                        // leaf (prob): pure class id or kCompactImpureLeaf;
                        // leaf (hard-vote cls): winning class id
  union {
    float threshold;       // numeric split
    uint32_t split_bin;    // ignore-mode categorical split
    int32_t cat_mask_off;  // bitset categorical split offset into RangerTree::cat_bitsets
  } aux;
};
static_assert(sizeof(CompactCatNode) == 16, "CompactCatNode must be 16 bytes");

struct CompactTree {
  bool use_fallback = false;
  bool has_cat = false;
  std::vector<CompactNumNode> num_nodes;
  std::vector<CompactCatNode> cat_nodes;
  // For probability tasks: C doubles per impure leaf.
  // For regression categorical trees: 1 double per leaf.
  std::vector<double> leaf_values;
};

}  // namespace

struct RangerPredictCache {
  int32_t n_features = 0;
  int32_t num_classes = 1;
  int32_t task_type = kRangerTaskRegression;
  bool any_cat = false;
  std::vector<int32_t> cat_feats;         // sorted categorical feature indices (when precomputing)
  std::vector<int32_t> feat_to_cat_slot;  // size n_features: -1 or compact slot in [0, cat_feats.size())
  std::vector<CompactTree> trees;
};

RangerPredictCacheSlot::~RangerPredictCacheSlot() = default;
RangerCUDAPredictCacheSlot::~RangerCUDAPredictCacheSlot() = default;

namespace {

// Determine whether a probability leaf is pure (exactly one class == 1.0, all others +0.0).
inline bool IsPureProbLeaf(const double* vals, int32_t C, uint32_t* out_pure_c) {
  int32_t found = -1;
  for (int32_t c = 0; c < C; ++c) {
    const double v = vals[c];
    if (v == 1.0) {
      if (found >= 0) return false;
      found = c;
    } else if (v == 0.0 && !std::signbit(v)) {
      continue;
    } else {
      return false;
    }
  }
  if (found < 0) return false;
  *out_pure_c = static_cast<uint32_t>(found);
  return true;
}

inline uint32_t HardVoteBestClass(const double* vals, int32_t C) {
  int32_t best_c = 0;
  double best_p = -1.0;
  for (int32_t c = 0; c < C; ++c) {
    const double p = vals[c];
    if (p > best_p) {
      best_p = p;
      best_c = c;
    }
  }
  return static_cast<uint32_t>(best_c);
}

// Build a cache-oblivious (Top-K BFS + DFS subtrees) 16-byte compact tree.
// Top 9 levels (<= 511 nodes = 8 KB) stay resident in L1d; deeper DFS subtrees pack
// consecutive parent-child steps 4 nodes per 64-byte cache line.
void BuildCompactTree(const RangerTree& tree,
                      const RangerForestModel& model,
                      CompactTree* out) {
  const int32_t nn = static_cast<int32_t>(tree.left_child.size());
  if (nn <= 0 || model.n_features <= 0) {
    out->use_fallback = true;
    return;
  }
  const int32_t C = model.num_classes;
  const bool is_reg = (model.params.task_type == kRangerTaskRegression);
  const bool is_prob = (model.params.task_type == kRangerTaskProbability);
  const uint8_t* feat_is_cat = model.is_categorical.data();
  const bool has_feat_cat_arr = (static_cast<int32_t>(model.is_categorical.size()) == model.n_features);

  // Detect whether any reachable internal node uses a categorical split or feature.
  constexpr int32_t kBfsDepth = 9;
  std::vector<int32_t> order;
  order.reserve(static_cast<size_t>(nn));
  std::vector<int32_t> orig_to_new(static_cast<size_t>(nn), -1);
  std::vector<std::pair<int32_t, int32_t>> bfs_q;
  bfs_q.reserve(1024);
  std::vector<int32_t> frontier;
  frontier.reserve(512);

  bfs_q.emplace_back(0, 0);
  size_t q_head = 0;
  while (q_head < bfs_q.size()) {
    const int32_t u = bfs_q[q_head].first;
    const int32_t d = bfs_q[q_head].second;
    ++q_head;
    if (u < 0 || u >= nn || orig_to_new[static_cast<size_t>(u)] != -1) continue;
    if (d < kBfsDepth) {
      orig_to_new[static_cast<size_t>(u)] = static_cast<int32_t>(order.size());
      order.push_back(u);
      const int32_t lc = tree.left_child[static_cast<size_t>(u)];
      if (lc >= 0) {
        const int32_t rc = tree.right_child[static_cast<size_t>(u)];
        bfs_q.emplace_back(lc, d + 1);
        bfs_q.emplace_back(rc, d + 1);
      }
    } else {
      frontier.push_back(u);
    }
  }

  std::vector<int32_t> dfs_stack;
  dfs_stack.reserve(256);
  for (int32_t f_root : frontier) {
    dfs_stack.clear();
    dfs_stack.push_back(f_root);
    while (!dfs_stack.empty()) {
      const int32_t u = dfs_stack.back();
      dfs_stack.pop_back();
      if (u < 0 || u >= nn || orig_to_new[static_cast<size_t>(u)] != -1) continue;
      orig_to_new[static_cast<size_t>(u)] = static_cast<int32_t>(order.size());
      order.push_back(u);
      const int32_t lc = tree.left_child[static_cast<size_t>(u)];
      if (lc >= 0) {
        const int32_t rc = tree.right_child[static_cast<size_t>(u)];
        dfs_stack.push_back(rc);
        dfs_stack.push_back(lc);
      }
    }
  }

  const size_t n_reach = order.size();
  bool has_cat = false;
  for (size_t idx = 0; idx < n_reach; ++idx) {
    const int32_t u = order[idx];
    if (tree.left_child[static_cast<size_t>(u)] < 0) continue;
    const int32_t f = tree.split_feature[static_cast<size_t>(u)];
    if (f < 0 || f >= model.n_features) {
      out->use_fallback = true;
      return;
    }
    const bool node_cat = (tree.is_cat_split[static_cast<size_t>(u)] != 0u) ||
                          (has_feat_cat_arr && feat_is_cat[f] != 0u);
    if (node_cat) {
      has_cat = true;
    } else if (IsSubnormalFloatThreshold(tree.split_threshold[static_cast<size_t>(u)])) {
      out->use_fallback = true;
      return;
    }
  }

  if (has_cat && static_cast<uint32_t>(model.n_features) >= kCatFeatFlag) {
    out->use_fallback = true;
    return;
  }

  out->has_cat = has_cat;
  out->use_fallback = false;
  if (!has_cat) {
    out->num_nodes.resize(n_reach);
    int32_t impure_count = 0;
    for (size_t idx = 0; idx < n_reach; ++idx) {
      const int32_t u = order[idx];
      CompactNumNode& node = out->num_nodes[idx];
      const int32_t lc = tree.left_child[static_cast<size_t>(u)];
      if (lc >= 0) {
        const int32_t rc = tree.right_child[static_cast<size_t>(u)];
        const int32_t f = tree.split_feature[static_cast<size_t>(u)];
        const uint32_t dl = (tree.default_left[static_cast<size_t>(u)] != 0u) ? kDefaultLeftFlag : 0u;
        node.left = orig_to_new[static_cast<size_t>(lc)];
        node.right = orig_to_new[static_cast<size_t>(rc)];
        node.split.feat_dl = static_cast<uint32_t>(f) | dl;
        node.split.threshold = DoubleThresholdToFloatFloor(tree.split_threshold[static_cast<size_t>(u)]);
      } else {
        node.right = u;
        if (is_reg) {
          node.left = -1;
          node.leaf_val = tree.node_values[static_cast<size_t>(u)];
        } else if (is_prob) {
          const double* vals = tree.node_values.data() + static_cast<size_t>(u) * static_cast<size_t>(C);
          uint32_t pure_c = 0u;
          if (IsPureProbLeaf(vals, C, &pure_c)) {
            node.left = -1;
            node.split.feat_dl = pure_c;
            node.split.threshold = 0.0f;
          } else {
            node.left = -(impure_count + 1);
            node.split.feat_dl = kCompactImpureLeaf;
            node.split.threshold = 0.0f;
            out->leaf_values.insert(out->leaf_values.end(), vals, vals + C);
            ++impure_count;
          }
        } else {
          const double* vals = tree.node_values.data() + static_cast<size_t>(u) * static_cast<size_t>(C);
          node.left = -1;
          node.split.feat_dl = HardVoteBestClass(vals, C);
          node.split.threshold = 0.0f;
        }
      }
    }
  } else {
    out->cat_nodes.resize(n_reach);
    int32_t leaf_val_count = 0;
    for (size_t idx = 0; idx < n_reach; ++idx) {
      const int32_t u = order[idx];
      CompactCatNode& node = out->cat_nodes[idx];
      const int32_t lc = tree.left_child[static_cast<size_t>(u)];
      if (lc >= 0) {
        const int32_t rc = tree.right_child[static_cast<size_t>(u)];
        const int32_t f = tree.split_feature[static_cast<size_t>(u)];
        const bool is_f_cat = has_feat_cat_arr && (feat_is_cat[f] != 0u);
        const bool is_bitset = (tree.is_cat_split[static_cast<size_t>(u)] != 0u);
        const uint32_t dl = (tree.default_left[static_cast<size_t>(u)] != 0u) ? kDefaultLeftFlag : 0u;
        node.left = orig_to_new[static_cast<size_t>(lc)];
        node.right = orig_to_new[static_cast<size_t>(rc)];
        node.feat_flags = static_cast<uint32_t>(f) |
                          (is_f_cat ? kCatFeatFlag : 0u) |
                          (is_bitset ? kCatBitsetFlag : 0u) | dl;
        if (is_bitset) {
          node.aux.cat_mask_off = tree.cat_mask_offset[static_cast<size_t>(u)];
        } else if (is_f_cat) {
          node.aux.split_bin = static_cast<uint32_t>(tree.split_bin[static_cast<size_t>(u)]);
        } else {
          node.aux.threshold = DoubleThresholdToFloatFloor(tree.split_threshold[static_cast<size_t>(u)]);
        }
      } else {
        node.right = u;
        node.aux.split_bin = 0u;
        if (is_reg) {
          node.left = -(leaf_val_count + 1);
          node.feat_flags = 0u;
          out->leaf_values.push_back(tree.node_values[static_cast<size_t>(u)]);
          ++leaf_val_count;
        } else if (is_prob) {
          const double* vals = tree.node_values.data() + static_cast<size_t>(u) * static_cast<size_t>(C);
          uint32_t pure_c = 0u;
          if (IsPureProbLeaf(vals, C, &pure_c)) {
            node.left = -1;
            node.feat_flags = pure_c;
          } else {
            node.left = -(leaf_val_count + 1);
            node.feat_flags = kCompactImpureLeaf;
            out->leaf_values.insert(out->leaf_values.end(), vals, vals + C);
            ++leaf_val_count;
          }
        } else {
          const double* vals = tree.node_values.data() + static_cast<size_t>(u) * static_cast<size_t>(C);
          node.left = -1;
          node.feat_flags = HardVoteBestClass(vals, C);
        }
      }
    }
  }
  out->leaf_values.shrink_to_fit();
}

std::shared_ptr<const RangerPredictCache> BuildPredictCache(const RangerForestModel& model, int32_t num_threads) {
  auto cache = std::make_shared<RangerPredictCache>();
  const int32_t T = static_cast<int32_t>(model.trees.size());
  cache->n_features = model.n_features;
  cache->num_classes = model.num_classes;
  cache->task_type = model.params.task_type;
  cache->trees.resize(static_cast<size_t>(T));

  if (static_cast<int32_t>(model.is_categorical.size()) == model.n_features) {
    cache->cat_feats = CollectPrecomputeCatFeats(model, T);
    if (!cache->cat_feats.empty()) {
      cache->feat_to_cat_slot.assign(static_cast<size_t>(model.n_features), -1);
      for (size_t s = 0; s < cache->cat_feats.size(); ++s) {
        cache->feat_to_cat_slot[static_cast<size_t>(cache->cat_feats[s])] = static_cast<int32_t>(s);
      }
    }
  }

  const int32_t n_thr = std::max(1, std::min(T, (num_threads > 0) ? num_threads : OMP_NUM_THREADS()));
  if (n_thr > 1 && T > 1) {
    OMP_INIT_EX();
    #pragma omp parallel for num_threads(n_thr) schedule(dynamic, 1)
    for (int32_t t = 0; t < T; ++t) {
      OMP_LOOP_EX_BEGIN();
      BuildCompactTree(model.trees[static_cast<size_t>(t)], model, &cache->trees[static_cast<size_t>(t)]);
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
  } else {
    for (int32_t t = 0; t < T; ++t) {
      BuildCompactTree(model.trees[static_cast<size_t>(t)], model, &cache->trees[static_cast<size_t>(t)]);
    }
  }
  for (int32_t t = 0; t < T; ++t) {
    if (cache->trees[static_cast<size_t>(t)].has_cat || cache->trees[static_cast<size_t>(t)].use_fallback) {
      cache->any_cat = true;
      break;
    }
  }
  return cache;
}

const RangerPredictCache& GetOrBuildPredictCache(const RangerForestModel& model, int32_t num_threads) {
  const RangerPredictCache* p = model.predict_cache_.fast_ptr.load(std::memory_order_acquire);
  if (p == nullptr) {
    std::lock_guard<std::mutex> lock(model.predict_cache_.mu);
    p = model.predict_cache_.fast_ptr.load(std::memory_order_relaxed);
    if (p == nullptr) {
      auto built = BuildPredictCache(model, num_threads);
      p = built.get();
      model.predict_cache_.owner = std::move(built);
      model.predict_cache_.fast_ptr.store(p, std::memory_order_release);
    }
  }
  return *p;
}

// Avoid paying O(total nodes) cache construction on a cold-cache single/tiny-row prediction.
constexpr int32_t kColdCacheMinRows = 32;

const RangerPredictCache* GetPredictCacheIfWorthwhile(const RangerForestModel& model,
                                                      int32_t n_rows,
                                                      int32_t num_threads) {
  const RangerPredictCache* p = model.predict_cache_.fast_ptr.load(std::memory_order_acquire);
  if (p != nullptr) return p;
  if (n_rows < kColdCacheMinRows) return nullptr;
  return &GetOrBuildPredictCache(model, num_threads);
}

// 8-lane interleaved numeric traversal with active lane refill (keeps 8 independent pointer chains in flight).
template <bool kFiniteOnly, typename EmitLeaf>
inline void TraverseNumBlock(const CompactNumNode* __restrict nodes,
                             const float* __restrict x_block,
                             int32_t n_rows,
                             size_t stride,
                             EmitLeaf&& emit_leaf) {
  if (n_rows <= 0) return;
  const CompactNumNode root = nodes[0];
  if (root.left < 0) {
    for (int32_t r = 0; r < n_rows; ++r) {
      emit_leaf(r, root);
    }
    return;
  }

  auto step_node = [](const CompactNumNode& node, const float* __restrict row_ptr) -> int32_t {
    const int32_t f = static_cast<int32_t>(node.split.feat_dl & kNumFeatMask);
    const float val = row_ptr[f];
    if constexpr (kFiniteOnly) {
      return (val <= node.split.threshold) ? node.left : node.right;
    } else {
      const bool go_left =
          std::isfinite(val) ? (val <= node.split.threshold) : ((node.split.feat_dl & kDefaultLeftFlag) != 0u);
      return go_left ? node.left : node.right;
    }
  };

  auto finish_scalar = [&](int32_t r, const float* __restrict row_ptr, int32_t nid) {
    for (;;) {
      const CompactNumNode node = nodes[nid];
      if (node.left < 0) {
        emit_leaf(r, node);
        return;
      }
      nid = step_node(node, row_ptr);
    }
  };

  constexpr int32_t kLanes = 8;
  if (n_rows < kLanes) {
    for (int32_t r = 0; r < n_rows; ++r) {
      const float* row_ptr = x_block + static_cast<size_t>(r) * stride;
      finish_scalar(r, row_ptr, step_node(root, row_ptr));
    }
    return;
  }

  int32_t lane_row[kLanes];
  const float* lane_x[kLanes];
  int32_t lane_nid[kLanes];
  for (int32_t k = 0; k < kLanes; ++k) {
    lane_row[k] = k;
    lane_x[k] = x_block + static_cast<size_t>(k) * stride;
    lane_nid[k] = step_node(root, lane_x[k]);
  }
  int32_t next_row = kLanes;

  for (;;) {
    bool draining = false;
    for (int32_t k = 0; k < kLanes; ++k) {
      const CompactNumNode node = nodes[lane_nid[k]];
      if (node.left >= 0) {
        const int32_t nxt = step_node(node, lane_x[k]);
        lane_nid[k] = nxt;
        PREFETCH_T0(nodes + nxt);
      } else {
        emit_leaf(lane_row[k], node);
        if (next_row < n_rows) {
          const int32_t r = next_row++;
          const float* rp = x_block + static_cast<size_t>(r) * stride;
          lane_row[k] = r;
          lane_x[k] = rp;
          const int32_t nxt = step_node(root, rp);
          lane_nid[k] = nxt;
          PREFETCH_T0(nodes + nxt);
        } else {
          lane_row[k] = -1;
          draining = true;
          break;
        }
      }
    }
    if (draining) break;
  }

  for (int32_t k = 0; k < kLanes; ++k) {
    if (lane_row[k] >= 0) {
      finish_scalar(lane_row[k], lane_x[k], lane_nid[k]);
    }
  }
}

// Indexed variant of 8-lane interleaved numeric traversal (used for OOB rows of a tree).
template <bool kFiniteOnly, typename EmitLeaf>
inline void TraverseNumIndexed(const CompactNumNode* __restrict nodes,
                               const float* __restrict x_base,
                               const int32_t* __restrict row_indices,
                               int32_t n_rows,
                               size_t stride,
                               EmitLeaf&& emit_leaf) {
  if (n_rows <= 0) return;
  const CompactNumNode root = nodes[0];
  if (root.left < 0) {
    for (int32_t i = 0; i < n_rows; ++i) {
      emit_leaf(row_indices[i], root);
    }
    return;
  }

  auto step_node = [](const CompactNumNode& node, const float* __restrict row_ptr) -> int32_t {
    const int32_t f = static_cast<int32_t>(node.split.feat_dl & kNumFeatMask);
    const float val = row_ptr[f];
    if constexpr (kFiniteOnly) {
      return (val <= node.split.threshold) ? node.left : node.right;
    } else {
      const bool go_left =
          std::isfinite(val) ? (val <= node.split.threshold) : ((node.split.feat_dl & kDefaultLeftFlag) != 0u);
      return go_left ? node.left : node.right;
    }
  };

  auto finish_scalar = [&](int32_t orig_r, const float* __restrict row_ptr, int32_t nid) {
    for (;;) {
      const CompactNumNode node = nodes[nid];
      if (node.left < 0) {
        emit_leaf(orig_r, node);
        return;
      }
      nid = step_node(node, row_ptr);
    }
  };

  constexpr int32_t kLanes = 8;
  if (n_rows < kLanes) {
    for (int32_t i = 0; i < n_rows; ++i) {
      const int32_t orig_r = row_indices[i];
      const float* row_ptr = x_base + static_cast<size_t>(orig_r) * stride;
      finish_scalar(orig_r, row_ptr, step_node(root, row_ptr));
    }
    return;
  }

  int32_t lane_orig_r[kLanes];
  const float* lane_x[kLanes];
  int32_t lane_nid[kLanes];
  for (int32_t k = 0; k < kLanes; ++k) {
    const int32_t orig_r = row_indices[k];
    lane_orig_r[k] = orig_r;
    lane_x[k] = x_base + static_cast<size_t>(orig_r) * stride;
    lane_nid[k] = step_node(root, lane_x[k]);
  }
  int32_t next_i = kLanes;

  for (;;) {
    bool draining = false;
    for (int32_t k = 0; k < kLanes; ++k) {
      const CompactNumNode node = nodes[lane_nid[k]];
      if (node.left >= 0) {
        const int32_t nxt = step_node(node, lane_x[k]);
        lane_nid[k] = nxt;
        PREFETCH_T0(nodes + nxt);
      } else {
        emit_leaf(lane_orig_r[k], node);
        if (next_i < n_rows) {
          const int32_t orig_r = row_indices[next_i++];
          const float* rp = x_base + static_cast<size_t>(orig_r) * stride;
          lane_orig_r[k] = orig_r;
          lane_x[k] = rp;
          const int32_t nxt = step_node(root, rp);
          lane_nid[k] = nxt;
          PREFETCH_T0(nodes + nxt);
        } else {
          lane_orig_r[k] = -1;
          draining = true;
          break;
        }
      }
    }
    if (draining) break;
  }

  for (int32_t k = 0; k < kLanes; ++k) {
    if (lane_orig_r[k] >= 0) {
      finish_scalar(lane_orig_r[k], lane_x[k], lane_nid[k]);
    }
  }
}

// Single-row compact categorical node traversal returning compact leaf node.
inline const CompactCatNode& TraverseCatSingleRow(const CompactCatNode* __restrict nodes,
                                                  const RangerTree& raw_tree,
                                                  const RangerForestModel& model,
                                                  const int32_t* feat_to_cat_slot,
                                                  const float* __restrict x_row,
                                                  const uint8_t* __restrict row_cat_slots,
                                                  int32_t perm_feat = -1,
                                                  const float* perm_row = nullptr) {
  const int32_t* bin_offsets = model.bin_offsets.data();
  const double* bin_bounds = model.bin_bounds.data();
  const uint64_t* cat_bitsets = raw_tree.cat_bitsets.data();
  int32_t nid = 0;
  for (;;) {
    const CompactCatNode& node = nodes[nid];
    if (node.left < 0) return node;
    const uint32_t ff = node.feat_flags;
    const int32_t f = static_cast<int32_t>(ff & kCatFeatMask);
    bool go_left = false;
    if ((ff & (kCatFeatFlag | kCatBitsetFlag)) != 0u) {
      uint8_t b;
      if (row_cat_slots != nullptr && (ff & kCatFeatFlag) != 0u && f != perm_feat) {
        b = row_cat_slots[feat_to_cat_slot[f]];
      } else {
        const float val = (f == perm_feat) ? perm_row[f] : x_row[f];
        const int32_t off = bin_offsets[f];
        b = LookupCatBin(static_cast<double>(val), bin_bounds + off, bin_offsets[f + 1] - off);
      }
      if (b == kRangerMissingBin) {
        go_left = ((ff & kDefaultLeftFlag) != 0u);
      } else if ((ff & kCatBitsetFlag) != 0u) {
        go_left = CatBitsetTest(cat_bitsets + node.aux.cat_mask_off, b);
      } else {
        go_left = (b <= static_cast<uint8_t>(node.aux.split_bin));
      }
    } else {
      const float val = (f == perm_feat) ? perm_row[f] : x_row[f];
      if (!std::isfinite(val)) {
        go_left = ((ff & kDefaultLeftFlag) != 0u);
      } else {
        go_left = (val <= node.aux.threshold);
      }
    }
    nid = go_left ? node.left : node.right;
  }
}

// Single-row compact traversal (with optional feature permutation) returning original node_id.
inline int32_t TraverseCompactSingleRow(const CompactTree& ct,
                                        const RangerTree& raw_tree,
                                        const RangerForestModel& model,
                                        const RangerPredictCache& cache,
                                        const float* x_row,
                                        int32_t perm_feat = -1,
                                        const float* perm_row = nullptr,
                                        const uint8_t* row_cat_slots = nullptr) {
  if (ct.use_fallback) {
    return TraverseTreeRaw(raw_tree, model, x_row, perm_feat, perm_row, nullptr);
  }
  if (!ct.has_cat) {
    const CompactNumNode* nodes = ct.num_nodes.data();
    int32_t nid = 0;
    for (;;) {
      const CompactNumNode node = nodes[nid];
      if (node.left < 0) return node.right;
      const int32_t f = static_cast<int32_t>(node.split.feat_dl & kNumFeatMask);
      const float val = (f == perm_feat) ? perm_row[f] : x_row[f];
      const bool go_left = std::isfinite(val) ? (val <= node.split.threshold)
                                              : ((node.split.feat_dl & kDefaultLeftFlag) != 0u);
      nid = go_left ? node.left : node.right;
    }
  }
  const int32_t* slot_map = cache.feat_to_cat_slot.empty() ? nullptr : cache.feat_to_cat_slot.data();
  return TraverseCatSingleRow(ct.cat_nodes.data(), raw_tree, model, slot_map, x_row, row_cat_slots,
                              perm_feat, perm_row).right;
}

inline void FillBlockCatSlots(const RangerForestModel& model,
                              const std::vector<int32_t>& cat_feats,
                              const float* x_block,
                              int32_t n_rows,
                              size_t stride,
                              uint8_t* out_slots) {
  const int32_t* bin_offsets = model.bin_offsets.data();
  const double* bin_bounds = model.bin_bounds.data();
  const size_t K = cat_feats.size();
  for (int32_t r = 0; r < n_rows; ++r) {
    const float* x_row = x_block + static_cast<size_t>(r) * stride;
    uint8_t* dst = out_slots + static_cast<size_t>(r) * K;
    for (size_t s = 0; s < K; ++s) {
      const int32_t f = cat_feats[s];
      const int32_t off = bin_offsets[f];
      dst[s] = LookupCatBin(static_cast<double>(x_row[f]), bin_bounds + off, bin_offsets[f + 1] - off);
    }
  }
}

inline void AccumulateCatLeaf(const CompactCatNode& node,
                              const CompactTree& ct,
                              int32_t task_type,
                              int32_t C,
                              double* __restrict dst) {
  if (task_type == kRangerTaskRegression) {
    dst[0] += ct.leaf_values[static_cast<size_t>(-(node.left + 1))];
  } else if (task_type == kRangerTaskProbability) {
    if (node.feat_flags != kCompactImpureLeaf) {
      dst[node.feat_flags] += 1.0;
    } else {
      const double* lv = ct.leaf_values.data() + static_cast<size_t>(-(node.left + 1)) * static_cast<size_t>(C);
      for (int32_t c = 0; c < C; ++c) dst[c] += lv[c];
    }
  } else {
    dst[node.feat_flags] += 1.0;
  }
}

inline void AccumulateRawLeaf(const RangerTree& tree,
                              int32_t leaf,
                              int32_t task_type,
                              int32_t C,
                              double* __restrict dst) {
  if (task_type == kRangerTaskRegression) {
    dst[0] += tree.node_values[static_cast<size_t>(leaf)];
  } else if (task_type == kRangerTaskProbability) {
    const double* vals = tree.node_values.data() + static_cast<size_t>(leaf) * static_cast<size_t>(C);
    for (int32_t c = 0; c < C; ++c) dst[c] += vals[c];
  } else {
    const double* vals = tree.node_values.data() + static_cast<size_t>(leaf) * static_cast<size_t>(C);
    dst[HardVoteBestClass(vals, C)] += 1.0;
  }
}

inline bool ShouldCheckBlockFinite(int32_t n_features, int32_t n_trees) {
  return n_features <= 256 || static_cast<size_t>(n_features) <= static_cast<size_t>(n_trees) * 4u;
}

}  // namespace

void RangerForestModel::InvalidatePredictCache() const {
  {
    std::lock_guard<std::mutex> lock(predict_cache_.mu);
    predict_cache_.fast_ptr.store(nullptr, std::memory_order_release);
    predict_cache_.owner.reset();
  }
  {
    std::lock_guard<std::mutex> lock(cuda_predict_cache_.mu);
    cuda_predict_cache_.owner.reset();
  }
}

namespace ranger_detail {

// Compute OOB predictions, OOB error, and optional permutation / local importance on CPU (OpenMP).
void ComputeOOBAndPermImportance(const RangerFitInput& input,
                                 const RangerParams& params,
                                 const BinnedRangerData& binned,
                                 const std::vector<uint16_t>& inbag_all,
                                 RangerForestModel* model) {
  const int32_t n = input.n_rows;
  const int32_t P = input.n_features;
  const int32_t T = params.num_trees;
  const int32_t C = model->num_classes;
  const bool is_reg = (params.task_type == kRangerTaskRegression);
  const bool is_prob = (params.task_type == kRangerTaskProbability);
  const int32_t out_dim = is_reg ? 1 : C;
  const int32_t n_threads = (params.num_threads > 0) ? params.num_threads : OMP_NUM_THREADS();

  const bool use_raw = (params.split_rule == kRangerSplitGeurts || params.sklearn_rules != 0);
  // Build compact prediction cache only when raw traversal is actually used (avoid unused host work for binned OOB).
  const RangerPredictCache* cache_ptr = use_raw ? &GetOrBuildPredictCache(*model, n_threads) : nullptr;

  // The thresholds of geurts and sklearn_rules can lie in the gap between two bins, where rows that did not train may fall: use raw values.
  const auto find_leaf = [&](int32_t t, const RangerTree& tree, int32_t row, int32_t perm_feat, int32_t perm_src_row) {
    if (!use_raw) {
      return TraverseTreeBinned(tree, binned, row, perm_feat, perm_src_row);
    }
    const auto raw_row = [&](int32_t r) { return input.x + static_cast<size_t>(r) * static_cast<size_t>(P); };
    return TraverseCompactSingleRow(cache_ptr->trees[static_cast<size_t>(t)], tree, *model, *cache_ptr,
                                    raw_row(row), perm_feat, raw_row(perm_src_row), nullptr);
  };

  std::vector<double> oob_sum(static_cast<size_t>(n) * static_cast<size_t>(out_dim), 0.0);
  std::vector<int32_t> oob_cnt(static_cast<size_t>(n), 0);

  if (use_raw && T > 0 && n > 0) {
    const RangerPredictCache& cache = *cache_ptr;
    const int32_t eff_thr = std::max(1, std::min(n_threads, n));
    (void)eff_thr;
    const size_t stride = static_cast<size_t>(P);
    const size_t bytes_per_row = stride * sizeof(float) + static_cast<size_t>(out_dim) * sizeof(double);
    const int32_t max_chunk = static_cast<int32_t>(
        std::max<size_t>(64, std::min<size_t>(16384, (8u * 1024u * 1024u) / std::max<size_t>(bytes_per_row, 16u))));
    const bool precomp_cats = cache.any_cat && !cache.cat_feats.empty();
    const size_t n_cat_slots = cache.cat_feats.size();
    const int32_t* slot_map = cache.feat_to_cat_slot.empty() ? nullptr : cache.feat_to_cat_slot.data();

    OMP_INIT_EX();
    #pragma omp parallel num_threads(eff_thr)
    {
      OMP_LOOP_EX_BEGIN();
      const int32_t tid = omp_get_thread_num();
      const int32_t n_t = CurrentOmpNumThreads();
      const int32_t r_start = static_cast<int32_t>((static_cast<int64_t>(n) * tid) / n_t);
      const int32_t r_end = static_cast<int32_t>((static_cast<int64_t>(n) * (tid + 1)) / n_t);
      std::vector<int32_t> chunk_eligible;
      std::vector<int32_t> oob_rows;
      const size_t reserve_n = static_cast<size_t>(std::min(max_chunk, std::max(0, r_end - r_start)));
      chunk_eligible.reserve(reserve_n);
      oob_rows.reserve(reserve_n);
      std::vector<uint8_t> chunk_cat_slots;

      for (int32_t c0 = r_start; c0 < r_end;) {
        const int32_t chunk_n = std::min(max_chunk, r_end - c0);
        // Filter holdout-excluded rows once per chunk instead of rescanning every row per tree.
        chunk_eligible.clear();
        for (int32_t i = 0; i < chunk_n; ++i) {
          const int32_t r = c0 + i;
          if (params.holdout != 0 && input.case_weights != nullptr && input.case_weights[r] > 0.0f) {
            continue;
          }
          chunk_eligible.push_back(r);
        }
        if (chunk_eligible.empty()) {
          c0 += chunk_n;
          continue;
        }

        const float* x_chunk = input.x + static_cast<size_t>(c0) * stride;
        const bool chunk_finite =
            ShouldCheckBlockFinite(P, T) && IsAllFinite(x_chunk, static_cast<size_t>(chunk_n) * stride);
        if (precomp_cats) {
          chunk_cat_slots.resize(static_cast<size_t>(chunk_n) * n_cat_slots);
          FillBlockCatSlots(*model, cache.cat_feats, x_chunk, chunk_n, stride, chunk_cat_slots.data());
        }

        for (int32_t t = 0; t < T; ++t) {
          oob_rows.clear();
          for (int32_t r : chunk_eligible) {
            if (inbag_all[static_cast<size_t>(r) * static_cast<size_t>(T) + static_cast<size_t>(t)] == 0u) {
              oob_rows.push_back(r);
            }
          }
          const int32_t n_oob = static_cast<int32_t>(oob_rows.size());
          if (n_oob == 0) continue;

          const CompactTree& ct = cache.trees[static_cast<size_t>(t)];
          const RangerTree& raw_tree = model->trees[static_cast<size_t>(t)];
          if (!ct.use_fallback && !ct.has_cat) {
            const CompactNumNode* nodes = ct.num_nodes.data();
            if (is_reg) {
              auto emit = [&](int32_t r, const CompactNumNode& node) {
                oob_sum[static_cast<size_t>(r)] += node.leaf_val;
                oob_cnt[static_cast<size_t>(r)] += 1;
              };
              if (chunk_finite) {
                TraverseNumIndexed<true>(nodes, input.x, oob_rows.data(), n_oob, stride, emit);
              } else {
                TraverseNumIndexed<false>(nodes, input.x, oob_rows.data(), n_oob, stride, emit);
              }
            } else if (is_prob) {
              const double* lv_base = ct.leaf_values.data();
              auto emit = [&](int32_t r, const CompactNumNode& node) {
                double* dst = oob_sum.data() + static_cast<size_t>(r) * static_cast<size_t>(C);
                if (node.split.feat_dl != kCompactImpureLeaf) {
                  dst[node.split.feat_dl] += 1.0;
                } else {
                  const double* lv = lv_base + static_cast<size_t>(-(node.left + 1)) * static_cast<size_t>(C);
                  for (int32_t c = 0; c < C; ++c) dst[c] += lv[c];
                }
                oob_cnt[static_cast<size_t>(r)] += 1;
              };
              if (chunk_finite) {
                TraverseNumIndexed<true>(nodes, input.x, oob_rows.data(), n_oob, stride, emit);
              } else {
                TraverseNumIndexed<false>(nodes, input.x, oob_rows.data(), n_oob, stride, emit);
              }
            } else {
              auto emit = [&](int32_t r, const CompactNumNode& node) {
                oob_sum[static_cast<size_t>(r) * static_cast<size_t>(C) +
                        static_cast<size_t>(node.split.feat_dl)] += 1.0;
                oob_cnt[static_cast<size_t>(r)] += 1;
              };
              if (chunk_finite) {
                TraverseNumIndexed<true>(nodes, input.x, oob_rows.data(), n_oob, stride, emit);
              } else {
                TraverseNumIndexed<false>(nodes, input.x, oob_rows.data(), n_oob, stride, emit);
              }
            }
          } else if (!ct.use_fallback && ct.has_cat) {
            const CompactCatNode* nodes = ct.cat_nodes.data();
            for (int32_t i = 0; i < n_oob; ++i) {
              const int32_t r = oob_rows[static_cast<size_t>(i)];
              const uint8_t* cat_ptr = precomp_cats
                                           ? (chunk_cat_slots.data() + static_cast<size_t>(r - c0) * n_cat_slots)
                                           : nullptr;
              const CompactCatNode& node = TraverseCatSingleRow(
                  nodes, raw_tree, *model, slot_map, input.x + static_cast<size_t>(r) * stride, cat_ptr);
              AccumulateCatLeaf(node, ct, params.task_type, C,
                                oob_sum.data() + static_cast<size_t>(r) * static_cast<size_t>(out_dim));
              oob_cnt[static_cast<size_t>(r)] += 1;
            }
          } else {
            for (int32_t i = 0; i < n_oob; ++i) {
              const int32_t r = oob_rows[static_cast<size_t>(i)];
              const int32_t leaf = TraverseTreeRaw(raw_tree, *model, input.x + static_cast<size_t>(r) * stride);
              AccumulateRawLeaf(raw_tree, leaf, params.task_type, C,
                                oob_sum.data() + static_cast<size_t>(r) * static_cast<size_t>(out_dim));
              oob_cnt[static_cast<size_t>(r)] += 1;
            }
          }
        }
        c0 += chunk_n;
      }
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
  } else {
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int32_t r = 0; r < n; ++r) {
      if (params.holdout != 0 && input.case_weights != nullptr && input.case_weights[r] > 0.0f) {
        continue;  // In holdout mode, only zero-weight rows are OOB.
      }
      for (int32_t t = 0; t < T; ++t) {
        if (inbag_all[static_cast<size_t>(r) * static_cast<size_t>(T) + static_cast<size_t>(t)] != 0u) {
          continue;
        }
        const RangerTree& tree = model->trees[static_cast<size_t>(t)];
        const int32_t leaf = find_leaf(t, tree, r, -1, r);
        AccumulateRawLeaf(tree, leaf, params.task_type, C,
                          oob_sum.data() + static_cast<size_t>(r) * static_cast<size_t>(out_dim));
        oob_cnt[static_cast<size_t>(r)] += 1;
      }
    }
  }

  model->oob_predictions.assign(static_cast<size_t>(n) * static_cast<size_t>(out_dim),
                                std::numeric_limits<double>::quiet_NaN());
  double err_sum = 0.0;
  int32_t err_cnt = 0;
  for (int32_t r = 0; r < n; ++r) {
    const int32_t cnt = oob_cnt[static_cast<size_t>(r)];
    if (cnt <= 0 || !std::isfinite(input.y[r])) continue;
    const double inv = 1.0 / static_cast<double>(cnt);
    if (is_reg) {
      const double pred = oob_sum[static_cast<size_t>(r)] * inv;
      model->oob_predictions[static_cast<size_t>(r)] = pred;
      const double d = pred - static_cast<double>(input.y[r]);
      err_sum += d * d;
      ++err_cnt;
    } else if (is_prob) {
      const int32_t y_cls = static_cast<int32_t>(input.y[r]);
      double brier = 0.0;
      for (int32_t c = 0; c < C; ++c) {
        const double p = oob_sum[static_cast<size_t>(r) * static_cast<size_t>(C) + static_cast<size_t>(c)] * inv;
        model->oob_predictions[static_cast<size_t>(r) * static_cast<size_t>(C) + static_cast<size_t>(c)] = p;
        const double tgt = (c == y_cls) ? 1.0 : 0.0;
        const double d = p - tgt;
        brier += d * d;
      }
      err_sum += brier;
      ++err_cnt;
    } else {
      int32_t best_c = 0;
      double best_v = -1.0;
      for (int32_t c = 0; c < C; ++c) {
        const double p = oob_sum[static_cast<size_t>(r) * static_cast<size_t>(C) + static_cast<size_t>(c)] * inv;
        model->oob_predictions[static_cast<size_t>(r) * static_cast<size_t>(C) + static_cast<size_t>(c)] = p;
        if (p > best_v) {
          best_v = p;
          best_c = c;
        }
      }
      err_sum += (best_c != static_cast<int32_t>(input.y[r])) ? 1.0 : 0.0;
      ++err_cnt;
    }
  }
  model->oob_error = (err_cnt > 0) ? (err_sum / static_cast<double>(err_cnt))
                                   : std::numeric_limits<double>::quiet_NaN();

  // OOB permutation importance & optional local importance.
  if (params.importance_mode == kRangerImpPermutation || params.local_importance != 0) {
    std::vector<double> perm_sum(static_cast<size_t>(P), 0.0);
    std::vector<double> perm_sum2(static_cast<size_t>(P), 0.0);
    if (params.local_importance != 0) {
      model->local_importance.assign(static_cast<size_t>(n) * static_cast<size_t>(P), 0.0);
    }

    auto row_loss = [&](const RangerTree& tree, int32_t r, int32_t leaf) -> double {
      if (is_reg) {
        const double d = tree.node_values[static_cast<size_t>(leaf)] - static_cast<double>(input.y[r]);
        return d * d;
      } else if (is_prob) {
        const int32_t y_cls = static_cast<int32_t>(input.y[r]);
        double brier = 0.0;
        for (int32_t c = 0; c < C; ++c) {
          const double p = tree.node_values[static_cast<size_t>(leaf) * static_cast<size_t>(C) + static_cast<size_t>(c)];
          const double d = p - ((c == y_cls) ? 1.0 : 0.0);
          brier += d * d;
        }
        return brier;
      } else {
        int32_t best_c = 0;
        double best_p = -1.0;
        for (int32_t c = 0; c < C; ++c) {
          const double p = tree.node_values[static_cast<size_t>(leaf) * static_cast<size_t>(C) + static_cast<size_t>(c)];
          if (p > best_p) {
            best_p = p;
            best_c = c;
          }
        }
        return (best_c != static_cast<int32_t>(input.y[r])) ? 1.0 : 0.0;
      }
    };

    std::vector<std::vector<double>> tree_perm(static_cast<size_t>(T), std::vector<double>(static_cast<size_t>(P), 0.0));

    #pragma omp parallel num_threads(n_threads)
    {
      std::vector<int32_t> oob_rows;
      std::vector<double> base_loss;
      std::vector<int32_t> used_feats;
      std::vector<uint8_t> feat_seen(static_cast<size_t>(P), 0u);
      #pragma omp for schedule(dynamic, 1)
      for (int32_t t = 0; t < T; ++t) {
        const RangerTree& tree = model->trees[static_cast<size_t>(t)];
        oob_rows.clear();
        for (int32_t r = 0; r < n; ++r) {
          if (params.holdout != 0 && input.case_weights != nullptr && input.case_weights[r] > 0.0f) continue;
          if (inbag_all[static_cast<size_t>(r) * static_cast<size_t>(T) + static_cast<size_t>(t)] == 0u &&
              std::isfinite(input.y[r])) {
            oob_rows.push_back(r);
          }
        }
        const int32_t n_oob = static_cast<int32_t>(oob_rows.size());
        if (n_oob <= 1) continue;

        used_feats.clear();
        for (size_t nid = 0; nid < tree.split_feature.size(); ++nid) {
          const int32_t f = tree.split_feature[nid];
          if (f >= 0 && f < P && feat_seen[static_cast<size_t>(f)] == 0u) {
            feat_seen[static_cast<size_t>(f)] = 1u;
            used_feats.push_back(f);
          }
        }
        if (used_feats.empty()) continue;

        base_loss.resize(static_cast<size_t>(n_oob));
        for (int32_t i = 0; i < n_oob; ++i) {
          const int32_t r = oob_rows[static_cast<size_t>(i)];
          const int32_t leaf = find_leaf(t, tree, r, -1, r);
          base_loss[static_cast<size_t>(i)] = row_loss(tree, r, leaf);
        }

        const int32_t perm_bits = RFComputeFeistelBits(n_oob);
        for (int32_t f : used_feats) {
          double diff_acc = 0.0;
          const uint32_t tag = (static_cast<uint32_t>(t) * 0x9E3779B9u) ^ (static_cast<uint32_t>(f) * 0x85EBCA6Bu);
          for (int32_t i = 0; i < n_oob; ++i) {
            const int32_t r = oob_rows[static_cast<size_t>(i)];
            const int32_t pi = RFFeistelPermute(i, n_oob, perm_bits, params.seed ^ 0xA5A5A5A5u, tag);
            const int32_t src_r = oob_rows[static_cast<size_t>(pi)];
            const int32_t leaf = find_leaf(t, tree, r, f, src_r);
            const double delta = row_loss(tree, r, leaf) - base_loss[static_cast<size_t>(i)];
            diff_acc += delta;
            if (params.local_importance != 0) {
              #pragma omp atomic
              model->local_importance[static_cast<size_t>(r) * static_cast<size_t>(P) + static_cast<size_t>(f)] += delta;
            }
          }
          const double tree_imp = diff_acc / static_cast<double>(n_oob);
          tree_perm[static_cast<size_t>(t)][static_cast<size_t>(f)] = tree_imp;
          feat_seen[static_cast<size_t>(f)] = 0u;
        }
      }
    }

    for (int32_t t = 0; t < T; ++t) {
      for (int32_t f = 0; f < P; ++f) {
        const double v = tree_perm[static_cast<size_t>(t)][static_cast<size_t>(f)];
        perm_sum[static_cast<size_t>(f)] += v;
        perm_sum2[static_cast<size_t>(f)] += v * v;
      }
    }
    if (params.local_importance != 0) {
      for (int32_t r = 0; r < n; ++r) {
        const int32_t c = oob_cnt[static_cast<size_t>(r)];
        const double inv = (c > 0) ? (1.0 / static_cast<double>(c)) : 0.0;
        for (int32_t f = 0; f < P; ++f) {
          model->local_importance[static_cast<size_t>(r) * static_cast<size_t>(P) + static_cast<size_t>(f)] *= inv;
        }
      }
    }
    if (params.importance_mode == kRangerImpPermutation) {
      model->importance_raw.assign(static_cast<size_t>(P), 0.0);
      model->importance_normalized.assign(static_cast<size_t>(P), 0.0);
      const double inv_t = (T > 0) ? (1.0 / static_cast<double>(T)) : 0.0;
      double total = 0.0;
      for (int32_t f = 0; f < P; ++f) {
        const double mean = perm_sum[static_cast<size_t>(f)] * inv_t;
        double val = mean;
        if (params.scale_permutation_importance != 0 && T > 1) {
          const double var = std::max(0.0, perm_sum2[static_cast<size_t>(f)] * inv_t - mean * mean);
          const double se = std::sqrt(var / static_cast<double>(T));
          val = (se > 1e-12) ? (mean / se) : 0.0;
        }
        model->importance_raw[static_cast<size_t>(f)] = val;
        if (val > 0.0) total += val;
      }
      for (int32_t f = 0; f < P; ++f) {
        model->importance_normalized[static_cast<size_t>(f)] =
            (total > 0.0) ? (model->importance_raw[static_cast<size_t>(f)] / total) : 0.0;
      }
    }
  }
}

}  // namespace ranger_detail

namespace {

// Grow a single tree on CPU with full ranger feature set.
void GrowSingleTreeCPU(const RangerFitInput& input,
                       const RangerParams& params,
                       const BinnedRangerData& binned,
                       const std::vector<double>& class_w,
                       const std::vector<double>& y_log,
                       const std::vector<double>& y_log1m,
                       const std::vector<uint8_t>& always_mask,
                       const std::vector<int32_t>& always_list,
                       const std::vector<int32_t>& non_always_pool,
                       int32_t tree_id,
                       int32_t mtry,
                       bool air_mode,
                       std::vector<uint16_t>* tree_inbag,
                       RangerTree* tree,
                       std::vector<double>* imp_real,
                       std::vector<double>* imp_shadow) {
  const int32_t n = input.n_rows;
  const int32_t P = input.n_features;
  const int32_t C = (params.task_type == kRangerTaskRegression) ? 1 : input.num_classes;
  const bool is_reg = (params.task_type == kRangerTaskRegression);
  const bool sklearn_rules = params.sklearn_rules != 0;
  const int32_t depth_cap = sklearn_rules ? std::numeric_limits<int32_t>::max() : kMaxDepthCap;
  const int32_t max_depth = (params.max_depth > 0) ? std::min(params.max_depth, depth_cap) : depth_cap;
  const int32_t min_bucket = std::max(1, params.min_bucket);
  double min_weight = 0.0;  // of a child, set at the root
  const double min_score = RFMinSplitScore(params.split_rule, sklearn_rules);
  const int32_t min_node_size = std::max(1, params.min_node_size);
  const int32_t feistel_bits = RFComputeFeistelBits(n);
  const uint32_t air_perm_seed = params.seed ^ (static_cast<uint32_t>(tree_id + 1) * 0x9E3779B9u);

  std::vector<int32_t> row_idx;
  SampleTreeRows(input, params, tree_id, tree_inbag, &row_idx);
  const size_t n_active_tree = row_idx.size();
  // Contiguous per-active-row weight and target/class arrays, permuted alongside row_idx during Partition
  // so histogram scans avoid repeated random gathers from tree_inbag, y, and class_w.
  std::vector<double> node_w(n_active_tree, 0.0);
  std::vector<double> node_wy;
  std::vector<int32_t> node_cls;
  bool all_valid_cls = true;
  if (is_reg) {
    node_wy.resize(n_active_tree, 0.0);
    for (size_t i = 0; i < n_active_tree; ++i) {
      const int32_t r = row_idx[i];
      const double w = static_cast<double>((*tree_inbag)[static_cast<size_t>(r)]);
      node_w[i] = w;
      node_wy[i] = w * static_cast<double>(input.y[r]);
    }
  } else {
    node_cls.resize(n_active_tree, -1);
    for (size_t i = 0; i < n_active_tree; ++i) {
      const int32_t r = row_idx[i];
      const int32_t c = static_cast<int32_t>(input.y[r]);
      if (c >= 0 && c < C) {
        node_cls[i] = c;
        node_w[i] = static_cast<double>((*tree_inbag)[static_cast<size_t>(r)]) * class_w[static_cast<size_t>(c)];
      } else {
        all_valid_cls = false;
      }
    }
  }

  struct NodeTask {
    int32_t nid;               // < 0 => unwind const_trail to `start`
    int32_t start;
    int32_t end;
    int32_t depth;
    uint64_t key;              // see SampleCandidateFeatures
    int32_t extra_const_feat;  // >= 0 => feature proven constant in this child by parent's split
  };

  auto add_node = [&]() -> int32_t {
    const int32_t id = static_cast<int32_t>(tree->left_child.size());
    tree->left_child.push_back(-1);
    tree->right_child.push_back(-1);
    tree->split_feature.push_back(-1);
    tree->split_threshold.push_back(0.0);
    tree->split_bin.push_back(0u);
    tree->default_left.push_back(1u);
    tree->is_cat_split.push_back(0u);
    tree->cat_mask_offset.push_back(-1);
    tree->leaf_count.push_back(0);
    for (int32_t c = 0; c < C; ++c) {
      tree->node_values.push_back(0.0);
    }
    return id;
  };

  std::vector<NodeTask> stack;
  stack.reserve(256);
  const int32_t root_id = add_node();
  stack.push_back(NodeTask{root_id, 0, static_cast<int32_t>(row_idx.size()), 0,
                           sklearn_rules ? GeurtsRootKey(params.seed, tree_id) : 0u, -1});

  // Track features already proven constant in an ancestor (undo-trail bitset, zero per-node copy).
  const int32_t total_feats = air_mode ? (2 * P) : P;
  std::vector<uint64_t> known_const;
  std::vector<int32_t> const_trail;
  if (sklearn_rules) {
    known_const.assign(static_cast<size_t>((total_feats + 63) / 64), 0ULL);
    const_trail.reserve(static_cast<size_t>(total_feats));
  }
  const auto is_known_const = [&](int32_t fid) -> bool {
    return ((known_const[static_cast<size_t>(fid) >> 6] >> (fid & 63)) & 1ULL) != 0ULL;
  };
  const auto mark_known_const = [&](int32_t fid) {
    const size_t w = static_cast<size_t>(fid) >> 6;
    const uint64_t mask = 1ULL << (fid & 63);
    if ((known_const[w] & mask) == 0ULL) {
      known_const[w] |= mask;
      const_trail.push_back(fid);
    }
  };
  const auto unwind_const = [&](size_t target) {
    while (const_trail.size() > target) {
      const int32_t fid = const_trail.back();
      const_trail.pop_back();
      known_const[static_cast<size_t>(fid) >> 6] &= ~(1ULL << (fid & 63));
    }
  };

  const int32_t pool_n = static_cast<int32_t>(non_always_pool.size());
  const int32_t total_pool = air_mode ? (2 * pool_n) : pool_n;
  const int32_t pool_feistel_bits = RFComputeFeistelBits(total_pool);
  const bool uniform_select = (input.split_select_weights == nullptr);

  std::vector<int32_t> cands;
  cands.reserve(static_cast<size_t>(mtry + input.n_always_split + 8));

  // Reusable per-node histograms (256 bins max, bin 255 = missing).
  double h_w[256];
  int32_t h_rows[256];
  double h_sy[256];
  double h_sy2[256];
  double h_slogy[256];
  double h_slog1my[256];
  std::vector<double> h_cls(static_cast<size_t>(256) * static_cast<size_t>(C), 0.0);
  std::vector<int32_t> order_bins;
  order_bins.reserve(256);
  std::vector<std::pair<double, int32_t>> cat_order_buf;
  cat_order_buf.reserve(256);
  std::vector<double> parent_cls(static_cast<size_t>(C), 0.0);
  std::vector<double> acc_cls(static_cast<size_t>(C), 0.0);
  std::vector<int32_t> cut_positions;
  cut_positions.reserve(static_cast<size_t>(std::max(1, params.num_random_splits)));

  // Quantile regression leaf tracking (store leaf slices until tree finishes).
  std::vector<std::pair<int32_t, std::pair<int32_t, int32_t>>> quant_leaf_ranges;

  while (!stack.empty()) {
    const NodeTask task = stack.back();
    stack.pop_back();
    if (task.nid < 0) {
      unwind_const(static_cast<size_t>(task.start));
      continue;
    }
    const size_t entry_const_mark = const_trail.size();
    struct ConstUnwindGuard {
      const decltype(unwind_const)& fn;
      size_t mark;
      bool active;
      ~ConstUnwindGuard() {
        if (active) fn(mark);
      }
    } unwind_guard{unwind_const, entry_const_mark, sklearn_rules};
    if (sklearn_rules && task.extra_const_feat >= 0) {
      mark_known_const(task.extra_const_feat);
    }

    const int32_t nid = task.nid;
    const int32_t st = task.start;
    const int32_t en = task.end;
    const int32_t n_unique_rows = en - st;

    // Compute parent stats and store node prediction.
    double parent_w = 0.0;
    double parent_sy = 0.0;
    double parent_sy2 = 0.0;
    double parent_slogy = 0.0;
    double parent_slog1my = 0.0;
    int32_t total_inbag_cnt = 0;
    if (!is_reg) std::fill(parent_cls.begin(), parent_cls.end(), 0.0);

    for (int32_t i = st; i < en; ++i) {
      const int32_t r = row_idx[static_cast<size_t>(i)];
      const int32_t mult = static_cast<int32_t>((*tree_inbag)[static_cast<size_t>(r)]);
      total_inbag_cnt += mult;
      if (is_reg) {
        const double w = static_cast<double>(mult);
        const double yv = static_cast<double>(input.y[r]);
        parent_w += w;
        parent_sy += w * yv;
        parent_sy2 += w * yv * yv;
        if (params.split_rule == kRangerSplitBeta) {
          parent_slogy += w * y_log[static_cast<size_t>(r)];
          parent_slog1my += w * y_log1m[static_cast<size_t>(r)];
        }
      } else {
        const int32_t c = static_cast<int32_t>(input.y[r]);
        if (c >= 0 && c < C) {
          const double w = static_cast<double>(mult) * class_w[static_cast<size_t>(c)];
          parent_cls[static_cast<size_t>(c)] += w;
          parent_w += w;
        }
      }
    }

    if (nid == root_id) min_weight = RFMinChildWeight(params.min_weight_fraction, parent_w);
    tree->leaf_count[static_cast<size_t>(nid)] = total_inbag_cnt;
    bool pure = false;
    if (is_reg) {
      const double mean_y = (parent_w > 0.0) ? (parent_sy / parent_w) : 0.0;
      tree->node_values[static_cast<size_t>(nid)] = mean_y;
      const double var = (parent_w > 0.0) ? (parent_sy2 / parent_w - mean_y * mean_y) : 0.0;
      if (sklearn_rules) {
        // Rounding leaves some variance in a constant node, which would then be split without a gain.
        pure = std::all_of(row_idx.begin() + st, row_idx.begin() + en,
                           [&](int32_t r) { return input.y[r] == input.y[row_idx[static_cast<size_t>(st)]]; });
      } else {
        pure = !(var > 1e-12);
      }
    } else {
      int32_t non_empty_cls = 0;
      for (int32_t c = 0; c < C; ++c) {
        tree->node_values[static_cast<size_t>(nid) * static_cast<size_t>(C) + static_cast<size_t>(c)] =
            (parent_w > 0.0) ? (parent_cls[static_cast<size_t>(c)] / parent_w) : (1.0 / static_cast<double>(C));
        if (parent_cls[static_cast<size_t>(c)] > 0.0) ++non_empty_cls;
      }
      pure = (non_empty_cls <= 1);
    }

    // Check stopping criteria (matches ranger: min.node.size is minimum node size to attempt splitting,
    // or minimum leaf size >= 1 for children; ranger splits if n >= min_node_size and children >= 1).
    const bool too_small = sklearn_rules ? (n_unique_rows < min_node_size || n_unique_rows / 2 < min_bucket)
                                         : total_inbag_cnt < std::max(2, min_node_size);
    if (task.depth >= max_depth || too_small || n_unique_rows < 2 || pure) {
      if (params.quantreg != 0 && is_reg) {
        quant_leaf_ranges.push_back({nid, {st, en}});
      }
      continue;
    }

    const double parent_mean = (parent_w > 0.0) ? (parent_sy / parent_w) : 0.0;
    const double parent_var_s = (is_reg && parent_w > 0.0) ? (parent_sy * parent_sy / parent_w) : 0.0;
    double parent_gini_s = 0.0;
    if (!is_reg && parent_w > 0.0) {
      for (int32_t c = 0; c < C; ++c) parent_gini_s += parent_cls[static_cast<size_t>(c)] * parent_cls[static_cast<size_t>(c)];
      parent_gini_s /= parent_w;
    }
    const double parent_beta_ll = (params.split_rule == kRangerSplitBeta)
                                      ? RFBetaNodeLogLikelihood(parent_w, parent_sy, parent_sy2, parent_slogy, parent_slog1my)
                                      : 0.0;
    const double parent_pois = (params.split_rule == kRangerSplitPoisson) ? RFPoissonNodeTerm(parent_w, parent_sy) : 0.0;
    const double parent_sigma2 =
        (is_reg && parent_w > 1.0) ? std::max(1e-12, (parent_sy2 - parent_sy * parent_sy / parent_w) / (parent_w - 1.0)) : 1.0;

    NodeSplitResult best;
    const double maxstat_thresh = (params.split_rule == kRangerSplitMaxstat) ? -std::log(std::max(params.alpha, 1e-12)) : 0.0;

    // Evaluates one candidate feature; returns true iff the feature varies in the node.
    auto eval_feature = [&](int32_t feat_id) -> bool {
      const bool is_shadow = (feat_id >= P);
      const int32_t real_f = is_shadow ? (feat_id - P) : feat_id;
      const int32_t nbins = binned.num_bins[static_cast<size_t>(real_f)];
      if (nbins <= 1 && !sklearn_rules) return false;

      // Clear bins 0..nbins-1 and 255 (missing).
      if (min_bucket > 1) std::memset(h_rows, 0, sizeof(h_rows));
      std::memset(h_w, 0, static_cast<size_t>(nbins) * sizeof(double));
      h_w[kRangerMissingBin] = 0.0;
      if (is_reg) {
        std::memset(h_sy, 0, static_cast<size_t>(nbins) * sizeof(double));
        h_sy[kRangerMissingBin] = 0.0;
        if (params.split_rule == kRangerSplitBeta) {
          std::memset(h_sy2, 0, static_cast<size_t>(nbins) * sizeof(double));
          std::memset(h_slogy, 0, static_cast<size_t>(nbins) * sizeof(double));
          std::memset(h_slog1my, 0, static_cast<size_t>(nbins) * sizeof(double));
          h_sy2[kRangerMissingBin] = 0.0;
          h_slogy[kRangerMissingBin] = 0.0;
          h_slog1my[kRangerMissingBin] = 0.0;
        }
      } else {
        std::memset(h_cls.data(), 0, static_cast<size_t>(nbins) * static_cast<size_t>(C) * sizeof(double));
        std::memset(h_cls.data() + static_cast<size_t>(kRangerMissingBin) * static_cast<size_t>(C), 0,
                    static_cast<size_t>(C) * sizeof(double));
      }

      const uint8_t* col_bins = binned.bins.data() + static_cast<size_t>(real_f) * static_cast<size_t>(n);
      const int32_t* rows_ptr = row_idx.data();
      const double* nw_ptr = node_w.data();
      if (!is_shadow && min_bucket <= 1) {
        if (is_reg && params.split_rule != kRangerSplitBeta) {
          const double* nwy_ptr = node_wy.data();
          for (int32_t i = st; i < en; ++i) {
            const uint8_t b = col_bins[rows_ptr[i]];
            h_w[b] += nw_ptr[i];
            h_sy[b] += nwy_ptr[i];
          }
        } else if (!is_reg && all_valid_cls) {
          const int32_t* ncls_ptr = node_cls.data();
          double* h_cls_ptr = h_cls.data();
          if (C == 2) {
            for (int32_t i = st; i < en; ++i) {
              const uint8_t b = col_bins[rows_ptr[i]];
              const double w = nw_ptr[i];
              h_w[b] += w;
              h_cls_ptr[static_cast<size_t>(b) * 2 + static_cast<size_t>(ncls_ptr[i])] += w;
            }
          } else {
            const size_t stride_c = static_cast<size_t>(C);
            for (int32_t i = st; i < en; ++i) {
              const uint8_t b = col_bins[rows_ptr[i]];
              const double w = nw_ptr[i];
              h_w[b] += w;
              h_cls_ptr[static_cast<size_t>(b) * stride_c + static_cast<size_t>(ncls_ptr[i])] += w;
            }
          }
        } else {
          for (int32_t i = st; i < en; ++i) {
            const int32_t r = rows_ptr[i];
            const uint8_t b = col_bins[r];
            if (is_reg) {
              const double w = nw_ptr[i];
              const double yv = static_cast<double>(input.y[r]);
              h_w[b] += w;
              h_sy[b] += node_wy[static_cast<size_t>(i)];
              if (params.split_rule == kRangerSplitBeta) {
                h_sy2[b] += w * yv * yv;
                h_slogy[b] += w * y_log[static_cast<size_t>(r)];
                h_slog1my[b] += w * y_log1m[static_cast<size_t>(r)];
              }
            } else {
              const int32_t c = node_cls[static_cast<size_t>(i)];
              if (c >= 0) {
                const double w = nw_ptr[i];
                h_w[b] += w;
                h_cls[static_cast<size_t>(b) * static_cast<size_t>(C) + static_cast<size_t>(c)] += w;
              }
            }
          }
        }
      } else {
        for (int32_t i = st; i < en; ++i) {
          const int32_t r = rows_ptr[i];
          const int32_t src_r = is_shadow
                                    ? RFFeistelPermute(r, n, feistel_bits, air_perm_seed, static_cast<uint32_t>(real_f))
                                    : r;
          const uint8_t b = col_bins[src_r];
          if (min_bucket > 1) ++h_rows[b];
          if (is_reg) {
            const double w = nw_ptr[i];
            const double yv = static_cast<double>(input.y[r]);
            h_w[b] += w;
            h_sy[b] += node_wy[static_cast<size_t>(i)];
            if (params.split_rule == kRangerSplitBeta) {
              h_sy2[b] += w * yv * yv;
              h_slogy[b] += w * y_log[static_cast<size_t>(r)];
              h_slog1my[b] += w * y_log1m[static_cast<size_t>(r)];
            }
          } else {
            const int32_t c = node_cls[static_cast<size_t>(i)];
            if (c >= 0) {
              const double w = nw_ptr[i];
              h_w[b] += w;
              h_cls[static_cast<size_t>(b) * static_cast<size_t>(C) + static_cast<size_t>(c)] += w;
            }
          }
        }
      }

      const bool is_cat_order =
          (binned.is_categorical[static_cast<size_t>(real_f)] != 0u &&
           params.respect_unordered_factors == kRangerFactorOrder);
      order_bins.clear();
      if (is_cat_order) {
        cat_order_buf.clear();
        for (int32_t b = 0; b < nbins; ++b) {
          if (h_w[b] > 0.0) {
            double key = 0.0;
            if (is_reg) {
              key = h_sy[b] / h_w[b];
            } else if (C == 2) {
              key = h_cls[static_cast<size_t>(b) * 2 + 1] / h_w[b];
            } else {
              // Multiclass ordering by class-0 vs remaining weighted index (deterministic, Wright & Konig 2019).
              double weighted_c = 0.0;
              for (int32_t c = 0; c < C; ++c) {
                weighted_c += static_cast<double>(c) * h_cls[static_cast<size_t>(b) * static_cast<size_t>(C) + static_cast<size_t>(c)];
              }
              key = weighted_c / h_w[b];
            }
            cat_order_buf.emplace_back(key, b);
          }
        }
        std::sort(cat_order_buf.begin(), cat_order_buf.end());
        for (const auto& kv : cat_order_buf) order_bins.push_back(kv.second);
      } else {
        for (int32_t b = 0; b < nbins; ++b) {
          if (h_w[b] > 0.0) order_bins.push_back(b);
        }
      }
      const int32_t n_act = static_cast<int32_t>(order_bins.size());
      // scikit-learn also separates the rows with a value from those without one.
      const bool split_missing = sklearn_rules && n_act >= 1 && h_w[kRangerMissingBin] > 0.0 &&
                                 params.split_rule != kRangerSplitMaxstat;
      if (n_act <= 1 && !split_missing) return false;
      const auto next_bin = [&](int32_t pos) {
        return pos + 1 < n_act ? static_cast<uint8_t>(order_bins[static_cast<size_t>(pos) + 1]) : kRangerMissingBin;
      };

      // Determine candidate cut positions in [0, n_act - 2].
      cut_positions.clear();
      if (params.split_rule == kRangerSplitExtraTrees && n_act == 1) {
        cut_positions.push_back(0);
      } else if (params.split_rule == kRangerSplitExtraTrees) {
        const int32_t n_rs = std::max(1, params.num_random_splits);
        for (int32_t k = 0; k < n_rs; ++k) {
          const uint32_t u = RFCutBits(sklearn_rules, task.key, tree_id, feat_id, k, params.seed);
          cut_positions.push_back(static_cast<int32_t>(u % static_cast<uint32_t>(n_act - 1)));
        }
        std::sort(cut_positions.begin(), cut_positions.end());
        cut_positions.erase(std::unique(cut_positions.begin(), cut_positions.end()), cut_positions.end());
      }

      const double miss_w = h_w[kRangerMissingBin];
      const bool feat_has_miss = (miss_w > 0.0);
      const double miss_sy = is_reg ? h_sy[kRangerMissingBin] : 0.0;
      const double miss_sy2 = (params.split_rule == kRangerSplitBeta) ? h_sy2[kRangerMissingBin] : 0.0;
      const double miss_slogy = (params.split_rule == kRangerSplitBeta) ? h_slogy[kRangerMissingBin] : 0.0;
      const double miss_slog1my = (params.split_rule == kRangerSplitBeta) ? h_slog1my[kRangerMissingBin] : 0.0;
      const int32_t n_miss_dirs = feat_has_miss ? 2 : 1;

      const auto child_const_bits = [&](int32_t pos, bool m_left) -> uint8_t {
        uint8_t cc = 0u;
        if (pos == 0 && !(feat_has_miss && m_left)) cc |= 1u;
        if ((pos == n_act - 2 && !(feat_has_miss && !m_left)) || pos == n_act - 1) cc |= 2u;
        return cc;
      };

      double acc_w = 0.0;
      double acc_sy = 0.0;
      double acc_sy2 = 0.0;
      double acc_slogy = 0.0;
      double acc_slog1my = 0.0;
      if (!is_reg) std::fill(acc_cls.begin(), acc_cls.end(), 0.0);

      // For maxstat, track max |T| across valid cutpoints and p_first/p_last for Lausen-Schumacher adjustment.
      double feat_max_t = -1.0;
      double feat_p_first = 1.0;
      double feat_p_last = 0.0;
      int32_t feat_best_pos = -1;
      uint8_t feat_best_def_left = 1u;
      double feat_best_imp = 0.0;

      size_t et_cursor = 0;
      int32_t acc_rows = 0;
      for (int32_t pos = 0; pos < n_act - 1 + (split_missing ? 1 : 0); ++pos) {
        const int32_t b = order_bins[static_cast<size_t>(pos)];
        acc_w += h_w[b];
        if (min_bucket > 1) acc_rows += h_rows[b];
        if (is_reg) {
          acc_sy += h_sy[b];
          if (params.split_rule == kRangerSplitBeta) {
            acc_sy2 += h_sy2[b];
            acc_slogy += h_slogy[b];
            acc_slog1my += h_slog1my[b];
          }
        } else {
          for (int32_t c = 0; c < C; ++c) {
            acc_cls[static_cast<size_t>(c)] += h_cls[static_cast<size_t>(b) * static_cast<size_t>(C) + static_cast<size_t>(c)];
          }
        }

        if (params.split_rule == kRangerSplitExtraTrees) {
          if (et_cursor >= cut_positions.size() || pos != cut_positions[et_cursor]) continue;
          ++et_cursor;
        }

        for (int32_t md = 0; md < (pos == n_act - 1 ? 1 : n_miss_dirs); ++md) {
          const bool m_left = (md == 1);
          const double lw = acc_w + (m_left ? miss_w : 0.0);
          const double rw = pos == n_act - 1 ? miss_w : parent_w - lw;
          if (sklearn_rules) {
            if (!(lw > 0.0 && rw > 0.0 && lw >= min_weight && rw >= min_weight)) continue;
            if (min_bucket > 1) {
              const int32_t l_rows = acc_rows + (m_left ? h_rows[kRangerMissingBin] : 0);
              if (l_rows < min_bucket || n_unique_rows - l_rows < min_bucket) continue;
            }
          } else if (!(lw >= 1.0 && rw >= 1.0)) {
            continue;
          }

          if (params.split_rule == kRangerSplitMaxstat && is_reg) {
            const double prop = lw / parent_w;
            if (prop < params.minprop || prop > 1.0 - params.minprop) continue;
            const double lsy = acc_sy + (m_left ? miss_sy : 0.0);
            const double centered = lsy - lw * parent_mean;
            const double denom = std::sqrt(parent_sigma2 * (lw * rw / parent_w));
            if (!(denom > 1e-12)) continue;
            const double t_stat = std::fabs(centered) / denom;
            if (prop < feat_p_first) feat_p_first = prop;
            if (prop > feat_p_last) feat_p_last = prop;
            if (t_stat > feat_max_t) {
              feat_max_t = t_stat;
              feat_best_pos = pos;
              feat_best_def_left = m_left ? 1u : 0u;
              const double rsy = parent_sy - lsy;
              feat_best_imp = (lsy * lsy / lw + rsy * rsy / rw) - parent_var_s;
            }
            continue;
          }

          double cand_score = -1e300;
          double cand_imp = 0.0;
          if (is_reg) {
            const double lsy = acc_sy + (m_left ? miss_sy : 0.0);
            const double rsy = parent_sy - lsy;
            const double var_gain = (lsy * lsy / lw + rsy * rsy / rw) - parent_var_s;
            if (params.split_rule == kRangerSplitBeta) {
              const double lsy2 = acc_sy2 + (m_left ? miss_sy2 : 0.0);
              const double lslogy = acc_slogy + (m_left ? miss_slogy : 0.0);
              const double lslog1my = acc_slog1my + (m_left ? miss_slog1my : 0.0);
              const double ll_l = RFBetaNodeLogLikelihood(lw, lsy, lsy2, lslogy, lslog1my);
              const double ll_r = RFBetaNodeLogLikelihood(rw, rsy, parent_sy2 - lsy2,
                                                   parent_slogy - lslogy, parent_slog1my - lslog1my);
              if (ll_l > -1e200 && ll_r > -1e200) {
                cand_score = (ll_l + ll_r) - parent_beta_ll;
                cand_imp = std::max(0.0, cand_score);
              }
            } else if (params.split_rule == kRangerSplitPoisson) {
              cand_score = RFPoissonNodeTerm(lw, lsy) + RFPoissonNodeTerm(rw, rsy) - parent_pois;
              cand_imp = std::max(0.0, cand_score);
            } else {
              // variance or extratrees regression
              cand_score = var_gain;
              cand_imp = std::max(0.0, var_gain);
            }
          } else {
            double l_sq = 0.0;
            double r_sq = 0.0;
            for (int32_t c = 0; c < C; ++c) {
              const double mc = m_left ? h_cls[static_cast<size_t>(kRangerMissingBin) * static_cast<size_t>(C) + static_cast<size_t>(c)] : 0.0;
              const double lc = acc_cls[static_cast<size_t>(c)] + mc;
              const double rc = parent_cls[static_cast<size_t>(c)] - lc;
              l_sq += lc * lc;
              r_sq += rc * rc;
            }
            const double gini_gain = (l_sq / lw + r_sq / rw) - parent_gini_s;
            if (params.split_rule == kRangerSplitHellinger && C == 2) {
              const double mc0 = m_left ? h_cls[static_cast<size_t>(kRangerMissingBin) * 2] : 0.0;
              const double mc1 = m_left ? h_cls[static_cast<size_t>(kRangerMissingBin) * 2 + 1] : 0.0;
              cand_score = RFHellingerScore(acc_cls[0] + mc0, acc_cls[1] + mc1, parent_cls[0], parent_cls[1]);
              cand_imp = std::max(0.0, gini_gain);
            } else {
              cand_score = gini_gain;
              cand_imp = std::max(0.0, gini_gain);
            }
          }

          if (cand_score > min_score &&
              (cand_score > best.score || (cand_score == best.score && (best.feat_id < 0 || feat_id < best.feat_id)))) {
            best.score = cand_score;
            best.imp_gain = cand_imp;
            best.feat_id = feat_id;
            best.default_left = m_left ? 1u : 0u;
            best.is_cat = is_cat_order ? 1u : 0u;
            best.bin_thr = static_cast<uint8_t>(order_bins[static_cast<size_t>(pos)]);
            best.next_bin = next_bin(pos);
            best.child_const = child_const_bits(pos, m_left);
            if (is_cat_order) {
              std::memset(best.cat_mask, 0, sizeof(best.cat_mask));
              for (int32_t k = 0; k <= pos; ++k) {
                CatBitsetSet(best.cat_mask, static_cast<uint8_t>(order_bins[static_cast<size_t>(k)]));
              }
            }
          }
        }
      }

      if (params.split_rule == kRangerSplitMaxstat && is_reg && feat_best_pos >= 0 && feat_max_t > 0.0) {
        const double neg_log_p = RFMaxstatNegLogP(feat_max_t, feat_p_first, feat_p_last);
        if (neg_log_p >= maxstat_thresh &&
            (neg_log_p > best.score || (neg_log_p == best.score && (best.feat_id < 0 || feat_id < best.feat_id)))) {
          best.score = neg_log_p;
          best.imp_gain = std::max(0.0, feat_best_imp);
          best.feat_id = feat_id;
          best.default_left = feat_best_def_left;
          best.is_cat = is_cat_order ? 1u : 0u;
          best.bin_thr = static_cast<uint8_t>(order_bins[static_cast<size_t>(feat_best_pos)]);
          best.next_bin = next_bin(feat_best_pos);
          best.child_const = child_const_bits(feat_best_pos, feat_best_def_left != 0u);
          if (is_cat_order) {
            std::memset(best.cat_mask, 0, sizeof(best.cat_mask));
            for (int32_t k = 0; k <= feat_best_pos; ++k) {
              CatBitsetSet(best.cat_mask, static_cast<uint8_t>(order_bins[static_cast<size_t>(k)]));
            }
          }
        }
      }
      return true;
    };

    bool varies = false;  // whether a tried feature could be split at all
    if (sklearn_rules && uniform_select) {
      if (static_cast<int32_t>(const_trail.size()) < total_feats) {
        auto try_cand = [&](int32_t feat_id) {
          if (is_known_const(feat_id)) return;
          if (eval_feature(feat_id)) {
            varies = true;
          } else {
            mark_known_const(feat_id);
          }
        };
        for (int32_t f : always_list) {
          try_cand(f);
          if (air_mode) try_cand(f + P);
        }
        if (total_pool > 0 && mtry > 0 && static_cast<int32_t>(const_trail.size()) < total_feats) {
          if (mtry >= total_pool) {
            for (int32_t f : non_always_pool) {
              try_cand(f);
              if (air_mode) try_cand(f + P);
            }
          } else {
            const int32_t rot = (total_pool <= 32) ? 0 : UniformBijectionRotation(task.key, total_pool);
            for (int32_t k = 0; k < total_pool && (k < mtry || !varies); ++k) {
              const int32_t slot = UniformBijectionPermuteWithRot(task.key, k, total_pool, pool_feistel_bits, rot);
              const int32_t feat_id = (slot < pool_n) ? non_always_pool[static_cast<size_t>(slot)]
                                                      : (non_always_pool[static_cast<size_t>(slot - pool_n)] + P);
              try_cand(feat_id);
              if (static_cast<int32_t>(const_trail.size()) == total_feats) break;
            }
          }
        }
      }
    } else {
      SampleCandidateFeatures(input, params, tree_id, task.key, mtry, air_mode, always_mask, always_list,
                              non_always_pool, &cands);
      int32_t drawn = mtry;
      for (size_t ci = 0;; ++ci) {
        if (ci == cands.size()) {
          if (!sklearn_rules || varies || static_cast<int32_t>(const_trail.size()) == total_feats) break;
          // Ask for twice as many features each time; the result does not depend on that.
          SampleCandidateFeatures(input, params, tree_id, task.key, drawn, air_mode, always_mask, always_list,
                                  non_always_pool, &cands, drawn);
          drawn *= 2;
          ci = 0;
          if (cands.empty()) break;
        } else if (varies && drawn > mtry) {
          break;  // of the features beyond mtry, only the first that varies counts
        }
        const int32_t feat_id = cands[ci];
        if (sklearn_rules && is_known_const(feat_id)) continue;
        if (eval_feature(feat_id)) {
          varies = true;
        } else if (sklearn_rules) {
          mark_known_const(feat_id);
        }
      }
    }

    if (best.feat_id < 0) {
      if (params.quantreg != 0 && is_reg) {
        quant_leaf_ranges.push_back({nid, {st, en}});
      }
      continue;
    }

    // Partition active rows in-place around best split.
    const bool best_shadow = (best.feat_id >= P);
    const int32_t best_real_f = best_shadow ? (best.feat_id - P) : best.feat_id;
    const uint8_t* best_col = binned.bins.data() + static_cast<size_t>(best_real_f) * static_cast<size_t>(n);

    int32_t mid = st;
    bool has_missing = false;
    for (int32_t i = st; i < en; ++i) {
      const int32_t r = row_idx[static_cast<size_t>(i)];
      const int32_t src_r = best_shadow
                                ? RFFeistelPermute(r, n, feistel_bits, air_perm_seed, static_cast<uint32_t>(best_real_f))
                                : r;
      const uint8_t b = best_col[src_r];
      bool go_left = false;
      if (b == kRangerMissingBin) {
        go_left = (best.default_left != 0u);
        has_missing = true;
      } else if (best.is_cat != 0u) {
        go_left = CatBitsetTest(best.cat_mask, b);
      } else {
        go_left = (b <= best.bin_thr);
      }
      if (go_left) {
        std::swap(row_idx[static_cast<size_t>(mid)], row_idx[static_cast<size_t>(i)]);
        std::swap(node_w[static_cast<size_t>(mid)], node_w[static_cast<size_t>(i)]);
        if (is_reg) {
          std::swap(node_wy[static_cast<size_t>(mid)], node_wy[static_cast<size_t>(i)]);
        } else {
          std::swap(node_cls[static_cast<size_t>(mid)], node_cls[static_cast<size_t>(i)]);
        }
        ++mid;
      }
    }

    if (mid <= st || mid >= en) {
      if (params.quantreg != 0 && is_reg) {
        quant_leaf_ranges.push_back({nid, {st, en}});
      }
      continue;
    }

    // Record impurity / AIR importance.
    if (best_shadow) {
      (*imp_shadow)[static_cast<size_t>(best_real_f)] += best.imp_gain;
    } else {
      (*imp_real)[static_cast<size_t>(best_real_f)] += best.imp_gain;
    }

    // Note: for AIR shadow splits, the tree only uses the real split feature for prediction
    // (or in ranger's AIR implementation, splits on shadow variables still partition the tree using
    // the permuted feature during training to keep bias=0, while real predictions use real_f).
    const int32_t left_id = add_node();
    const int32_t right_id = add_node();
    tree->left_child[static_cast<size_t>(nid)] = left_id;
    tree->right_child[static_cast<size_t>(nid)] = right_id;
    tree->split_feature[static_cast<size_t>(nid)] = best_real_f;
    tree->split_bin[static_cast<size_t>(nid)] = best.bin_thr;
    tree->default_left[static_cast<size_t>(nid)] =
        ranger_detail::MissingSide(params, has_missing, best.default_left, mid - st, en - mid);
    tree->is_cat_split[static_cast<size_t>(nid)] = best.is_cat;
    if (best.is_cat != 0u) {
      const int32_t m_off = static_cast<int32_t>(tree->cat_bitsets.size());
      tree->cat_mask_offset[static_cast<size_t>(nid)] = m_off;
      for (int k = 0; k < 4; ++k) tree->cat_bitsets.push_back(best.cat_mask[k]);
      tree->split_threshold[static_cast<size_t>(nid)] = 0.0;
    } else {
      binned.SetNumericSplit(best_real_f, best.bin_thr, best.next_bin, nid, tree);
    }

    const auto child_key = [&](int32_t id, bool right) {
      return sklearn_rules ? GeurtsChildKey(task.key, right) : static_cast<uint64_t>(id);
    };
    if (sklearn_rules) {
      unwind_guard.active = false;
      stack.push_back(NodeTask{-1, static_cast<int32_t>(entry_const_mark), 0, 0, 0u, -1});
    }
    const int32_t left_extra = (sklearn_rules && (best.child_const & 1u) != 0u) ? best.feat_id : -1;
    const int32_t right_extra = (sklearn_rules && (best.child_const & 2u) != 0u) ? best.feat_id : -1;
    stack.push_back(NodeTask{right_id, mid, en, task.depth + 1, child_key(right_id, true), right_extra});
    stack.push_back(NodeTask{left_id, st, mid, task.depth + 1, child_key(left_id, false), left_extra});
  }

  // Finalize compact CSR leaf value store for quantile regression forests (Meinshausen 2006).
  if (params.quantreg != 0 && is_reg) {
    const int32_t n_nodes = static_cast<int32_t>(tree->left_child.size());
    std::vector<std::pair<int32_t, int32_t>> node_range(static_cast<size_t>(n_nodes), {0, 0});
    for (const auto& kv : quant_leaf_ranges) {
      node_range[static_cast<size_t>(kv.first)] = kv.second;
    }
    tree->leaf_y_offsets.assign(static_cast<size_t>(n_nodes) + 1, 0);
    for (int32_t nid = 0; nid < n_nodes; ++nid) {
      const auto rg = node_range[static_cast<size_t>(nid)];
      for (int32_t i = rg.first; i < rg.second; ++i) {
        const int32_t r = row_idx[static_cast<size_t>(i)];
        tree->leaf_y_vals.push_back(input.y[r]);
        tree->leaf_y_weights.push_back(static_cast<float>((*tree_inbag)[static_cast<size_t>(r)]));
      }
      tree->leaf_y_offsets[static_cast<size_t>(nid) + 1] = static_cast<int32_t>(tree->leaf_y_vals.size());
    }
  }
}

}  // namespace

std::unique_ptr<RangerForestModel> FitRangerForestCPU(const RangerFitInput& input,
                                                      const RangerParams& given_params) {
  if (input.x == nullptr || input.y == nullptr || input.n_rows <= 0 || input.n_features <= 0) {
    Log::Fatal("FitRangerForestCPU: x, y must be non-null and n_rows, n_features > 0.");
  }
  if (given_params.split_rule == kRangerSplitGeurts) {
    return ranger_detail::FitGeurtsForestCPU(input, given_params);
  }
  const RangerParams params = ResolveRangerParams(input, given_params);
  const int32_t n = input.n_rows;
  const int32_t P = input.n_features;
  const int32_t T = std::max(1, params.num_trees);
  const int32_t C = (params.task_type == kRangerTaskRegression) ? 1 : std::max(2, input.num_classes);
  const int32_t n_threads = (params.num_threads > 0) ? params.num_threads : OMP_NUM_THREADS();
  const int32_t mtry = (params.mtry > 0) ? params.mtry : std::max<int32_t>(1, static_cast<int32_t>(std::sqrt(static_cast<double>(P))));
  const bool air_mode = (params.importance_mode == kRangerImpImpurityCorrected);

  BinnedRangerData binned = BinForForest(input, params, n_threads);

  std::vector<double> class_w(static_cast<size_t>(C), 1.0);
  if (input.class_weights != nullptr && params.task_type != kRangerTaskRegression) {
    for (int32_t c = 0; c < C; ++c) class_w[static_cast<size_t>(c)] = std::max(0.0, input.class_weights[c]);
  }

  std::vector<double> y_log, y_log1m;
  if (params.task_type == kRangerTaskRegression && params.split_rule == kRangerSplitBeta) {
    y_log.resize(static_cast<size_t>(n));
    y_log1m.resize(static_cast<size_t>(n));
    for (int32_t r = 0; r < n; ++r) {
      const double yv = std::max(1e-6, std::min(1.0 - 1e-6, static_cast<double>(input.y[r])));
      y_log[static_cast<size_t>(r)] = std::log(yv);
      y_log1m[static_cast<size_t>(r)] = std::log1p(-yv);
    }
  }

  std::vector<uint8_t> always_mask(static_cast<size_t>(P), 0u);
  std::vector<int32_t> always_list;
  if (input.always_split_vars != nullptr && input.n_always_split > 0) {
    for (int32_t i = 0; i < input.n_always_split; ++i) {
      const int32_t f = input.always_split_vars[i];
      if (f >= 0 && f < P && always_mask[static_cast<size_t>(f)] == 0u) {
        always_mask[static_cast<size_t>(f)] = 1u;
        always_list.push_back(f);
      }
    }
  }
  std::vector<int32_t> non_always_pool;
  non_always_pool.reserve(static_cast<size_t>(P));
  for (int32_t f = 0; f < P; ++f) {
    if (always_mask[static_cast<size_t>(f)] == 0u) non_always_pool.push_back(f);
  }

  auto model = std::make_unique<RangerForestModel>();
  model->params = params;
  model->n_rows = n;
  model->n_features = P;
  model->num_classes = C;
  model->used_cuda = false;
  model->num_bins = binned.num_bins;
  model->bin_offsets = binned.bin_offsets;
  model->bin_bounds = binned.bin_bounds;
  model->is_categorical = binned.is_categorical;
  model->trees.resize(static_cast<size_t>(T));

  std::vector<uint16_t> inbag_all(static_cast<size_t>(n) * static_cast<size_t>(T), 0u);
  std::vector<std::vector<double>> tree_imp_real(static_cast<size_t>(T), std::vector<double>(static_cast<size_t>(P), 0.0));
  std::vector<std::vector<double>> tree_imp_shadow(static_cast<size_t>(T), std::vector<double>(static_cast<size_t>(P), 0.0));

  #pragma omp parallel num_threads(n_threads)
  {
    std::vector<uint16_t> tree_inbag;
    #pragma omp for schedule(dynamic, 1)
    for (int32_t t = 0; t < T; ++t) {
      GrowSingleTreeCPU(input, params, binned, class_w, y_log, y_log1m,
                        always_mask, always_list, non_always_pool,
                        t, mtry, air_mode, &tree_inbag, &model->trees[static_cast<size_t>(t)],
                        &tree_imp_real[static_cast<size_t>(t)],
                        &tree_imp_shadow[static_cast<size_t>(t)]);
      for (int32_t r = 0; r < n; ++r) {
        inbag_all[static_cast<size_t>(r) * static_cast<size_t>(T) + static_cast<size_t>(t)] = tree_inbag[static_cast<size_t>(r)];
      }
    }
  }

  // Aggregate impurity / AIR importances in strict tree order t = 0..T-1 for bit-exact thread invariance.
  model->importance_raw.assign(static_cast<size_t>(P), 0.0);
  model->importance_normalized.assign(static_cast<size_t>(P), 0.0);
  if (params.importance_mode == kRangerImpImpurity || params.importance_mode == kRangerImpImpurityCorrected) {
    const double inv_t = 1.0 / static_cast<double>(T);
    double total = 0.0;
    for (int32_t f = 0; f < P; ++f) {
      double r_acc = 0.0;
      double s_acc = 0.0;
      for (int32_t t = 0; t < T; ++t) {
        r_acc += tree_imp_real[static_cast<size_t>(t)][static_cast<size_t>(f)];
        s_acc += tree_imp_shadow[static_cast<size_t>(t)][static_cast<size_t>(f)];
      }
      const double raw_val = air_mode ? ((r_acc - s_acc) * inv_t) : (r_acc * inv_t);
      model->importance_raw[static_cast<size_t>(f)] = raw_val;
      if (raw_val > 0.0) total += raw_val;
    }
    for (int32_t f = 0; f < P; ++f) {
      model->importance_normalized[static_cast<size_t>(f)] =
          (total > 0.0) ? (model->importance_raw[static_cast<size_t>(f)] / total) : 0.0;
    }
    if (params.sklearn_rules != 0 && !air_mode) AverageTreeImportances(tree_imp_real, &model->importance_normalized);
  }

  ComputeOOBAndPermImportance(input, params, binned, inbag_all, model.get());

  if (params.keep_inbag != 0) {
    model->inbag_counts = std::move(inbag_all);
  }
  return model;
}

void RangerForestModel::Predict(const float* x, int32_t n_test, int32_t se_mode, int32_t num_threads,
                                double* out_preds, double* out_se) const {
  if (x == nullptr || out_preds == nullptr || n_test <= 0) return;
  const int32_t T = static_cast<int32_t>(trees.size());
  const bool is_reg = (params.task_type == kRangerTaskRegression);
  const bool is_prob = (params.task_type == kRangerTaskProbability);
  const int32_t C = num_classes;
  const int32_t out_dim = is_reg ? 1 : C;
  const bool want_se = (se_mode != kRangerSENone && out_se != nullptr);
  if (want_se && inbag_counts.empty()) {
    Log::Fatal("RangerForestModel::Predict: standard errors (jack/infjack) require keep_inbag=True during fit.");
  }
  if (T <= 0) {
    const size_t total = static_cast<size_t>(n_test) * static_cast<size_t>(out_dim);
    std::fill(out_preds, out_preds + total, std::numeric_limits<double>::quiet_NaN());
    if (want_se) std::fill(out_se, out_se + total, std::numeric_limits<double>::quiet_NaN());
    return;
  }

#ifdef USE_CUDA
  if (used_cuda || params.device_type == kRangerDeviceCUDA) {
    if (ranger_detail::RangerPredictCUDA(*this, x, n_test, se_mode, out_preds, out_se)) {
      return;
    }
  }
#endif

  const int32_t n_thr = (num_threads > 0) ? num_threads : OMP_NUM_THREADS();
  const RangerPredictCache* cache_ptr = GetPredictCacheIfWorthwhile(*this, n_test, n_thr);
  const double inv_t = 1.0 / static_cast<double>(T);
  const size_t stride = static_cast<size_t>(n_features);

  // Cold-cache small-batch path: avoid O(total nodes) cache construction for tiny batches.
  if (cache_ptr == nullptr && !want_se) {
    const int32_t eff_thr = std::max(1, std::min(n_thr, n_test));
    (void)eff_thr;
    OMP_INIT_EX();
    #pragma omp parallel num_threads(eff_thr)
    {
      OMP_LOOP_EX_BEGIN();
      std::vector<double> acc(static_cast<size_t>(out_dim), 0.0);
      #pragma omp for schedule(static)
      for (int32_t r = 0; r < n_test; ++r) {
        const float* x_row = x + static_cast<size_t>(r) * stride;
        std::fill(acc.begin(), acc.end(), 0.0);
        for (int32_t t = 0; t < T; ++t) {
          const RangerTree& tree = trees[static_cast<size_t>(t)];
          const int32_t leaf = TraverseTreeRaw(tree, *this, x_row);
          AccumulateRawLeaf(tree, leaf, params.task_type, C, acc.data());
        }
        double* dst = out_preds + static_cast<size_t>(r) * static_cast<size_t>(out_dim);
        for (int32_t d = 0; d < out_dim; ++d) dst[d] = acc[static_cast<size_t>(d)] * inv_t;
      }
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
    return;
  }

  if (!want_se) {
    const RangerPredictCache& cache = *cache_ptr;
    const bool precomp_cats = cache.any_cat && !cache.cat_feats.empty();
    const size_t n_cat_slots = cache.cat_feats.size();
    const int32_t* slot_map = cache.feat_to_cat_slot.empty() ? nullptr : cache.feat_to_cat_slot.data();
    const int32_t eff_thr = std::max(1, std::min(n_thr, n_test));
    (void)eff_thr;
    const size_t bytes_per_row = stride * sizeof(float) + static_cast<size_t>(out_dim) * sizeof(double);
    const int32_t max_chunk = static_cast<int32_t>(
        std::max<size_t>(64, std::min<size_t>(32768, (16u * 1024u * 1024u) / std::max<size_t>(bytes_per_row, 16u))));

    OMP_INIT_EX();
    #pragma omp parallel num_threads(eff_thr)
    {
      OMP_LOOP_EX_BEGIN();
      const int32_t tid = omp_get_thread_num();
      const int32_t n_t = CurrentOmpNumThreads();
      const int32_t r_start = static_cast<int32_t>((static_cast<int64_t>(n_test) * tid) / n_t);
      const int32_t r_end = static_cast<int32_t>((static_cast<int64_t>(n_test) * (tid + 1)) / n_t);
      std::vector<uint8_t> chunk_cat_slots;

      for (int32_t c0 = r_start; c0 < r_end;) {
        const int32_t chunk_n = std::min(max_chunk, r_end - c0);
        const float* x_chunk = x + static_cast<size_t>(c0) * stride;
        double* out_chunk = out_preds + static_cast<size_t>(c0) * static_cast<size_t>(out_dim);
        std::fill(out_chunk, out_chunk + static_cast<size_t>(chunk_n) * static_cast<size_t>(out_dim), 0.0);

        const bool chunk_finite =
            ShouldCheckBlockFinite(n_features, T) && IsAllFinite(x_chunk, static_cast<size_t>(chunk_n) * stride);
        if (precomp_cats) {
          chunk_cat_slots.resize(static_cast<size_t>(chunk_n) * n_cat_slots);
          FillBlockCatSlots(*this, cache.cat_feats, x_chunk, chunk_n, stride, chunk_cat_slots.data());
        }

        for (int32_t t = 0; t < T; ++t) {
          const CompactTree& ct = cache.trees[static_cast<size_t>(t)];
          if (!ct.use_fallback && !ct.has_cat) {
            const CompactNumNode* nodes = ct.num_nodes.data();
            if (is_reg) {
              auto emit = [&](int32_t local_r, const CompactNumNode& node) {
                out_chunk[static_cast<size_t>(local_r)] += node.leaf_val;
              };
              if (chunk_finite) {
                TraverseNumBlock<true>(nodes, x_chunk, chunk_n, stride, emit);
              } else {
                TraverseNumBlock<false>(nodes, x_chunk, chunk_n, stride, emit);
              }
            } else if (is_prob) {
              const double* lv_base = ct.leaf_values.data();
              auto emit = [&](int32_t local_r, const CompactNumNode& node) {
                double* dst = out_chunk + static_cast<size_t>(local_r) * static_cast<size_t>(C);
                if (node.split.feat_dl != kCompactImpureLeaf) {
                  dst[node.split.feat_dl] += 1.0;
                } else {
                  const double* lv = lv_base + static_cast<size_t>(-(node.left + 1)) * static_cast<size_t>(C);
                  for (int32_t c = 0; c < C; ++c) dst[c] += lv[c];
                }
              };
              if (chunk_finite) {
                TraverseNumBlock<true>(nodes, x_chunk, chunk_n, stride, emit);
              } else {
                TraverseNumBlock<false>(nodes, x_chunk, chunk_n, stride, emit);
              }
            } else {
              auto emit = [&](int32_t local_r, const CompactNumNode& node) {
                out_chunk[static_cast<size_t>(local_r) * static_cast<size_t>(C) +
                          static_cast<size_t>(node.split.feat_dl)] += 1.0;
              };
              if (chunk_finite) {
                TraverseNumBlock<true>(nodes, x_chunk, chunk_n, stride, emit);
              } else {
                TraverseNumBlock<false>(nodes, x_chunk, chunk_n, stride, emit);
              }
            }
          } else if (!ct.use_fallback && ct.has_cat) {
            const CompactCatNode* nodes = ct.cat_nodes.data();
            const RangerTree& raw_tree = trees[static_cast<size_t>(t)];
            for (int32_t local_r = 0; local_r < chunk_n; ++local_r) {
              const uint8_t* cat_ptr = precomp_cats
                                           ? (chunk_cat_slots.data() + static_cast<size_t>(local_r) * n_cat_slots)
                                           : nullptr;
              const CompactCatNode& node = TraverseCatSingleRow(
                  nodes, raw_tree, *this, slot_map, x_chunk + static_cast<size_t>(local_r) * stride, cat_ptr);
              AccumulateCatLeaf(node, ct, params.task_type, C,
                                out_chunk + static_cast<size_t>(local_r) * static_cast<size_t>(out_dim));
            }
          } else {
            const RangerTree& raw_tree = trees[static_cast<size_t>(t)];
            for (int32_t local_r = 0; local_r < chunk_n; ++local_r) {
              const int32_t leaf = TraverseTreeRaw(raw_tree, *this, x_chunk + static_cast<size_t>(local_r) * stride);
              AccumulateRawLeaf(raw_tree, leaf, params.task_type, C,
                                out_chunk + static_cast<size_t>(local_r) * static_cast<size_t>(out_dim));
            }
          }
        }

        const size_t n_vals = static_cast<size_t>(chunk_n) * static_cast<size_t>(out_dim);
        for (size_t i = 0; i < n_vals; ++i) {
          out_chunk[i] *= inv_t;
        }
        c0 += chunk_n;
      }
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
    return;
  }

  // Standard error path (jackknife / infinitesimal jackknife): uses compact cache when warm or batch >= threshold.
  const bool precomp_cats = (cache_ptr != nullptr) && cache_ptr->any_cat && !cache_ptr->cat_feats.empty();
  const size_t n_cat_slots = precomp_cats ? cache_ptr->cat_feats.size() : 0u;
  const int32_t eff_thr = std::max(1, std::min(n_thr, n_test));
  (void)eff_thr;
  OMP_INIT_EX();
  #pragma omp parallel num_threads(eff_thr)
  {
    OMP_LOOP_EX_BEGIN();
    std::vector<double> per_tree(static_cast<size_t>(T) * static_cast<size_t>(out_dim), 0.0);
    std::vector<double> acc(static_cast<size_t>(out_dim), 0.0);
    std::vector<uint8_t> row_cat_slots;
    if (precomp_cats) row_cat_slots.resize(n_cat_slots, kRangerMissingBin);
    const uint8_t* cat_slots_ptr = precomp_cats ? row_cat_slots.data() : nullptr;

    #pragma omp for schedule(static)
    for (int32_t r = 0; r < n_test; ++r) {
      const float* x_row = x + static_cast<size_t>(r) * stride;
      if (precomp_cats) FillBlockCatSlots(*this, cache_ptr->cat_feats, x_row, 1, stride, row_cat_slots.data());
      std::fill(acc.begin(), acc.end(), 0.0);
      if (!is_reg && !is_prob) {
        std::fill(per_tree.begin(), per_tree.end(), 0.0);
      }

      for (int32_t t = 0; t < T; ++t) {
        const RangerTree& tree = trees[static_cast<size_t>(t)];
        const int32_t leaf =
            (cache_ptr != nullptr)
                ? TraverseCompactSingleRow(cache_ptr->trees[static_cast<size_t>(t)], tree, *this, *cache_ptr,
                                           x_row, -1, nullptr, cat_slots_ptr)
                : TraverseTreeRaw(tree, *this, x_row);
        if (is_reg) {
          const double v = tree.node_values[static_cast<size_t>(leaf)];
          acc[0] += v;
          per_tree[static_cast<size_t>(t)] = v;
        } else if (is_prob) {
          for (int32_t c = 0; c < C; ++c) {
            const double v = tree.node_values[static_cast<size_t>(leaf) * static_cast<size_t>(C) + static_cast<size_t>(c)];
            acc[static_cast<size_t>(c)] += v;
            per_tree[static_cast<size_t>(t) * static_cast<size_t>(C) + static_cast<size_t>(c)] = v;
          }
        } else {
          const uint32_t best_c =
              HardVoteBestClass(tree.node_values.data() + static_cast<size_t>(leaf) * static_cast<size_t>(C), C);
          acc[static_cast<size_t>(best_c)] += 1.0;
          per_tree[static_cast<size_t>(t) * static_cast<size_t>(C) + static_cast<size_t>(best_c)] = 1.0;
        }
      }

      for (int32_t d = 0; d < out_dim; ++d) {
        out_preds[static_cast<size_t>(r) * static_cast<size_t>(out_dim) + static_cast<size_t>(d)] =
            acc[static_cast<size_t>(d)] * inv_t;
      }

      for (int32_t d = 0; d < out_dim; ++d) {
        const double y_bar = acc[static_cast<size_t>(d)] * inv_t;
        double tree_var = 0.0;
        for (int32_t t = 0; t < T; ++t) {
          const double diff = per_tree[static_cast<size_t>(t) * static_cast<size_t>(out_dim) + static_cast<size_t>(d)] - y_bar;
          tree_var += diff * diff;
        }
        tree_var *= inv_t;

        double var_est = 0.0;
        if (se_mode == kRangerSEInfJack) {
          // Wager, Hastie & Efron (2014) Eq. 7 bias-corrected Infinitesimal Jackknife:
          //   V_IJ-U = sum_i Cov_*(N_{b,i}, y_b)^2 - (n / B) * Var_*(y_b)
          double cov2_sum = 0.0;
          for (int32_t i = 0; i < n_rows; ++i) {
            const uint16_t* ib_i = inbag_counts.data() + static_cast<size_t>(i) * static_cast<size_t>(T);
            double sum_n = 0.0;
            double sum_ny = 0.0;
            for (int32_t t = 0; t < T; ++t) {
              const double nib = static_cast<double>(ib_i[t]);
              if (nib > 0.0) {
                sum_n += nib;
                sum_ny += nib * per_tree[static_cast<size_t>(t) * static_cast<size_t>(out_dim) + static_cast<size_t>(d)];
              }
            }
            const double cov = (sum_ny - sum_n * y_bar) * inv_t;
            cov2_sum += cov * cov;
          }
          const double bias = (static_cast<double>(n_rows) * inv_t) * tree_var;
          var_est = std::max(0.0, cov2_sum - bias);
        } else {
          // Bias-corrected Jackknife-after-bootstrap (Efron 1992 / Wager et al. 2014 / ranger se="jack").
          double jack_sum = 0.0;
          int32_t valid_i = 0;
          for (int32_t i = 0; i < n_rows; ++i) {
            const uint16_t* ib_i = inbag_counts.data() + static_cast<size_t>(i) * static_cast<size_t>(T);
            double oob_y_sum = 0.0;
            int32_t oob_c = 0;
            for (int32_t t = 0; t < T; ++t) {
              if (ib_i[t] == 0u) {
                oob_y_sum += per_tree[static_cast<size_t>(t) * static_cast<size_t>(out_dim) + static_cast<size_t>(d)];
                ++oob_c;
              }
            }
            if (oob_c > 0) {
              const double y_minus_i = oob_y_sum / static_cast<double>(oob_c);
              const double diff = y_minus_i - y_bar;
              jack_sum += diff * diff;
              ++valid_i;
            }
          }
          if (valid_i > 1) {
            const double scale = static_cast<double>(valid_i - 1) / static_cast<double>(valid_i);
            const double bias = (std::exp(1.0) - 1.0) * (static_cast<double>(valid_i) * inv_t) * tree_var;
            var_est = std::max(0.0, scale * jack_sum - bias);
          }
        }
        out_se[static_cast<size_t>(r) * static_cast<size_t>(out_dim) + static_cast<size_t>(d)] = std::sqrt(var_est);
      }
    }
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
}

void RangerForestModel::PredictTerminalNodes(const float* x, int32_t n_test, int32_t num_threads,
                                             int32_t* out_nodes) const {
  if (x == nullptr || out_nodes == nullptr || n_test <= 0 || trees.empty()) return;
#ifdef USE_CUDA
  if (used_cuda || params.device_type == kRangerDeviceCUDA) {
    if (ranger_detail::RangerPredictTerminalNodesCUDA(*this, x, n_test, out_nodes)) {
      return;
    }
  }
#endif
  const int32_t T = static_cast<int32_t>(trees.size());
  const int32_t n_thr = (num_threads > 0) ? num_threads : OMP_NUM_THREADS();
  const RangerPredictCache* cache_ptr = GetPredictCacheIfWorthwhile(*this, n_test, n_thr);
  const int32_t eff_thr = std::max(1, std::min(n_thr, n_test));
  (void)eff_thr;
  const size_t stride = static_cast<size_t>(n_features);

  if (cache_ptr == nullptr) {
    #pragma omp parallel for num_threads(eff_thr) schedule(static)
    for (int32_t r = 0; r < n_test; ++r) {
      const float* x_row = x + static_cast<size_t>(r) * stride;
      int32_t* dst = out_nodes + static_cast<size_t>(r) * static_cast<size_t>(T);
      for (int32_t t = 0; t < T; ++t) {
        dst[t] = TraverseTreeRaw(trees[static_cast<size_t>(t)], *this, x_row);
      }
    }
    return;
  }

  const RangerPredictCache& cache = *cache_ptr;
  const bool precomp_cats = cache.any_cat && !cache.cat_feats.empty();
  const size_t n_cat_slots = cache.cat_feats.size();
  const int32_t* slot_map = cache.feat_to_cat_slot.empty() ? nullptr : cache.feat_to_cat_slot.data();

  constexpr int32_t kTreeTile = 16;
  const size_t bytes_per_row = stride * sizeof(float) + static_cast<size_t>(kTreeTile) * sizeof(int32_t);
  const int32_t max_chunk = static_cast<int32_t>(
      std::max<size_t>(64, std::min<size_t>(32768, (16u * 1024u * 1024u) / std::max<size_t>(bytes_per_row, 16u))));

  OMP_INIT_EX();
  #pragma omp parallel num_threads(eff_thr)
  {
    OMP_LOOP_EX_BEGIN();
    const int32_t tid = omp_get_thread_num();
    const int32_t n_t = CurrentOmpNumThreads();
    const int32_t r_start = static_cast<int32_t>((static_cast<int64_t>(n_test) * tid) / n_t);
    const int32_t r_end = static_cast<int32_t>((static_cast<int64_t>(n_test) * (tid + 1)) / n_t);
    std::vector<int32_t> tile;
    std::vector<uint8_t> chunk_cat_slots;

    for (int32_t c0 = r_start; c0 < r_end;) {
      const int32_t chunk_n = std::min(max_chunk, r_end - c0);
      const float* x_chunk = x + static_cast<size_t>(c0) * stride;
      const bool chunk_finite =
          ShouldCheckBlockFinite(n_features, T) && IsAllFinite(x_chunk, static_cast<size_t>(chunk_n) * stride);
      if (precomp_cats) {
        chunk_cat_slots.resize(static_cast<size_t>(chunk_n) * n_cat_slots);
        FillBlockCatSlots(*this, cache.cat_feats, x_chunk, chunk_n, stride, chunk_cat_slots.data());
      }

      for (int32_t t0 = 0; t0 < T;) {
        const int32_t t_cnt = std::min(kTreeTile, T - t0);
        tile.resize(static_cast<size_t>(t_cnt) * static_cast<size_t>(chunk_n));

        for (int32_t ti = 0; ti < t_cnt; ++ti) {
          const int32_t t = t0 + ti;
          int32_t* tile_col = tile.data() + static_cast<size_t>(ti) * static_cast<size_t>(chunk_n);
          const CompactTree& ct = cache.trees[static_cast<size_t>(t)];
          if (!ct.use_fallback && !ct.has_cat) {
            const CompactNumNode* nodes = ct.num_nodes.data();
            auto emit = [&](int32_t local_r, const CompactNumNode& node) {
              tile_col[local_r] = node.right;
            };
            if (chunk_finite) {
              TraverseNumBlock<true>(nodes, x_chunk, chunk_n, stride, emit);
            } else {
              TraverseNumBlock<false>(nodes, x_chunk, chunk_n, stride, emit);
            }
          } else if (!ct.use_fallback && ct.has_cat) {
            const CompactCatNode* nodes = ct.cat_nodes.data();
            const RangerTree& raw_tree = trees[static_cast<size_t>(t)];
            for (int32_t local_r = 0; local_r < chunk_n; ++local_r) {
              const uint8_t* cat_ptr = precomp_cats
                                           ? (chunk_cat_slots.data() + static_cast<size_t>(local_r) * n_cat_slots)
                                           : nullptr;
              tile_col[local_r] = TraverseCatSingleRow(
                  nodes, raw_tree, *this, slot_map, x_chunk + static_cast<size_t>(local_r) * stride, cat_ptr).right;
            }
          } else {
            const RangerTree& raw_tree = trees[static_cast<size_t>(t)];
            for (int32_t local_r = 0; local_r < chunk_n; ++local_r) {
              tile_col[local_r] = TraverseTreeRaw(raw_tree, *this, x_chunk + static_cast<size_t>(local_r) * stride);
            }
          }
        }

        // Transpose [t_cnt, chunk_n] -> row-major out_nodes[c0..c0+chunk_n, t0..t0+t_cnt).
        for (int32_t local_r = 0; local_r < chunk_n; ++local_r) {
          int32_t* dst = out_nodes + static_cast<size_t>(c0 + local_r) * static_cast<size_t>(T) +
                         static_cast<size_t>(t0);
          for (int32_t ti = 0; ti < t_cnt; ++ti) {
            dst[ti] = tile[static_cast<size_t>(ti) * static_cast<size_t>(chunk_n) + static_cast<size_t>(local_r)];
          }
        }
        t0 += t_cnt;
      }
      c0 += chunk_n;
    }
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
}

void RangerForestModel::PredictQuantiles(const float* x, int32_t n_test,
                                         const double* quantiles, int32_t n_quantiles,
                                         int32_t num_threads, double* out_quantiles) const {
  if (params.quantreg == 0 || params.task_type != kRangerTaskRegression) {
    Log::Fatal("RangerForestModel::PredictQuantiles: model was not trained with quantreg=True.");
  }
  if (x == nullptr || quantiles == nullptr || out_quantiles == nullptr ||
      n_test <= 0 || n_quantiles <= 0) {
    return;
  }
  const int32_t T = static_cast<int32_t>(trees.size());
  if (T <= 0) {
    std::fill(out_quantiles,
              out_quantiles + static_cast<size_t>(n_test) * static_cast<size_t>(n_quantiles),
              std::numeric_limits<double>::quiet_NaN());
    return;
  }

#ifdef USE_CUDA
  if (used_cuda || params.device_type == kRangerDeviceCUDA) {
    if (ranger_detail::RangerPredictQuantilesCUDA(*this, x, n_test, quantiles, n_quantiles, out_quantiles)) {
      return;
    }
  }
#endif

  const int32_t n_thr = (num_threads > 0) ? num_threads : OMP_NUM_THREADS();
  const RangerPredictCache* cache_ptr = GetPredictCacheIfWorthwhile(*this, n_test, n_thr);
  const int32_t eff_thr = std::max(1, std::min(n_thr, n_test));
  (void)eff_thr;
  const double inv_t = 1.0 / static_cast<double>(T);
  const size_t stride = static_cast<size_t>(n_features);

  auto emit_row_quantiles = [&](std::vector<std::pair<float, double>>* obs_ptr, double* dst) {
    auto& obs = *obs_ptr;
    if (obs.empty()) {
      for (int32_t q = 0; q < n_quantiles; ++q) dst[q] = std::numeric_limits<double>::quiet_NaN();
      return;
    }
    std::sort(obs.begin(), obs.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    double total_w = 0.0;
    for (const auto& kv : obs) total_w += kv.second;
    for (int32_t q = 0; q < n_quantiles; ++q) {
      const double target = std::max(0.0, std::min(1.0, quantiles[q])) * total_w;
      double acc = 0.0;
      double val = static_cast<double>(obs.back().first);
      for (const auto& kv : obs) {
        acc += kv.second;
        if (acc >= target) {
          val = static_cast<double>(kv.first);
          break;
        }
      }
      dst[q] = val;
    }
  };

  if (cache_ptr == nullptr) {
    OMP_INIT_EX();
    #pragma omp parallel num_threads(eff_thr)
    {
      OMP_LOOP_EX_BEGIN();
      std::vector<std::pair<float, double>> obs;
      obs.reserve(1024);
      #pragma omp for schedule(static)
      for (int32_t r = 0; r < n_test; ++r) {
        obs.clear();
        const float* x_row = x + static_cast<size_t>(r) * stride;
        for (int32_t t = 0; t < T; ++t) {
          const RangerTree& tree = trees[static_cast<size_t>(t)];
          const int32_t leaf = TraverseTreeRaw(tree, *this, x_row);
          const int32_t off0 = tree.leaf_y_offsets[static_cast<size_t>(leaf)];
          const int32_t off1 = tree.leaf_y_offsets[static_cast<size_t>(leaf) + 1];
          double leaf_w = 0.0;
          for (int32_t k = off0; k < off1; ++k) leaf_w += static_cast<double>(tree.leaf_y_weights[static_cast<size_t>(k)]);
          if (!(leaf_w > 0.0)) continue;
          const double w_scale = inv_t / leaf_w;
          for (int32_t k = off0; k < off1; ++k) {
            obs.emplace_back(tree.leaf_y_vals[static_cast<size_t>(k)],
                             static_cast<double>(tree.leaf_y_weights[static_cast<size_t>(k)]) * w_scale);
          }
        }
        emit_row_quantiles(&obs, out_quantiles + static_cast<size_t>(r) * static_cast<size_t>(n_quantiles));
      }
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
    return;
  }

  const RangerPredictCache& cache = *cache_ptr;
  const bool precomp_cats = cache.any_cat && !cache.cat_feats.empty();
  const size_t n_cat_slots = cache.cat_feats.size();
  const int32_t* slot_map = cache.feat_to_cat_slot.empty() ? nullptr : cache.feat_to_cat_slot.data();
  const int32_t block_rows = std::max(16, std::min(512, 65536 / std::max(1, T)));

  OMP_INIT_EX();
  #pragma omp parallel num_threads(eff_thr)
  {
    OMP_LOOP_EX_BEGIN();
    const int32_t tid = omp_get_thread_num();
    const int32_t n_t = CurrentOmpNumThreads();
    const int32_t r_start = static_cast<int32_t>((static_cast<int64_t>(n_test) * tid) / n_t);
    const int32_t r_end = static_cast<int32_t>((static_cast<int64_t>(n_test) * (tid + 1)) / n_t);
    std::vector<std::pair<float, double>> obs;
    obs.reserve(1024);
    std::vector<int32_t> block_leaves;
    std::vector<uint8_t> block_cat_slots;

    for (int32_t b0 = r_start; b0 < r_end;) {
      const int32_t bn = std::min(block_rows, r_end - b0);
      const float* x_block = x + static_cast<size_t>(b0) * stride;
      const bool block_finite =
          ShouldCheckBlockFinite(n_features, T) && IsAllFinite(x_block, static_cast<size_t>(bn) * stride);
      if (precomp_cats) {
        block_cat_slots.resize(static_cast<size_t>(bn) * n_cat_slots);
        FillBlockCatSlots(*this, cache.cat_feats, x_block, bn, stride, block_cat_slots.data());
      }
      block_leaves.resize(static_cast<size_t>(T) * static_cast<size_t>(bn));

      for (int32_t t = 0; t < T; ++t) {
        int32_t* leaf_col = block_leaves.data() + static_cast<size_t>(t) * static_cast<size_t>(bn);
        const CompactTree& ct = cache.trees[static_cast<size_t>(t)];
        if (!ct.use_fallback && !ct.has_cat) {
          const CompactNumNode* nodes = ct.num_nodes.data();
          auto emit = [&](int32_t local_r, const CompactNumNode& node) {
            leaf_col[local_r] = node.right;
          };
          if (block_finite) {
            TraverseNumBlock<true>(nodes, x_block, bn, stride, emit);
          } else {
            TraverseNumBlock<false>(nodes, x_block, bn, stride, emit);
          }
        } else if (!ct.use_fallback && ct.has_cat) {
          const CompactCatNode* nodes = ct.cat_nodes.data();
          const RangerTree& raw_tree = trees[static_cast<size_t>(t)];
          for (int32_t local_r = 0; local_r < bn; ++local_r) {
            const uint8_t* cat_ptr = precomp_cats
                                         ? (block_cat_slots.data() + static_cast<size_t>(local_r) * n_cat_slots)
                                         : nullptr;
            leaf_col[local_r] = TraverseCatSingleRow(
                nodes, raw_tree, *this, slot_map, x_block + static_cast<size_t>(local_r) * stride, cat_ptr).right;
          }
        } else {
          const RangerTree& raw_tree = trees[static_cast<size_t>(t)];
          for (int32_t local_r = 0; local_r < bn; ++local_r) {
            leaf_col[local_r] = TraverseTreeRaw(raw_tree, *this, x_block + static_cast<size_t>(local_r) * stride);
          }
        }
      }

      for (int32_t local_r = 0; local_r < bn; ++local_r) {
        obs.clear();
        for (int32_t t = 0; t < T; ++t) {
          const RangerTree& tree = trees[static_cast<size_t>(t)];
          const int32_t leaf = block_leaves[static_cast<size_t>(t) * static_cast<size_t>(bn) + static_cast<size_t>(local_r)];
          const int32_t off0 = tree.leaf_y_offsets[static_cast<size_t>(leaf)];
          const int32_t off1 = tree.leaf_y_offsets[static_cast<size_t>(leaf) + 1];
          double leaf_w = 0.0;
          for (int32_t k = off0; k < off1; ++k) leaf_w += static_cast<double>(tree.leaf_y_weights[static_cast<size_t>(k)]);
          if (!(leaf_w > 0.0)) continue;
          const double w_scale = inv_t / leaf_w;
          for (int32_t k = off0; k < off1; ++k) {
            obs.emplace_back(tree.leaf_y_vals[static_cast<size_t>(k)],
                             static_cast<double>(tree.leaf_y_weights[static_cast<size_t>(k)]) * w_scale);
          }
        }
        emit_row_quantiles(&obs, out_quantiles + static_cast<size_t>(b0 + local_r) * static_cast<size_t>(n_quantiles));
      }
      b0 += bn;
    }
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
}

std::unique_ptr<RangerForestModel> FitRangerForest(const RangerFitInput& input,
                                                   const RangerParams& params) {
#ifdef USE_CUDA
  if (params.device_type == kRangerDeviceCUDA || params.device_type == kRangerDeviceAuto) {
    try {
      return FitRangerForestCUDA(input, params);
    } catch (const std::exception& e) {
      if (params.device_type == kRangerDeviceCUDA) {
        throw;
      }
      if (params.split_rule == kRangerSplitGeurts || params.sklearn_rules != 0) {
        Log::Warning("FitRangerForest: training on CUDA failed (%s); using the CPU.", e.what());
      }
    }
  }
#else
  if (params.device_type == kRangerDeviceCUDA) {
    Log::Fatal("FitRangerForest: device='cuda' requested but Falcata was built without USE_CUDA.");
  }
#endif
#ifdef USE_METAL
  if (params.split_rule == kRangerSplitGeurts) {
    if (params.device_type == kRangerDeviceMetal ||
        (params.device_type == kRangerDeviceAuto && ranger_detail::ShouldUseMetalGeurts(input, params))) {
      try {
        return FitRangerForestMetal(input, params);
      } catch (const std::exception& e) {
        if (params.device_type == kRangerDeviceMetal) {
          throw;
        }
        Log::Warning("split_rule=geurts: training on Metal failed (%s); using the CPU.", e.what());
      }
    }
  } else if (params.device_type == kRangerDeviceMetal || params.device_type == kRangerDeviceAuto) {
    const int32_t eff_classes =
        (params.task_type == kRangerTaskRegression) ? 1 : std::max(2, input.num_classes);
    const int64_t row_trees =
        static_cast<int64_t>(input.n_rows) * static_cast<int64_t>(std::max(1, params.num_trees));
    const bool large_enough =
        (params.sklearn_rules != 0)
            ? (eff_classes <= 4 && params.max_depth > 0 && params.max_depth <= 10 &&
               input.n_rows >= 100000 && row_trees >= 10000000LL)
            : (eff_classes <= 4 &&
               ((input.n_rows >= 65536 && row_trees >= 6000000LL) || (row_trees >= 10000000LL)));
    if (params.device_type == kRangerDeviceMetal ||
        (metal::HasMetalDevice() && large_enough)) {
      try {
        return FitRangerForestMetal(input, params);
      } catch (const std::exception& e) {
        if (params.device_type == kRangerDeviceMetal) {
          throw;
        }
        Log::Warning("FitRangerForest: Metal backend failed (%s); falling back to CPU.", e.what());
      }
    }
  }
#else
  if (params.device_type == kRangerDeviceMetal) {
    Log::Fatal("FitRangerForest: device='metal' requested but Falcata was built without USE_METAL.");
  }
#endif
  return FitRangerForestCPU(input, params);
}

}  // namespace Falcata
