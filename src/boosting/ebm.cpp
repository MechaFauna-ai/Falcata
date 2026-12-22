/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/ebm.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/file_io.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Falcata {

namespace {

constexpr char kEBMMagic[8] = {'F', 'L', 'C', '_', 'E', 'B', 'M', '\0'};
constexpr uint32_t kEBMVersion = 1;
constexpr double kProbClampMin = 1e-12;
constexpr double kProbClampMax = 1.0 - 1e-12;
constexpr double kHessFloor = 1e-16;
constexpr double kSplitGainEps = 1e-12;

inline uint64_t SplitMix64(uint64_t* state) {
  uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

inline double ClampVal(double v, double lo, double hi) {
  if (v < lo) return lo;
  if (v > hi) return hi;
  return v;
}

inline double Sigmoid(double z) {
  if (z >= 0.0) {
    const double ez = std::exp(-z);
    return 1.0 / (1.0 + ez);
  }
  const double ez = std::exp(z);
  return ez / (1.0 + ez);
}

inline double BinaryLogLoss(double score, double y) {
  // log(1 + exp(score)) - y * score, numerically stable
  if (score >= 0.0) {
    return score + std::log1p(std::exp(-score)) - y * score;
  }
  return std::log1p(std::exp(score)) - y * score;
}

inline double LeafObjective(double g, double h, double l2_reg, double v) {
  // Exact quadratic loss reduction: -(2*g*v + (h + lambda)*v^2)
  // Equals g^2 / (h + lambda) when v = -g / (h + lambda).
  return -(2.0 * g * v + (h + l2_reg) * v * v);
}

void ValidateConfigAndInputs(const float* data_row_major,
                             const double* labels,
                             const double* weights,
                             int64_t nrow,
                             int32_t ncol,
                             const EBMConfig& config) {
  if (nrow <= 0) {
    Log::Fatal("FitEBM: nrow must be > 0, got %" PRId64 ".", nrow);
  }
  if (ncol <= 0) {
    Log::Fatal("FitEBM: ncol must be > 0, got %d.", ncol);
  }
  if (data_row_major == nullptr) {
    Log::Fatal("FitEBM: data_row_major must be non-null.");
  }
  if (labels == nullptr) {
    Log::Fatal("FitEBM: labels must be non-null.");
  }
  if (config.objective != EBMObjective::kRegression &&
      config.objective != EBMObjective::kBinary &&
      config.objective != EBMObjective::kMulticlass) {
    Log::Fatal("FitEBM: invalid objective %d.", static_cast<int>(config.objective));
  }
  if (config.objective == EBMObjective::kMulticlass) {
    if (config.num_class < 2) {
      Log::Fatal("FitEBM: multiclass requires num_class >= 2, got %d.", config.num_class);
    }
  } else if (config.num_class != 1 && config.num_class != 2) {
    Log::Fatal("FitEBM: invalid num_class %d for regression/binary.", config.num_class);
  }
  if (config.max_bins < 2 || config.max_bins > 256) {
    Log::Fatal("FitEBM: max_bins must be in [2, 256], got %d.", config.max_bins);
  }
  if (config.max_interaction_bins < 2 || config.max_interaction_bins > 32) {
    Log::Fatal("FitEBM: max_interaction_bins must be in [2, 32], got %d.",
               config.max_interaction_bins);
  }
  if (config.outer_bags < 1) {
    Log::Fatal("FitEBM: outer_bags must be >= 1, got %d.", config.outer_bags);
  }
  if (!std::isfinite(config.validation_size) ||
      config.validation_size < 0.0 || config.validation_size >= 1.0) {
    Log::Fatal("FitEBM: validation_size must be in [0, 1), got %g.", config.validation_size);
  }
  if (config.max_rounds < 0 || config.max_interaction_rounds < 0) {
    Log::Fatal("FitEBM: max_rounds and max_interaction_rounds must be >= 0.");
  }
  if (!std::isfinite(config.learning_rate) || config.learning_rate <= 0.0) {
    Log::Fatal("FitEBM: learning_rate must be finite and > 0, got %g.", config.learning_rate);
  }
  if (!std::isfinite(config.interaction_learning_rate) ||
      config.interaction_learning_rate <= 0.0) {
    Log::Fatal("FitEBM: interaction_learning_rate must be finite and > 0, got %g.",
               config.interaction_learning_rate);
  }
  if (config.max_leaves < 2 || config.max_leaves > 256) {
    Log::Fatal("FitEBM: max_leaves must be in [2, 256], got %d.", config.max_leaves);
  }
  if (config.max_interaction_leaves < 2 || config.max_interaction_leaves > 256) {
    Log::Fatal("FitEBM: max_interaction_leaves must be in [2, 256], got %d.",
               config.max_interaction_leaves);
  }
  if (config.min_samples_leaf < 1) {
    Log::Fatal("FitEBM: min_samples_leaf must be >= 1, got %d.", config.min_samples_leaf);
  }
  if (!std::isfinite(config.min_hessian_leaf) || config.min_hessian_leaf < 0.0) {
    Log::Fatal("FitEBM: min_hessian_leaf must be finite and >= 0, got %g.",
               config.min_hessian_leaf);
  }
  if (!std::isfinite(config.l2_reg) || config.l2_reg < 0.0) {
    Log::Fatal("FitEBM: l2_reg must be finite and >= 0, got %g.", config.l2_reg);
  }
  if (config.max_interactions < 0) {
    Log::Fatal("FitEBM: max_interactions must be >= 0, got %d.", config.max_interactions);
  }
  if (!config.is_categorical.empty() &&
      static_cast<int32_t>(config.is_categorical.size()) != ncol) {
    Log::Fatal("FitEBM: is_categorical length (%zu) must match ncol (%d).",
               config.is_categorical.size(), ncol);
  }
  if (!config.monotone_constraints.empty() &&
      static_cast<int32_t>(config.monotone_constraints.size()) != ncol) {
    Log::Fatal("FitEBM: monotone_constraints length (%zu) must match ncol (%d).",
               config.monotone_constraints.size(), ncol);
  }
  for (int32_t f = 0; f < static_cast<int32_t>(config.monotone_constraints.size()); ++f) {
    const int8_t mc = config.monotone_constraints[f];
    if (mc != -1 && mc != 0 && mc != 1) {
      Log::Fatal("FitEBM: monotone_constraints[%d] must be in {-1, 0, 1}, got %d.",
                 f, static_cast<int>(mc));
    }
    if (mc != 0 && !config.is_categorical.empty() && config.is_categorical[f] != 0) {
      Log::Fatal("FitEBM: monotone constraint cannot be set on categorical feature %d.", f);
    }
  }
  for (const auto& p : config.explicit_interactions) {
    if (p.first < 0 || p.first >= ncol || p.second < 0 || p.second >= ncol ||
        p.first == p.second) {
      Log::Fatal("FitEBM: invalid explicit interaction pair (%d, %d) for ncol=%d.",
                 p.first, p.second, ncol);
    }
  }

  double total_weight = 0.0;
  for (int64_t r = 0; r < nrow; ++r) {
    const double y = labels[r];
    if (!std::isfinite(y)) {
      Log::Fatal("FitEBM: non-finite label at row %" PRId64 ".", r);
    }
    if (config.objective == EBMObjective::kBinary) {
      if (y != 0.0 && y != 1.0) {
        Log::Fatal("FitEBM: binary label must be 0 or 1, got %g at row %" PRId64 ".", y, r);
      }
    } else if (config.objective == EBMObjective::kMulticlass) {
      const double y_int = std::floor(y);
      if (y != y_int || y < 0.0 || y >= static_cast<double>(config.num_class)) {
        Log::Fatal("FitEBM: multiclass label must be integer in [0, %d), got %g at row %" PRId64 ".",
                   config.num_class, y, r);
      }
    }
    const double w = (weights != nullptr) ? weights[r] : 1.0;
    if (!std::isfinite(w) || w < 0.0) {
      Log::Fatal("FitEBM: weights must be finite and >= 0, got %g at row %" PRId64 ".", w, r);
    }
    total_weight += w;
  }
  if (!(total_weight > 0.0)) {
    Log::Fatal("FitEBM: total sample weight must be > 0.");
  }
}

inline uint8_t MapValueToMainBin(const EBMFeatureBinning& fb, float raw_val) {
  const double v = static_cast<double>(raw_val);
  const int32_t valid_bins = fb.num_main_bins - 1;
  if (valid_bins <= 0 || std::isnan(v)) {
    return static_cast<uint8_t>(valid_bins);
  }
  if (!fb.is_categorical) {
    const auto it = std::upper_bound(fb.bin_edges.begin(), fb.bin_edges.end(), v);
    const int32_t idx = static_cast<int32_t>(it - fb.bin_edges.begin());
    return static_cast<uint8_t>(std::min(idx, valid_bins - 1));
  }
  if (!std::isfinite(v)) {
    return static_cast<uint8_t>(valid_bins);
  }
  const double rounded = std::nearbyint(v);
  if (std::fabs(v - rounded) > 1e-6) {
    return static_cast<uint8_t>(valid_bins);
  }
  const auto it = std::lower_bound(fb.bin_edges.begin(), fb.bin_edges.end(), rounded);
  if (it != fb.bin_edges.end() && *it == rounded) {
    return static_cast<uint8_t>(it - fb.bin_edges.begin());
  }
  return static_cast<uint8_t>(valid_bins);
}

void BuildFeatureBinningsAndMatrix(const float* data_row_major,
                                   const double* weights,
                                   int64_t nrow,
                                   int32_t ncol,
                                   const EBMConfig& config,
                                   std::vector<EBMFeatureBinning>* out_binnings,
                                   std::vector<uint8_t>* out_x_main_col_major,
                                   std::vector<uint8_t>* out_x_inter_col_major,
                                   int32_t num_threads) {
  out_binnings->assign(static_cast<size_t>(ncol), EBMFeatureBinning{});
  out_x_main_col_major->assign(static_cast<size_t>(ncol) * static_cast<size_t>(nrow), 0);
  out_x_inter_col_major->assign(static_cast<size_t>(ncol) * static_cast<size_t>(nrow), 0);

  const int max_valid_main = config.max_bins - 1;
  const int max_valid_inter = config.max_interaction_bins - 1;
  (void)num_threads;

  OMP_INIT_EX();
  #pragma omp parallel for schedule(dynamic, 1) num_threads(num_threads)
  for (int32_t f = 0; f < ncol; ++f) {
    OMP_LOOP_EX_BEGIN();
    EBMFeatureBinning fb;
    fb.is_categorical = (!config.is_categorical.empty() && config.is_categorical[f] != 0);

    if (!fb.is_categorical) {
      std::vector<double> vals;
      vals.reserve(static_cast<size_t>(nrow));
      for (int64_t r = 0; r < nrow; ++r) {
        const double v = static_cast<double>(data_row_major[r * ncol + f]);
        if (std::isfinite(v)) {
          vals.push_back(v);
        }
      }
      if (vals.empty()) {
        fb.num_main_bins = 1;  // only missing bin 0
        fb.bin_edges.clear();
        fb.num_inter_bins = 1;
        fb.main_to_inter = {0};
      } else {
        std::sort(vals.begin(), vals.end());
        // Extract unique values first to check if cardinality <= max_valid_main
        std::vector<double> uniq;
        uniq.reserve(std::min<size_t>(vals.size(), static_cast<size_t>(max_valid_main) + 2));
        uniq.push_back(vals[0]);
        for (size_t i = 1; i < vals.size(); ++i) {
          if (vals[i] != uniq.back()) {
            uniq.push_back(vals[i]);
            if (static_cast<int>(uniq.size()) > max_valid_main + 1) {
              break;
            }
          }
        }
        if (static_cast<int>(uniq.size()) <= max_valid_main) {
          fb.bin_edges.reserve(uniq.size() > 0 ? uniq.size() - 1 : 0);
          for (size_t i = 0; i + 1 < uniq.size(); ++i) {
            fb.bin_edges.push_back(0.5 * (uniq[i] + uniq[i + 1]));
          }
          // Deduplicate any edges collapsed by float rounding
          fb.bin_edges.erase(std::unique(fb.bin_edges.begin(), fb.bin_edges.end()),
                             fb.bin_edges.end());
        } else {
          // Equal-frequency quantile edges
          fb.bin_edges.reserve(static_cast<size_t>(max_valid_main - 1));
          const size_t n_finite = vals.size();
          for (int b = 1; b < max_valid_main; ++b) {
            const size_t pos =
                (static_cast<uint64_t>(b) * static_cast<uint64_t>(n_finite)) /
                static_cast<uint64_t>(max_valid_main);
            const size_t idx = std::min(pos, n_finite - 1);
            const double cand = vals[idx];
            if (cand > vals.front() && cand < vals.back()) {
              if (fb.bin_edges.empty() || cand > fb.bin_edges.back()) {
                fb.bin_edges.push_back(cand);
              }
            }
          }
        }
        const int32_t valid_main = static_cast<int32_t>(fb.bin_edges.size()) + 1;
        fb.num_main_bins = valid_main + 1;  // +1 missing bin

        // Map rows to main bins and compute bin weights for balanced interaction coarsening
        std::vector<double> bin_w(static_cast<size_t>(valid_main), 0.0);
        uint8_t* main_col = out_x_main_col_major->data() +
                            static_cast<size_t>(f) * static_cast<size_t>(nrow);
        for (int64_t r = 0; r < nrow; ++r) {
          const uint8_t b = MapValueToMainBin(fb, data_row_major[r * ncol + f]);
          main_col[r] = b;
          if (b < valid_main) {
            bin_w[b] += (weights != nullptr) ? weights[r] : 1.0;
          }
        }

        // Exact many-to-one coarsening of main bins [0..valid_main-1] into <= max_valid_inter bins
        fb.main_to_inter.assign(static_cast<size_t>(fb.num_main_bins), 0);
        if (valid_main <= max_valid_inter) {
          fb.num_inter_bins = fb.num_main_bins;
          for (int32_t b = 0; b < fb.num_main_bins; ++b) {
            fb.main_to_inter[b] = static_cast<uint8_t>(b);
          }
        } else {
          double total_w = 0.0;
          for (int32_t b = 0; b < valid_main; ++b) total_w += bin_w[b];
          const int32_t target_inter = max_valid_inter;
          int32_t cur_inter = 0;
          double cum_w = 0.0;
          for (int32_t b = 0; b < valid_main; ++b) {
            fb.main_to_inter[b] = static_cast<uint8_t>(cur_inter);
            cum_w += bin_w[b];
            const int32_t rem_main = valid_main - 1 - b;
            const int32_t rem_inter = target_inter - 1 - cur_inter;
            if (rem_inter > 0) {
              const double target_cum =
                  (total_w > 0.0)
                      ? (total_w * static_cast<double>(cur_inter + 1) /
                         static_cast<double>(target_inter))
                      : (static_cast<double>(b + 1));
              const bool advance = (total_w > 0.0)
                                       ? (cum_w >= target_cum - 1e-12 || rem_main < rem_inter)
                                       : (((b + 1) * target_inter) >=
                                          ((cur_inter + 1) * valid_main));
              if (advance) {
                ++cur_inter;
              }
            }
          }
          const int32_t valid_inter = cur_inter + 1;
          fb.num_inter_bins = valid_inter + 1;
          fb.main_to_inter[valid_main] = static_cast<uint8_t>(valid_inter);
        }
      }
    } else {
      // Categorical feature: count finite integer categories by weight
      std::unordered_map<int64_t, double> cat_weights;
      for (int64_t r = 0; r < nrow; ++r) {
        const double v = static_cast<double>(data_row_major[r * ncol + f]);
        if (!std::isfinite(v)) continue;
        const double rounded = std::nearbyint(v);
        if (std::fabs(v - rounded) > 1e-6) continue;
        if (rounded < static_cast<double>(std::numeric_limits<int64_t>::min() / 2) ||
            rounded > static_cast<double>(std::numeric_limits<int64_t>::max() / 2)) {
          continue;
        }
        const int64_t cid = static_cast<int64_t>(rounded);
        cat_weights[cid] += (weights != nullptr) ? weights[r] : 1.0;
      }
      if (cat_weights.empty()) {
        fb.num_main_bins = 1;
        fb.bin_edges.clear();
        fb.num_inter_bins = 1;
        fb.main_to_inter = {0};
      } else {
        std::vector<std::pair<int64_t, double>> cats(cat_weights.begin(), cat_weights.end());
        // Sort by descending weight (break ties by ascending category id)
        std::sort(cats.begin(), cats.end(),
                  [](const std::pair<int64_t, double>& a,
                     const std::pair<int64_t, double>& b) {
                    if (a.second != b.second) return a.second > b.second;
                    return a.first < b.first;
                  });
        const int32_t keep_main =
            std::min<int32_t>(static_cast<int32_t>(cats.size()), max_valid_main);
        const int32_t keep_inter =
            std::min<int32_t>(keep_main, max_valid_inter);

        // Remember which top categories stay in interaction bins
        std::unordered_map<int64_t, uint8_t> inter_rank;
        for (int32_t i = 0; i < keep_inter; ++i) {
          inter_rank[cats[i].first] = static_cast<uint8_t>(i);
        }

        // Sort kept main categories by ascending category ID for O(log V) lookup
        std::vector<int64_t> kept_ids(static_cast<size_t>(keep_main));
        for (int32_t i = 0; i < keep_main; ++i) kept_ids[i] = cats[i].first;
        std::sort(kept_ids.begin(), kept_ids.end());

        fb.bin_edges.resize(static_cast<size_t>(keep_main));
        for (int32_t i = 0; i < keep_main; ++i) {
          fb.bin_edges[i] = static_cast<double>(kept_ids[i]);
        }
        fb.num_main_bins = keep_main + 1;    // +1 other/missing bin
        fb.num_inter_bins = keep_inter + 1;  // +1 other/missing bin
        fb.main_to_inter.assign(static_cast<size_t>(fb.num_main_bins),
                                static_cast<uint8_t>(keep_inter));
        // Re-order interaction indices cleanly by ascending category ID too
        uint8_t next_inter = 0;
        for (int32_t i = 0; i < keep_main; ++i) {
          if (inter_rank.find(kept_ids[i]) != inter_rank.end()) {
            fb.main_to_inter[i] = next_inter++;
          }
        }
      }
      uint8_t* main_col = out_x_main_col_major->data() +
                          static_cast<size_t>(f) * static_cast<size_t>(nrow);
      for (int64_t r = 0; r < nrow; ++r) {
        main_col[r] = MapValueToMainBin(fb, data_row_major[r * ncol + f]);
      }
    }

    // Populate interaction column using exact main_to_inter map
    const uint8_t* main_col = out_x_main_col_major->data() +
                              static_cast<size_t>(f) * static_cast<size_t>(nrow);
    uint8_t* inter_col = out_x_inter_col_major->data() +
                         static_cast<size_t>(f) * static_cast<size_t>(nrow);
    for (int64_t r = 0; r < nrow; ++r) {
      inter_col[r] = fb.main_to_inter[main_col[r]];
    }
    (*out_binnings)[f] = std::move(fb);
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
}

void BuildOuterBagSplits(const double* labels,
                         int64_t nrow,
                         const EBMConfig& config,
                         std::vector<uint8_t>* out_bag_is_train) {
  const int32_t M = config.outer_bags;
  out_bag_is_train->assign(static_cast<size_t>(M) * static_cast<size_t>(nrow), 1);
  if (config.validation_size <= 0.0 || nrow < 2) {
    return;
  }

  for (int32_t bag = 0; bag < M; ++bag) {
    uint8_t* mask = out_bag_is_train->data() +
                    static_cast<size_t>(bag) * static_cast<size_t>(nrow);
    uint64_t rng = config.seed ^ (0x517cc1b727220a95ULL * static_cast<uint64_t>(bag + 1));

    if (config.objective == EBMObjective::kRegression) {
      std::vector<int64_t> idx(static_cast<size_t>(nrow));
      std::iota(idx.begin(), idx.end(), 0);
      for (int64_t i = nrow - 1; i > 0; --i) {
        const int64_t j = static_cast<int64_t>(SplitMix64(&rng) % static_cast<uint64_t>(i + 1));
        std::swap(idx[i], idx[j]);
      }
      int64_t n_val = static_cast<int64_t>(std::llround(
          config.validation_size * static_cast<double>(nrow)));
      n_val = std::max<int64_t>(1, std::min<int64_t>(nrow - 1, n_val));
      for (int64_t i = 0; i < n_val; ++i) {
        mask[idx[i]] = 0;
      }
    } else {
      // Stratified train/validation split by class label
      const int32_t K = (config.objective == EBMObjective::kBinary) ? 2 : config.num_class;
      std::vector<std::vector<int64_t>> by_class(static_cast<size_t>(K));
      for (int64_t r = 0; r < nrow; ++r) {
        const int32_t c = std::max<int32_t>(
            0, std::min<int32_t>(K - 1, static_cast<int32_t>(std::llround(labels[r]))));
        by_class[c].push_back(r);
      }
      int64_t total_val = 0;
      for (int32_t c = 0; c < K; ++c) {
        auto& vec = by_class[c];
        const int64_t nc = static_cast<int64_t>(vec.size());
        if (nc <= 1) continue;
        for (int64_t i = nc - 1; i > 0; --i) {
          const int64_t j =
              static_cast<int64_t>(SplitMix64(&rng) % static_cast<uint64_t>(i + 1));
          std::swap(vec[i], vec[j]);
        }
        int64_t nv = static_cast<int64_t>(std::llround(
            config.validation_size * static_cast<double>(nc)));
        nv = std::max<int64_t>(1, std::min<int64_t>(nc - 1, nv));
        for (int64_t i = 0; i < nv; ++i) {
          mask[vec[i]] = 0;
          ++total_val;
        }
      }
      if (total_val == 0) {
        // Fallback if every class had <= 1 sample
        const int64_t pick = static_cast<int64_t>(SplitMix64(&rng) % static_cast<uint64_t>(nrow));
        mask[pick] = 0;
      }
    }
  }
}

void ComputeBagInitScores(const double* labels,
                          const double* weights,
                          const uint8_t* bag_is_train,
                          int64_t nrow,
                          int32_t num_score_cols,
                          const EBMConfig& config,
                          std::vector<double>* out_bag_init) {
  const int32_t M = config.outer_bags;
  out_bag_init->assign(static_cast<size_t>(M) * static_cast<size_t>(num_score_cols), 0.0);

  for (int32_t bag = 0; bag < M; ++bag) {
    const uint8_t* is_train = bag_is_train + static_cast<size_t>(bag) * static_cast<size_t>(nrow);
    double* init = out_bag_init->data() +
                   static_cast<size_t>(bag) * static_cast<size_t>(num_score_cols);

    if (config.objective == EBMObjective::kRegression) {
      double sum_wy = 0.0;
      double sum_w = 0.0;
      for (int64_t r = 0; r < nrow; ++r) {
        if (!is_train[r]) continue;
        const double w = (weights != nullptr) ? weights[r] : 1.0;
        sum_wy += w * labels[r];
        sum_w += w;
      }
      init[0] = (sum_w > 0.0) ? (sum_wy / sum_w) : 0.0;
    } else if (config.objective == EBMObjective::kBinary) {
      double sum_wy = 0.0;
      double sum_w = 0.0;
      for (int64_t r = 0; r < nrow; ++r) {
        if (!is_train[r]) continue;
        const double w = (weights != nullptr) ? weights[r] : 1.0;
        sum_wy += w * labels[r];
        sum_w += w;
      }
      const double p = ClampVal((sum_w > 0.0) ? (sum_wy / sum_w) : 0.5,
                                kProbClampMin, kProbClampMax);
      init[0] = std::log(p / (1.0 - p));
    } else {
      std::vector<double> sum_wc(static_cast<size_t>(num_score_cols), 0.0);
      double sum_w = 0.0;
      for (int64_t r = 0; r < nrow; ++r) {
        if (!is_train[r]) continue;
        const double w = (weights != nullptr) ? weights[r] : 1.0;
        const int32_t c = static_cast<int32_t>(std::llround(labels[r]));
        if (c >= 0 && c < num_score_cols) {
          sum_wc[c] += w;
        }
        sum_w += w;
      }
      double mean_log = 0.0;
      for (int32_t c = 0; c < num_score_cols; ++c) {
        const double p = ClampVal((sum_w > 0.0) ? (sum_wc[c] / sum_w)
                                                : (1.0 / static_cast<double>(num_score_cols)),
                                  kProbClampMin, kProbClampMax);
        init[c] = std::log(p);
        mean_log += init[c];
      }
      mean_log /= static_cast<double>(num_score_cols);
      for (int32_t c = 0; c < num_score_cols; ++c) {
        init[c] -= mean_log;
      }
    }
  }
}

struct Leaf1D {
  int32_t lo = 0;
  int32_t hi = -1;
  bool has_missing = false;
  bool missing_only = false;
  double g = 0.0;
  double h = 0.0;
  int64_t cnt = 0;
  double bound_lo = -std::numeric_limits<double>::infinity();
  double bound_hi = std::numeric_limits<double>::infinity();
  double val = 0.0;
};

void Fit1DTreeFromHistogram(const double* hist_g,
                            const double* hist_h,
                            const int64_t* hist_c,
                            int32_t num_bins,
                            bool is_categorical,
                            int8_t monotone,
                            int32_t max_leaves,
                            int32_t min_samples_leaf,
                            double min_hessian_leaf,
                            double l2_reg,
                            double learning_rate,
                            double* out_delta) {
  std::fill(out_delta, out_delta + num_bins, 0.0);
  const int32_t valid_bins = num_bins - 1;
  if (valid_bins <= 0 || max_leaves < 2) {
    return;
  }

  const int32_t miss_bin = valid_bins;
  const bool miss_present = (hist_c[miss_bin] > 0);

  // Build working bin ordering over [0..valid_bins-1]
  int32_t order[256];
  for (int32_t i = 0; i < valid_bins; ++i) order[i] = i;
  if (is_categorical && valid_bins > 1) {
    double keys[256];
    for (int32_t i = 0; i < valid_bins; ++i) {
      keys[i] = (hist_c[i] > 0) ? (-hist_g[i] / (hist_h[i] + l2_reg)) : 0.0;
    }
    std::stable_sort(order, order + valid_bins,
                     [&keys, hist_c](int32_t a, int32_t b) {
                       const bool pa = (hist_c[a] > 0);
                       const bool pb = (hist_c[b] > 0);
                       if (pa != pb) return pa;  // populated bins first
                       if (keys[a] != keys[b]) return keys[a] < keys[b];
                       return a < b;
                     });
  }

  // Prefix sums in working order
  double pref_g[257];
  double pref_h[257];
  int64_t pref_c[257];
  pref_g[0] = 0.0;
  pref_h[0] = 0.0;
  pref_c[0] = 0;
  for (int32_t i = 0; i < valid_bins; ++i) {
    const int32_t b = order[i];
    pref_g[i + 1] = pref_g[i] + hist_g[b];
    pref_h[i + 1] = pref_h[i] + hist_h[b];
    pref_c[i + 1] = pref_c[i] + hist_c[b];
  }

  Leaf1D root;
  root.lo = 0;
  root.hi = valid_bins - 1;
  root.has_missing = miss_present;
  root.missing_only = false;
  root.g = pref_g[valid_bins] + (miss_present ? hist_g[miss_bin] : 0.0);
  root.h = pref_h[valid_bins] + (miss_present ? hist_h[miss_bin] : 0.0);
  root.cnt = pref_c[valid_bins] + (miss_present ? hist_c[miss_bin] : 0);
  if (root.cnt < 2 * min_samples_leaf || root.h < 2.0 * min_hessian_leaf) {
    return;
  }
  root.val = -root.g / (root.h + l2_reg);

  Leaf1D leaves[256];
  int32_t num_leaves = 1;
  leaves[0] = root;
  bool did_split = false;

  while (num_leaves < max_leaves) {
    int32_t best_leaf = -1;
    int32_t best_s = -1;
    int32_t best_miss_mode = 0;  // 0: no miss, 1: miss->left, 2: miss->right, 3: miss separate
    double best_gain = kSplitGainEps;
    double best_vl = 0.0;
    double best_vr = 0.0;

    for (int32_t li = 0; li < num_leaves; ++li) {
      const Leaf1D& lf = leaves[li];
      if (lf.missing_only) continue;
      if (lf.cnt < 2 * min_samples_leaf) continue;
      const double parent_obj = LeafObjective(lf.g, lf.h, l2_reg, lf.val);

      // Standard ordered splits across [lf.lo .. lf.hi - 1]
      for (int32_t s = lf.lo; s < lf.hi; ++s) {
        if (hist_c[order[s]] == 0) continue;
        const double gl0 = pref_g[s + 1] - pref_g[lf.lo];
        const double hl0 = pref_h[s + 1] - pref_h[lf.lo];
        const int64_t cl0 = pref_c[s + 1] - pref_c[lf.lo];
        const double gr0 = pref_g[lf.hi + 1] - pref_g[s + 1];
        const double hr0 = pref_h[lf.hi + 1] - pref_h[s + 1];
        const int64_t cr0 = pref_c[lf.hi + 1] - pref_c[s + 1];

        const int32_t modes[2] = {lf.has_missing ? 1 : 0, lf.has_missing ? 2 : -1};
        for (int m_idx = 0; m_idx < 2; ++m_idx) {
          const int32_t mode = modes[m_idx];
          if (mode < 0) continue;
          const double gl = gl0 + (mode == 1 ? hist_g[miss_bin] : 0.0);
          const double hl = hl0 + (mode == 1 ? hist_h[miss_bin] : 0.0);
          const int64_t cl = cl0 + (mode == 1 ? hist_c[miss_bin] : 0);
          const double gr = gr0 + (mode == 2 ? hist_g[miss_bin] : 0.0);
          const double hr = hr0 + (mode == 2 ? hist_h[miss_bin] : 0.0);
          const int64_t cr = cr0 + (mode == 2 ? hist_c[miss_bin] : 0);

          if (cl < min_samples_leaf || cr < min_samples_leaf) continue;
          if (hl < min_hessian_leaf || hr < min_hessian_leaf) continue;

          const double vl = ClampVal(-gl / (hl + l2_reg), lf.bound_lo, lf.bound_hi);
          const double vr = ClampVal(-gr / (hr + l2_reg), lf.bound_lo, lf.bound_hi);
          if (monotone > 0 && vl > vr) continue;
          if (monotone < 0 && vl < vr) continue;

          const double gain = LeafObjective(gl, hl, l2_reg, vl) +
                              LeafObjective(gr, hr, l2_reg, vr) - parent_obj;
          if (gain > best_gain) {
            best_gain = gain;
            best_leaf = li;
            best_s = s;
            best_miss_mode = mode;
            best_vl = vl;
            best_vr = vr;
          }
        }
      }

      // Optional split separating missing bin into its own leaf (when unconstrained)
      if (lf.has_missing && monotone == 0) {
        const double gl = pref_g[lf.hi + 1] - pref_g[lf.lo];
        const double hl = pref_h[lf.hi + 1] - pref_h[lf.lo];
        const int64_t cl = pref_c[lf.hi + 1] - pref_c[lf.lo];
        const double gr = hist_g[miss_bin];
        const double hr = hist_h[miss_bin];
        const int64_t cr = hist_c[miss_bin];
        if (cl >= min_samples_leaf && cr >= min_samples_leaf &&
            hl >= min_hessian_leaf && hr >= min_hessian_leaf) {
          const double vl = ClampVal(-gl / (hl + l2_reg), lf.bound_lo, lf.bound_hi);
          const double vr = ClampVal(-gr / (hr + l2_reg), lf.bound_lo, lf.bound_hi);
          const double gain = LeafObjective(gl, hl, l2_reg, vl) +
                              LeafObjective(gr, hr, l2_reg, vr) - parent_obj;
          if (gain > best_gain) {
            best_gain = gain;
            best_leaf = li;
            best_s = lf.hi;
            best_miss_mode = 3;
            best_vl = vl;
            best_vr = vr;
          }
        }
      }
    }

    if (best_leaf < 0) break;
    did_split = true;

    Leaf1D parent = leaves[best_leaf];
    Leaf1D left_child;
    Leaf1D right_child;
    if (best_miss_mode == 3) {
      left_child.lo = parent.lo;
      left_child.hi = parent.hi;
      left_child.has_missing = false;
      left_child.missing_only = false;
      left_child.g = pref_g[parent.hi + 1] - pref_g[parent.lo];
      left_child.h = pref_h[parent.hi + 1] - pref_h[parent.lo];
      left_child.cnt = pref_c[parent.hi + 1] - pref_c[parent.lo];
      left_child.bound_lo = parent.bound_lo;
      left_child.bound_hi = parent.bound_hi;
      left_child.val = best_vl;

      right_child.lo = 0;
      right_child.hi = -1;
      right_child.has_missing = true;
      right_child.missing_only = true;
      right_child.g = hist_g[miss_bin];
      right_child.h = hist_h[miss_bin];
      right_child.cnt = hist_c[miss_bin];
      right_child.bound_lo = parent.bound_lo;
      right_child.bound_hi = parent.bound_hi;
      right_child.val = best_vr;
    } else {
      left_child.lo = parent.lo;
      left_child.hi = best_s;
      left_child.has_missing = (best_miss_mode == 1);
      left_child.missing_only = false;
      left_child.g = (pref_g[best_s + 1] - pref_g[parent.lo]) +
                     (left_child.has_missing ? hist_g[miss_bin] : 0.0);
      left_child.h = (pref_h[best_s + 1] - pref_h[parent.lo]) +
                     (left_child.has_missing ? hist_h[miss_bin] : 0.0);
      left_child.cnt = (pref_c[best_s + 1] - pref_c[parent.lo]) +
                       (left_child.has_missing ? hist_c[miss_bin] : 0);
      left_child.val = best_vl;

      right_child.lo = best_s + 1;
      right_child.hi = parent.hi;
      right_child.has_missing = (best_miss_mode == 2);
      right_child.missing_only = false;
      right_child.g = (pref_g[parent.hi + 1] - pref_g[best_s + 1]) +
                      (right_child.has_missing ? hist_g[miss_bin] : 0.0);
      right_child.h = (pref_h[parent.hi + 1] - pref_h[best_s + 1]) +
                      (right_child.has_missing ? hist_h[miss_bin] : 0.0);
      right_child.cnt = (pref_c[parent.hi + 1] - pref_c[best_s + 1]) +
                        (right_child.has_missing ? hist_c[miss_bin] : 0);
      right_child.val = best_vr;

      if (monotone > 0) {
        const double mid = 0.5 * (best_vl + best_vr);
        left_child.bound_lo = parent.bound_lo;
        left_child.bound_hi = mid;
        right_child.bound_lo = mid;
        right_child.bound_hi = parent.bound_hi;
      } else if (monotone < 0) {
        const double mid = 0.5 * (best_vl + best_vr);
        left_child.bound_lo = mid;
        left_child.bound_hi = parent.bound_hi;
        right_child.bound_lo = parent.bound_lo;
        right_child.bound_hi = mid;
      } else {
        left_child.bound_lo = parent.bound_lo;
        left_child.bound_hi = parent.bound_hi;
        right_child.bound_lo = parent.bound_lo;
        right_child.bound_hi = parent.bound_hi;
      }
    }

    leaves[best_leaf] = left_child;
    leaves[num_leaves++] = right_child;
  }

  if (!did_split) return;

  for (int32_t li = 0; li < num_leaves; ++li) {
    const Leaf1D& lf = leaves[li];
    const double step = learning_rate * lf.val;
    if (!lf.missing_only) {
      for (int32_t idx = lf.lo; idx <= lf.hi; ++idx) {
        const int32_t b = order[idx];
        // For categorical bins unseen in this bag, keep 0.0; for numerical bins, inherit interval
        if (!is_categorical || hist_c[b] > 0) {
          out_delta[b] = step;
        }
      }
    }
    if (lf.has_missing && miss_present) {
      out_delta[miss_bin] = step;
    }
  }
}

struct Leaf2D {
  int32_t a0 = 0;
  int32_t a1 = -1;
  int32_t b0 = 0;
  int32_t b1 = -1;
  double g = 0.0;
  double h = 0.0;
  int64_t cnt = 0;
  double val = 0.0;
};

void Fit2DTreeFromHistogram(const double* hist_g,
                            const double* hist_h,
                            const int64_t* hist_c,
                            int32_t bins_a,
                            int32_t bb,
                            int32_t max_leaves,
                            int32_t min_samples_leaf,
                            double min_hessian_leaf,
                            double l2_reg,
                            double learning_rate,
                            double* out_delta) {
  const int32_t cells = bins_a * bb;
  std::fill(out_delta, out_delta + cells, 0.0);
  if (bins_a < 2 || bb < 2 || max_leaves < 2) return;

  // Exclude trailing missing row/col from the root box if completely unobserved
  int32_t a_max = bins_a - 1;
  int32_t b_max = bb - 1;
  {
    int64_t miss_a_cnt = 0;
    for (int32_t b = 0; b < bb; ++b) miss_a_cnt += hist_c[(bins_a - 1) * bb + b];
    if (miss_a_cnt == 0 && a_max > 0) --a_max;
    int64_t miss_b_cnt = 0;
    for (int32_t a = 0; a < bins_a; ++a) miss_b_cnt += hist_c[a * bb + (bb - 1)];
    if (miss_b_cnt == 0 && b_max > 0) --b_max;
  }

  Leaf2D root;
  root.a0 = 0;
  root.a1 = a_max;
  root.b0 = 0;
  root.b1 = b_max;
  for (int32_t a = root.a0; a <= root.a1; ++a) {
    for (int32_t b = root.b0; b <= root.b1; ++b) {
      const int32_t idx = a * bb + b;
      root.g += hist_g[idx];
      root.h += hist_h[idx];
      root.cnt += hist_c[idx];
    }
  }
  if (root.cnt < 2 * min_samples_leaf || root.h < 2.0 * min_hessian_leaf) {
    return;
  }
  root.val = -root.g / (root.h + l2_reg);

  Leaf2D leaves[256];
  int32_t num_leaves = 1;
  leaves[0] = root;
  bool did_split = false;

  double row_g[32], row_h[32], col_g[32], col_h[32];
  int64_t row_c[32], col_c[32];

  while (num_leaves < max_leaves) {
    int32_t best_leaf = -1;
    int32_t best_axis = -1;  // 0: split along a, 1: split along b
    int32_t best_cut = -1;
    double best_gain = kSplitGainEps;
    double best_gl = 0.0, best_hl = 0.0, best_gr = 0.0, best_hr = 0.0;
    int64_t best_cl = 0, best_cr = 0;

    for (int32_t li = 0; li < num_leaves; ++li) {
      const Leaf2D& lf = leaves[li];
      if (lf.cnt < 2 * min_samples_leaf) continue;
      const double parent_obj = (lf.g * lf.g) / (lf.h + l2_reg);

      // Horizontal splits (along axis a)
      if (lf.a0 < lf.a1) {
        for (int32_t a = lf.a0; a <= lf.a1; ++a) {
          double sg = 0.0, sh = 0.0;
          int64_t sc = 0;
          for (int32_t b = lf.b0; b <= lf.b1; ++b) {
            const int32_t idx = a * bb + b;
            sg += hist_g[idx];
            sh += hist_h[idx];
            sc += hist_c[idx];
          }
          row_g[a] = sg;
          row_h[a] = sh;
          row_c[a] = sc;
        }
        double gl = 0.0, hl = 0.0;
        int64_t cl = 0;
        for (int32_t a = lf.a0; a < lf.a1; ++a) {
          gl += row_g[a];
          hl += row_h[a];
          cl += row_c[a];
          const double gr = lf.g - gl;
          const double hr = lf.h - hl;
          const int64_t cr = lf.cnt - cl;
          if (cl < min_samples_leaf || cr < min_samples_leaf) continue;
          if (hl < min_hessian_leaf || hr < min_hessian_leaf) continue;
          const double gain = (gl * gl) / (hl + l2_reg) +
                              (gr * gr) / (hr + l2_reg) - parent_obj;
          if (gain > best_gain) {
            best_gain = gain;
            best_leaf = li;
            best_axis = 0;
            best_cut = a;
            best_gl = gl; best_hl = hl; best_cl = cl;
            best_gr = gr; best_hr = hr; best_cr = cr;
          }
        }
      }

      // Vertical splits (along axis b)
      if (lf.b0 < lf.b1) {
        for (int32_t b = lf.b0; b <= lf.b1; ++b) {
          double sg = 0.0, sh = 0.0;
          int64_t sc = 0;
          for (int32_t a = lf.a0; a <= lf.a1; ++a) {
            const int32_t idx = a * bb + b;
            sg += hist_g[idx];
            sh += hist_h[idx];
            sc += hist_c[idx];
          }
          col_g[b] = sg;
          col_h[b] = sh;
          col_c[b] = sc;
        }
        double gl = 0.0, hl = 0.0;
        int64_t cl = 0;
        for (int32_t b = lf.b0; b < lf.b1; ++b) {
          gl += col_g[b];
          hl += col_h[b];
          cl += col_c[b];
          const double gr = lf.g - gl;
          const double hr = lf.h - hl;
          const int64_t cr = lf.cnt - cl;
          if (cl < min_samples_leaf || cr < min_samples_leaf) continue;
          if (hl < min_hessian_leaf || hr < min_hessian_leaf) continue;
          const double gain = (gl * gl) / (hl + l2_reg) +
                              (gr * gr) / (hr + l2_reg) - parent_obj;
          if (gain > best_gain) {
            best_gain = gain;
            best_leaf = li;
            best_axis = 1;
            best_cut = b;
            best_gl = gl; best_hl = hl; best_cl = cl;
            best_gr = gr; best_hr = hr; best_cr = cr;
          }
        }
      }
    }

    if (best_leaf < 0) break;
    did_split = true;

    Leaf2D parent = leaves[best_leaf];
    Leaf2D lc = parent;
    Leaf2D rc = parent;
    if (best_axis == 0) {
      lc.a1 = best_cut;
      rc.a0 = best_cut + 1;
    } else {
      lc.b1 = best_cut;
      rc.b0 = best_cut + 1;
    }
    lc.g = best_gl; lc.h = best_hl; lc.cnt = best_cl;
    lc.val = -best_gl / (best_hl + l2_reg);
    rc.g = best_gr; rc.h = best_hr; rc.cnt = best_cr;
    rc.val = -best_gr / (best_hr + l2_reg);
    leaves[best_leaf] = lc;
    leaves[num_leaves++] = rc;
  }

  if (!did_split) return;

  for (int32_t li = 0; li < num_leaves; ++li) {
    const Leaf2D& lf = leaves[li];
    const double step = learning_rate * lf.val;
    for (int32_t a = lf.a0; a <= lf.a1; ++a) {
      for (int32_t b = lf.b0; b <= lf.b1; ++b) {
        out_delta[a * bb + b] = step;
      }
    }
  }
}

void ComputeGradHessRow(const EBMConfig& config,
                        int32_t num_score_cols,
                        const double* scores_bag,
                        int64_t nrow,
                        int64_t r,
                        double y,
                        double w,
                        double* out_g,
                        double* out_h) {
  if (config.objective == EBMObjective::kRegression) {
    const double s = scores_bag[r];
    out_g[0] = w * (s - y);
    out_h[0] = w;
  } else if (config.objective == EBMObjective::kBinary) {
    const double p = Sigmoid(scores_bag[r]);
    out_g[0] = w * (p - y);
    out_h[0] = w * std::max(p * (1.0 - p), kHessFloor);
  } else {
    double max_s = -std::numeric_limits<double>::infinity();
    for (int32_t c = 0; c < num_score_cols; ++c) {
      const double sc = scores_bag[static_cast<size_t>(c) * static_cast<size_t>(nrow) + r];
      if (sc > max_s) max_s = sc;
    }
    double sum_exp = 0.0;
    for (int32_t c = 0; c < num_score_cols; ++c) {
      const double sc = scores_bag[static_cast<size_t>(c) * static_cast<size_t>(nrow) + r];
      const double e = std::exp(sc - max_s);
      out_g[c] = e;
      sum_exp += e;
    }
    const int32_t yc = static_cast<int32_t>(std::llround(y));
    const double inv_sum = 1.0 / sum_exp;
    for (int32_t c = 0; c < num_score_cols; ++c) {
      const double p = out_g[c] * inv_sum;
      out_g[c] = w * (p - (c == yc ? 1.0 : 0.0));
      out_h[c] = w * std::max(2.0 * p * (1.0 - p), kHessFloor);
    }
  }
}

double ComputeBagValLoss(const EBMConfig& config,
                         int32_t num_score_cols,
                         const double* scores_bag,
                         const double* labels,
                         const double* weights,
                         const uint8_t* is_train,
                         int64_t nrow) {
  double loss_sum = 0.0;
  double w_sum = 0.0;
  for (int64_t r = 0; r < nrow; ++r) {
    if (is_train[r]) continue;
    const double w = (weights != nullptr) ? weights[r] : 1.0;
    if (w <= 0.0) continue;
    w_sum += w;
    if (config.objective == EBMObjective::kRegression) {
      const double diff = scores_bag[r] - labels[r];
      loss_sum += w * 0.5 * diff * diff;
    } else if (config.objective == EBMObjective::kBinary) {
      loss_sum += w * BinaryLogLoss(scores_bag[r], labels[r]);
    } else {
      double max_s = -std::numeric_limits<double>::infinity();
      for (int32_t c = 0; c < num_score_cols; ++c) {
        const double sc = scores_bag[static_cast<size_t>(c) * static_cast<size_t>(nrow) + r];
        if (sc > max_s) max_s = sc;
      }
      double sum_exp = 0.0;
      for (int32_t c = 0; c < num_score_cols; ++c) {
        const double sc = scores_bag[static_cast<size_t>(c) * static_cast<size_t>(nrow) + r];
        sum_exp += std::exp(sc - max_s);
      }
      const int32_t yc = static_cast<int32_t>(std::llround(labels[r]));
      const double sy = scores_bag[static_cast<size_t>(yc) * static_cast<size_t>(nrow) + r];
      loss_sum += w * (max_s + std::log(sum_exp) - sy);
    }
  }
  return (w_sum > 0.0) ? (loss_sum / w_sum) : 0.0;
}

void FitEBMMainEffectsCPU(const uint8_t* x_main_col_major,
                          const double* labels,
                          const double* weights,
                          const uint8_t* bag_is_train,
                          const int32_t* num_main_bins,
                          const int32_t* main_bin_offsets,
                          const int8_t* is_categorical,
                          const int8_t* monotone_constraints,
                          const double* bag_init_scores,
                          int64_t nrow,
                          int32_t ncol,
                          int32_t total_main_bins,
                          int32_t num_score_cols,
                          const EBMConfig& config,
                          int32_t num_threads,
                          std::vector<double>* out_bag_main_shapes,
                          std::vector<int32_t>* out_best_rounds) {
  const int32_t M = config.outer_bags;
  const int32_t C = num_score_cols;
  const size_t bag_shape_size = static_cast<size_t>(C) * static_cast<size_t>(total_main_bins);
  out_bag_main_shapes->assign(static_cast<size_t>(M) * bag_shape_size, 0.0);
  out_best_rounds->assign(static_cast<size_t>(M), 0);
  if (config.max_rounds <= 0) return;

  const bool use_early_stop =
      (config.validation_size > 0.0 && nrow >= 2 && config.early_stopping_rounds > 0);
  (void)num_threads;

  // Precompute deterministic per-round feature order shared by all bags (matches CUDA!)
  std::vector<int32_t> round_orders(static_cast<size_t>(config.max_rounds) *
                                    static_cast<size_t>(ncol));
  for (int32_t round = 0; round < config.max_rounds; ++round) {
    int32_t* ord = round_orders.data() + static_cast<size_t>(round) * static_cast<size_t>(ncol);
    std::iota(ord, ord + ncol, 0);
    if (config.shuffle_features && ncol > 1) {
      uint64_t rng = config.seed ^ (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(round + 1));
      for (int32_t i = ncol - 1; i > 0; --i) {
        const int32_t j = static_cast<int32_t>(SplitMix64(&rng) % static_cast<uint64_t>(i + 1));
        std::swap(ord[i], ord[j]);
      }
    }
  }

  OMP_INIT_EX();
  #pragma omp parallel for schedule(dynamic, 1) num_threads(num_threads)
  for (int32_t bag = 0; bag < M; ++bag) {
    OMP_LOOP_EX_BEGIN();
    const uint8_t* is_train = bag_is_train + static_cast<size_t>(bag) * static_cast<size_t>(nrow);
    const double* init = bag_init_scores + static_cast<size_t>(bag) * static_cast<size_t>(C);

    std::vector<double> scores(static_cast<size_t>(C) * static_cast<size_t>(nrow), 0.0);
    for (int32_t c = 0; c < C; ++c) {
      std::fill(scores.begin() + static_cast<size_t>(c) * static_cast<size_t>(nrow),
                scores.begin() + static_cast<size_t>(c + 1) * static_cast<size_t>(nrow),
                init[c]);
    }
    std::vector<double> cur_shape(bag_shape_size, 0.0);
    std::vector<double> best_shape(bag_shape_size, 0.0);

    double best_val_loss = use_early_stop
                               ? ComputeBagValLoss(config, C, scores.data(), labels,
                                                   weights, is_train, nrow)
                               : std::numeric_limits<double>::infinity();
    int32_t best_round = 0;
    int32_t no_improve = 0;

    std::vector<double> hist_g(static_cast<size_t>(C) * 256, 0.0);
    std::vector<double> hist_h(static_cast<size_t>(C) * 256, 0.0);
    std::vector<int64_t> hist_c(256, 0);
    std::vector<double> delta(static_cast<size_t>(C) * 256, 0.0);
    std::vector<double> row_g(static_cast<size_t>(C), 0.0);
    std::vector<double> row_h(static_cast<size_t>(C), 0.0);

    for (int32_t round = 0; round < config.max_rounds; ++round) {
      const int32_t* ord =
          round_orders.data() + static_cast<size_t>(round) * static_cast<size_t>(ncol);
      for (int32_t step = 0; step < ncol; ++step) {
        const int32_t f = ord[step];
        const int32_t B = num_main_bins[f];
        if (B <= 1) continue;
        const int32_t f_off = main_bin_offsets[f];
        const uint8_t* x_col = x_main_col_major + static_cast<size_t>(f) * static_cast<size_t>(nrow);

        for (int32_t c = 0; c < C; ++c) {
          std::fill(hist_g.data() + c * 256, hist_g.data() + c * 256 + B, 0.0);
          std::fill(hist_h.data() + c * 256, hist_h.data() + c * 256 + B, 0.0);
        }
        std::fill(hist_c.data(), hist_c.data() + B, 0);

        for (int64_t r = 0; r < nrow; ++r) {
          if (!is_train[r]) continue;
          const double w = (weights != nullptr) ? weights[r] : 1.0;
          if (w <= 0.0) continue;
          const uint8_t b = x_col[r];
          ComputeGradHessRow(config, C, scores.data(), nrow, r, labels[r], w,
                             row_g.data(), row_h.data());
          hist_c[b] += 1;
          for (int32_t c = 0; c < C; ++c) {
            hist_g[c * 256 + b] += row_g[c];
            hist_h[c * 256 + b] += row_h[c];
          }
        }

        const bool is_cat = (is_categorical[f] != 0);
        const int8_t mono = monotone_constraints[f];
        bool any_nonzero = false;
        for (int32_t c = 0; c < C; ++c) {
          double* d_c = delta.data() + c * 256;
          Fit1DTreeFromHistogram(hist_g.data() + c * 256, hist_h.data() + c * 256,
                                 hist_c.data(), B, is_cat, mono,
                                 config.max_leaves, config.min_samples_leaf,
                                 config.min_hessian_leaf, config.l2_reg,
                                 config.learning_rate, d_c);
          double* sh_c = cur_shape.data() +
                         static_cast<size_t>(c) * static_cast<size_t>(total_main_bins) + f_off;
          for (int32_t b = 0; b < B; ++b) {
            if (d_c[b] != 0.0) {
              sh_c[b] += d_c[b];
              any_nonzero = true;
            }
          }
        }

        if (any_nonzero) {
          for (int32_t c = 0; c < C; ++c) {
            double* s_c = scores.data() + static_cast<size_t>(c) * static_cast<size_t>(nrow);
            const double* d_c = delta.data() + c * 256;
            for (int64_t r = 0; r < nrow; ++r) {
              s_c[r] += d_c[x_col[r]];
            }
          }
        }
      }

      if (use_early_stop) {
        const double val_loss = ComputeBagValLoss(config, C, scores.data(), labels,
                                                  weights, is_train, nrow);
        if (val_loss < best_val_loss - 1e-12) {
          best_val_loss = val_loss;
          best_round = round + 1;
          no_improve = 0;
          best_shape = cur_shape;
        } else {
          ++no_improve;
          if (no_improve >= config.early_stopping_rounds) {
            break;
          }
        }
      } else {
        best_round = round + 1;
      }
    }

    double* dst = out_bag_main_shapes->data() + static_cast<size_t>(bag) * bag_shape_size;
    const std::vector<double>& chosen = use_early_stop ? best_shape : cur_shape;
    std::memcpy(dst, chosen.data(), bag_shape_size * sizeof(double));
    (*out_best_rounds)[bag] = best_round;
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
}

void DetectFastInteractionsCPU(const uint8_t* x_inter_col_major,
                               const double* residual_grad,
                               const double* residual_hess,
                               const int32_t* num_inter_bins,
                               const std::vector<std::pair<int32_t, int32_t>>& candidate_pairs,
                               int64_t nrow,
                               int32_t num_score_cols,
                               const EBMConfig& config,
                               int32_t num_threads,
                               std::vector<double>* out_pair_scores) {
  const size_t npairs = candidate_pairs.size();
  out_pair_scores->assign(npairs, 0.0);
  if (npairs == 0) return;

  const int32_t C = num_score_cols;
  const int32_t min_cnt = config.min_samples_leaf;
  const double min_h = config.min_hessian_leaf;
  const double l2 = config.l2_reg;
  (void)num_threads;

  OMP_INIT_EX();
  #pragma omp parallel for schedule(dynamic, 4) num_threads(num_threads)
  for (int64_t p_idx = 0; p_idx < static_cast<int64_t>(npairs); ++p_idx) {
    OMP_LOOP_EX_BEGIN();
    const int32_t fi = candidate_pairs[p_idx].first;
    const int32_t fj = candidate_pairs[p_idx].second;
    const int32_t bins_a = num_inter_bins[fi];
    const int32_t bb = num_inter_bins[fj];
    if (bins_a < 2 || bb < 2) {
      (*out_pair_scores)[p_idx] = 0.0;
      continue;
    }

    const uint8_t* xi = x_inter_col_major + static_cast<size_t>(fi) * static_cast<size_t>(nrow);
    const uint8_t* xj = x_inter_col_major + static_cast<size_t>(fj) * static_cast<size_t>(nrow);

    std::vector<double> hist_g(static_cast<size_t>(C) * static_cast<size_t>(bins_a * bb), 0.0);
    std::vector<double> hist_h(static_cast<size_t>(C) * static_cast<size_t>(bins_a * bb), 0.0);
    std::vector<int64_t> hist_c(static_cast<size_t>(bins_a * bb), 0);

    for (int64_t r = 0; r < nrow; ++r) {
      const int32_t cell = static_cast<int32_t>(xi[r]) * bb + static_cast<int32_t>(xj[r]);
      hist_c[cell] += 1;
      for (int32_t c = 0; c < C; ++c) {
        const size_t rc = static_cast<size_t>(c) * static_cast<size_t>(nrow) + r;
        hist_g[static_cast<size_t>(c) * static_cast<size_t>(bins_a * bb) + cell] += residual_grad[rc];
        hist_h[static_cast<size_t>(c) * static_cast<size_t>(bins_a * bb) + cell] += residual_hess[rc];
      }
    }

    // 2D inclusive prefix sums for counts (shared across classes)
    std::vector<int64_t> pc(static_cast<size_t>(bins_a * bb), 0);
    for (int32_t a = 0; a < bins_a; ++a) {
      int64_t row_acc = 0;
      for (int32_t b = 0; b < bb; ++b) {
        row_acc += hist_c[a * bb + b];
        pc[a * bb + b] = row_acc + (a > 0 ? pc[(a - 1) * bb + b] : 0);
      }
    }
    const int64_t total_c = pc[(bins_a - 1) * bb + (bb - 1)];

    double pair_score = 0.0;
    std::vector<double> pg(static_cast<size_t>(bins_a * bb), 0.0);
    std::vector<double> ph(static_cast<size_t>(bins_a * bb), 0.0);

    for (int32_t c = 0; c < C; ++c) {
      const double* hg = hist_g.data() + static_cast<size_t>(c) * static_cast<size_t>(bins_a * bb);
      const double* hh = hist_h.data() + static_cast<size_t>(c) * static_cast<size_t>(bins_a * bb);
      for (int32_t a = 0; a < bins_a; ++a) {
        double rg = 0.0, rh = 0.0;
        for (int32_t b = 0; b < bb; ++b) {
          rg += hg[a * bb + b];
          rh += hh[a * bb + b];
          pg[a * bb + b] = rg + (a > 0 ? pg[(a - 1) * bb + b] : 0.0);
          ph[a * bb + b] = rh + (a > 0 ? ph[(a - 1) * bb + b] : 0.0);
        }
      }
      const double total_g = pg[(bins_a - 1) * bb + (bb - 1)];
      const double total_h = ph[(bins_a - 1) * bb + (bb - 1)];
      const double base_obj = (total_g * total_g) / (total_h + l2);
      double best_c_gain = 0.0;

      for (int32_t a = 0; a < bins_a - 1; ++a) {
        const double g_top = pg[a * bb + (bb - 1)];
        const double h_top = ph[a * bb + (bb - 1)];
        const int64_t c_top = pc[a * bb + (bb - 1)];
        for (int32_t b = 0; b < bb - 1; ++b) {
          const double g_tl = pg[a * bb + b];
          const double h_tl = ph[a * bb + b];
          const int64_t c_tl = pc[a * bb + b];

          const double g_tr = g_top - g_tl;
          const double h_tr = h_top - h_tl;
          const int64_t c_tr = c_top - c_tl;

          const double g_left = pg[(bins_a - 1) * bb + b];
          const double h_left = ph[(bins_a - 1) * bb + b];
          const int64_t c_left = pc[(bins_a - 1) * bb + b];

          const double g_bl = g_left - g_tl;
          const double h_bl = h_left - h_tl;
          const int64_t c_bl = c_left - c_tl;

          const double g_br = total_g - g_top - g_bl;
          const double h_br = total_h - h_top - h_bl;
          const int64_t c_br = total_c - c_top - c_bl;

          if (c_tl < min_cnt || c_tr < min_cnt || c_bl < min_cnt || c_br < min_cnt) continue;
          if (h_tl < min_h || h_tr < min_h || h_bl < min_h || h_br < min_h) continue;

          const double q_obj = (g_tl * g_tl) / (h_tl + l2) +
                               (g_tr * g_tr) / (h_tr + l2) +
                               (g_bl * g_bl) / (h_bl + l2) +
                               (g_br * g_br) / (h_br + l2);
          const double gain = q_obj - base_obj;
          if (gain > best_c_gain) {
            best_c_gain = gain;
          }
        }
      }
      pair_score += best_c_gain;
    }
    (*out_pair_scores)[p_idx] = pair_score;
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
}

void FitEBMInteractionsCPU(const uint8_t* x_main_col_major,
                           const uint16_t* x_inter_pairs_col_major,
                           const double* labels,
                           const double* weights,
                           const uint8_t* bag_is_train,
                           const int32_t* main_bin_offsets,
                           const double* bag_init_scores,
                           const double* bag_main_shapes,
                           const std::vector<std::pair<int32_t, int32_t>>& interaction_pairs,
                           const int32_t* inter_bins_a,
                           const int32_t* inter_bins_b,
                           const int32_t* inter_cell_offsets,
                           int64_t nrow,
                           int32_t ncol,
                           int32_t total_main_bins,
                           int32_t total_inter_cells,
                           int32_t num_score_cols,
                           const EBMConfig& config,
                           int32_t num_threads,
                           std::vector<double>* out_bag_inter_shapes,
                           std::vector<int32_t>* out_best_rounds) {
  const int32_t M = config.outer_bags;
  const int32_t C = num_score_cols;
  const int32_t K_inter = static_cast<int32_t>(interaction_pairs.size());
  const size_t bag_inter_size = static_cast<size_t>(C) * static_cast<size_t>(total_inter_cells);
  out_bag_inter_shapes->assign(static_cast<size_t>(M) * bag_inter_size, 0.0);
  out_best_rounds->assign(static_cast<size_t>(M), 0);
  if (K_inter == 0 || config.max_interaction_rounds <= 0) return;

  const bool use_early_stop =
      (config.validation_size > 0.0 && nrow >= 2 && config.early_stopping_rounds > 0);
  (void)num_threads;

  // Deterministic per-round interaction ordering (shared by CPU & CUDA)
  std::vector<int32_t> round_orders(static_cast<size_t>(config.max_interaction_rounds) *
                                    static_cast<size_t>(K_inter));
  for (int32_t round = 0; round < config.max_interaction_rounds; ++round) {
    int32_t* ord =
        round_orders.data() + static_cast<size_t>(round) * static_cast<size_t>(K_inter);
    std::iota(ord, ord + K_inter, 0);
    if (config.shuffle_features && K_inter > 1) {
      uint64_t rng =
          (config.seed ^ 0x6c62272e07bb0142ULL) ^
          (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(round + 1));
      for (int32_t i = K_inter - 1; i > 0; --i) {
        const int32_t j = static_cast<int32_t>(SplitMix64(&rng) % static_cast<uint64_t>(i + 1));
        std::swap(ord[i], ord[j]);
      }
    }
  }

  OMP_INIT_EX();
  #pragma omp parallel for schedule(dynamic, 1) num_threads(num_threads)
  for (int32_t bag = 0; bag < M; ++bag) {
    OMP_LOOP_EX_BEGIN();
    const uint8_t* is_train = bag_is_train + static_cast<size_t>(bag) * static_cast<size_t>(nrow);
    const double* init = bag_init_scores + static_cast<size_t>(bag) * static_cast<size_t>(C);
    const double* main_sh = bag_main_shapes +
                            static_cast<size_t>(bag) * static_cast<size_t>(C) *
                                static_cast<size_t>(total_main_bins);

    // Initialize scores from converged main-effect bag model
    std::vector<double> scores(static_cast<size_t>(C) * static_cast<size_t>(nrow), 0.0);
    for (int32_t c = 0; c < C; ++c) {
      double* s_c = scores.data() + static_cast<size_t>(c) * static_cast<size_t>(nrow);
      const double* m_c = main_sh + static_cast<size_t>(c) * static_cast<size_t>(total_main_bins);
      std::fill(s_c, s_c + nrow, init[c]);
      for (int32_t f = 0; f < ncol; ++f) {
        const double* f_sh = m_c + main_bin_offsets[f];
        const uint8_t* x_col = x_main_col_major + static_cast<size_t>(f) * static_cast<size_t>(nrow);
        for (int64_t r = 0; r < nrow; ++r) {
          s_c[r] += f_sh[x_col[r]];
        }
      }
    }

    std::vector<double> cur_shape(bag_inter_size, 0.0);
    std::vector<double> best_shape(bag_inter_size, 0.0);
    double best_val_loss = use_early_stop
                               ? ComputeBagValLoss(config, C, scores.data(), labels,
                                                   weights, is_train, nrow)
                               : std::numeric_limits<double>::infinity();
    int32_t best_round = 0;
    int32_t no_improve = 0;

    std::vector<double> hist_g(static_cast<size_t>(C) * 1024, 0.0);
    std::vector<double> hist_h(static_cast<size_t>(C) * 1024, 0.0);
    std::vector<int64_t> hist_c(1024, 0);
    std::vector<double> delta(static_cast<size_t>(C) * 1024, 0.0);
    std::vector<double> row_g(static_cast<size_t>(C), 0.0);
    std::vector<double> row_h(static_cast<size_t>(C), 0.0);

    for (int32_t round = 0; round < config.max_interaction_rounds; ++round) {
      const int32_t* ord =
          round_orders.data() + static_cast<size_t>(round) * static_cast<size_t>(K_inter);
      for (int32_t step = 0; step < K_inter; ++step) {
        const int32_t k = ord[step];
        const int32_t bins_a = inter_bins_a[k];
        const int32_t bb = inter_bins_b[k];
        const int32_t cells = bins_a * bb;
        const int32_t cell_off = inter_cell_offsets[k];
        const uint16_t* x_pair =
            x_inter_pairs_col_major + static_cast<size_t>(k) * static_cast<size_t>(nrow);

        for (int32_t c = 0; c < C; ++c) {
          std::fill(hist_g.data() + c * 1024, hist_g.data() + c * 1024 + cells, 0.0);
          std::fill(hist_h.data() + c * 1024, hist_h.data() + c * 1024 + cells, 0.0);
        }
        std::fill(hist_c.data(), hist_c.data() + cells, 0);

        for (int64_t r = 0; r < nrow; ++r) {
          if (!is_train[r]) continue;
          const double w = (weights != nullptr) ? weights[r] : 1.0;
          if (w <= 0.0) continue;
          const uint16_t cell = x_pair[r];
          ComputeGradHessRow(config, C, scores.data(), nrow, r, labels[r], w,
                             row_g.data(), row_h.data());
          hist_c[cell] += 1;
          for (int32_t c = 0; c < C; ++c) {
            hist_g[c * 1024 + cell] += row_g[c];
            hist_h[c * 1024 + cell] += row_h[c];
          }
        }

        bool any_nonzero = false;
        for (int32_t c = 0; c < C; ++c) {
          double* d_c = delta.data() + c * 1024;
          Fit2DTreeFromHistogram(hist_g.data() + c * 1024, hist_h.data() + c * 1024,
                                 hist_c.data(), bins_a, bb,
                                 config.max_interaction_leaves, config.min_samples_leaf,
                                 config.min_hessian_leaf, config.l2_reg,
                                 config.interaction_learning_rate, d_c);
          double* sh_c = cur_shape.data() +
                         static_cast<size_t>(c) * static_cast<size_t>(total_inter_cells) + cell_off;
          for (int32_t idx = 0; idx < cells; ++idx) {
            if (d_c[idx] != 0.0) {
              sh_c[idx] += d_c[idx];
              any_nonzero = true;
            }
          }
        }

        if (any_nonzero) {
          for (int32_t c = 0; c < C; ++c) {
            double* s_c = scores.data() + static_cast<size_t>(c) * static_cast<size_t>(nrow);
            const double* d_c = delta.data() + c * 1024;
            for (int64_t r = 0; r < nrow; ++r) {
              s_c[r] += d_c[x_pair[r]];
            }
          }
        }
      }

      if (use_early_stop) {
        const double val_loss = ComputeBagValLoss(config, C, scores.data(), labels,
                                                  weights, is_train, nrow);
        if (val_loss < best_val_loss - 1e-12) {
          best_val_loss = val_loss;
          best_round = round + 1;
          no_improve = 0;
          best_shape = cur_shape;
        } else {
          ++no_improve;
          if (no_improve >= config.early_stopping_rounds) {
            break;
          }
        }
      } else {
        best_round = round + 1;
      }
    }

    double* dst = out_bag_inter_shapes->data() + static_cast<size_t>(bag) * bag_inter_size;
    const std::vector<double>& chosen = use_early_stop ? best_shape : cur_shape;
    std::memcpy(dst, chosen.data(), bag_inter_size * sizeof(double));
    (*out_best_rounds)[bag] = best_round;
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
}

// Exact f-ANOVA purification for a single bag (Lengerich et al. 2020):
// folds 2D row/col weighted marginals into 1D main effects (via exact main_to_inter map)
// and 1D weighted means into intercept, preserving predictions bit-for-bit on all inputs.
void PurifyBagShapes(const std::vector<EBMFeatureBinning>& features,
                     const std::vector<std::pair<int32_t, int32_t>>& interaction_pairs,
                     const std::vector<std::vector<double>>& main_bin_weights,
                     const std::vector<std::vector<double>>& inter_cell_weights,
                     const int32_t* main_bin_offsets,
                     const int32_t* inter_cell_offsets,
                     int32_t total_main_bins,
                     int32_t total_inter_cells,
                     int32_t num_score_cols,
                     double* bag_intercept,
                     double* bag_main_shape,
                     double* bag_inter_shape) {
  const int32_t P = static_cast<int32_t>(features.size());
  const int32_t K_inter = static_cast<int32_t>(interaction_pairs.size());

  for (int32_t c = 0; c < num_score_cols; ++c) {
    double* m_c = bag_main_shape + static_cast<size_t>(c) * static_cast<size_t>(total_main_bins);
    double* i_c = bag_inter_shape + static_cast<size_t>(c) * static_cast<size_t>(total_inter_cells);

    // 1. Purify each 2D interaction table via alternating weighted row/column centering
    for (int32_t k = 0; k < K_inter; ++k) {
      const int32_t fi = interaction_pairs[k].first;
      const int32_t fj = interaction_pairs[k].second;
      const int32_t bins_a = features[fi].num_inter_bins;
      const int32_t bb = features[fj].num_inter_bins;
      double* tbl = i_c + inter_cell_offsets[k];
      const double* cw = inter_cell_weights[k].data();
      double* sh_i = m_c + main_bin_offsets[fi];
      double* sh_j = m_c + main_bin_offsets[fj];
      const auto& map_i = features[fi].main_to_inter;
      const auto& map_j = features[fj].main_to_inter;

      double row_shift[32];
      double col_shift[32];
      constexpr int kMaxSweeps = 100;
      for (int sweep = 0; sweep < kMaxSweeps; ++sweep) {
        double max_delta = 0.0;
        // Center rows -> fold into main effect fi
        for (int32_t a = 0; a < bins_a; ++a) {
          double wsum = 0.0;
          double wfsum = 0.0;
          for (int32_t b = 0; b < bb; ++b) {
            const double w = cw[a * bb + b];
            wsum += w;
            wfsum += w * tbl[a * bb + b];
          }
          const double mean = (wsum > 0.0) ? (wfsum / wsum) : 0.0;
          row_shift[a] = mean;
          if (std::fabs(mean) > max_delta) max_delta = std::fabs(mean);
          if (mean != 0.0) {
            for (int32_t b = 0; b < bb; ++b) {
              tbl[a * bb + b] -= mean;
            }
          }
        }
        for (int32_t b_main = 0; b_main < features[fi].num_main_bins; ++b_main) {
          sh_i[b_main] += row_shift[map_i[b_main]];
        }

        // Center columns -> fold into main effect fj
        for (int32_t b = 0; b < bb; ++b) {
          double wsum = 0.0;
          double wfsum = 0.0;
          for (int32_t a = 0; a < bins_a; ++a) {
            const double w = cw[a * bb + b];
            wsum += w;
            wfsum += w * tbl[a * bb + b];
          }
          const double mean = (wsum > 0.0) ? (wfsum / wsum) : 0.0;
          col_shift[b] = mean;
          if (std::fabs(mean) > max_delta) max_delta = std::fabs(mean);
          if (mean != 0.0) {
            for (int32_t a = 0; a < bins_a; ++a) {
              tbl[a * bb + b] -= mean;
            }
          }
        }
        for (int32_t b_main = 0; b_main < features[fj].num_main_bins; ++b_main) {
          sh_j[b_main] += col_shift[map_j[b_main]];
        }
        if (max_delta < 1e-12) break;
      }
    }

    // 2. Center every 1D main effect -> fold weighted mean into intercept
    for (int32_t f = 0; f < P; ++f) {
      const int32_t B = features[f].num_main_bins;
      double* sh = m_c + main_bin_offsets[f];
      const double* bw = main_bin_weights[f].data();
      double wsum = 0.0;
      double wfsum = 0.0;
      for (int32_t b = 0; b < B; ++b) {
        wsum += bw[b];
        wfsum += bw[b] * sh[b];
      }
      if (wsum > 0.0) {
        const double mean = wfsum / wsum;
        for (int32_t b = 0; b < B; ++b) {
          sh[b] -= mean;
        }
        bag_intercept[c] += mean;
      }
    }
  }
}

void WritePOD(std::string* out, const void* ptr, size_t bytes) {
  out->append(reinterpret_cast<const char*>(ptr), bytes);
}

template <typename T>
void WriteVal(std::string* out, const T& v) {
  WritePOD(out, &v, sizeof(T));
}

template <typename T>
void ReadVal(const char* buf, size_t len, size_t* pos, T* out) {
  if (*pos + sizeof(T) > len) {
    Log::Fatal("DeserializeEBM: unexpected end of buffer.");
  }
  std::memcpy(out, buf + *pos, sizeof(T));
  *pos += sizeof(T);
}

template <typename T>
void ReadVec(const char* buf, size_t len, size_t* pos, size_t count, std::vector<T>* out) {
  if (count > (len - *pos) / sizeof(T)) {
    Log::Fatal("DeserializeEBM: truncated or oversized vector (count=%zu).", count);
  }
  out->resize(count);
  if (count > 0) {
    std::memcpy(out->data(), buf + *pos, count * sizeof(T));
    *pos += count * sizeof(T);
  }
}

}  // namespace

void FitEBM(const float* data_row_major,
            const double* labels,
            const double* weights,
            int64_t nrow,
            int32_t ncol,
            const EBMConfig& config,
            std::unique_ptr<EBMModel>* out_model) {
  if (out_model == nullptr) {
    Log::Fatal("FitEBM: out_model must be non-null.");
  }
  out_model->reset();
  ValidateConfigAndInputs(data_row_major, labels, weights, nrow, ncol, config);

#ifndef USE_CUDA
  if (config.use_cuda) {
    Log::Fatal("FitEBM: use_cuda=true requested, but Falcata was compiled without CUDA support.");
  }
#endif

  const int32_t num_threads = (config.num_threads > 0) ? config.num_threads : OMP_NUM_THREADS();
  const int32_t num_score_cols =
      (config.objective == EBMObjective::kMulticlass) ? config.num_class : 1;

  // 1. Bin features & build exact main/interaction binned column matrices
  std::vector<EBMFeatureBinning> features;
  std::vector<uint8_t> x_main_col_major;
  std::vector<uint8_t> x_inter_col_major;
  BuildFeatureBinningsAndMatrix(data_row_major, weights, nrow, ncol, config,
                                &features, &x_main_col_major, &x_inter_col_major,
                                num_threads);

  std::vector<int32_t> num_main_bins(static_cast<size_t>(ncol));
  std::vector<int32_t> main_bin_offsets(static_cast<size_t>(ncol));
  std::vector<int32_t> num_inter_bins(static_cast<size_t>(ncol));
  std::vector<int8_t> is_categorical(static_cast<size_t>(ncol), 0);
  std::vector<int8_t> monotone(static_cast<size_t>(ncol), 0);
  int32_t total_main_bins = 0;
  for (int32_t f = 0; f < ncol; ++f) {
    num_main_bins[f] = features[f].num_main_bins;
    main_bin_offsets[f] = total_main_bins;
    total_main_bins += num_main_bins[f];
    num_inter_bins[f] = features[f].num_inter_bins;
    is_categorical[f] = features[f].is_categorical ? 1 : 0;
    if (!config.monotone_constraints.empty()) {
      monotone[f] = config.monotone_constraints[f];
    }
  }

  // 2. Build outer bag train/val splits and per-bag initial scores
  std::vector<uint8_t> bag_is_train;
  BuildOuterBagSplits(labels, nrow, config, &bag_is_train);

  std::vector<double> bag_init_scores;
  ComputeBagInitScores(labels, weights, bag_is_train.data(), nrow,
                       num_score_cols, config, &bag_init_scores);

  // 3. Stage 1: Cyclic 1D main-effect boosting across all outer bags
  std::vector<double> bag_main_shapes;
  std::vector<int32_t> main_best_rounds;
  bool ran_main_cuda = false;
#ifdef USE_CUDA
  if (config.use_cuda) {
    cuda_ebm::FitEBMMainEffectsCUDA(x_main_col_major.data(), labels, weights,
                                    bag_is_train.data(), num_main_bins.data(),
                                    main_bin_offsets.data(), is_categorical.data(),
                                    monotone.data(), bag_init_scores.data(),
                                    nrow, ncol, total_main_bins, config,
                                    &bag_main_shapes, &main_best_rounds);
    ran_main_cuda = true;
  }
#endif
  if (!ran_main_cuda) {
    FitEBMMainEffectsCPU(x_main_col_major.data(), labels, weights,
                         bag_is_train.data(), num_main_bins.data(),
                         main_bin_offsets.data(), is_categorical.data(),
                         monotone.data(), bag_init_scores.data(),
                         nrow, ncol, total_main_bins, num_score_cols,
                         config, num_threads, &bag_main_shapes, &main_best_rounds);
  }

  // 4. Stage 2: FAST 2D interaction selection (or explicit user pairs)
  std::vector<std::pair<int32_t, int32_t>> selected_pairs;
  if (!config.explicit_interactions.empty()) {
    for (const auto& raw_p : config.explicit_interactions) {
      const int32_t a = std::min(raw_p.first, raw_p.second);
      const int32_t b = std::max(raw_p.first, raw_p.second);
      if (num_inter_bins[a] >= 2 && num_inter_bins[b] >= 2) {
        if (std::find(selected_pairs.begin(), selected_pairs.end(),
                      std::make_pair(a, b)) == selected_pairs.end()) {
          selected_pairs.emplace_back(a, b);
        }
      }
    }
  } else if (config.max_interactions > 0 && config.max_interaction_rounds > 0 && ncol >= 2) {
    // Build candidate pairs (skipping constant features and monotone-constrained features
    // to preserve global monotonicity guarantees)
    std::vector<std::pair<int32_t, int32_t>> candidate_pairs;
    for (int32_t i = 0; i < ncol; ++i) {
      if (num_inter_bins[i] < 2 || monotone[i] != 0) continue;
      for (int32_t j = i + 1; j < ncol; ++j) {
        if (num_inter_bins[j] < 2 || monotone[j] != 0) continue;
        candidate_pairs.emplace_back(i, j);
      }
    }

    if (!candidate_pairs.empty()) {
      // Compute averaged main-effect raw predictions & residual (g, h) on all training rows
      const int32_t M = config.outer_bags;
      const double inv_m = 1.0 / static_cast<double>(M);
      std::vector<double> avg_init(static_cast<size_t>(num_score_cols), 0.0);
      std::vector<double> avg_main(static_cast<size_t>(num_score_cols) *
                                       static_cast<size_t>(total_main_bins),
                                   0.0);
      for (int32_t bag = 0; bag < M; ++bag) {
        for (int32_t c = 0; c < num_score_cols; ++c) {
          avg_init[c] += bag_init_scores[bag * num_score_cols + c] * inv_m;
          const double* src = bag_main_shapes.data() +
                              (static_cast<size_t>(bag) * static_cast<size_t>(num_score_cols) +
                               static_cast<size_t>(c)) *
                                  static_cast<size_t>(total_main_bins);
          double* dst = avg_main.data() +
                        static_cast<size_t>(c) * static_cast<size_t>(total_main_bins);
          for (int32_t b = 0; b < total_main_bins; ++b) dst[b] += src[b] * inv_m;
        }
      }

      std::vector<double> main_scores(static_cast<size_t>(num_score_cols) *
                                          static_cast<size_t>(nrow),
                                      0.0);
      std::vector<double> res_grad(static_cast<size_t>(num_score_cols) *
                                       static_cast<size_t>(nrow),
                                   0.0);
      std::vector<double> res_hess(static_cast<size_t>(num_score_cols) *
                                       static_cast<size_t>(nrow),
                                   0.0);
      (void)num_threads;
      OMP_INIT_EX();
      #pragma omp parallel for schedule(static) num_threads(num_threads)
      for (int64_t r = 0; r < nrow; ++r) {
        OMP_LOOP_EX_BEGIN();
        for (int32_t c = 0; c < num_score_cols; ++c) {
          const double* m_c =
              avg_main.data() + static_cast<size_t>(c) * static_cast<size_t>(total_main_bins);
          double s = avg_init[c];
          for (int32_t f = 0; f < ncol; ++f) {
            const uint8_t b = x_main_col_major[static_cast<size_t>(f) * static_cast<size_t>(nrow) + r];
            s += m_c[main_bin_offsets[f] + b];
          }
          main_scores[static_cast<size_t>(c) * static_cast<size_t>(nrow) + r] = s;
        }
        const double w = (weights != nullptr) ? weights[r] : 1.0;
        if (w > 0.0) {
          std::vector<double> rg(static_cast<size_t>(num_score_cols));
          std::vector<double> rh(static_cast<size_t>(num_score_cols));
          ComputeGradHessRow(config, num_score_cols, main_scores.data(), nrow, r,
                             labels[r], w, rg.data(), rh.data());
          for (int32_t c = 0; c < num_score_cols; ++c) {
            const size_t idx = static_cast<size_t>(c) * static_cast<size_t>(nrow) + r;
            res_grad[idx] = rg[c];
            res_hess[idx] = rh[c];
          }
        }
        OMP_LOOP_EX_END();
      }
      OMP_THROW_EX();

      std::vector<double> pair_scores;
      bool ran_fast_cuda = false;
#ifdef USE_CUDA
      if (config.use_cuda) {
        cuda_ebm::DetectFastInteractionsCUDA(x_inter_col_major.data(), res_grad.data(),
                                             res_hess.data(), num_inter_bins.data(),
                                             candidate_pairs, nrow, num_score_cols,
                                             config, &pair_scores);
        ran_fast_cuda = true;
      }
#endif
      if (!ran_fast_cuda) {
        DetectFastInteractionsCPU(x_inter_col_major.data(), res_grad.data(),
                                  res_hess.data(), num_inter_bins.data(),
                                  candidate_pairs, nrow, num_score_cols,
                                  config, num_threads, &pair_scores);
      }

      std::vector<size_t> order(candidate_pairs.size());
      std::iota(order.begin(), order.end(), 0);
      std::stable_sort(order.begin(), order.end(),
                       [&pair_scores](size_t a, size_t b) {
                         return pair_scores[a] > pair_scores[b];
                       });
      const size_t top_k = std::min<size_t>(order.size(),
                                            static_cast<size_t>(config.max_interactions));
      for (size_t i = 0; i < top_k; ++i) {
        if (pair_scores[order[i]] > kSplitGainEps) {
          selected_pairs.push_back(candidate_pairs[order[i]]);
        }
      }
    }
  }

  // 5. Stage 3: Cyclic 2D interaction boosting across all outer bags
  const int32_t K_inter = static_cast<int32_t>(selected_pairs.size());
  std::vector<int32_t> inter_bins_a(static_cast<size_t>(K_inter));
  std::vector<int32_t> inter_bins_b(static_cast<size_t>(K_inter));
  std::vector<int32_t> inter_cell_offsets(static_cast<size_t>(K_inter));
  int32_t total_inter_cells = 0;
  for (int32_t k = 0; k < K_inter; ++k) {
    inter_bins_a[k] = num_inter_bins[selected_pairs[k].first];
    inter_bins_b[k] = num_inter_bins[selected_pairs[k].second];
    inter_cell_offsets[k] = total_inter_cells;
    total_inter_cells += inter_bins_a[k] * inter_bins_b[k];
  }

  std::vector<uint16_t> x_inter_pairs_col_major;
  if (K_inter > 0) {
    x_inter_pairs_col_major.resize(static_cast<size_t>(K_inter) * static_cast<size_t>(nrow));
    for (int32_t k = 0; k < K_inter; ++k) {
      const uint8_t* xi = x_inter_col_major.data() +
                          static_cast<size_t>(selected_pairs[k].first) * static_cast<size_t>(nrow);
      const uint8_t* xj = x_inter_col_major.data() +
                          static_cast<size_t>(selected_pairs[k].second) * static_cast<size_t>(nrow);
      uint16_t* dst =
          x_inter_pairs_col_major.data() + static_cast<size_t>(k) * static_cast<size_t>(nrow);
      const uint16_t bb = static_cast<uint16_t>(inter_bins_b[k]);
      for (int64_t r = 0; r < nrow; ++r) {
        dst[r] = static_cast<uint16_t>(static_cast<uint16_t>(xi[r]) * bb +
                                       static_cast<uint16_t>(xj[r]));
      }
    }
  }

  std::vector<double> bag_inter_shapes;
  std::vector<int32_t> inter_best_rounds(static_cast<size_t>(config.outer_bags), 0);
  if (K_inter > 0 && config.max_interaction_rounds > 0) {
    bool ran_inter_cuda = false;
#ifdef USE_CUDA
    if (config.use_cuda) {
      cuda_ebm::FitEBMInteractionsCUDA(x_main_col_major.data(),
                                       x_inter_pairs_col_major.data(),
                                       labels, weights, bag_is_train.data(),
                                       main_bin_offsets.data(), bag_init_scores.data(),
                                       bag_main_shapes.data(), selected_pairs,
                                       inter_bins_a.data(), inter_bins_b.data(),
                                       inter_cell_offsets.data(),
                                       nrow, ncol, total_main_bins, total_inter_cells,
                                       config, &bag_inter_shapes, &inter_best_rounds);
      ran_inter_cuda = true;
    }
#endif
    if (!ran_inter_cuda) {
      FitEBMInteractionsCPU(x_main_col_major.data(), x_inter_pairs_col_major.data(),
                            labels, weights, bag_is_train.data(),
                            main_bin_offsets.data(), bag_init_scores.data(),
                            bag_main_shapes.data(), selected_pairs,
                            inter_bins_a.data(), inter_bins_b.data(),
                            inter_cell_offsets.data(),
                            nrow, ncol, total_main_bins, total_inter_cells,
                            num_score_cols, config, num_threads,
                            &bag_inter_shapes, &inter_best_rounds);
    }
  } else {
    bag_inter_shapes.assign(static_cast<size_t>(config.outer_bags) *
                                static_cast<size_t>(num_score_cols) *
                                static_cast<size_t>(total_inter_cells),
                            0.0);
  }

  // 6. Compute training bin weights for purification, density reporting, and importances
  std::vector<std::vector<double>> main_bin_weights(static_cast<size_t>(ncol));
  double total_weight = 0.0;
  for (int64_t r = 0; r < nrow; ++r) {
    total_weight += (weights != nullptr) ? weights[r] : 1.0;
  }
  for (int32_t f = 0; f < ncol; ++f) {
    main_bin_weights[f].assign(static_cast<size_t>(num_main_bins[f]), 0.0);
    const uint8_t* x_col =
        x_main_col_major.data() + static_cast<size_t>(f) * static_cast<size_t>(nrow);
    for (int64_t r = 0; r < nrow; ++r) {
      main_bin_weights[f][x_col[r]] += (weights != nullptr) ? weights[r] : 1.0;
    }
  }
  std::vector<std::vector<double>> inter_cell_weights(static_cast<size_t>(K_inter));
  for (int32_t k = 0; k < K_inter; ++k) {
    const int32_t cells = inter_bins_a[k] * inter_bins_b[k];
    inter_cell_weights[k].assign(static_cast<size_t>(cells), 0.0);
    const uint16_t* x_pair =
        x_inter_pairs_col_major.data() + static_cast<size_t>(k) * static_cast<size_t>(nrow);
    for (int64_t r = 0; r < nrow; ++r) {
      inter_cell_weights[k][x_pair[r]] += (weights != nullptr) ? weights[r] : 1.0;
    }
  }

  // 7. Exact f-ANOVA purification per bag (so both mean shapes & bag stds are purified)
  const int32_t M = config.outer_bags;
  if (config.purify) {
    for (int32_t bag = 0; bag < M; ++bag) {
      double* b_init = bag_init_scores.data() +
                       static_cast<size_t>(bag) * static_cast<size_t>(num_score_cols);
      double* b_main = bag_main_shapes.data() +
                       static_cast<size_t>(bag) * static_cast<size_t>(num_score_cols) *
                           static_cast<size_t>(total_main_bins);
      double* b_inter = (total_inter_cells > 0)
                            ? (bag_inter_shapes.data() +
                               static_cast<size_t>(bag) * static_cast<size_t>(num_score_cols) *
                                   static_cast<size_t>(total_inter_cells))
                            : nullptr;
      PurifyBagShapes(features, selected_pairs, main_bin_weights, inter_cell_weights,
                      main_bin_offsets.data(), inter_cell_offsets.data(),
                      total_main_bins, total_inter_cells, num_score_cols,
                      b_init, b_main, b_inter);
    }
  }

  // 8. Assemble final EBMModel (bag-averaged shape tables, outer-bag stds, importances)
  auto model = std::make_unique<EBMModel>();
  model->objective = config.objective;
  model->num_features = ncol;
  model->num_class = (config.objective == EBMObjective::kMulticlass) ? config.num_class : 1;
  model->num_score_cols = num_score_cols;
  model->outer_bags = M;
  model->features = std::move(features);
  model->main_best_rounds = std::move(main_best_rounds);
  model->interaction_best_rounds = std::move(inter_best_rounds);

  model->intercept.assign(static_cast<size_t>(num_score_cols), 0.0);
  model->intercept_std.assign(static_cast<size_t>(num_score_cols), 0.0);
  for (int32_t c = 0; c < num_score_cols; ++c) {
    double mean = 0.0;
    for (int32_t bag = 0; bag < M; ++bag) {
      mean += bag_init_scores[bag * num_score_cols + c];
    }
    mean /= static_cast<double>(M);
    model->intercept[c] = mean;
    double var = 0.0;
    for (int32_t bag = 0; bag < M; ++bag) {
      const double d = bag_init_scores[bag * num_score_cols + c] - mean;
      var += d * d;
    }
    model->intercept_std[c] = std::sqrt(var / static_cast<double>(M));
  }

  model->terms.reserve(static_cast<size_t>(ncol + K_inter));
  // 1D main effect terms
  for (int32_t f = 0; f < ncol; ++f) {
    EBMTerm term;
    term.features = {f};
    term.bin_dims = {num_main_bins[f]};
    term.num_cells = num_main_bins[f];
    term.scores.assign(static_cast<size_t>(term.num_cells) * static_cast<size_t>(num_score_cols),
                       0.0);
    term.stds.assign(static_cast<size_t>(term.num_cells) * static_cast<size_t>(num_score_cols),
                     0.0);
    term.bin_weights = main_bin_weights[f];

    const int32_t f_off = main_bin_offsets[f];
    for (int32_t b = 0; b < term.num_cells; ++b) {
      for (int32_t c = 0; c < num_score_cols; ++c) {
        double mean = 0.0;
        for (int32_t bag = 0; bag < M; ++bag) {
          const size_t idx =
              (static_cast<size_t>(bag) * static_cast<size_t>(num_score_cols) +
               static_cast<size_t>(c)) *
                  static_cast<size_t>(total_main_bins) +
              static_cast<size_t>(f_off + b);
          mean += bag_main_shapes[idx];
        }
        mean /= static_cast<double>(M);
        term.scores[static_cast<size_t>(b) * static_cast<size_t>(num_score_cols) + c] = mean;
        double var = 0.0;
        for (int32_t bag = 0; bag < M; ++bag) {
          const size_t idx =
              (static_cast<size_t>(bag) * static_cast<size_t>(num_score_cols) +
               static_cast<size_t>(c)) *
                  static_cast<size_t>(total_main_bins) +
              static_cast<size_t>(f_off + b);
          const double d = bag_main_shapes[idx] - mean;
          var += d * d;
        }
        term.stds[static_cast<size_t>(b) * static_cast<size_t>(num_score_cols) + c] =
            std::sqrt(var / static_cast<double>(M));
      }
    }
    double imp = 0.0;
    for (int32_t b = 0; b < term.num_cells; ++b) {
      double abs_c = 0.0;
      for (int32_t c = 0; c < num_score_cols; ++c) {
        abs_c += std::fabs(
            term.scores[static_cast<size_t>(b) * static_cast<size_t>(num_score_cols) + c]);
      }
      imp += term.bin_weights[b] * (abs_c / static_cast<double>(num_score_cols));
    }
    term.importance = (total_weight > 0.0) ? (imp / total_weight) : 0.0;
    model->terms.push_back(std::move(term));
  }

  // 2D interaction terms
  for (int32_t k = 0; k < K_inter; ++k) {
    EBMTerm term;
    term.features = {selected_pairs[k].first, selected_pairs[k].second};
    term.bin_dims = {inter_bins_a[k], inter_bins_b[k]};
    term.num_cells = inter_bins_a[k] * inter_bins_b[k];
    term.scores.assign(static_cast<size_t>(term.num_cells) * static_cast<size_t>(num_score_cols),
                       0.0);
    term.stds.assign(static_cast<size_t>(term.num_cells) * static_cast<size_t>(num_score_cols),
                     0.0);
    term.bin_weights = inter_cell_weights[k];

    const int32_t c_off = inter_cell_offsets[k];
    for (int32_t cell = 0; cell < term.num_cells; ++cell) {
      for (int32_t c = 0; c < num_score_cols; ++c) {
        double mean = 0.0;
        for (int32_t bag = 0; bag < M; ++bag) {
          const size_t idx =
              (static_cast<size_t>(bag) * static_cast<size_t>(num_score_cols) +
               static_cast<size_t>(c)) *
                  static_cast<size_t>(total_inter_cells) +
              static_cast<size_t>(c_off + cell);
          mean += bag_inter_shapes[idx];
        }
        mean /= static_cast<double>(M);
        term.scores[static_cast<size_t>(cell) * static_cast<size_t>(num_score_cols) + c] = mean;
        double var = 0.0;
        for (int32_t bag = 0; bag < M; ++bag) {
          const size_t idx =
              (static_cast<size_t>(bag) * static_cast<size_t>(num_score_cols) +
               static_cast<size_t>(c)) *
                  static_cast<size_t>(total_inter_cells) +
              static_cast<size_t>(c_off + cell);
          const double d = bag_inter_shapes[idx] - mean;
          var += d * d;
        }
        term.stds[static_cast<size_t>(cell) * static_cast<size_t>(num_score_cols) + c] =
            std::sqrt(var / static_cast<double>(M));
      }
    }
    double imp = 0.0;
    for (int32_t cell = 0; cell < term.num_cells; ++cell) {
      double abs_c = 0.0;
      for (int32_t c = 0; c < num_score_cols; ++c) {
        abs_c += std::fabs(
            term.scores[static_cast<size_t>(cell) * static_cast<size_t>(num_score_cols) + c]);
      }
      imp += term.bin_weights[cell] * (abs_c / static_cast<double>(num_score_cols));
    }
    term.importance = (total_weight > 0.0) ? (imp / total_weight) : 0.0;
    model->terms.push_back(std::move(term));
  }

  *out_model = std::move(model);
}

void PredictEBM(const EBMModel& model,
                const float* data_row_major,
                int64_t nrow,
                int32_t ncol,
                bool raw_score,
                bool use_cuda,
                int32_t gpu_device_id,
                int32_t num_threads,
                double* out_preds) {
  if (nrow < 0) {
    Log::Fatal("PredictEBM: nrow must be >= 0, got %" PRId64 ".", nrow);
  }
  if (ncol != model.num_features) {
    Log::Fatal("PredictEBM: ncol (%d) does not match model num_features (%d).",
               ncol, model.num_features);
  }
  if (nrow == 0) return;
  if (data_row_major == nullptr || out_preds == nullptr) {
    Log::Fatal("PredictEBM: data_row_major and out_preds must be non-null.");
  }

#ifdef USE_CUDA
  if (use_cuda) {
    cuda_ebm::PredictOrExplainEBMCUDA(model, data_row_major, nrow, raw_score,
                                      /*explain_local=*/false, gpu_device_id, out_preds);
    return;
  }
#else
  (void)gpu_device_id;
  if (use_cuda) {
    Log::Fatal("PredictEBM: use_cuda=true requested, but Falcata was compiled without CUDA support.");
  }
#endif

  const int32_t C = model.num_score_cols;
  const int32_t P = model.num_features;
  const int32_t T = static_cast<int32_t>(model.terms.size());
  const int32_t n_threads = (num_threads > 0) ? num_threads : OMP_NUM_THREADS();
  (void)n_threads;

  OMP_INIT_EX();
  #pragma omp parallel for schedule(static) num_threads(n_threads)
  for (int64_t r = 0; r < nrow; ++r) {
    OMP_LOOP_EX_BEGIN();
    const float* row = data_row_major + static_cast<size_t>(r) * static_cast<size_t>(P);
    double* out_r = out_preds + static_cast<size_t>(r) * static_cast<size_t>(C);
    for (int32_t c = 0; c < C; ++c) out_r[c] = model.intercept[c];

    // Map each feature once per row (used by main effect and any interaction terms)
    std::vector<uint8_t> row_bins(static_cast<size_t>(P));
    for (int32_t f = 0; f < P; ++f) {
      row_bins[f] = MapValueToMainBin(model.features[f], row[f]);
    }

    for (int32_t t = 0; t < T; ++t) {
      const EBMTerm& term = model.terms[t];
      int32_t cell = 0;
      if (term.features.size() == 1) {
        cell = static_cast<int32_t>(row_bins[term.features[0]]);
      } else {
        const int32_t fi = term.features[0];
        const int32_t fj = term.features[1];
        const uint8_t bi = model.features[fi].main_to_inter[row_bins[fi]];
        const uint8_t bj = model.features[fj].main_to_inter[row_bins[fj]];
        cell = static_cast<int32_t>(bi) * term.bin_dims[1] + static_cast<int32_t>(bj);
      }
      const double* sc = term.scores.data() + static_cast<size_t>(cell) * static_cast<size_t>(C);
      for (int32_t c = 0; c < C; ++c) out_r[c] += sc[c];
    }

    if (!raw_score) {
      if (model.objective == EBMObjective::kBinary) {
        out_r[0] = Sigmoid(out_r[0]);
      } else if (model.objective == EBMObjective::kMulticlass) {
        double max_s = out_r[0];
        for (int32_t c = 1; c < C; ++c) {
          if (out_r[c] > max_s) max_s = out_r[c];
        }
        double sum_e = 0.0;
        for (int32_t c = 0; c < C; ++c) {
          out_r[c] = std::exp(out_r[c] - max_s);
          sum_e += out_r[c];
        }
        const double inv = 1.0 / sum_e;
        for (int32_t c = 0; c < C; ++c) out_r[c] *= inv;
      }
    }
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
}

void ExplainLocalEBM(const EBMModel& model,
                     const float* data_row_major,
                     int64_t nrow,
                     int32_t ncol,
                     bool use_cuda,
                     int32_t gpu_device_id,
                     int32_t num_threads,
                     double* out_contribs) {
  if (nrow < 0) {
    Log::Fatal("ExplainLocalEBM: nrow must be >= 0, got %" PRId64 ".", nrow);
  }
  if (ncol != model.num_features) {
    Log::Fatal("ExplainLocalEBM: ncol (%d) does not match model num_features (%d).",
               ncol, model.num_features);
  }
  if (nrow == 0) return;
  if (data_row_major == nullptr || out_contribs == nullptr) {
    Log::Fatal("ExplainLocalEBM: data_row_major and out_contribs must be non-null.");
  }

#ifdef USE_CUDA
  if (use_cuda) {
    cuda_ebm::PredictOrExplainEBMCUDA(model, data_row_major, nrow, /*raw_score=*/true,
                                      /*explain_local=*/true, gpu_device_id, out_contribs);
    return;
  }
#else
  (void)gpu_device_id;
  if (use_cuda) {
    Log::Fatal("ExplainLocalEBM: use_cuda=true requested, but Falcata was compiled without CUDA support.");
  }
#endif

  const int32_t C = model.num_score_cols;
  const int32_t P = model.num_features;
  const int32_t T = static_cast<int32_t>(model.terms.size());
  const int32_t n_threads = (num_threads > 0) ? num_threads : OMP_NUM_THREADS();
  (void)n_threads;

  OMP_INIT_EX();
  #pragma omp parallel for schedule(static) num_threads(n_threads)
  for (int64_t r = 0; r < nrow; ++r) {
    OMP_LOOP_EX_BEGIN();
    const float* row = data_row_major + static_cast<size_t>(r) * static_cast<size_t>(P);
    double* out_r = out_contribs +
                    static_cast<size_t>(r) * static_cast<size_t>(T) * static_cast<size_t>(C);
    std::vector<uint8_t> row_bins(static_cast<size_t>(P));
    for (int32_t f = 0; f < P; ++f) {
      row_bins[f] = MapValueToMainBin(model.features[f], row[f]);
    }
    for (int32_t t = 0; t < T; ++t) {
      const EBMTerm& term = model.terms[t];
      int32_t cell = 0;
      if (term.features.size() == 1) {
        cell = static_cast<int32_t>(row_bins[term.features[0]]);
      } else {
        const int32_t fi = term.features[0];
        const int32_t fj = term.features[1];
        const uint8_t bi = model.features[fi].main_to_inter[row_bins[fi]];
        const uint8_t bj = model.features[fj].main_to_inter[row_bins[fj]];
        cell = static_cast<int32_t>(bi) * term.bin_dims[1] + static_cast<int32_t>(bj);
      }
      const double* sc = term.scores.data() + static_cast<size_t>(cell) * static_cast<size_t>(C);
      double* dst = out_r + static_cast<size_t>(t) * static_cast<size_t>(C);
      for (int32_t c = 0; c < C; ++c) dst[c] = sc[c];
    }
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
}

size_t ComputeEBMSerializedBytes(const EBMModel& model) {
  std::string tmp;
  SerializeEBM(model, &tmp);
  return tmp.size();
}

void SerializeEBM(const EBMModel& model, std::string* out_bytes) {
  if (out_bytes == nullptr) {
    Log::Fatal("SerializeEBM: out_bytes must be non-null.");
  }
  out_bytes->clear();
  WritePOD(out_bytes, kEBMMagic, sizeof(kEBMMagic));
  WriteVal(out_bytes, kEBMVersion);
  WriteVal(out_bytes, static_cast<int32_t>(model.objective));
  WriteVal(out_bytes, model.num_features);
  WriteVal(out_bytes, model.num_class);
  WriteVal(out_bytes, model.num_score_cols);
  WriteVal(out_bytes, model.outer_bags);
  WriteVal(out_bytes, static_cast<uint32_t>(model.terms.size()));

  WritePOD(out_bytes, model.intercept.data(),
           model.intercept.size() * sizeof(double));
  WritePOD(out_bytes, model.intercept_std.data(),
           model.intercept_std.size() * sizeof(double));

  const uint32_t n_main_r = static_cast<uint32_t>(model.main_best_rounds.size());
  WriteVal(out_bytes, n_main_r);
  if (n_main_r > 0) {
    WritePOD(out_bytes, model.main_best_rounds.data(), n_main_r * sizeof(int32_t));
  }
  const uint32_t n_inter_r = static_cast<uint32_t>(model.interaction_best_rounds.size());
  WriteVal(out_bytes, n_inter_r);
  if (n_inter_r > 0) {
    WritePOD(out_bytes, model.interaction_best_rounds.data(), n_inter_r * sizeof(int32_t));
  }

  for (const auto& fb : model.features) {
    const uint8_t is_cat = fb.is_categorical ? 1 : 0;
    WriteVal(out_bytes, is_cat);
    WriteVal(out_bytes, fb.num_main_bins);
    WriteVal(out_bytes, fb.num_inter_bins);
    const uint32_t n_edges = static_cast<uint32_t>(fb.bin_edges.size());
    WriteVal(out_bytes, n_edges);
    if (n_edges > 0) {
      WritePOD(out_bytes, fb.bin_edges.data(), n_edges * sizeof(double));
    }
    const uint32_t n_map = static_cast<uint32_t>(fb.main_to_inter.size());
    WriteVal(out_bytes, n_map);
    if (n_map > 0) {
      WritePOD(out_bytes, fb.main_to_inter.data(), n_map * sizeof(uint8_t));
    }
  }

  for (const auto& term : model.terms) {
    const uint32_t dim = static_cast<uint32_t>(term.features.size());
    WriteVal(out_bytes, dim);
    WritePOD(out_bytes, term.features.data(), dim * sizeof(int32_t));
    WritePOD(out_bytes, term.bin_dims.data(), dim * sizeof(int32_t));
    WriteVal(out_bytes, term.num_cells);
    WriteVal(out_bytes, term.importance);
    WritePOD(out_bytes, term.scores.data(), term.scores.size() * sizeof(double));
    WritePOD(out_bytes, term.stds.data(), term.stds.size() * sizeof(double));
    WritePOD(out_bytes, term.bin_weights.data(), term.bin_weights.size() * sizeof(double));
  }
}

void DeserializeEBM(const char* buffer,
                    size_t buffer_len,
                    std::unique_ptr<EBMModel>* out_model) {
  if (out_model == nullptr) {
    Log::Fatal("DeserializeEBM: out_model must be non-null.");
  }
  out_model->reset();
  if (buffer == nullptr || buffer_len < sizeof(kEBMMagic) + sizeof(uint32_t)) {
    Log::Fatal("DeserializeEBM: invalid or truncated buffer.");
  }
  if (std::memcmp(buffer, kEBMMagic, sizeof(kEBMMagic)) != 0) {
    Log::Fatal("DeserializeEBM: invalid magic header.");
  }
  size_t pos = sizeof(kEBMMagic);
  uint32_t version = 0;
  ReadVal(buffer, buffer_len, &pos, &version);
  if (version != kEBMVersion) {
    Log::Fatal("DeserializeEBM: unsupported format version %u.", version);
  }

  auto model = std::make_unique<EBMModel>();
  int32_t obj_i = 0;
  ReadVal(buffer, buffer_len, &pos, &obj_i);
  if (obj_i < 0 || obj_i > 2) {
    Log::Fatal("DeserializeEBM: invalid objective %d.", obj_i);
  }
  model->objective = static_cast<EBMObjective>(obj_i);
  ReadVal(buffer, buffer_len, &pos, &model->num_features);
  ReadVal(buffer, buffer_len, &pos, &model->num_class);
  ReadVal(buffer, buffer_len, &pos, &model->num_score_cols);
  ReadVal(buffer, buffer_len, &pos, &model->outer_bags);
  uint32_t num_terms = 0;
  ReadVal(buffer, buffer_len, &pos, &num_terms);

  if (model->num_features <= 0 || model->num_score_cols <= 0 || model->outer_bags <= 0) {
    Log::Fatal("DeserializeEBM: invalid model metadata dimensions.");
  }
  if (static_cast<size_t>(model->num_features) > buffer_len ||
      static_cast<size_t>(num_terms) > buffer_len ||
      static_cast<size_t>(model->num_score_cols) > buffer_len) {
    Log::Fatal("DeserializeEBM: metadata counts exceed serialized buffer length.");
  }
  if (model->objective == EBMObjective::kMulticlass) {
    if (model->num_class < 2 || model->num_score_cols != model->num_class) {
      Log::Fatal("DeserializeEBM: inconsistent multiclass metadata.");
    }
  } else if (model->num_score_cols != 1) {
    Log::Fatal("DeserializeEBM: invalid num_score_cols %d for scalar objective.",
               model->num_score_cols);
  }

  ReadVec(buffer, buffer_len, &pos, static_cast<size_t>(model->num_score_cols), &model->intercept);
  ReadVec(buffer, buffer_len, &pos, static_cast<size_t>(model->num_score_cols),
          &model->intercept_std);

  uint32_t n_main_r = 0;
  ReadVal(buffer, buffer_len, &pos, &n_main_r);
  ReadVec(buffer, buffer_len, &pos, static_cast<size_t>(n_main_r), &model->main_best_rounds);
  uint32_t n_inter_r = 0;
  ReadVal(buffer, buffer_len, &pos, &n_inter_r);
  ReadVec(buffer, buffer_len, &pos, static_cast<size_t>(n_inter_r),
          &model->interaction_best_rounds);

  model->features.resize(static_cast<size_t>(model->num_features));
  for (int32_t f = 0; f < model->num_features; ++f) {
    auto& fb = model->features[f];
    uint8_t is_cat = 0;
    ReadVal(buffer, buffer_len, &pos, &is_cat);
    fb.is_categorical = (is_cat != 0);
    ReadVal(buffer, buffer_len, &pos, &fb.num_main_bins);
    ReadVal(buffer, buffer_len, &pos, &fb.num_inter_bins);
    if (fb.num_main_bins < 1 || fb.num_main_bins > 256 ||
        fb.num_inter_bins < 1 || fb.num_inter_bins > 32) {
      Log::Fatal("DeserializeEBM: invalid bin counts (%d, %d) for feature %d.",
                 fb.num_main_bins, fb.num_inter_bins, f);
    }
    uint32_t n_edges = 0;
    ReadVal(buffer, buffer_len, &pos, &n_edges);
    ReadVec(buffer, buffer_len, &pos, static_cast<size_t>(n_edges), &fb.bin_edges);
    if (!fb.is_categorical) {
      const size_t expected_edges =
          (fb.num_main_bins > 1) ? static_cast<size_t>(fb.num_main_bins - 2) : 0;
      if (fb.bin_edges.size() != expected_edges) {
        Log::Fatal("DeserializeEBM: numerical bin_edges size mismatch for feature %d.", f);
      }
    } else {
      const size_t expected_cats = static_cast<size_t>(fb.num_main_bins - 1);
      if (fb.bin_edges.size() != expected_cats) {
        Log::Fatal("DeserializeEBM: categorical bin_edges size mismatch for feature %d.", f);
      }
    }
    uint32_t n_map = 0;
    ReadVal(buffer, buffer_len, &pos, &n_map);
    if (n_map != static_cast<uint32_t>(fb.num_main_bins)) {
      Log::Fatal("DeserializeEBM: main_to_inter length mismatch for feature %d.", f);
    }
    ReadVec(buffer, buffer_len, &pos, static_cast<size_t>(n_map), &fb.main_to_inter);
    for (uint8_t mapped : fb.main_to_inter) {
      if (static_cast<int32_t>(mapped) >= fb.num_inter_bins) {
        Log::Fatal("DeserializeEBM: main_to_inter value out of range for feature %d.", f);
      }
    }
  }

  model->terms.resize(static_cast<size_t>(num_terms));
  for (uint32_t t = 0; t < num_terms; ++t) {
    auto& term = model->terms[t];
    uint32_t dim = 0;
    ReadVal(buffer, buffer_len, &pos, &dim);
    if (dim != 1 && dim != 2) {
      Log::Fatal("DeserializeEBM: invalid term arity %u.", dim);
    }
    ReadVec(buffer, buffer_len, &pos, static_cast<size_t>(dim), &term.features);
    ReadVec(buffer, buffer_len, &pos, static_cast<size_t>(dim), &term.bin_dims);
    ReadVal(buffer, buffer_len, &pos, &term.num_cells);
    ReadVal(buffer, buffer_len, &pos, &term.importance);

    int32_t expected_cells = 1;
    for (uint32_t d = 0; d < dim; ++d) {
      const int32_t fi = term.features[d];
      if (fi < 0 || fi >= model->num_features) {
        Log::Fatal("DeserializeEBM: term feature index %d out of range.", fi);
      }
      const int32_t expected_bins = (dim == 1) ? model->features[fi].num_main_bins
                                               : model->features[fi].num_inter_bins;
      if (term.bin_dims[d] != expected_bins) {
        Log::Fatal("DeserializeEBM: term bin_dims mismatch.");
      }
      expected_cells *= expected_bins;
    }
    if (term.num_cells != expected_cells || term.num_cells <= 0) {
      Log::Fatal("DeserializeEBM: invalid term num_cells %d.", term.num_cells);
    }
    const size_t score_len =
        static_cast<size_t>(term.num_cells) * static_cast<size_t>(model->num_score_cols);
    ReadVec(buffer, buffer_len, &pos, score_len, &term.scores);
    ReadVec(buffer, buffer_len, &pos, score_len, &term.stds);
    ReadVec(buffer, buffer_len, &pos, static_cast<size_t>(term.num_cells), &term.bin_weights);
  }

  if (pos != buffer_len) {
    Log::Fatal("DeserializeEBM: trailing unexpected bytes (%zu).", buffer_len - pos);
  }
  *out_model = std::move(model);
}

void SaveEBMToFile(const EBMModel& model, const std::string& filename) {
  std::string bytes;
  SerializeEBM(model, &bytes);
  auto writer = VirtualFileWriter::Make(filename.c_str());
  if (!writer || !writer->Init()) {
    Log::Fatal("SaveEBMToFile: failed to open '%s' for writing.", filename.c_str());
  }
  if (!bytes.empty() && writer->Write(bytes.data(), bytes.size()) != bytes.size()) {
    Log::Fatal("SaveEBMToFile: failed to write full model to '%s'.", filename.c_str());
  }
}

void LoadEBMFromFile(const std::string& filename, std::unique_ptr<EBMModel>* out_model) {
  auto reader = VirtualFileReader::Make(filename.c_str());
  if (!reader || !reader->Init()) {
    Log::Fatal("LoadEBMFromFile: failed to open '%s' for reading.", filename.c_str());
  }
  std::string bytes;
  char chunk[65536];
  while (true) {
    const size_t n = reader->Read(chunk, sizeof(chunk));
    if (n == 0) break;
    bytes.append(chunk, n);
  }
  DeserializeEBM(bytes.data(), bytes.size(), out_model);
}

}  // namespace Falcata
