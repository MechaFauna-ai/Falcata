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

#include "../metal/specialized_device.hpp"

namespace Falcata {

namespace {

constexpr char kEBMMagic[8] = {'F', 'L', 'C', '_', 'E', 'B', 'M', '\0'};
constexpr uint32_t kEBMVersion = 1;
constexpr double kProbClampMin = 1e-12;
constexpr double kProbClampMax = 1.0 - 1e-12;
constexpr double kHessFloor = 1e-16;
constexpr double kMinDenom = 1e-30;
// Scale-invariant relative tolerances for split gain and early-stopping validation loss:
// reject floating-point cancellation noise on constant/converged targets while preserving
// identical learning across arbitrary target scales (e.g. 1e-12 to 1e+8).
constexpr double kSplitGainRelEps = 1e-12;
constexpr double kValLossRelTol = 1e-12;

inline bool IsSignificantGain(double gain, double parent_obj, double child_obj) {
  if (!std::isfinite(gain) || !(gain > 0.0)) return false;
  const double scale = std::max(std::fabs(parent_obj), std::fabs(child_obj));
  return gain > kSplitGainRelEps * scale;
}

inline bool IsValLossImproved(double val_loss, double best_val_loss) {
  if (!std::isfinite(val_loss)) return false;
  if (!std::isfinite(best_val_loss)) return true;
  const double tol = kValLossRelTol * std::fabs(best_val_loss);
  return val_loss < best_val_loss - tol;
}
constexpr int32_t kMaxCudaGridY = 65535;

inline int32_t ResolveNumThreads(int32_t requested) {
  const int32_t max_threads = std::max<int32_t>(1, OMP_NUM_THREADS());
  if (requested <= 0) return max_threads;
  return std::min<int32_t>(requested, max_threads);
}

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
  if (score >= 0.0) {
    return score + std::log1p(std::exp(-score)) - y * score;
  }
  return std::log1p(std::exp(score)) - y * score;
}

inline double LeafObjective(double g, double h, double l2_reg, double v) {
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
    if (config.num_class < 2 || config.num_class > kMaxCudaGridY) {
      Log::Fatal("FitEBM: multiclass requires num_class in [2, %d], got %d.",
                 kMaxCudaGridY, config.num_class);
    }
  } else if (config.num_class != 1) {
    Log::Fatal("FitEBM: regression/binary requires num_class == 1, got %d.", config.num_class);
  }
  if (config.max_bins < 2 || config.max_bins > 256) {
    Log::Fatal("FitEBM: max_bins must be in [2, 256], got %d.", config.max_bins);
  }
  if (config.max_interaction_bins < 2 || config.max_interaction_bins > 32) {
    Log::Fatal("FitEBM: max_interaction_bins must be in [2, 32], got %d.",
               config.max_interaction_bins);
  }
  if (config.outer_bags < 1 || config.outer_bags > kMaxCudaGridY) {
    Log::Fatal("FitEBM: outer_bags must be in [1, %d], got %d.",
               kMaxCudaGridY, config.outer_bags);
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
  if (!config.is_categorical.empty()) {
    if (static_cast<int32_t>(config.is_categorical.size()) != ncol) {
      Log::Fatal("FitEBM: is_categorical length (%zu) must match ncol (%d).",
                 config.is_categorical.size(), ncol);
    }
    for (int32_t f = 0; f < ncol; ++f) {
      const int8_t ic = config.is_categorical[f];
      if (ic != 0 && ic != 1) {
        Log::Fatal("FitEBM: is_categorical[%d] must be 0 or 1, got %d.",
                   f, static_cast<int>(ic));
      }
    }
  }
  if (!config.monotone_constraints.empty()) {
    if (static_cast<int32_t>(config.monotone_constraints.size()) != ncol) {
      Log::Fatal("FitEBM: monotone_constraints length (%zu) must match ncol (%d).",
                 config.monotone_constraints.size(), ncol);
    }
    for (int32_t f = 0; f < ncol; ++f) {
      const int8_t mc = config.monotone_constraints[f];
      if (mc != -1 && mc != 0 && mc != 1) {
        Log::Fatal("FitEBM: monotone_constraints[%d] must be in {-1, 0, 1}, got %d.",
                   f, static_cast<int>(mc));
      }
      if (mc != 0 && !config.is_categorical.empty() && config.is_categorical[f] != 0) {
        Log::Fatal("FitEBM: monotone constraint cannot be set on categorical feature %d.", f);
      }
    }
  }
  for (const auto& p : config.explicit_interactions) {
    if (p.first < 0 || p.first >= ncol || p.second < 0 || p.second >= ncol ||
        p.first == p.second) {
      Log::Fatal("FitEBM: invalid explicit interaction pair (%d, %d) for ncol=%d.",
                 p.first, p.second, ncol);
    }
    if (!config.monotone_constraints.empty() &&
        (config.monotone_constraints[p.first] != 0 ||
         config.monotone_constraints[p.second] != 0)) {
      Log::Fatal("FitEBM: explicit interaction pair (%d, %d) cannot involve a "
                 "monotone-constrained feature.", p.first, p.second);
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
  if (!(total_weight > 0.0) || !std::isfinite(total_weight)) {
    Log::Fatal("FitEBM: total sample weight must be finite and > 0.");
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
        if (weights != nullptr && weights[r] <= 0.0) continue;
        const double v = static_cast<double>(data_row_major[static_cast<size_t>(r) * ncol + f]);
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
            const double mid = 0.5 * (uniq[i] + uniq[i + 1]);
            const double edge = (mid > uniq[i] && mid < uniq[i + 1]) ? mid : uniq[i];
            if (fb.bin_edges.empty() || edge > fb.bin_edges.back()) {
              fb.bin_edges.push_back(edge);
            }
          }
        } else {
          // Equal-frequency quantile thresholds placed strictly between adjacent distinct values
          // so tied maxima (e.g. [0,1,2,2,2] with max_bins=3) always preserve a separating cut.
          fb.bin_edges.reserve(static_cast<size_t>(max_valid_main - 1));
          const size_t n_finite = vals.size();
          for (int b = 1; b < max_valid_main; ++b) {
            const size_t pos =
                (static_cast<uint64_t>(b) * static_cast<uint64_t>(n_finite)) /
                static_cast<uint64_t>(max_valid_main);
            const size_t idx = std::min(pos, n_finite - 1);
            const double cand = vals[idx];
            double edge = cand;
            if (cand >= vals.back()) {
              // Step back to last value strictly below cand and take midpoint
              auto it = std::lower_bound(vals.begin(), vals.end(), cand);
              if (it != vals.begin()) {
                const double prev_v = *(it - 1);
                const double mid = 0.5 * (prev_v + cand);
                edge = (mid > prev_v && mid < cand) ? mid : prev_v;
              } else {
                continue;
              }
            } else {
              // Place midpoint between cand and the next strictly larger value
              auto it = std::upper_bound(vals.begin(), vals.end(), cand);
              if (it != vals.end()) {
                const double next_v = *it;
                const double mid = 0.5 * (cand + next_v);
                edge = (mid > cand && mid < next_v) ? mid : cand;
              }
            }
            if (edge >= vals.front() && edge < vals.back()) {
              if (fb.bin_edges.empty() || edge > fb.bin_edges.back()) {
                fb.bin_edges.push_back(edge);
              }
            }
          }
        }
        const int32_t valid_main = static_cast<int32_t>(fb.bin_edges.size()) + 1;
        fb.num_main_bins = valid_main + 1;  // +1 missing bin

        std::vector<double> bin_w(static_cast<size_t>(valid_main), 0.0);
        uint8_t* main_col = out_x_main_col_major->data() +
                            static_cast<size_t>(f) * static_cast<size_t>(nrow);
        for (int64_t r = 0; r < nrow; ++r) {
          const uint8_t b = MapValueToMainBin(fb, data_row_major[static_cast<size_t>(r) * ncol + f]);
          main_col[r] = b;
          if (b < valid_main) {
            bin_w[b] += (weights != nullptr) ? weights[r] : 1.0;
          }
        }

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
                                       ? (cum_w >= target_cum - 1e-12 * total_w || rem_main < rem_inter)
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
      std::unordered_map<int64_t, double> cat_weights;
      for (int64_t r = 0; r < nrow; ++r) {
        const double w = (weights != nullptr) ? weights[r] : 1.0;
        if (w <= 0.0) continue;
        const double v = static_cast<double>(data_row_major[static_cast<size_t>(r) * ncol + f]);
        if (!std::isfinite(v)) continue;
        const double rounded = std::nearbyint(v);
        if (std::fabs(v - rounded) > 1e-6) continue;
        if (rounded < static_cast<double>(std::numeric_limits<int64_t>::min() / 2) ||
            rounded > static_cast<double>(std::numeric_limits<int64_t>::max() / 2)) {
          continue;
        }
        const int64_t cid = static_cast<int64_t>(rounded);
        cat_weights[cid] += w;
      }
      if (cat_weights.empty()) {
        fb.num_main_bins = 1;
        fb.bin_edges.clear();
        fb.num_inter_bins = 1;
        fb.main_to_inter = {0};
      } else {
        std::vector<std::pair<int64_t, double>> cats(cat_weights.begin(), cat_weights.end());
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

        std::unordered_map<int64_t, uint8_t> inter_rank;
        for (int32_t i = 0; i < keep_inter; ++i) {
          inter_rank[cats[i].first] = static_cast<uint8_t>(i);
        }

        std::vector<int64_t> kept_ids(static_cast<size_t>(keep_main));
        for (int32_t i = 0; i < keep_main; ++i) kept_ids[i] = cats[i].first;
        std::sort(kept_ids.begin(), kept_ids.end());

        fb.bin_edges.resize(static_cast<size_t>(keep_main));
        for (int32_t i = 0; i < keep_main; ++i) {
          fb.bin_edges[i] = static_cast<double>(kept_ids[i]);
        }
        fb.num_main_bins = keep_main + 1;
        fb.num_inter_bins = keep_inter + 1;
        fb.main_to_inter.assign(static_cast<size_t>(fb.num_main_bins),
                                static_cast<uint8_t>(keep_inter));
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
        main_col[r] = MapValueToMainBin(fb, data_row_major[static_cast<size_t>(r) * ncol + f]);
      }
    }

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
                         const double* weights,
                         int64_t nrow,
                         const EBMConfig& config,
                         std::vector<uint8_t>* out_bag_is_train) {
  const int32_t M = config.outer_bags;
  out_bag_is_train->assign(static_cast<size_t>(M) * static_cast<size_t>(nrow), 1);
  if (config.validation_size <= 0.0 || nrow < 2) {
    return;
  }

  // Only positive-weight rows are eligible for validation holdout so validation
  // loss is never vacuously zero due to selecting zero-weight rows.
  std::vector<int64_t> pos_rows;
  pos_rows.reserve(static_cast<size_t>(nrow));
  for (int64_t r = 0; r < nrow; ++r) {
    if (weights == nullptr || weights[r] > 0.0) {
      pos_rows.push_back(r);
    }
  }
  const int64_t n_pos = static_cast<int64_t>(pos_rows.size());
  if (n_pos < 2) {
    return;
  }

  for (int32_t bag = 0; bag < M; ++bag) {
    uint8_t* mask = out_bag_is_train->data() +
                    static_cast<size_t>(bag) * static_cast<size_t>(nrow);
    uint64_t rng = config.seed ^ (0x517cc1b727220a95ULL * static_cast<uint64_t>(bag + 1));

    if (config.objective == EBMObjective::kRegression) {
      std::vector<int64_t> idx = pos_rows;
      for (int64_t i = n_pos - 1; i > 0; --i) {
        const int64_t j = static_cast<int64_t>(SplitMix64(&rng) % static_cast<uint64_t>(i + 1));
        std::swap(idx[i], idx[j]);
      }
      int64_t n_val = static_cast<int64_t>(std::llround(
          config.validation_size * static_cast<double>(n_pos)));
      n_val = std::max<int64_t>(1, std::min<int64_t>(n_pos - 1, n_val));
      for (int64_t i = 0; i < n_val; ++i) {
        mask[idx[i]] = 0;
      }
    } else {
      const int32_t K = (config.objective == EBMObjective::kBinary) ? 2 : config.num_class;
      std::vector<std::vector<int64_t>> by_class(static_cast<size_t>(K));
      for (int64_t r : pos_rows) {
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
        const int64_t pick =
            pos_rows[static_cast<size_t>(SplitMix64(&rng) % static_cast<uint64_t>(n_pos))];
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
        if (w <= 0.0) continue;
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
        if (w <= 0.0) continue;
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
        if (w <= 0.0) continue;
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
  const int64_t min_cnt_i64 = static_cast<int64_t>(min_samples_leaf);
  const int64_t two_min_cnt = int64_t{2} * min_cnt_i64;

  // Build working bin ordering over [0..valid_bins-1]
  // Exact Fisher ordering for categoricals uses unregularized -G_i / H_i.
  int32_t order[256];
  for (int32_t i = 0; i < valid_bins; ++i) order[i] = i;
  if (is_categorical && valid_bins > 1) {
    double keys[256];
    for (int32_t i = 0; i < valid_bins; ++i) {
      keys[i] = (hist_c[i] > 0 && hist_h[i] > kMinDenom) ? (-hist_g[i] / hist_h[i]) : 0.0;
    }
    std::stable_sort(order, order + valid_bins,
                     [&keys, hist_c](int32_t a, int32_t b) {
                       const bool pa = (hist_c[a] > 0);
                       const bool pb = (hist_c[b] > 0);
                       if (pa != pb) return pa;
                       if (keys[a] != keys[b]) return keys[a] < keys[b];
                       return a < b;
                     });
  }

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
  if (root.cnt < two_min_cnt || root.h < 2.0 * min_hessian_leaf ||
      root.h + l2_reg <= kMinDenom) {
    return;
  }
  root.val = -root.g / (root.h + l2_reg);
  if (!std::isfinite(root.val)) return;

  Leaf1D leaves[256];
  int32_t num_leaves = 1;
  leaves[0] = root;
  bool did_split = false;

  auto sum_range = [&](int32_t a, int32_t b_end, double* sg, double* sh) {
    double g = 0.0;
    double h = 0.0;
    for (int32_t idx = a; idx <= b_end; ++idx) {
      const int32_t bin = order[idx];
      g += hist_g[bin];
      h += hist_h[bin];
    }
    *sg = g;
    *sh = h;
  };

  while (num_leaves < max_leaves) {
    int32_t best_leaf = -1;
    int32_t best_s = -1;
    int32_t best_miss_mode = 0;
    double best_gain = 0.0;
    double best_vl = 0.0;
    double best_vr = 0.0;
    double best_gl = 0.0, best_hl = 0.0, best_gr = 0.0, best_hr = 0.0;
    int64_t best_cl = 0, best_cr = 0;

    for (int32_t li = 0; li < num_leaves; ++li) {
      const Leaf1D& lf = leaves[li];
      if (lf.missing_only) continue;
      if (lf.cnt < two_min_cnt) continue;
      const double parent_obj = LeafObjective(lf.g, lf.h, l2_reg, lf.val);

      for (int32_t s = lf.lo; s < lf.hi; ++s) {
        if (hist_c[order[s]] == 0) continue;
        double gl0 = pref_g[s + 1] - pref_g[lf.lo];
        double hl0 = pref_h[s + 1] - pref_h[lf.lo];
        const int64_t cl0 = pref_c[s + 1] - pref_c[lf.lo];
        double gr0 = pref_g[lf.hi + 1] - pref_g[s + 1];
        double hr0 = pref_h[lf.hi + 1] - pref_h[s + 1];
        const int64_t cr0 = pref_c[lf.hi + 1] - pref_c[s + 1];

        // Avoid catastrophic cancellation when extreme weights dominate prefix sums
        if (cl0 > 0 && hl0 <= 1e-12 * lf.h) sum_range(lf.lo, s, &gl0, &hl0);
        if (cr0 > 0 && hr0 <= 1e-12 * lf.h) sum_range(s + 1, lf.hi, &gr0, &hr0);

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

          if (cl < min_cnt_i64 || cr < min_cnt_i64) continue;
          if (hl < min_hessian_leaf || hr < min_hessian_leaf) continue;
          if (hl + l2_reg <= kMinDenom || hr + l2_reg <= kMinDenom) continue;

          const double vl = ClampVal(-gl / (hl + l2_reg), lf.bound_lo, lf.bound_hi);
          const double vr = ClampVal(-gr / (hr + l2_reg), lf.bound_lo, lf.bound_hi);
          if (!std::isfinite(vl) || !std::isfinite(vr)) continue;
          if (monotone > 0 && vl > vr) continue;
          if (monotone < 0 && vl < vr) continue;

          const double child_obj = LeafObjective(gl, hl, l2_reg, vl) +
                                   LeafObjective(gr, hr, l2_reg, vr);
          const double gain = child_obj - parent_obj;
          if (IsSignificantGain(gain, parent_obj, child_obj) && gain > best_gain) {
            best_gain = gain;
            best_leaf = li;
            best_s = s;
            best_miss_mode = mode;
            best_vl = vl;
            best_vr = vr;
            best_gl = gl; best_hl = hl; best_cl = cl;
            best_gr = gr; best_hr = hr; best_cr = cr;
          }
        }
      }

      // Allow separating missing bin into its own unordered leaf (even when monotone != 0,
      // because missing values are unordered and finite-bin ordering remains strictly monotone).
      if (lf.has_missing) {
        double gl = pref_g[lf.hi + 1] - pref_g[lf.lo];
        double hl = pref_h[lf.hi + 1] - pref_h[lf.lo];
        const int64_t cl = pref_c[lf.hi + 1] - pref_c[lf.lo];
        if (cl > 0 && hl <= 1e-12 * lf.h) sum_range(lf.lo, lf.hi, &gl, &hl);
        const double gr = hist_g[miss_bin];
        const double hr = hist_h[miss_bin];
        const int64_t cr = hist_c[miss_bin];
        if (cl >= min_cnt_i64 && cr >= min_cnt_i64 &&
            hl >= min_hessian_leaf && hr >= min_hessian_leaf &&
            hl + l2_reg > kMinDenom && hr + l2_reg > kMinDenom) {
          const double vl = ClampVal(-gl / (hl + l2_reg), lf.bound_lo, lf.bound_hi);
          const double vr = -gr / (hr + l2_reg);
          if (std::isfinite(vl) && std::isfinite(vr)) {
            const double child_obj = LeafObjective(gl, hl, l2_reg, vl) +
                                     LeafObjective(gr, hr, l2_reg, vr);
            const double gain = child_obj - parent_obj;
            if (IsSignificantGain(gain, parent_obj, child_obj) && gain > best_gain) {
              best_gain = gain;
              best_leaf = li;
              best_s = lf.hi;
              best_miss_mode = 3;
              best_vl = vl;
              best_vr = vr;
              best_gl = gl; best_hl = hl; best_cl = cl;
              best_gr = gr; best_hr = hr; best_cr = cr;
            }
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
      left_child.g = best_gl;
      left_child.h = best_hl;
      left_child.cnt = best_cl;
      left_child.bound_lo = parent.bound_lo;
      left_child.bound_hi = parent.bound_hi;
      left_child.val = best_vl;

      right_child.lo = 0;
      right_child.hi = -1;
      right_child.has_missing = true;
      right_child.missing_only = true;
      right_child.g = best_gr;
      right_child.h = best_hr;
      right_child.cnt = best_cr;
      right_child.bound_lo = -std::numeric_limits<double>::infinity();
      right_child.bound_hi = std::numeric_limits<double>::infinity();
      right_child.val = best_vr;
    } else {
      left_child.lo = parent.lo;
      left_child.hi = best_s;
      left_child.has_missing = (best_miss_mode == 1);
      left_child.missing_only = false;
      left_child.g = best_gl;
      left_child.h = best_hl;
      left_child.cnt = best_cl;
      left_child.val = best_vl;

      right_child.lo = best_s + 1;
      right_child.hi = parent.hi;
      right_child.has_missing = (best_miss_mode == 2);
      right_child.missing_only = false;
      right_child.g = best_gr;
      right_child.h = best_hr;
      right_child.cnt = best_cr;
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

  const int64_t min_cnt_i64 = static_cast<int64_t>(min_samples_leaf);
  const int64_t two_min_cnt = int64_t{2} * min_cnt_i64;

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
  if (root.cnt < two_min_cnt || root.h < 2.0 * min_hessian_leaf ||
      root.h + l2_reg <= kMinDenom) {
    return;
  }
  root.val = -root.g / (root.h + l2_reg);
  if (!std::isfinite(root.val)) return;

  Leaf2D leaves[256];
  int32_t num_leaves = 1;
  leaves[0] = root;
  bool did_split = false;

  double row_g[32], row_h[32], col_g[32], col_h[32];
  int64_t row_c[32], col_c[32];
  double suf_g[33], suf_h[33];
  int64_t suf_c[33];

  auto sum_box = [&](int32_t a0, int32_t a1, int32_t b0, int32_t b1,
                     double* sg, double* sh, int64_t* sc) {
    double g = 0.0;
    double h = 0.0;
    int64_t c = 0;
    for (int32_t a = a0; a <= a1; ++a) {
      for (int32_t b = b0; b <= b1; ++b) {
        const int32_t idx = a * bb + b;
        g += hist_g[idx];
        h += hist_h[idx];
        c += hist_c[idx];
      }
    }
    *sg = g;
    *sh = h;
    *sc = c;
  };

  while (num_leaves < max_leaves) {
    int32_t best_leaf = -1;
    int32_t best_axis = -1;  // 0: split along a, 1: split along b, 2: joint 4-quadrant split
    int32_t best_cut_a = -1;
    int32_t best_cut_b = -1;
    double best_gain = 0.0;
    double best_gl = 0.0, best_hl = 0.0, best_gr = 0.0, best_hr = 0.0;
    int64_t best_cl = 0, best_cr = 0;
    double q_g[4] = {0.0, 0.0, 0.0, 0.0};
    double q_h[4] = {0.0, 0.0, 0.0, 0.0};
    int64_t q_c[4] = {0, 0, 0, 0};

    const bool allow_quad = (num_leaves + 3 <= max_leaves);

    for (int32_t li = 0; li < num_leaves; ++li) {
      const Leaf2D& lf = leaves[li];
      if (lf.cnt < two_min_cnt) continue;
      const double parent_obj = (lf.g * lf.g) / (lf.h + l2_reg);

      // Horizontal splits (along axis a) using exact suffix sums to prevent cancellation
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
          row_g[a] = sg; row_h[a] = sh; row_c[a] = sc;
        }
        suf_g[lf.a1 + 1] = 0.0;
        suf_h[lf.a1 + 1] = 0.0;
        suf_c[lf.a1 + 1] = 0;
        for (int32_t a = lf.a1; a >= lf.a0; --a) {
          suf_g[a] = suf_g[a + 1] + row_g[a];
          suf_h[a] = suf_h[a + 1] + row_h[a];
          suf_c[a] = suf_c[a + 1] + row_c[a];
        }
        double gl = 0.0, hl = 0.0;
        int64_t cl = 0;
        for (int32_t a = lf.a0; a < lf.a1; ++a) {
          gl += row_g[a]; hl += row_h[a]; cl += row_c[a];
          const double gr = suf_g[a + 1];
          const double hr = suf_h[a + 1];
          const int64_t cr = suf_c[a + 1];
          if (cl < min_cnt_i64 || cr < min_cnt_i64) continue;
          if (hl < min_hessian_leaf || hr < min_hessian_leaf) continue;
          if (hl + l2_reg <= kMinDenom || hr + l2_reg <= kMinDenom) continue;
          const double child_obj = (gl * gl) / (hl + l2_reg) + (gr * gr) / (hr + l2_reg);
          const double gain = child_obj - parent_obj;
          if (IsSignificantGain(gain, parent_obj, child_obj) && gain > best_gain) {
            best_gain = gain; best_leaf = li; best_axis = 0; best_cut_a = a;
            best_gl = gl; best_hl = hl; best_cl = cl;
            best_gr = gr; best_hr = hr; best_cr = cr;
          }
        }
      }

      // Vertical splits (along axis b) using exact suffix sums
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
          col_g[b] = sg; col_h[b] = sh; col_c[b] = sc;
        }
        suf_g[lf.b1 + 1] = 0.0;
        suf_h[lf.b1 + 1] = 0.0;
        suf_c[lf.b1 + 1] = 0;
        for (int32_t b = lf.b1; b >= lf.b0; --b) {
          suf_g[b] = suf_g[b + 1] + col_g[b];
          suf_h[b] = suf_h[b + 1] + col_h[b];
          suf_c[b] = suf_c[b + 1] + col_c[b];
        }
        double gl = 0.0, hl = 0.0;
        int64_t cl = 0;
        for (int32_t b = lf.b0; b < lf.b1; ++b) {
          gl += col_g[b]; hl += col_h[b]; cl += col_c[b];
          const double gr = suf_g[b + 1];
          const double hr = suf_h[b + 1];
          const int64_t cr = suf_c[b + 1];
          if (cl < min_cnt_i64 || cr < min_cnt_i64) continue;
          if (hl < min_hessian_leaf || hr < min_hessian_leaf) continue;
          if (hl + l2_reg <= kMinDenom || hr + l2_reg <= kMinDenom) continue;
          const double child_obj = (gl * gl) / (hl + l2_reg) + (gr * gr) / (hr + l2_reg);
          const double gain = child_obj - parent_obj;
          if (IsSignificantGain(gain, parent_obj, child_obj) && gain > best_gain) {
            best_gain = gain; best_leaf = li; best_axis = 1; best_cut_b = b;
            best_gl = gl; best_hl = hl; best_cl = cl;
            best_gr = gr; best_hr = hr; best_cr = cr;
          }
        }
      }
    }

    // Joint 4-quadrant split fallback when greedy binary splitting stalls (pure XOR/checkerboard)
    if (best_leaf < 0 && allow_quad) {
      for (int32_t li = 0; li < num_leaves; ++li) {
        const Leaf2D& lf = leaves[li];
        if (lf.a0 >= lf.a1 || lf.b0 >= lf.b1 || lf.cnt < int64_t{4} * min_cnt_i64) continue;
        const double parent_obj = (lf.g * lf.g) / (lf.h + l2_reg);
        const int32_t ha = lf.a1 - lf.a0 + 1;
        const int32_t hb = lf.b1 - lf.b0 + 1;
        double pg[1024], ph[1024];
        int64_t pc[1024];
        for (int32_t da = 0; da < ha; ++da) {
          double rg = 0.0, rh = 0.0;
          int64_t rc = 0;
          for (int32_t db = 0; db < hb; ++db) {
            const int32_t idx = (lf.a0 + da) * bb + (lf.b0 + db);
            rg += hist_g[idx];
            rh += hist_h[idx];
            rc += hist_c[idx];
            const int32_t p = da * hb + db;
            pg[p] = rg + (da > 0 ? pg[(da - 1) * hb + db] : 0.0);
            ph[p] = rh + (da > 0 ? ph[(da - 1) * hb + db] : 0.0);
            pc[p] = rc + (da > 0 ? pc[(da - 1) * hb + db] : 0);
          }
        }
        const double tot_g = pg[(ha - 1) * hb + (hb - 1)];
        const double tot_h = ph[(ha - 1) * hb + (hb - 1)];
        const int64_t tot_c = pc[(ha - 1) * hb + (hb - 1)];

        for (int32_t da = 0; da < ha - 1; ++da) {
          const double g_top = pg[da * hb + (hb - 1)];
          const double h_top = ph[da * hb + (hb - 1)];
          const int64_t c_top = pc[da * hb + (hb - 1)];
          for (int32_t db = 0; db < hb - 1; ++db) {
            const int32_t p = da * hb + db;
            double g_tl = pg[p], h_tl = ph[p];
            int64_t c_tl = pc[p];
            double g_tr = g_top - g_tl, h_tr = h_top - h_tl;
            int64_t c_tr = c_top - c_tl;
            const double g_left = pg[(ha - 1) * hb + db];
            const double h_left = ph[(ha - 1) * hb + db];
            const int64_t c_left = pc[(ha - 1) * hb + db];
            double g_bl = g_left - g_tl, h_bl = h_left - h_tl;
            int64_t c_bl = c_left - c_tl;
            double g_br = tot_g - g_top - g_bl, h_br = tot_h - h_top - h_bl;
            int64_t c_br = tot_c - c_top - c_bl;

            if (c_tl < min_cnt_i64 || c_tr < min_cnt_i64 ||
                c_bl < min_cnt_i64 || c_br < min_cnt_i64) {
              continue;
            }
            const int32_t ca = lf.a0 + da;
            const int32_t cb = lf.b0 + db;
            if (h_tr <= 1e-12 * tot_h) sum_box(lf.a0, ca, cb + 1, lf.b1, &g_tr, &h_tr, &c_tr);
            if (h_bl <= 1e-12 * tot_h) sum_box(ca + 1, lf.a1, lf.b0, cb, &g_bl, &h_bl, &c_bl);
            if (h_br <= 1e-12 * tot_h) sum_box(ca + 1, lf.a1, cb + 1, lf.b1, &g_br, &h_br, &c_br);

            if (h_tl < min_hessian_leaf || h_tr < min_hessian_leaf ||
                h_bl < min_hessian_leaf || h_br < min_hessian_leaf) {
              continue;
            }
            if (h_tl + l2_reg <= kMinDenom || h_tr + l2_reg <= kMinDenom ||
                h_bl + l2_reg <= kMinDenom || h_br + l2_reg <= kMinDenom) {
              continue;
            }
            const double child_obj = (g_tl * g_tl) / (h_tl + l2_reg) +
                                     (g_tr * g_tr) / (h_tr + l2_reg) +
                                     (g_bl * g_bl) / (h_bl + l2_reg) +
                                     (g_br * g_br) / (h_br + l2_reg);
            const double gain = child_obj - parent_obj;
            if (IsSignificantGain(gain, parent_obj, child_obj) && gain > best_gain) {
              best_gain = gain;
              best_leaf = li;
              best_axis = 2;
              best_cut_a = ca;
              best_cut_b = cb;
              q_g[0] = g_tl; q_h[0] = h_tl; q_c[0] = c_tl;
              q_g[1] = g_tr; q_h[1] = h_tr; q_c[1] = c_tr;
              q_g[2] = g_bl; q_h[2] = h_bl; q_c[2] = c_bl;
              q_g[3] = g_br; q_h[3] = h_br; q_c[3] = c_br;
            }
          }
        }
      }
    }

    if (best_leaf < 0) break;
    did_split = true;

    Leaf2D parent = leaves[best_leaf];
    if (best_axis == 2) {
      Leaf2D tl = parent;
      tl.a1 = best_cut_a; tl.b1 = best_cut_b;
      tl.g = q_g[0]; tl.h = q_h[0]; tl.cnt = q_c[0];
      tl.val = -q_g[0] / (q_h[0] + l2_reg);

      Leaf2D tr = parent;
      tr.a1 = best_cut_a; tr.b0 = best_cut_b + 1;
      tr.g = q_g[1]; tr.h = q_h[1]; tr.cnt = q_c[1];
      tr.val = -q_g[1] / (q_h[1] + l2_reg);

      Leaf2D bl = parent;
      bl.a0 = best_cut_a + 1; bl.b1 = best_cut_b;
      bl.g = q_g[2]; bl.h = q_h[2]; bl.cnt = q_c[2];
      bl.val = -q_g[2] / (q_h[2] + l2_reg);

      Leaf2D br = parent;
      br.a0 = best_cut_a + 1; br.b0 = best_cut_b + 1;
      br.g = q_g[3]; br.h = q_h[3]; br.cnt = q_c[3];
      br.val = -q_g[3] / (q_h[3] + l2_reg);

      leaves[best_leaf] = tl;
      leaves[num_leaves++] = tr;
      leaves[num_leaves++] = bl;
      leaves[num_leaves++] = br;
    } else {
      Leaf2D lc = parent;
      Leaf2D rc = parent;
      if (best_axis == 0) {
        lc.a1 = best_cut_a;
        rc.a0 = best_cut_a + 1;
      } else {
        lc.b1 = best_cut_b;
        rc.b0 = best_cut_b + 1;
      }
      lc.g = best_gl; lc.h = best_hl; lc.cnt = best_cl;
      lc.val = -best_gl / (best_hl + l2_reg);
      rc.g = best_gr; rc.h = best_hr; rc.cnt = best_cr;
      rc.val = -best_gr / (best_hr + l2_reg);
      leaves[best_leaf] = lc;
      leaves[num_leaves++] = rc;
    }
  }

  if (!did_split) return;

  for (int32_t li = 0; li < num_leaves; ++li) {
    const Leaf2D& lf = leaves[li];
    const double step = learning_rate * lf.val;
    if (!std::isfinite(step)) continue;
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
    // Multiclass softmax with diagonal Friedman/LightGBM upper-bound hessian 2*p*(1-p)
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

bool ComputeBagValLoss(const EBMConfig& config,
                       int32_t num_score_cols,
                       const double* scores_bag,
                       const double* labels,
                       const double* weights,
                       const uint8_t* is_train,
                       int64_t nrow,
                       double* out_loss) {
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
  if (!(w_sum > 0.0)) {
    *out_loss = 0.0;
    return false;
  }
  *out_loss = loss_sum / w_sum;
  return true;
}

void BuildRoundOrder(int32_t n_terms,
                     int32_t round,
                     uint64_t seed_salt,
                     bool shuffle,
                     std::vector<int32_t>* out_ord) {
  out_ord->resize(static_cast<size_t>(n_terms));
  std::iota(out_ord->begin(), out_ord->end(), int32_t{0});
  if (shuffle && n_terms > 1) {
    uint64_t rng = seed_salt ^ (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(round + 1));
    for (int32_t i = n_terms - 1; i > 0; --i) {
      const int32_t j = static_cast<int32_t>(SplitMix64(&rng) % static_cast<uint64_t>(i + 1));
      std::swap((*out_ord)[i], (*out_ord)[j]);
    }
  }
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

  const bool global_es =
      (config.validation_size > 0.0 && nrow >= 2 && config.early_stopping_rounds > 0);
  (void)num_threads;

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

    double best_val_loss = std::numeric_limits<double>::infinity();
    bool use_early_stop = false;
    if (global_es) {
      use_early_stop = ComputeBagValLoss(config, C, scores.data(), labels,
                                         weights, is_train, nrow, &best_val_loss);
    }
    int32_t best_round = 0;
    int32_t no_improve = 0;

    std::vector<double> hist_g(static_cast<size_t>(C) * 256, 0.0);
    std::vector<double> hist_h(static_cast<size_t>(C) * 256, 0.0);
    std::vector<int64_t> hist_c(256, 0);
    std::vector<double> delta(static_cast<size_t>(C) * 256, 0.0);
    std::vector<double> row_g(static_cast<size_t>(C), 0.0);
    std::vector<double> row_h(static_cast<size_t>(C), 0.0);
    std::vector<int32_t> ord;

    for (int32_t round = 0; round < config.max_rounds; ++round) {
      BuildRoundOrder(ncol, round, config.seed, config.shuffle_features, &ord);
      for (int32_t step = 0; step < ncol; ++step) {
        const int32_t f = ord[step];
        const int32_t B = num_main_bins[f];
        if (B <= 1) continue;
        const int32_t f_off = main_bin_offsets[f];
        const uint8_t* x_col = x_main_col_major + static_cast<size_t>(f) * static_cast<size_t>(nrow);

        for (int32_t c = 0; c < C; ++c) {
          const size_t c_off = static_cast<size_t>(c) * 256;
          std::fill(hist_g.data() + c_off, hist_g.data() + c_off + B, 0.0);
          std::fill(hist_h.data() + c_off, hist_h.data() + c_off + B, 0.0);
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
            const size_t idx = static_cast<size_t>(c) * 256 + b;
            hist_g[idx] += row_g[c];
            hist_h[idx] += row_h[c];
          }
        }

        const bool is_cat = (is_categorical[f] != 0);
        const int8_t mono = monotone_constraints[f];
        bool any_nonzero = false;
        for (int32_t c = 0; c < C; ++c) {
          const size_t c_off = static_cast<size_t>(c) * 256;
          double* d_c = delta.data() + c_off;
          Fit1DTreeFromHistogram(hist_g.data() + c_off, hist_h.data() + c_off,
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
            const double* d_c = delta.data() + static_cast<size_t>(c) * 256;
            for (int64_t r = 0; r < nrow; ++r) {
              s_c[r] += d_c[x_col[r]];
            }
          }
        }
      }

      if (use_early_stop) {
        double val_loss = 0.0;
        ComputeBagValLoss(config, C, scores.data(), labels, weights, is_train, nrow, &val_loss);
        if (IsValLossImproved(val_loss, best_val_loss)) {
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
                               const double* weights,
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
  const int64_t min_cnt = static_cast<int64_t>(config.min_samples_leaf);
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
    const size_t cells = static_cast<size_t>(bins_a) * static_cast<size_t>(bb);

    std::vector<double> hist_g(static_cast<size_t>(C) * cells, 0.0);
    std::vector<double> hist_h(static_cast<size_t>(C) * cells, 0.0);
    std::vector<int64_t> hist_c(cells, 0);

    for (int64_t r = 0; r < nrow; ++r) {
      if (weights != nullptr && weights[r] <= 0.0) continue;
      const int32_t cell = static_cast<int32_t>(xi[r]) * bb + static_cast<int32_t>(xj[r]);
      hist_c[cell] += 1;
      for (int32_t c = 0; c < C; ++c) {
        const size_t rc = static_cast<size_t>(c) * static_cast<size_t>(nrow) + r;
        hist_g[static_cast<size_t>(c) * cells + cell] += residual_grad[rc];
        hist_h[static_cast<size_t>(c) * cells + cell] += residual_hess[rc];
      }
    }

    std::vector<int64_t> pc(cells, 0);
    for (int32_t a = 0; a < bins_a; ++a) {
      int64_t row_acc = 0;
      for (int32_t b = 0; b < bb; ++b) {
        row_acc += hist_c[a * bb + b];
        pc[a * bb + b] = row_acc + (a > 0 ? pc[(a - 1) * bb + b] : 0);
      }
    }
    const int64_t total_c = pc[(bins_a - 1) * bb + (bb - 1)];

    double pair_score = 0.0;
    std::vector<double> pg(cells, 0.0);
    std::vector<double> ph(cells, 0.0);

    for (int32_t c = 0; c < C; ++c) {
      const double* hg = hist_g.data() + static_cast<size_t>(c) * cells;
      const double* hh = hist_h.data() + static_cast<size_t>(c) * cells;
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
      if (total_h + l2 <= kMinDenom) continue;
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
          if (h_tl + l2 <= kMinDenom || h_tr + l2 <= kMinDenom ||
              h_bl + l2 <= kMinDenom || h_br + l2 <= kMinDenom) {
            continue;
          }

          const double q_obj = (g_tl * g_tl) / (h_tl + l2) +
                               (g_tr * g_tr) / (h_tr + l2) +
                               (g_bl * g_bl) / (h_bl + l2) +
                               (g_br * g_br) / (h_br + l2);
          const double gain = q_obj - base_obj;
          if (IsSignificantGain(gain, base_obj, q_obj) && gain > best_c_gain) {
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

  const bool global_es =
      (config.validation_size > 0.0 && nrow >= 2 && config.early_stopping_rounds > 0);
  (void)num_threads;

  OMP_INIT_EX();
  #pragma omp parallel for schedule(dynamic, 1) num_threads(num_threads)
  for (int32_t bag = 0; bag < M; ++bag) {
    OMP_LOOP_EX_BEGIN();
    const uint8_t* is_train = bag_is_train + static_cast<size_t>(bag) * static_cast<size_t>(nrow);
    const double* init = bag_init_scores + static_cast<size_t>(bag) * static_cast<size_t>(C);
    const double* main_sh = bag_main_shapes +
                            static_cast<size_t>(bag) * static_cast<size_t>(C) *
                                static_cast<size_t>(total_main_bins);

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
    double best_val_loss = std::numeric_limits<double>::infinity();
    bool use_early_stop = false;
    if (global_es) {
      use_early_stop = ComputeBagValLoss(config, C, scores.data(), labels,
                                         weights, is_train, nrow, &best_val_loss);
    }
    int32_t best_round = 0;
    int32_t no_improve = 0;

    std::vector<double> hist_g(static_cast<size_t>(C) * 1024, 0.0);
    std::vector<double> hist_h(static_cast<size_t>(C) * 1024, 0.0);
    std::vector<int64_t> hist_c(1024, 0);
    std::vector<double> delta(static_cast<size_t>(C) * 1024, 0.0);
    std::vector<double> row_g(static_cast<size_t>(C), 0.0);
    std::vector<double> row_h(static_cast<size_t>(C), 0.0);
    std::vector<int32_t> ord;

    for (int32_t round = 0; round < config.max_interaction_rounds; ++round) {
      BuildRoundOrder(K_inter, round, config.seed ^ 0x6c62272e07bb0142ULL,
                      config.shuffle_features, &ord);
      for (int32_t step = 0; step < K_inter; ++step) {
        const int32_t k = ord[step];
        const int32_t bins_a = inter_bins_a[k];
        const int32_t bb = inter_bins_b[k];
        const int32_t cells = bins_a * bb;
        const int32_t cell_off = inter_cell_offsets[k];
        const uint16_t* x_pair =
            x_inter_pairs_col_major + static_cast<size_t>(k) * static_cast<size_t>(nrow);

        for (int32_t c = 0; c < C; ++c) {
          const size_t c_off = static_cast<size_t>(c) * 1024;
          std::fill(hist_g.data() + c_off, hist_g.data() + c_off + cells, 0.0);
          std::fill(hist_h.data() + c_off, hist_h.data() + c_off + cells, 0.0);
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
            const size_t idx = static_cast<size_t>(c) * 1024 + cell;
            hist_g[idx] += row_g[c];
            hist_h[idx] += row_h[c];
          }
        }

        bool any_nonzero = false;
        for (int32_t c = 0; c < C; ++c) {
          const size_t c_off = static_cast<size_t>(c) * 1024;
          double* d_c = delta.data() + c_off;
          Fit2DTreeFromHistogram(hist_g.data() + c_off, hist_h.data() + c_off,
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
            const double* d_c = delta.data() + static_cast<size_t>(c) * 1024;
            for (int64_t r = 0; r < nrow; ++r) {
              s_c[r] += d_c[x_pair[r]];
            }
          }
        }
      }

      if (use_early_stop) {
        double val_loss = 0.0;
        ComputeBagValLoss(config, C, scores.data(), labels, weights, is_train, nrow, &val_loss);
        if (IsValLossImproved(val_loss, best_val_loss)) {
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

// Direct exact weighted additive projection for a single 2D table (bins_a x bb <= 32x32):
// Solves min_{r, c} sum_{a,b} w_{a,b} (T_{a,b} - r_a - c_b)^2 exactly by connected component
// via small pivoted dense normal equations (<= 64 unknowns), guaranteeing zero weighted
// row and column marginals even for arbitrarily correlated or disconnected weight supports.
void SolveExactWeightedAdditiveProjection(const double* tbl,
                                          const double* cw,
                                          int32_t bins_a,
                                          int32_t bb,
                                          double* out_row_shift,
                                          double* out_col_shift) {
  std::fill(out_row_shift, out_row_shift + bins_a, 0.0);
  std::fill(out_col_shift, out_col_shift + bb, 0.0);

  const int32_t n_nodes = bins_a + bb;
  int32_t comp[64];
  std::fill(comp, comp + n_nodes, -1);

  int32_t queue[64];
  for (int32_t start = 0; start < bins_a; ++start) {
    if (comp[start] >= 0) continue;
    double rw = 0.0;
    for (int32_t b = 0; b < bb; ++b) rw += cw[start * bb + b];
    if (!(rw > 0.0)) continue;

    // BFS to find all populated rows and columns in this bipartite connected component
    int32_t qh = 0, qt = 0;
    comp[start] = 1;
    queue[qt++] = start;
    int32_t comp_rows[32], comp_cols[32];
    int32_t nr = 0, nc = 0;
    while (qh < qt) {
      const int32_t u = queue[qh++];
      if (u < bins_a) {
        comp_rows[nr++] = u;
        for (int32_t b = 0; b < bb; ++b) {
          if (cw[u * bb + b] > 0.0 && comp[bins_a + b] < 0) {
            comp[bins_a + b] = 1;
            queue[qt++] = bins_a + b;
          }
        }
      } else {
        const int32_t b = u - bins_a;
        comp_cols[nc++] = b;
        for (int32_t a = 0; a < bins_a; ++a) {
          if (cw[a * bb + b] > 0.0 && comp[a] < 0) {
            comp[a] = 1;
            queue[qt++] = a;
          }
        }
      }
    }

    // Pin the last column in the connected component to 0 (eliminating the 1-D null space
    // r -> r + delta, c -> c - delta); remaining unknowns: nr rows + (nc - 1) columns.
    const int32_t m = nr + (nc - 1);
    if (m <= 0) continue;

    std::vector<double> mat(static_cast<size_t>(m) * static_cast<size_t>(m + 1), 0.0);
    auto A = [&](int32_t i, int32_t j) -> double& {
      return mat[static_cast<size_t>(i) * static_cast<size_t>(m + 1) + static_cast<size_t>(j)];
    };

    for (int32_t ir = 0; ir < nr; ++ir) {
      const int32_t a = comp_rows[ir];
      double w_row = 0.0;
      double wt_row = 0.0;
      for (int32_t ic = 0; ic < nc; ++ic) {
        const int32_t b = comp_cols[ic];
        const double w = cw[a * bb + b];
        if (w <= 0.0) continue;
        w_row += w;
        wt_row += w * tbl[a * bb + b];
        if (ic < nc - 1) {
          A(ir, nr + ic) += w;
          A(nr + ic, ir) += w;
        }
      }
      A(ir, ir) += w_row;
      A(ir, m) += wt_row;
    }
    for (int32_t ic = 0; ic < nc - 1; ++ic) {
      const int32_t b = comp_cols[ic];
      double w_col = 0.0;
      double wt_col = 0.0;
      for (int32_t ir = 0; ir < nr; ++ir) {
        const int32_t a = comp_rows[ir];
        const double w = cw[a * bb + b];
        if (w <= 0.0) continue;
        w_col += w;
        wt_col += w * tbl[a * bb + b];
      }
      A(nr + ic, nr + ic) += w_col;
      A(nr + ic, m) += wt_col;
    }

    // Gaussian elimination with partial pivoting (strictly SPD system on each component)
    for (int32_t k = 0; k < m; ++k) {
      int32_t piv = k;
      double max_v = std::fabs(A(k, k));
      for (int32_t i = k + 1; i < m; ++i) {
        const double v = std::fabs(A(i, k));
        if (v > max_v) {
          max_v = v;
          piv = i;
        }
      }
      if (max_v <= kMinDenom) continue;
      if (piv != k) {
        for (int32_t j = k; j <= m; ++j) std::swap(A(k, j), A(piv, j));
      }
      const double inv_piv = 1.0 / A(k, k);
      for (int32_t i = k + 1; i < m; ++i) {
        const double factor = A(i, k) * inv_piv;
        if (factor == 0.0) continue;
        A(i, k) = 0.0;
        for (int32_t j = k + 1; j <= m; ++j) {
          A(i, j) -= factor * A(k, j);
        }
      }
    }

    double sol[64];
    std::fill(sol, sol + m, 0.0);
    for (int32_t i = m - 1; i >= 0; --i) {
      double rhs = A(i, m);
      for (int32_t j = i + 1; j < m; ++j) rhs -= A(i, j) * sol[j];
      const double diag = A(i, i);
      sol[i] = (std::fabs(diag) > kMinDenom) ? (rhs / diag) : 0.0;
    }

    for (int32_t ir = 0; ir < nr; ++ir) {
      out_row_shift[comp_rows[ir]] = std::isfinite(sol[ir]) ? sol[ir] : 0.0;
    }
    for (int32_t ic = 0; ic < nc - 1; ++ic) {
      out_col_shift[comp_cols[ic]] = std::isfinite(sol[nr + ic]) ? sol[nr + ic] : 0.0;
    }
    out_col_shift[comp_cols[nc - 1]] = 0.0;
  }
}

// Exact f-ANOVA purification for a single bag (Lengerich et al. 2020):
// solves the exact weighted additive projection for every 2D interaction table,
// folds row/col shifts into 1D main effects (via exact main_to_inter coarsening),
// and folds 1D weighted means into intercept, preserving predictions to ~1e-12.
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
      SolveExactWeightedAdditiveProjection(tbl, cw, bins_a, bb, row_shift, col_shift);
      for (int32_t a = 0; a < bins_a; ++a) {
        for (int32_t b = 0; b < bb; ++b) {
          tbl[a * bb + b] -= (row_shift[a] + col_shift[b]);
        }
      }
      for (int32_t b_main = 0; b_main < features[fi].num_main_bins; ++b_main) {
        sh_i[b_main] += row_shift[map_i[b_main]];
      }
      for (int32_t b_main = 0; b_main < features[fj].num_main_bins; ++b_main) {
        sh_j[b_main] += col_shift[map_j[b_main]];
      }
    }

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

void WriteStringVec(std::string* out, const std::vector<std::string>& vec) {
  const uint32_t n = static_cast<uint32_t>(vec.size());
  WriteVal(out, n);
  for (const auto& s : vec) {
    const uint32_t slen = static_cast<uint32_t>(s.size());
    WriteVal(out, slen);
    if (slen > 0) WritePOD(out, s.data(), slen);
  }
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

void ReadStringVec(const char* buf, size_t len, size_t* pos, std::vector<std::string>* out) {
  uint32_t n = 0;
  ReadVal(buf, len, pos, &n);
  if (static_cast<size_t>(n) > (len - *pos) / sizeof(uint32_t)) {
    Log::Fatal("DeserializeEBM: string vector count (%u) exceeds remaining bytes.", n);
  }
  out->resize(static_cast<size_t>(n));
  for (uint32_t i = 0; i < n; ++i) {
    uint32_t slen = 0;
    ReadVal(buf, len, pos, &slen);
    if (static_cast<size_t>(slen) > (len - *pos)) {
      Log::Fatal("DeserializeEBM: string length (%u) exceeds remaining bytes.", slen);
    }
    (*out)[i].assign(buf + *pos, static_cast<size_t>(slen));
    *pos += static_cast<size_t>(slen);
  }
}

}  // namespace

void ValidateEBMModel(const EBMModel& model) {
  if (model.objective != EBMObjective::kRegression &&
      model.objective != EBMObjective::kBinary &&
      model.objective != EBMObjective::kMulticlass) {
    Log::Fatal("ValidateEBMModel: invalid objective %d.", static_cast<int>(model.objective));
  }
  if (model.num_features <= 0 || model.num_score_cols <= 0 || model.outer_bags <= 0) {
    Log::Fatal("ValidateEBMModel: invalid dimensions.");
  }
  if (model.objective == EBMObjective::kMulticlass) {
    if (model.num_class < 2 || model.num_score_cols != model.num_class) {
      Log::Fatal("ValidateEBMModel: inconsistent multiclass num_class/num_score_cols.");
    }
  } else if (model.num_class != 1 || model.num_score_cols != 1) {
    Log::Fatal("ValidateEBMModel: invalid num_class/num_score_cols for scalar objective.");
  }
  if (static_cast<int32_t>(model.intercept.size()) != model.num_score_cols ||
      static_cast<int32_t>(model.intercept_std.size()) != model.num_score_cols) {
    Log::Fatal("ValidateEBMModel: intercept/intercept_std size mismatch.");
  }
  for (int32_t c = 0; c < model.num_score_cols; ++c) {
    if (!std::isfinite(model.intercept[c])) {
      Log::Fatal("ValidateEBMModel: non-finite intercept[%d].", c);
    }
    if (!std::isfinite(model.intercept_std[c]) || model.intercept_std[c] < 0.0) {
      Log::Fatal("ValidateEBMModel: invalid intercept_std[%d].", c);
    }
  }
  if (!model.main_best_rounds.empty() &&
      static_cast<int32_t>(model.main_best_rounds.size()) != model.outer_bags) {
    Log::Fatal("ValidateEBMModel: main_best_rounds length mismatch.");
  }
  if (!model.interaction_best_rounds.empty() &&
      static_cast<int32_t>(model.interaction_best_rounds.size()) != model.outer_bags) {
    Log::Fatal("ValidateEBMModel: interaction_best_rounds length mismatch.");
  }
  if (static_cast<int32_t>(model.features.size()) != model.num_features) {
    Log::Fatal("ValidateEBMModel: features vector length mismatch.");
  }
  for (int32_t f = 0; f < model.num_features; ++f) {
    const auto& fb = model.features[f];
    if (fb.num_main_bins < 1 || fb.num_main_bins > 256 ||
        fb.num_inter_bins < 1 || fb.num_inter_bins > 32) {
      Log::Fatal("ValidateEBMModel: invalid bin counts for feature %d.", f);
    }
    if (!fb.is_categorical) {
      const size_t expected = (fb.num_main_bins > 1) ? static_cast<size_t>(fb.num_main_bins - 2) : 0;
      if (fb.bin_edges.size() != expected) {
        Log::Fatal("ValidateEBMModel: numerical bin_edges length mismatch for feature %d.", f);
      }
      for (size_t i = 0; i < fb.bin_edges.size(); ++i) {
        if (!std::isfinite(fb.bin_edges[i])) {
          Log::Fatal("ValidateEBMModel: non-finite bin edge in feature %d.", f);
        }
        if (i > 0 && !(fb.bin_edges[i] > fb.bin_edges[i - 1])) {
          Log::Fatal("ValidateEBMModel: numerical bin_edges not strictly increasing in feature %d.", f);
        }
      }
    } else {
      if (fb.bin_edges.size() != static_cast<size_t>(fb.num_main_bins - 1)) {
        Log::Fatal("ValidateEBMModel: categorical bin_edges length mismatch for feature %d.", f);
      }
      for (size_t i = 0; i < fb.bin_edges.size(); ++i) {
        const double e = fb.bin_edges[i];
        if (!std::isfinite(e) || std::floor(e) != e) {
          Log::Fatal("ValidateEBMModel: non-integral categorical edge in feature %d.", f);
        }
        if (i > 0 && !(e > fb.bin_edges[i - 1])) {
          Log::Fatal("ValidateEBMModel: categorical IDs not strictly increasing in feature %d.", f);
        }
      }
    }
    if (static_cast<int32_t>(fb.main_to_inter.size()) != fb.num_main_bins) {
      Log::Fatal("ValidateEBMModel: main_to_inter length mismatch for feature %d.", f);
    }
    for (uint8_t m : fb.main_to_inter) {
      if (static_cast<int32_t>(m) >= fb.num_inter_bins) {
        Log::Fatal("ValidateEBMModel: main_to_inter out of range for feature %d.", f);
      }
    }
  }

  if (static_cast<int32_t>(model.terms.size()) < model.num_features) {
    Log::Fatal("ValidateEBMModel: fewer terms than main effects.");
  }
  std::unordered_map<uint64_t, bool> seen_pairs;
  for (size_t t = 0; t < model.terms.size(); ++t) {
    const auto& term = model.terms[t];
    if (t < static_cast<size_t>(model.num_features)) {
      if (term.features.size() != 1 || term.features[0] != static_cast<int32_t>(t) ||
          term.bin_dims.size() != 1 || term.bin_dims[0] != model.features[t].num_main_bins) {
        Log::Fatal("ValidateEBMModel: invalid 1D main term %zu.", t);
      }
    } else {
      if (term.features.size() != 2 || term.bin_dims.size() != 2) {
        Log::Fatal("ValidateEBMModel: invalid 2D interaction term %zu.", t);
      }
      const int32_t f0 = term.features[0];
      const int32_t f1 = term.features[1];
      if (f0 < 0 || f0 >= model.num_features || f1 < 0 || f1 >= model.num_features || f0 == f1) {
        Log::Fatal("ValidateEBMModel: interaction term %zu has invalid feature indices.", t);
      }
      if (term.bin_dims[0] != model.features[f0].num_inter_bins ||
          term.bin_dims[1] != model.features[f1].num_inter_bins) {
        Log::Fatal("ValidateEBMModel: interaction term %zu bin_dims mismatch.", t);
      }
      const uint64_t pk = (static_cast<uint64_t>(std::min(f0, f1)) << 32) |
                          static_cast<uint64_t>(std::max(f0, f1));
      if (seen_pairs.count(pk) > 0) {
        Log::Fatal("ValidateEBMModel: duplicate interaction pair (%d, %d).", f0, f1);
      }
      seen_pairs[pk] = true;
    }
    int32_t expected_cells = 1;
    for (int32_t d : term.bin_dims) expected_cells *= d;
    if (term.num_cells != expected_cells || term.num_cells <= 0) {
      Log::Fatal("ValidateEBMModel: term %zu num_cells mismatch.", t);
    }
    const size_t score_len =
        static_cast<size_t>(term.num_cells) * static_cast<size_t>(model.num_score_cols);
    if (term.scores.size() != score_len || term.stds.size() != score_len ||
        term.bin_weights.size() != static_cast<size_t>(term.num_cells)) {
      Log::Fatal("ValidateEBMModel: term %zu array length mismatch.", t);
    }
    if (!std::isfinite(term.importance) || term.importance < 0.0) {
      Log::Fatal("ValidateEBMModel: invalid importance on term %zu.", t);
    }
    for (double v : term.scores) {
      if (!std::isfinite(v)) Log::Fatal("ValidateEBMModel: non-finite score on term %zu.", t);
    }
    for (double v : term.stds) {
      if (!std::isfinite(v) || v < 0.0) {
        Log::Fatal("ValidateEBMModel: invalid std on term %zu.", t);
      }
    }
    for (double v : term.bin_weights) {
      if (!std::isfinite(v) || v < 0.0) {
        Log::Fatal("ValidateEBMModel: invalid bin_weight on term %zu.", t);
      }
    }
  }
  if (!model.feature_names.empty() &&
      static_cast<int32_t>(model.feature_names.size()) != model.num_features) {
    Log::Fatal("ValidateEBMModel: feature_names length mismatch.");
  }
  if (model.class_label_type < 0 || model.class_label_type > 4) {
    Log::Fatal("ValidateEBMModel: invalid class_label_type %d.", model.class_label_type);
  }
  if (!model.class_labels.empty()) {
    const int32_t expected_cls =
        (model.objective == EBMObjective::kBinary)
            ? 2
            : ((model.objective == EBMObjective::kMulticlass) ? model.num_class : 0);
    if (static_cast<int32_t>(model.class_labels.size()) != expected_cls) {
      Log::Fatal("ValidateEBMModel: class_labels length mismatch.");
    }
  }
}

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

  const int32_t raw_dev_mode = (config.device_mode >= 0) ? config.device_mode
                                                         : (config.use_cuda ? 1 : 0);
  [[maybe_unused]] SpecializedDevice resolved_dev = ResolveSpecializedDevice(raw_dev_mode, "FitEBM");

  const int32_t num_threads = ResolveNumThreads(config.num_threads);
  const int32_t num_score_cols =
      (config.objective == EBMObjective::kMulticlass) ? config.num_class : 1;
#ifdef USE_METAL
  // Calibrated Apple Silicon crossover (#1222): for device="auto" (kAuto == 3),
  // per-round GPU dispatch latency outweighs parallelism below ~240k bag-class-rows.
  // Explicit device="metal" (kMetal == 2) always runs on Metal.
  if (raw_dev_mode == static_cast<int32_t>(SpecializedDevice::kAuto) &&
      resolved_dev == SpecializedDevice::kMetal) {
    const int64_t bag_class_rows =
        nrow * static_cast<int64_t>(std::max<int32_t>(1, config.outer_bags)) *
        static_cast<int64_t>(num_score_cols);
    if (bag_class_rows < 240000) {
      resolved_dev = SpecializedDevice::kCPU;
    }
  }
#endif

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
  int64_t total_main_bins_64 = 0;
  for (int32_t f = 0; f < ncol; ++f) {
    num_main_bins[f] = features[f].num_main_bins;
    if (total_main_bins_64 > std::numeric_limits<int32_t>::max() - num_main_bins[f]) {
      Log::Fatal("FitEBM: total main bins exceeds INT32_MAX.");
    }
    main_bin_offsets[f] = static_cast<int32_t>(total_main_bins_64);
    total_main_bins_64 += num_main_bins[f];
    num_inter_bins[f] = features[f].num_inter_bins;
    is_categorical[f] = features[f].is_categorical ? 1 : 0;
    if (!config.monotone_constraints.empty()) {
      monotone[f] = config.monotone_constraints[f];
    }
  }
  const int32_t total_main_bins = static_cast<int32_t>(total_main_bins_64);

  std::vector<uint8_t> bag_is_train;
  BuildOuterBagSplits(labels, weights, nrow, config, &bag_is_train);

  std::vector<double> bag_init_scores;
  ComputeBagInitScores(labels, weights, bag_is_train.data(), nrow,
                       num_score_cols, config, &bag_init_scores);

  std::vector<double> bag_main_shapes;
  std::vector<int32_t> main_best_rounds;
  bool ran_main_accel = false;
#ifdef USE_CUDA
  if (resolved_dev == SpecializedDevice::kCUDA) {
    cuda_ebm::FitEBMMainEffectsCUDA(x_main_col_major.data(), labels, weights,
                                    bag_is_train.data(), num_main_bins.data(),
                                    main_bin_offsets.data(), is_categorical.data(),
                                    monotone.data(), bag_init_scores.data(),
                                    nrow, ncol, total_main_bins, config,
                                    &bag_main_shapes, &main_best_rounds);
    ran_main_accel = true;
  }
#endif
#ifdef USE_METAL
  if (!ran_main_accel && resolved_dev == SpecializedDevice::kMetal) {
    ran_main_accel = metal_ebm::FitEBMMainEffectsMetal(
        x_main_col_major.data(), labels, weights, bag_is_train.data(),
        num_main_bins.data(), main_bin_offsets.data(), is_categorical.data(),
        monotone.data(), bag_init_scores.data(), nrow, ncol, total_main_bins,
        config, &bag_main_shapes, &main_best_rounds);
  }
#endif
  if (!ran_main_accel) {
    FitEBMMainEffectsCPU(x_main_col_major.data(), labels, weights,
                         bag_is_train.data(), num_main_bins.data(),
                         main_bin_offsets.data(), is_categorical.data(),
                         monotone.data(), bag_init_scores.data(),
                         nrow, ncol, total_main_bins, num_score_cols,
                         config, num_threads, &bag_main_shapes, &main_best_rounds);
  }

  // Stage 2: FAST 2D interaction selection (or explicit user pairs)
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
    std::vector<std::pair<int32_t, int32_t>> candidate_pairs;
    for (int32_t i = 0; i < ncol; ++i) {
      if (num_inter_bins[i] < 2 || monotone[i] != 0) continue;
      for (int32_t j = i + 1; j < ncol; ++j) {
        if (num_inter_bins[j] < 2 || monotone[j] != 0) continue;
        candidate_pairs.emplace_back(i, j);
      }
    }

    if (!candidate_pairs.empty()) {
      const int32_t M = config.outer_bags;
      const double inv_m = 1.0 / static_cast<double>(M);
      std::vector<double> avg_init(static_cast<size_t>(num_score_cols), 0.0);
      std::vector<double> avg_main(static_cast<size_t>(num_score_cols) *
                                       static_cast<size_t>(total_main_bins),
                                   0.0);
      for (int32_t bag = 0; bag < M; ++bag) {
        for (int32_t c = 0; c < num_score_cols; ++c) {
          avg_init[c] +=
              bag_init_scores[static_cast<size_t>(bag) * num_score_cols + c] * inv_m;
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
      bool ran_fast_accel = false;
#ifdef USE_CUDA
      if (resolved_dev == SpecializedDevice::kCUDA) {
        cuda_ebm::DetectFastInteractionsCUDA(x_inter_col_major.data(), res_grad.data(),
                                             res_hess.data(), weights, num_inter_bins.data(),
                                             candidate_pairs, nrow, num_score_cols,
                                             config, &pair_scores);
        ran_fast_accel = true;
      }
#endif
#ifdef USE_METAL
      if (!ran_fast_accel && resolved_dev == SpecializedDevice::kMetal) {
        ran_fast_accel = metal_ebm::DetectFastInteractionsMetal(
            x_inter_col_major.data(), res_grad.data(), res_hess.data(), weights,
            num_inter_bins.data(), candidate_pairs, nrow, ncol, num_score_cols,
            config, &pair_scores);
      }
#endif
      if (!ran_fast_accel) {
        DetectFastInteractionsCPU(x_inter_col_major.data(), res_grad.data(),
                                  res_hess.data(), weights, num_inter_bins.data(),
                                  candidate_pairs, nrow, num_score_cols,
                                  config, num_threads, &pair_scores);
      }

      // Scale-invariant FAST pair selection floor: rejects residual FP64 roundoff on
      // perfectly additive regression targets and balanced classification datasets while
      // remaining invariant across arbitrary regression target scales.
      double fast_pair_floor = kSplitGainRelEps;
      if (config.objective == EBMObjective::kRegression) {
        double sum_w = 0.0;
        double sum_wy = 0.0;
        for (int64_t r = 0; r < nrow; ++r) {
          const double w = (weights != nullptr) ? weights[r] : 1.0;
          if (w <= 0.0) continue;
          sum_w += w;
          sum_wy += w * labels[r];
        }
        double sum_w_dy2 = 0.0;
        if (sum_w > 0.0) {
          const double mean_y = sum_wy / sum_w;
          for (int64_t r = 0; r < nrow; ++r) {
            const double w = (weights != nullptr) ? weights[r] : 1.0;
            if (w <= 0.0) continue;
            const double dy = labels[r] - mean_y;
            sum_w_dy2 += w * dy * dy;
          }
        }
        fast_pair_floor = kSplitGainRelEps * sum_w_dy2;
      }

      std::vector<size_t> order(candidate_pairs.size());
      std::iota(order.begin(), order.end(), size_t{0});
      std::stable_sort(order.begin(), order.end(),
                       [&pair_scores](size_t a, size_t b) {
                         return pair_scores[a] > pair_scores[b];
                       });
      const size_t top_k = std::min<size_t>(order.size(),
                                            static_cast<size_t>(config.max_interactions));
      for (size_t i = 0; i < top_k; ++i) {
        if (pair_scores[order[i]] > fast_pair_floor && pair_scores[order[i]] > 0.0) {
          selected_pairs.push_back(candidate_pairs[order[i]]);
        }
      }
    }
  }

  const int32_t K_inter = static_cast<int32_t>(selected_pairs.size());
  std::vector<int32_t> inter_bins_a(static_cast<size_t>(K_inter));
  std::vector<int32_t> inter_bins_b(static_cast<size_t>(K_inter));
  std::vector<int32_t> inter_cell_offsets(static_cast<size_t>(K_inter));
  int64_t total_inter_cells_64 = 0;
  for (int32_t k = 0; k < K_inter; ++k) {
    inter_bins_a[k] = num_inter_bins[selected_pairs[k].first];
    inter_bins_b[k] = num_inter_bins[selected_pairs[k].second];
    const int32_t cells_k = inter_bins_a[k] * inter_bins_b[k];
    if (total_inter_cells_64 > std::numeric_limits<int32_t>::max() - cells_k) {
      Log::Fatal("FitEBM: total interaction cells exceeds INT32_MAX.");
    }
    inter_cell_offsets[k] = static_cast<int32_t>(total_inter_cells_64);
    total_inter_cells_64 += cells_k;
  }
  const int32_t total_inter_cells = static_cast<int32_t>(total_inter_cells_64);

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
    bool ran_inter_accel = false;
#ifdef USE_CUDA
    if (resolved_dev == SpecializedDevice::kCUDA) {
      cuda_ebm::FitEBMInteractionsCUDA(x_main_col_major.data(),
                                       x_inter_pairs_col_major.data(),
                                       labels, weights, bag_is_train.data(),
                                       main_bin_offsets.data(), bag_init_scores.data(),
                                       bag_main_shapes.data(), selected_pairs,
                                       inter_bins_a.data(), inter_bins_b.data(),
                                       inter_cell_offsets.data(),
                                       nrow, ncol, total_main_bins, total_inter_cells,
                                       config, &bag_inter_shapes, &inter_best_rounds);
      ran_inter_accel = true;
    }
#endif
#ifdef USE_METAL
    if (!ran_inter_accel && resolved_dev == SpecializedDevice::kMetal) {
      ran_inter_accel = metal_ebm::FitEBMInteractionsMetal(
          x_main_col_major.data(), x_inter_pairs_col_major.data(),
          labels, weights, bag_is_train.data(), main_bin_offsets.data(),
          bag_init_scores.data(), bag_main_shapes.data(), selected_pairs,
          inter_bins_a.data(), inter_bins_b.data(), inter_cell_offsets.data(),
          nrow, ncol, total_main_bins, total_inter_cells,
          config, &bag_inter_shapes, &inter_best_rounds);
    }
#endif
    if (!ran_inter_accel) {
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
      mean += bag_init_scores[static_cast<size_t>(bag) * num_score_cols + c];
    }
    mean /= static_cast<double>(M);
    model->intercept[c] = mean;
    double var = 0.0;
    for (int32_t bag = 0; bag < M; ++bag) {
      const double d = bag_init_scores[static_cast<size_t>(bag) * num_score_cols + c] - mean;
      var += d * d;
    }
    model->intercept_std[c] = std::sqrt(var / static_cast<double>(M));
  }

  model->terms.reserve(static_cast<size_t>(ncol + K_inter));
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

  ValidateEBMModel(*model);
  *out_model = std::move(model);
}

void PredictEBMWithDevice(const EBMModel& model,
                          const float* data_row_major,
                          int64_t nrow,
                          int32_t ncol,
                          bool raw_score,
                          int32_t device_mode,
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
  [[maybe_unused]] SpecializedDevice resolved_dev = ResolveSpecializedDevice(device_mode, "PredictEBM");
#ifdef USE_METAL
  if (device_mode == static_cast<int32_t>(SpecializedDevice::kAuto) &&
      resolved_dev == SpecializedDevice::kMetal) {
    const int64_t pred_work =
        nrow * static_cast<int64_t>(std::max<size_t>(1, model.terms.size())) *
        static_cast<int64_t>(std::max<int32_t>(1, model.num_score_cols));
    if (pred_work < 300000) {
      resolved_dev = SpecializedDevice::kCPU;
    }
  }
#endif
  if (nrow == 0) return;
  if (data_row_major == nullptr || out_preds == nullptr) {
    Log::Fatal("PredictEBM: data_row_major and out_preds must be non-null.");
  }

  (void)gpu_device_id;
#ifdef USE_CUDA
  if (resolved_dev == SpecializedDevice::kCUDA) {
    cuda_ebm::PredictOrExplainEBMCUDA(model, data_row_major, nrow, raw_score,
                                      /*explain_local=*/false, gpu_device_id, out_preds);
    return;
  }
#endif
#ifdef USE_METAL
  if (resolved_dev == SpecializedDevice::kMetal) {
    if (metal_ebm::PredictOrExplainEBMMetal(model, data_row_major, nrow, raw_score,
                                            /*explain_local=*/false, ResolveNumThreads(num_threads), out_preds)) {
      return;
    }
  }
#endif

  const int32_t C = model.num_score_cols;
  const int32_t P = model.num_features;
  const int32_t T = static_cast<int32_t>(model.terms.size());
  const int32_t n_threads = ResolveNumThreads(num_threads);
  (void)n_threads;

  OMP_INIT_EX();
  #pragma omp parallel for schedule(static) num_threads(n_threads)
  for (int64_t r = 0; r < nrow; ++r) {
    OMP_LOOP_EX_BEGIN();
    const float* row = data_row_major + static_cast<size_t>(r) * static_cast<size_t>(P);
    double* out_r = out_preds + static_cast<size_t>(r) * static_cast<size_t>(C);
    for (int32_t c = 0; c < C; ++c) out_r[c] = model.intercept[c];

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

void PredictEBM(const EBMModel& model,
                const float* data_row_major,
                int64_t nrow,
                int32_t ncol,
                bool raw_score,
                bool use_cuda,
                int32_t gpu_device_id,
                int32_t num_threads,
                double* out_preds) {
  PredictEBMWithDevice(model, data_row_major, nrow, ncol, raw_score,
                       use_cuda ? 1 : 0, gpu_device_id, num_threads, out_preds);
}

void ExplainLocalEBMWithDevice(const EBMModel& model,
                               const float* data_row_major,
                               int64_t nrow,
                               int32_t ncol,
                               int32_t device_mode,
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
  [[maybe_unused]] SpecializedDevice resolved_dev = ResolveSpecializedDevice(device_mode, "ExplainLocalEBM");
#ifdef USE_METAL
  if (device_mode == static_cast<int32_t>(SpecializedDevice::kAuto) &&
      resolved_dev == SpecializedDevice::kMetal) {
    const int64_t explain_work =
        nrow * static_cast<int64_t>(std::max<size_t>(1, model.terms.size())) *
        static_cast<int64_t>(std::max<int32_t>(1, model.num_score_cols));
    if (explain_work < 300000) {
      resolved_dev = SpecializedDevice::kCPU;
    }
  }
#endif
  if (nrow == 0) return;
  if (data_row_major == nullptr || out_contribs == nullptr) {
    Log::Fatal("ExplainLocalEBM: data_row_major and out_contribs must be non-null.");
  }

  (void)gpu_device_id;
#ifdef USE_CUDA
  if (resolved_dev == SpecializedDevice::kCUDA) {
    cuda_ebm::PredictOrExplainEBMCUDA(model, data_row_major, nrow, /*raw_score=*/true,
                                      /*explain_local=*/true, gpu_device_id, out_contribs);
    return;
  }
#endif
#ifdef USE_METAL
  if (resolved_dev == SpecializedDevice::kMetal) {
    if (metal_ebm::PredictOrExplainEBMMetal(model, data_row_major, nrow, /*raw_score=*/true,
                                            /*explain_local=*/true, ResolveNumThreads(num_threads), out_contribs)) {
      return;
    }
  }
#endif

  const int32_t C = model.num_score_cols;
  const int32_t P = model.num_features;
  const int32_t T = static_cast<int32_t>(model.terms.size());
  const int32_t n_threads = ResolveNumThreads(num_threads);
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

void ExplainLocalEBM(const EBMModel& model,
                     const float* data_row_major,
                     int64_t nrow,
                     int32_t ncol,
                     bool use_cuda,
                     int32_t gpu_device_id,
                     int32_t num_threads,
                     double* out_contribs) {
  ExplainLocalEBMWithDevice(model, data_row_major, nrow, ncol,
                            use_cuda ? 1 : 0, gpu_device_id, num_threads, out_contribs);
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
  ValidateEBMModel(model);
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

  // Optional feature names and class labels metadata
  WriteStringVec(out_bytes, model.feature_names);
  WriteVal(out_bytes, model.class_label_type);
  WriteStringVec(out_bytes, model.class_labels);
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
  // Minimum serialized footprint per feature is 18 bytes, per term is 48 bytes,
  // per score_col intercept+std is 16 bytes -> prevent bad_alloc on crafted files.
  const size_t rem = buffer_len - pos;
  if (static_cast<size_t>(model->num_score_cols) > rem / (2 * sizeof(double)) ||
      static_cast<size_t>(model->num_features) > rem / 18 ||
      static_cast<size_t>(num_terms) > rem / 48) {
    Log::Fatal("DeserializeEBM: metadata counts exceed remaining buffer capacity.");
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
    uint32_t n_map = 0;
    ReadVal(buffer, buffer_len, &pos, &n_map);
    ReadVec(buffer, buffer_len, &pos, static_cast<size_t>(n_map), &fb.main_to_inter);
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
    if (term.num_cells <= 0 || term.num_cells > 1024) {
      Log::Fatal("DeserializeEBM: invalid term num_cells %d.", term.num_cells);
    }
    const size_t score_len =
        static_cast<size_t>(term.num_cells) * static_cast<size_t>(model->num_score_cols);
    ReadVec(buffer, buffer_len, &pos, score_len, &term.scores);
    ReadVec(buffer, buffer_len, &pos, score_len, &term.stds);
    ReadVec(buffer, buffer_len, &pos, static_cast<size_t>(term.num_cells), &term.bin_weights);
  }

  ReadStringVec(buffer, buffer_len, &pos, &model->feature_names);
  ReadVal(buffer, buffer_len, &pos, &model->class_label_type);
  ReadStringVec(buffer, buffer_len, &pos, &model->class_labels);

  if (pos != buffer_len) {
    Log::Fatal("DeserializeEBM: trailing unexpected bytes (%zu).", buffer_len - pos);
  }
  ValidateEBMModel(*model);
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
  if (!writer->Close()) {
    Log::Fatal("SaveEBMToFile: failed to flush and close '%s'.", filename.c_str());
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
