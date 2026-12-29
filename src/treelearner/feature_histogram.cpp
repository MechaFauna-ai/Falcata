/*!
 * Copyright (c) 2024-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2024-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */

#include "feature_histogram.hpp"

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

namespace Falcata {

namespace {

// Draws for the RANDOM categorical search come from a SplitMix64 stream: the
// per-feature Random is an LCG whose low bits carry short periods, so its raw
// output cannot supply independent subset draws.
inline uint64_t SplitMix64(uint64_t* state) {
  uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

// Uniform index in [0, n); n is a category count, so modulo bias is below 2^-48.
inline int NextIndex(uint64_t* state, int n) {
  return static_cast<int>(SplitMix64(state) % static_cast<uint64_t>(n));
}

// Seeds a trial stream from the feature's Random, keeping masks reproducible
// given extra_seed, the feature, and the sequence of node evaluations.
inline uint64_t SeedFromFeatureRandom(Random* rand) {
  return (static_cast<uint64_t>(rand->NextShort(0, 32768)) << 15) |
         static_cast<uint64_t>(rand->NextShort(0, 32768));
}

// Moves `size` uniformly-chosen candidates to the front of `pool` (partial
// Fisher-Yates; the residual order carries into the next trial, which stays
// uniform).
inline void DrawSubset(uint64_t* state, int size, std::vector<int>* pool) {
  const int num_cand = static_cast<int>(pool->size());
  for (int j = 0; j < size; ++j) {
    const int r = j + NextIndex(state, num_cand - j);
    std::swap((*pool)[j], (*pool)[r]);
  }
}

struct CatSortItem {
  double ctr;
  int idx;
};

struct CatScratchBuffers {
  std::vector<CatSortItem> sort_buf;
  std::vector<int> pool;
  std::vector<int> best_subset;
};

inline CatScratchBuffers& CatScratch() {
  static thread_local CatScratchBuffers buf;
  return buf;
}

int SortCategoriesByCtr(const hist_t* data, int bin_start, int bin_end,
                        double cnt_factor, double cat_smooth,
                        std::vector<CatSortItem>* cat_sort_buf) {
  cat_sort_buf->clear();
  bool has_nan = false;
  for (int i = bin_start; i < bin_end; ++i) {
    const double hess = GET_HESS(data, i);
    if (Common::RoundInt(hess * cnt_factor) >= cat_smooth) {
      const double ctr = GET_GRAD(data, i) / (hess + cat_smooth);
      if (std::isnan(ctr)) {
        has_nan = true;
      }
      cat_sort_buf->push_back({ctr, i});
    }
  }
  if (!has_nan) {
    // cat_sort_buf is populated in strictly increasing idx order, so breaking
    // ctr ties by idx matches std::stable_sort bit-for-bit without heap scratch.
    std::sort(
        cat_sort_buf->begin(), cat_sort_buf->end(),
        [](const CatSortItem& a, const CatSortItem& b) {
          return (a.ctr < b.ctr) || (a.ctr == b.ctr && a.idx < b.idx);
        });
  } else {
    std::stable_sort(
        cat_sort_buf->begin(), cat_sort_buf->end(),
        [](const CatSortItem& a, const CatSortItem& b) {
          const bool a_nan = std::isnan(a.ctr);
          const bool b_nan = std::isnan(b.ctr);
          if (a_nan || b_nan) {
            return !a_nan && b_nan;
          }
          return a.ctr < b.ctr;
        });
  }
  return static_cast<int>(cat_sort_buf->size());
}

void WriteCategoricalThresholds(bool use_onehot, bool use_random_search,
                                int best_threshold, int best_dir, int used_bin,
                                int8_t offset, const CatScratchBuffers& scratch,
                                SplitInfo* output) {
  if (use_onehot) {
    output->num_cat_threshold = 1;
    output->cat_threshold.assign(1, static_cast<uint32_t>(best_threshold + offset));
  } else if (use_random_search) {
    output->num_cat_threshold = best_threshold + 1;
    output->cat_threshold.resize(output->num_cat_threshold);
    const auto& best_subset = scratch.best_subset;
    for (int i = 0; i < output->num_cat_threshold; ++i) {
      output->cat_threshold[i] = static_cast<uint32_t>(best_subset[i] + offset);
    }
  } else {
    output->num_cat_threshold = best_threshold + 1;
    output->cat_threshold.resize(output->num_cat_threshold);
    const auto& cat_sort_buf = scratch.sort_buf;
    if (best_dir == 1) {
      for (int i = 0; i < output->num_cat_threshold; ++i) {
        output->cat_threshold[i] = static_cast<uint32_t>(cat_sort_buf[i].idx + offset);
      }
    } else {
      for (int i = 0; i < output->num_cat_threshold; ++i) {
        output->cat_threshold[i] = static_cast<uint32_t>(cat_sort_buf[used_bin - 1 - i].idx + offset);
      }
    }
  }
}

}  // namespace

template <bool USE_RAND, bool USE_MC, bool USE_L1, bool USE_MAX_OUTPUT,
          bool USE_SMOOTHING>  // NOLINT(whitespace/indent_namespace)
void FeatureHistogram::FindBestThresholdCategoricalDispatch(
    FeatureHistogram* self, double sum_gradient, double sum_hessian,
    data_size_t num_data, const FeatureConstraint* constraints,
    double parent_output, SplitInfo* output) {
  self->FindBestThresholdCategoricalInner<USE_RAND, USE_MC, USE_L1,
                                          USE_MAX_OUTPUT, USE_SMOOTHING>(
      sum_gradient, sum_hessian, num_data, constraints, parent_output, output);
}

void FeatureHistogram::FuncForCategorical() {
  if (meta_->config->extra_trees) {
    if (meta_->config->monotone_constraints.empty()) {
      FuncForCategoricalL1<true, false>();
    } else {
      FuncForCategoricalL1<true, true>();
    }
  } else {
    if (meta_->config->monotone_constraints.empty()) {
      FuncForCategoricalL1<false, false>();
    } else {
      FuncForCategoricalL1<false, true>();
    }
  }
}

template <bool USE_RAND, bool USE_MC>
void FeatureHistogram::FuncForCategoricalL1() {
  if (meta_->config->path_smooth > kEpsilon) {
    FuncForCategoricalL2<USE_RAND, USE_MC, true>();
  } else {
    FuncForCategoricalL2<USE_RAND, USE_MC, false>();
  }
}

template <bool USE_RAND, bool USE_MC, bool USE_SMOOTHING>
void FeatureHistogram::FuncForCategoricalL2() {
  if (meta_->config->lambda_l1 > 0) {
    if (meta_->config->max_delta_step > 0) {
      find_best_threshold_fun_ =
          &FeatureHistogram::FindBestThresholdCategoricalDispatch<
              USE_RAND, USE_MC, true, true, USE_SMOOTHING>;
    } else {
      find_best_threshold_fun_ =
          &FeatureHistogram::FindBestThresholdCategoricalDispatch<
              USE_RAND, USE_MC, true, false, USE_SMOOTHING>;
    }
  } else {
    if (meta_->config->max_delta_step > 0) {
      find_best_threshold_fun_ =
          &FeatureHistogram::FindBestThresholdCategoricalDispatch<
              USE_RAND, USE_MC, false, true, USE_SMOOTHING>;
    } else {
      find_best_threshold_fun_ =
          &FeatureHistogram::FindBestThresholdCategoricalDispatch<
              USE_RAND, USE_MC, false, false, USE_SMOOTHING>;
    }
  }
}

template <bool USE_RAND, bool USE_MC, bool USE_L1, bool USE_MAX_OUTPUT, bool USE_SMOOTHING>
void FeatureHistogram::FindBestThresholdCategoricalInner(double sum_gradient,
                                        double sum_hessian,
                                        data_size_t num_data,
                                        const FeatureConstraint* constraints,
                                        double parent_output,
                                        SplitInfo* output) {
  const Config* config = meta_->config;
  const data_size_t min_data_in_leaf = config->min_data_in_leaf;
  const double min_sum_hessian_in_leaf = config->min_sum_hessian_in_leaf;
  const data_size_t min_data_per_group = config->min_data_per_group;
  const double lambda_l1 = config->lambda_l1;
  const double max_delta_step = config->max_delta_step;
  const double path_smooth = config->path_smooth;
  const double cat_smooth = config->cat_smooth;
  const hist_t* data = data_;

  is_splittable_ = false;
  output->default_left = false;
  double best_gain = kMinScore;
  data_size_t best_left_count = 0;
  double best_sum_left_gradient = 0;
  double best_sum_left_hessian = 0;
  double gain_shift;
  if (USE_MC) {
    constraints->InitCumulativeConstraints(true);
  }
  if (USE_SMOOTHING) {
    gain_shift = GetLeafGainGivenOutput<USE_L1>(
        sum_gradient, sum_hessian, lambda_l1, meta_->effective_l2(), parent_output);
  } else {
    // Need special case for no smoothing to preserve existing behaviour. If no smoothing, the parent output is calculated
    // with the larger categorical l2, whereas min_split_gain uses the original l2.
    gain_shift = GetLeafGain<USE_L1, USE_MAX_OUTPUT, false>(sum_gradient, sum_hessian,
        lambda_l1, meta_->effective_l2(), max_delta_step, 0,
        num_data, 0);
  }

  double min_gain_shift = gain_shift + config->min_gain_to_split;
  const int8_t offset = meta_->offset;
  const int bin_start = 1 - offset;
  const int bin_end = meta_->num_bin - offset;
  int used_bin = -1;

  double l2 = meta_->effective_l2();
  const bool use_onehot = meta_->num_bin <= config->max_cat_to_onehot;
  const bool use_random_search = !use_onehot && config->cat_random_search > 0;
  int best_threshold = -1;
  int best_dir = 1;
  const double cnt_denom = CountDenominator(sum_hessian);
  const double cnt_factor = num_data / cnt_denom;
  int rand_threshold = 0;
  bool found_split = false;

  auto& scratch = CatScratch();
  if (use_onehot) {
    if (USE_RAND) {
      if (bin_end - bin_start > 0) {
        rand_threshold = meta_->rand.NextInt(bin_start, bin_end);
      }
    }
    for (int t = bin_start; t < bin_end; ++t) {
      const auto grad = GET_GRAD(data, t);
      const auto hess = GET_HESS(data, t);
      data_size_t cnt =
          static_cast<data_size_t>(Common::RoundInt(hess * cnt_factor));
      // if data not enough, or sum hessian too small
      if (cnt < min_data_in_leaf ||
          hess < min_sum_hessian_in_leaf) {
        continue;
      }
      data_size_t other_count = num_data - cnt;
      // if data not enough
      if (other_count < min_data_in_leaf) {
        continue;
      }

      double sum_other_hessian = sum_hessian - hess - kEpsilon;
      // if sum hessian too small
      if (sum_other_hessian < min_sum_hessian_in_leaf) {
        continue;
      }

      double sum_other_gradient = sum_gradient - grad;
      if (USE_RAND) {
        if (t != rand_threshold) {
          continue;
        }
      }
      // current split gain
      double current_gain = GetSplitGains<USE_MC, USE_L1, USE_MAX_OUTPUT, USE_SMOOTHING>(
          sum_other_gradient, sum_other_hessian, grad, hess + kEpsilon,
          lambda_l1, l2, max_delta_step,
          constraints, 0, path_smooth, other_count, cnt, parent_output);
      // gain with split is worse than without split
      if (!(current_gain > min_gain_shift)) {  // also skips a NaN gain
        continue;
      }

      // mark as able to be split
      found_split = true;
      // better split point
      if (current_gain > best_gain) {
        best_threshold = t;
        best_sum_left_gradient = grad;
        best_sum_left_hessian = hess + kEpsilon;
        best_left_count = cnt;
        best_gain = current_gain;
      }
    }
  } else if (use_random_search) {
    // RANDOM categorical search (YDF-style): each trial draws a random subset
    // of the present categories and evaluates subset-vs-rest with the exact
    // search's gain formula and constraints; the best subset wins. Subset
    // sizes are uniform over [1, max_num_cat], the same cap the exact search
    // puts on its prefix length -- drawing each category with probability 1/2
    // instead would put every subset of a high-cardinality feature over that
    // cap, so the feature would never split at all.
    auto& pool = scratch.pool;
    auto& best_subset = scratch.best_subset;
    pool.clear();
    best_subset.clear();
    for (int i = bin_start; i < bin_end; ++i) {
      if (Common::RoundInt(GET_HESS(data, i) * cnt_factor) >= cat_smooth) {
        pool.push_back(i);
      }
    }
    const int num_cand = static_cast<int>(pool.size());
    const int max_num_cat =
        std::min(config->max_cat_threshold, (num_cand + 1) / 2);

    l2 += config->cat_l2;

    uint64_t rand_state = SeedFromFeatureRandom(&meta_->rand);
    const int num_trials = config->cat_random_search;
    for (int trial = 0; trial < num_trials && max_num_cat > 0; ++trial) {
      const int subset_size = 1 + NextIndex(&rand_state, max_num_cat);
      DrawSubset(&rand_state, subset_size, &pool);

      double sum_left_gradient = 0.0;
      double sum_left_hessian_raw = 0.0;
      for (int j = 0; j < subset_size; ++j) {
        const int t = pool[j];
        const auto hess = GET_HESS(data, t);
        sum_left_gradient += GET_GRAD(data, t);
        sum_left_hessian_raw += hess;
      }
      const double sum_left_hessian = sum_left_hessian_raw + kEpsilon;
      const data_size_t left_count = static_cast<data_size_t>(
          Common::RoundInt(sum_left_hessian_raw * cnt_factor));
      // categories filtered by cat_smooth, and categories unseen in this node,
      // always go right
      const data_size_t right_count = num_data - left_count;
      if (left_count < min_data_in_leaf ||
          left_count < min_data_per_group ||
          sum_left_hessian < min_sum_hessian_in_leaf) {
        continue;
      }
      if (right_count < min_data_in_leaf ||
          right_count < min_data_per_group) {
        continue;
      }
      const double sum_right_hessian = sum_hessian - sum_left_hessian;
      if (sum_right_hessian < min_sum_hessian_in_leaf) {
        continue;
      }
      const double sum_right_gradient = sum_gradient - sum_left_gradient;
      double current_gain = GetSplitGains<USE_MC, USE_L1, USE_MAX_OUTPUT, USE_SMOOTHING>(
          sum_left_gradient, sum_left_hessian, sum_right_gradient,
          sum_right_hessian, lambda_l1, l2,
          max_delta_step, constraints, 0, path_smooth,
          left_count, right_count, parent_output);
      if (!(current_gain > min_gain_shift)) {  // also skips a NaN gain
        continue;
      }
      found_split = true;
      if (current_gain > best_gain) {
        best_subset.assign(pool.begin(), pool.begin() + subset_size);
        best_left_count = left_count;
        best_sum_left_gradient = sum_left_gradient;
        best_sum_left_hessian = sum_left_hessian;
        best_gain = current_gain;
      }
    }
    if (found_split) {
      // the shared output block below emits best_subset as the left set;
      // the bin order within a split is a bitset downstream, so the
      // ascending order is for reproducible model text only
      std::sort(best_subset.begin(), best_subset.end());
      used_bin = static_cast<int>(best_subset.size());
      best_threshold = used_bin - 1;
      best_dir = 1;
    }
  } else {
    auto& cat_sort_buf = scratch.sort_buf;
    used_bin = SortCategoriesByCtr(data, bin_start, bin_end, cnt_factor, cat_smooth, &cat_sort_buf);

    l2 += config->cat_l2;

    const int find_direction[2] = {1, -1};
    const int start_position[2] = {0, used_bin - 1};
    const int max_num_cat =
        std::min(config->max_cat_threshold, (used_bin + 1) / 2);
    const int max_threshold = std::max(std::min(max_num_cat, used_bin) - 1, 0);
    if (USE_RAND) {
      if (max_threshold > 0) {
        rand_threshold = meta_->rand.NextInt(0, max_threshold);
      }
    }

    const int scan_limit = std::min(used_bin, max_num_cat);
    for (int out_i = 0; out_i < 2; ++out_i) {
      const int dir = find_direction[out_i];
      int start_pos = start_position[out_i];
      data_size_t last_accepted_left_count = 0;
      double sum_left_gradient = 0.0f;
      double sum_left_hessian_raw = 0.0;
      for (int i = 0; i < scan_limit; ++i) {
        const int t = cat_sort_buf[start_pos].idx;
        start_pos += dir;
        const auto grad = GET_GRAD(data, t);
        const auto hess = GET_HESS(data, t);

        sum_left_gradient += grad;
        sum_left_hessian_raw += hess;
        const double sum_left_hessian = sum_left_hessian_raw + kEpsilon;
        const data_size_t left_count = static_cast<data_size_t>(
            Common::RoundInt(sum_left_hessian_raw * cnt_factor));

        if (left_count < min_data_in_leaf ||
            sum_left_hessian < min_sum_hessian_in_leaf) {
          continue;
        }
        data_size_t right_count = num_data - left_count;
        if (right_count < min_data_in_leaf ||
            right_count < min_data_per_group) {
          break;
        }

        double sum_right_hessian = sum_hessian - sum_left_hessian;
        if (sum_right_hessian < min_sum_hessian_in_leaf) {
          break;
        }

        if (left_count - last_accepted_left_count < min_data_per_group) {
          continue;
        }

        last_accepted_left_count = left_count;

        double sum_right_gradient = sum_gradient - sum_left_gradient;
        if (USE_RAND) {
          if (i != rand_threshold) {
            continue;
          }
        }
        double current_gain = GetSplitGains<USE_MC, USE_L1, USE_MAX_OUTPUT, USE_SMOOTHING>(
            sum_left_gradient, sum_left_hessian, sum_right_gradient,
            sum_right_hessian, lambda_l1, l2,
            max_delta_step, constraints, 0, path_smooth,
            left_count, right_count, parent_output);
        if (!(current_gain > min_gain_shift)) {  // also skips a NaN gain
          continue;
        }
        found_split = true;
        if (current_gain > best_gain) {
          best_left_count = left_count;
          best_sum_left_gradient = sum_left_gradient;
          best_sum_left_hessian = sum_left_hessian;
          best_threshold = i;
          best_gain = current_gain;
          best_dir = dir;
        }
      }
    }
  }

  is_splittable_ = found_split;
  // best_threshold stays -1 if no candidate's gain beat kMinScore (e.g. NaN gains from
  // non-finite gradients): there is no split to emit, and best_threshold + offset would
  // index the category tables out of range
  if (is_splittable_ && best_threshold >= 0) {
    // the constraint only matters with USE_MC, which is also what initialised the cumulative constraints: without
    // it the advanced constraints read their empty cumulative arrays (monotone_constraints_method=advanced with no
    // monotone constraint segfaulted on the first categorical split)
    const BasicConstraint left_constraint = USE_MC ? constraints->LeftToBasicConstraint() : BasicConstraint();
    const BasicConstraint right_constraint = USE_MC ? constraints->RightToBasicConstraint() : BasicConstraint();
    output->left_output = CalculateSplittedLeafOutput<USE_MC, USE_L1, USE_MAX_OUTPUT, USE_SMOOTHING>(
        best_sum_left_gradient, best_sum_left_hessian,
        lambda_l1, l2, max_delta_step,
        left_constraint, path_smooth, best_left_count, parent_output);
    output->left_count = best_left_count;
    output->left_sum_gradient = best_sum_left_gradient;
    output->left_sum_hessian = best_sum_left_hessian - kEpsilon;
    output->right_output = CalculateSplittedLeafOutput<USE_MC, USE_L1, USE_MAX_OUTPUT, USE_SMOOTHING>(
        sum_gradient - best_sum_left_gradient,
        sum_hessian - best_sum_left_hessian, lambda_l1, l2,
        max_delta_step, right_constraint, path_smooth,
        num_data - best_left_count, parent_output);
    output->right_count = num_data - best_left_count;
    output->right_sum_gradient = sum_gradient - best_sum_left_gradient;
    output->right_sum_hessian =
        sum_hessian - best_sum_left_hessian - kEpsilon;
    output->gain = best_gain - min_gain_shift;
    WriteCategoricalThresholds(use_onehot, use_random_search, best_threshold, best_dir,
                               used_bin, offset, scratch, output);
    output->monotone_type = 0;
  }
}

}  // namespace Falcata
