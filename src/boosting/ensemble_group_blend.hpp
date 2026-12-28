/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_BOOSTING_ENSEMBLE_GROUP_BLEND_HPP_
#define FALCATA_SRC_BOOSTING_ENSEMBLE_GROUP_BLEND_HPP_

#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "ensemble_selector.hpp"

namespace Falcata {
namespace detail {

/*! \brief Weighted moments of ``n_cols`` columns; merged in a fixed order so results do not depend on threads. */
struct BlendMoments {
  double weight = 0.0;
  std::vector<double> mean;
  std::vector<double> m2;
  std::vector<double> max_abs;

  explicit BlendMoments(size_t n_cols) : mean(n_cols, 0.0), m2(n_cols, 0.0), max_abs(n_cols, 0.0) {}

  void Merge(const BlendMoments& other) {
    if (other.weight <= 0.0) return;
    if (weight <= 0.0) {
      *this = other;
      return;
    }
    const double total = weight + other.weight;
    const bool heavier = weight >= other.weight;  // move the mean of the heavier side, which loses fewer digits
    const double frac = (heavier ? other.weight : weight) / total;
    const double pair_weight = (heavier ? weight : other.weight) * frac;
    for (size_t j = 0; j < mean.size(); ++j) {
      const double delta = other.mean[j] - mean[j];
      mean[j] = heavier ? mean[j] + delta * frac : other.mean[j] - delta * frac;
      m2[j] += other.m2[j] + delta * delta * pair_weight;
      max_abs[j] = std::max(max_abs[j], other.max_abs[j]);
    }
    weight = total;
  }
};

/*!
 * \brief Moments of a few thousand rows, visited twice: around the first row to get the mean, then around the mean.
 *        The second visit keeps the variance exact when the first row is an outlier with little weight.
 */
struct BlendChunkSums {
  double weight = 0.0;
  bool centered = false;
  std::vector<double> ref, sd, sdd, max_abs;

  explicit BlendChunkSums(size_t n_cols) : ref(n_cols), sd(n_cols), sdd(n_cols), max_abs(n_cols) {}

  void StartFirstVisit() {
    weight = 0.0;
    centered = false;
  }

  void StartSecondVisit() {
    if (weight > 0.0) {
      for (size_t j = 0; j < ref.size(); ++j) ref[j] += sd[j] / weight;
    }
    weight = 0.0;
    centered = true;
  }

  void Add(const double* v, double w) {
    const size_t n = ref.size();
    if (weight <= 0.0) {
      if (!centered) std::copy(v, v + n, ref.begin());
      std::fill(sd.begin(), sd.end(), 0.0);
      std::fill(sdd.begin(), sdd.end(), 0.0);
      std::fill(max_abs.begin(), max_abs.end(), 0.0);
    }
    weight += w;
    const double* r = ref.data();
    double* s1 = sd.data();
    double* s2 = sdd.data();
    double* mx = max_abs.data();
#ifndef _MSC_VER  // MSVC accepts omp simd only with -openmp:experimental
    #pragma omp simd
#endif
    for (size_t j = 0; j < n; ++j) {
      const double d = v[j] - r[j];
      const double wd = w * d;
      const double a = std::fabs(v[j]);
      s1[j] += wd;
      s2[j] += wd * d;
      mx[j] = a > mx[j] ? a : mx[j];
    }
  }

  void Finish(BlendMoments* out) const {
    out->weight = weight;
    if (weight <= 0.0) return;
    for (size_t j = 0; j < ref.size(); ++j) {
      const double shift = sd[j] / weight;
      out->mean[j] = ref[j] + shift;
      const double m2 = sdd[j] - sd[j] * shift;
      out->m2[j] = m2 < 0.0 ? 0.0 : m2;  // keeps NaN from an overflow, which the caller reports
      out->max_abs[j] = max_abs[j];
    }
  }
};

/*! \brief Rows per chunk: small enough for the second visit to find the rows in cache. */
constexpr int64_t kBlendChunkRows = 2048;

/*!
 * \brief Moments of ``n_cols`` derived columns in ``n_slots`` row subsets.
 *
 * ``visit(row, emit)`` calls ``emit(slot, values)`` for every subset that contains the row. Rows with zero
 * weight are skipped. The blocks depend on ``n_rows`` only, so the result is the same for any thread count,
 * and a subset's moments never depend on rows outside it.
 */
template <typename RowWeight, typename MakeVisitor>
std::vector<BlendMoments> ComputeBlendMoments(int64_t n_rows, const RowWeight& row_weight, int n_slots,
                                              size_t n_cols, int nthreads, const MakeVisitor& make_visitor) {
  const int64_t block = std::max<int64_t>(2 * kBlendChunkRows, (n_rows + 63) / 64);
  const int n_blocks = static_cast<int>((n_rows + block - 1) / block);
  std::vector<std::vector<BlendMoments>> parts(static_cast<size_t>(n_blocks));
  OMP_INIT_EX();
  #pragma omp parallel num_threads(std::max(1, std::min(nthreads, n_blocks)))
  {
    std::vector<BlendChunkSums> sums;
    auto visitor = make_visitor();
    BlendMoments chunk_moments(n_cols);
    #pragma omp for schedule(static)
    for (int b = 0; b < n_blocks; ++b) {
      OMP_LOOP_EX_BEGIN();
      if (sums.empty()) sums.assign(static_cast<size_t>(n_slots), BlendChunkSums(n_cols));
      auto& part = parts[static_cast<size_t>(b)];
      part.assign(static_cast<size_t>(n_slots), BlendMoments(n_cols));
      const int64_t block_end = std::min(n_rows, (b + 1) * block);
      for (int64_t begin = b * block; begin < block_end; begin += kBlendChunkRows) {
        const int64_t end = std::min(block_end, begin + kBlendChunkRows);
        for (int visit = 0; visit < 2; ++visit) {
          for (auto& s : sums) {
            if (visit == 0) {
              s.StartFirstVisit();
            } else {
              s.StartSecondVisit();
            }
          }
          for (int64_t i = begin; i < end; ++i) {
            const double w = row_weight(i);
            if (w <= 0.0) continue;
            visitor(i, [&](int slot, const double* v) { sums[static_cast<size_t>(slot)].Add(v, w); });
          }
        }
        for (int s = 0; s < n_slots; ++s) {
          sums[static_cast<size_t>(s)].Finish(&chunk_moments);
          part[static_cast<size_t>(s)].Merge(chunk_moments);
        }
      }
      OMP_LOOP_EX_END();
    }
  }
  OMP_THROW_EX();
  std::vector<BlendMoments> out(static_cast<size_t>(n_slots), BlendMoments(n_cols));
  for (const auto& part : parts) {
    for (int s = 0; s < n_slots; ++s) out[static_cast<size_t>(s)].Merge(part[static_cast<size_t>(s)]);
  }
  return out;
}

}  // namespace detail

/*!
 * \brief Fixed two-level blend: average the members of each group, then the groups. See
 *        ``FLC_EnsembleFitGroupBalancedBlend`` for the contract.
 */
inline void FitGroupBalancedBlend(const double* X, const double* y, const double* sample_weight,
                                  const uint8_t* fold_ids, int64_t n_rows, int n_candidates,
                                  const int* member_candidates, const int* member_groups,
                                  const double* member_weights, int num_members, const double* group_weights,
                                  int num_groups, bool standardize_members, bool standardize_groups,
                                  int num_threads, double* out_weights, double* out_intercept,
                                  double* out_oof_pred, double* out_oof_loss) {
  static const char* kName = "FLC_EnsembleFitGroupBalancedBlend";
  if (n_rows <= 0 || n_candidates <= 0 || num_members <= 0 || num_groups <= 0) {
    Log::Fatal("%s: n_rows (%" PRId64 "), n_candidates (%d), num_members (%d) and num_groups (%d) must be > 0",
               kName, n_rows, n_candidates, num_members, num_groups);
  }
  const size_t M = static_cast<size_t>(n_candidates);
  const size_t G = static_cast<size_t>(num_groups);

  // Mapping: every candidate appears exactly once; group -1 excludes it on purpose.
  std::vector<int> group_of(M, -2);
  std::vector<double> share(M, 0.0);
  std::vector<int> group_size(G, 0);
  std::vector<double> group_sum(G, 0.0);
  for (int m = 0; m < num_members; ++m) {
    const int c = member_candidates[m];
    const int g = member_groups[m];
    if (c < 0 || c >= n_candidates) {
      Log::Fatal("%s: member_candidates[%d]=%d is not a candidate in [0, %d)", kName, m, c, n_candidates);
    }
    if (g < -1 || g >= num_groups) {
      Log::Fatal("%s: member_groups[%d]=%d must be -1 (excluded) or in [0, %d)", kName, m, g, num_groups);
    }
    if (group_of[static_cast<size_t>(c)] != -2) {
      Log::Fatal("%s: candidate %d is listed more than once", kName, c);
    }
    group_of[static_cast<size_t>(c)] = g;
    const double mw = member_weights != nullptr ? member_weights[m] : 1.0;
    if (!std::isfinite(mw) || mw < 0.0) {
      Log::Fatal("%s: member_weights[%d] must be finite and >= 0", kName, m);
    }
    if (g < 0) continue;
    share[static_cast<size_t>(c)] = mw;
    group_sum[static_cast<size_t>(g)] += mw;
    ++group_size[static_cast<size_t>(g)];
  }
  for (size_t j = 0; j < M; ++j) {
    if (group_of[j] == -2) {
      Log::Fatal("%s: candidate %d has no group; assign it or exclude it with group -1", kName, static_cast<int>(j));
    }
  }
  std::vector<double> mass(G, 1.0);
  double mass_sum = 0.0;
  for (size_t g = 0; g < G; ++g) {
    if (group_size[g] == 0) Log::Fatal("%s: group %d has no members", kName, static_cast<int>(g));
    if (group_weights != nullptr) mass[g] = group_weights[g];
    if (!std::isfinite(mass[g]) || mass[g] < 0.0) {
      Log::Fatal("%s: group_weights[%d] must be finite and >= 0", kName, static_cast<int>(g));
    }
    if (mass[g] > 0.0 && !(group_sum[g] > 0.0 && std::isfinite(group_sum[g]))) {
      Log::Fatal("%s: the member weights of group %d must have a finite sum > 0", kName, static_cast<int>(g));
    }
    mass_sum += mass[g];
  }
  if (!(mass_sum > 0.0) || !std::isfinite(mass_sum)) {
    Log::Fatal("%s: group_weights must have a finite sum > 0", kName);
  }

  const int nthreads = detail::EffectiveSelectorThreads(num_threads);
  detail::ValidateSelectorInputs(X, y, sample_weight, n_rows, M, nthreads, kName);
  double max_weight = 1.0;
  if (sample_weight != nullptr) {
    double sum_weight = 0.0;
    max_weight = 0.0;
    for (int64_t i = 0; i < n_rows; ++i) {
      sum_weight += sample_weight[i];
      max_weight = std::max(max_weight, sample_weight[i]);
    }
    if (!std::isfinite(sum_weight)) Log::Fatal("%s: sum of sample weights must be finite", kName);
  }
  // Moments use the weights as they are, so that a held-out weight cannot affect the training side.
  const auto row_weight = [&](int64_t i) { return sample_weight != nullptr ? sample_weight[i] : 1.0; };

  // Compact list of the candidates that carry mass, ordered by group. The rest get weight 0 and no moments.
  std::vector<size_t> col, col_group, group_begin(1, 0), group_id;
  std::vector<double> col_share;
  std::vector<std::vector<size_t>> group_cols(G);
  for (size_t j = 0; j < M; ++j) {
    if (group_of[j] >= 0 && share[j] > 0.0) group_cols[static_cast<size_t>(group_of[j])].push_back(j);
  }
  for (size_t g = 0; g < G; ++g) {
    if (mass[g] <= 0.0) continue;
    for (const size_t j : group_cols[g]) {
      col.push_back(j);
      col_group.push_back(group_id.size());
      col_share.push_back(share[j] / group_sum[g]);
    }
    group_id.push_back(g);
    group_begin.push_back(col.size());
  }
  const size_t C = col.size();
  const size_t A = group_id.size();

  // Split 0 is the deployment fit on all rows; split s >= 1 leaves out one fold.
  std::vector<int> fold_slot(256, 0);
  std::vector<int> slot_fold;
  if (fold_ids != nullptr) {
    std::vector<uint8_t> seen(256, 0);
    for (int64_t i = 0; i < n_rows; ++i) seen[fold_ids[i]] = 1;
    for (int f = 0; f < 256; ++f) {
      if (!seen[static_cast<size_t>(f)]) continue;
      fold_slot[static_cast<size_t>(f)] = static_cast<int>(slot_fold.size());
      slot_fold.push_back(f);
    }
  } else {
    slot_fold.push_back(-1);
  }
  const int n_folds = static_cast<int>(slot_fold.size());
  const int n_splits = fold_ids != nullptr ? n_folds + 1 : 1;
  const auto row_fold = [&](int64_t i) {
    return fold_ids != nullptr ? fold_slot[fold_ids[i]] : 0;
  };
  if (fold_ids != nullptr) {
    std::vector<double> fold_weight(static_cast<size_t>(n_folds), 0.0);
    for (int64_t i = 0; i < n_rows; ++i) {
      fold_weight[static_cast<size_t>(row_fold(i))] += row_weight(i);
    }
    for (int f = 0; f < n_folds; ++f) {
      double train = 0.0;
      for (int o = 0; o < n_folds; ++o) {
        if (o != f) train += fold_weight[static_cast<size_t>(o)];
      }
      if (!(train > 0.0)) {
        Log::Fatal("%s: fold %d has no training rows with positive weight", kName, slot_fold[static_cast<size_t>(f)]);
      }
    }
  }
  const auto split_moments = [&](const std::vector<detail::BlendMoments>& by_fold, size_t n_cols) {
    std::vector<detail::BlendMoments> out(static_cast<size_t>(n_splits), detail::BlendMoments(n_cols));
    for (int s = 0; s < n_splits; ++s) {
      for (int f = 0; f < n_folds; ++f) {
        if (f != s - 1) out[static_cast<size_t>(s)].Merge(by_fold[static_cast<size_t>(f)]);
      }
    }
    return out;
  };
  const double kEps = std::numeric_limits<double>::epsilon();
  int n_constant = 0;
  // 1 / std, or 0 when the column is constant up to rounding on the rows of this split.
  const auto inverse_std = [&](double m2, double weight, double noise, double magnitude, int split) {
    const double sd = std::sqrt(m2 / weight);
    if (!std::isfinite(sd)) Log::Fatal("%s: predictions are too large to standardize", kName);
    if (sd <= noise) {
      // Below this size the squares underflow, so a varying column would look constant.
      if (magnitude > 0.0 && magnitude < 1e-140) Log::Fatal("%s: predictions are too small to standardize", kName);
      if (split == 0) ++n_constant;
      return 0.0;
    }
    const double inv = 1.0 / sd;
    if (!std::isfinite(inv)) Log::Fatal("%s: predictions are too small to standardize", kName);
    return inv;
  };

  // Within-group step of split s: u_g = sum_c coef[s][c] * (x_c - center[s][c]).
  const size_t S = static_cast<size_t>(n_splits);
  std::vector<std::vector<double>> coef(S, col_share);
  std::vector<std::vector<double>> center(S, std::vector<double>(C, 0.0));
  // Upper bound of |terms| in u_g, the scale of its rounding noise.
  std::vector<std::vector<double>> term_scale(S, std::vector<double>(A, 0.0));
  if (standardize_members || standardize_groups) {
    const auto by_fold = detail::ComputeBlendMoments(n_rows, row_weight, n_folds, C, nthreads, [&]() {
      return [&, v = std::vector<double>(C)](int64_t i, const auto& emit) mutable {
        const double* row = X + static_cast<size_t>(i) * M;
        for (size_t c = 0; c < C; ++c) v[c] = row[col[c]];
        emit(row_fold(i), v.data());
      };
    });
    const auto moments = split_moments(by_fold, C);
    for (size_t s = 0; s < S; ++s) {
      for (size_t c = 0; c < C; ++c) {
        if (standardize_members) {
          coef[s][c] *= inverse_std(moments[s].m2[c], moments[s].weight, 8.0 * kEps * moments[s].max_abs[c],
                                    moments[s].max_abs[c], static_cast<int>(s));
          center[s][c] = moments[s].mean[c];
        }
        term_scale[s][col_group[c]] += std::fabs(coef[s][c]) * moments[s].max_abs[c];
      }
    }
  }

  // Between-group step: z_g = (u_g - group_mean) * group_scale.
  std::vector<std::vector<double>> group_mean(S, std::vector<double>(A, 0.0));
  std::vector<std::vector<double>> group_scale(S, std::vector<double>(A, 1.0));
  if (standardize_groups) {
    const auto group_row = [&](const double* row, size_t s, double* u) {
      const double* a = coef[s].data();
      const double* m = center[s].data();
      for (size_t g = 0; g < A; ++g) {
        double acc = 0.0;
        for (size_t c = group_begin[g]; c < group_begin[g + 1]; ++c) acc += a[c] * (row[col[c]] - m[c]);
        u[g] = acc;
      }
    };
    std::vector<detail::BlendMoments> moments;
    if (!standardize_members) {
      // Raw group means are the same in every split, so one pass per fold is enough.
      moments = split_moments(
          detail::ComputeBlendMoments(n_rows, row_weight, n_folds, A, nthreads, [&]() {
            return [&, u = std::vector<double>(A)](int64_t i, const auto& emit) mutable {
              group_row(X + static_cast<size_t>(i) * M, 0, u.data());
              emit(row_fold(i), u.data());
            };
          }), A);
    } else {
      moments = detail::ComputeBlendMoments(n_rows, row_weight, n_splits, A, nthreads, [&]() {
        return [&, u = std::vector<double>(A)](int64_t i, const auto& emit) mutable {
          const int skip = fold_ids != nullptr ? row_fold(i) + 1 : -1;
          for (int s = 0; s < n_splits; ++s) {
            if (s == skip) continue;
            group_row(X + static_cast<size_t>(i) * M, static_cast<size_t>(s), u.data());
            emit(s, u.data());
          }
        };
      });
    }
    for (size_t s = 0; s < S; ++s) {
      for (size_t g = 0; g < A; ++g) {
        // Raw members: rounding of the terms. Standardized members are centered, have a spread of 1 and shares that
        // sum to 1: rounding of a sum over one chunk, plus that of the chunk means, which grows with the offset.
        const double terms = static_cast<double>(group_begin[g + 1] - group_begin[g]) + 7.0;
        const double noise =
            standardize_members
                ? kEps * (terms + static_cast<double>(detail::kBlendChunkRows) + 4.0 * term_scale[s][g])
                : kEps * terms * term_scale[s][g];
        group_mean[s][g] = moments[s].mean[g];
        group_scale[s][g] = inverse_std(moments[s].m2[g], moments[s].weight, noise, term_scale[s][g],
                                        static_cast<int>(s));
      }
    }
  }

  // Flatten to one weight per candidate and one bias per split. Nothing is rescaled after this point.
  std::vector<std::vector<double>> flat(S, std::vector<double>(C, 0.0));
  std::vector<double> bias(S, 0.0);
  for (size_t s = 0; s < S; ++s) {
    for (size_t g = 0; g < A; ++g) {
      const double scale = mass[group_id[g]] / mass_sum * group_scale[s][g];
      double offset = group_mean[s][g];
      for (size_t c = group_begin[g]; c < group_begin[g + 1]; ++c) {
        flat[s][c] = scale * coef[s][c];
        offset += coef[s][c] * center[s][c];
        if (!std::isfinite(flat[s][c])) Log::Fatal("%s: a flattened weight is not finite", kName);
      }
      bias[s] -= scale * offset;
    }
    bias[s] += 0.0;  // no negative zero
    if (!std::isfinite(bias[s])) Log::Fatal("%s: the flattened intercept is not finite", kName);
  }
  if (n_constant > 0) {
    Log::Warning("%s: %d constant column(s) or group mean(s) cannot be standardized and contribute 0; "
                 "their mass is not given to the others", kName, n_constant);
  }

  if (out_oof_pred != nullptr || (out_oof_loss != nullptr && y != nullptr)) {
    const int64_t block = std::max<int64_t>(4096, (n_rows + 63) / 64);
    const int n_blocks = static_cast<int>((n_rows + block - 1) / block);
    std::vector<double> loss(static_cast<size_t>(n_blocks), 0.0), weight(static_cast<size_t>(n_blocks), 0.0);
    #pragma omp parallel for num_threads(std::max(1, std::min(nthreads, n_blocks))) schedule(static)
    for (int b = 0; b < n_blocks; ++b) {
      const int64_t end = std::min(n_rows, (b + 1) * block);
      double sum_loss = 0.0, sum_weight = 0.0;
      for (int64_t i = b * block; i < end; ++i) {
        const size_t s = fold_ids != nullptr ? static_cast<size_t>(row_fold(i)) + 1 : 0;
        const double* row = X + static_cast<size_t>(i) * M;
        const double* w = flat[s].data();
        double acc = bias[s];
        for (size_t c = 0; c < C; ++c) acc += row[col[c]] * w[c];
        if (out_oof_pred != nullptr) out_oof_pred[i] = acc;
        if (y != nullptr) {
          const double wi = row_weight(i) / max_weight;  // relative weights suffice and cannot overflow
          const double diff = acc - y[i];
          if (wi > 0.0) sum_loss += wi * diff * diff;
          sum_weight += wi;
        }
      }
      loss[static_cast<size_t>(b)] = sum_loss;
      weight[static_cast<size_t>(b)] = sum_weight;
    }
    if (out_oof_loss != nullptr && y != nullptr) {
      double sum_loss = 0.0, sum_weight = 0.0;
      for (int b = 0; b < n_blocks; ++b) {
        sum_loss += loss[static_cast<size_t>(b)];
        sum_weight += weight[static_cast<size_t>(b)];
      }
      *out_oof_loss = std::sqrt(sum_loss / sum_weight);
    }
  }
  if (out_oof_loss != nullptr && y == nullptr) *out_oof_loss = std::numeric_limits<double>::quiet_NaN();

  std::fill(out_weights, out_weights + M, 0.0);
  for (size_t c = 0; c < C; ++c) out_weights[col[c]] = flat[0][c];
  *out_intercept = bias[0];
}

}  // namespace Falcata

#endif  // FALCATA_SRC_BOOSTING_ENSEMBLE_GROUP_BLEND_HPP_
