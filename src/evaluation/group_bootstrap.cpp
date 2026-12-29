/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "group_bootstrap.hpp"

#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

#include "../metal/specialized_device.hpp"
#include "../metric/pooled_pearson.hpp"

#if defined(__GNUC__) || defined(__clang__)
#define FLC_BOOTSTRAP_PREFETCH(p) __builtin_prefetch(p)
#else
#define FLC_BOOTSTRAP_PREFETCH(p)
#endif

namespace Falcata {
namespace group_bootstrap {
namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

/*! \brief Rows with a positive weight, ordered by group. Groups are numbered by ascending id. */
struct Grouping {
  std::vector<int32_t> rows;   // empty: rows are already in order
  std::vector<int32_t> begin;  // [num_groups + 1]
  int32_t num_groups() const { return static_cast<int32_t>(begin.size()) - 1; }
  int32_t row(int32_t i) const { return rows.empty() ? i : rows[i]; }
};

std::vector<int32_t> GroupCodes(const int64_t* group, int32_t num_rows, [[maybe_unused]] int threads,
                                int32_t* num_groups) {
  const auto range = std::minmax_element(group, group + num_rows);
  const int64_t lo = *range.first, hi = *range.second;
  std::vector<int32_t> codes(num_rows);
  // unsigned, because hi - lo may exceed int64
  const uint64_t base = static_cast<uint64_t>(lo), span = static_cast<uint64_t>(hi) - base;
  if (span < 4 * static_cast<uint64_t>(num_rows)) {
    std::vector<int32_t> code_of(static_cast<size_t>(span) + 1, 0);
    for (int32_t i = 0; i < num_rows; ++i) {
      code_of[static_cast<uint64_t>(group[i]) - base] = 1;
    }
    int32_t next = 0;
    for (auto& code : code_of) {
      const int32_t present = code;
      code = next;
      next += present;
    }
    *num_groups = next;
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int32_t i = 0; i < num_rows; ++i) {
      codes[i] = code_of[static_cast<uint64_t>(group[i]) - base];
    }
    return codes;
  }
  std::vector<int64_t> ids(group, group + num_rows);
  std::sort(ids.begin(), ids.end());
  ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
  *num_groups = static_cast<int32_t>(ids.size());
#pragma omp parallel for num_threads(threads) schedule(static)
  for (int32_t i = 0; i < num_rows; ++i) {
    codes[i] = static_cast<int32_t>(std::lower_bound(ids.begin(), ids.end(), group[i]) - ids.begin());
  }
  return codes;
}

Grouping GroupRows(const int64_t* group, int32_t num_rows, int threads) {
  Grouping out;
  if (group == nullptr) {
    out.begin.resize(static_cast<size_t>(num_rows) + 1);
    std::iota(out.begin.begin(), out.begin.end(), 0);
    return out;
  }
  int32_t num_groups = 0;
  const std::vector<int32_t> codes = GroupCodes(group, num_rows, threads, &num_groups);
  out.begin.assign(static_cast<size_t>(num_groups) + 1, 0);
  bool ordered = true;
  for (int32_t i = 0; i < num_rows; ++i) {
    ++out.begin[codes[i] + 1];
    ordered = ordered && (i == 0 || codes[i - 1] <= codes[i]);
  }
  std::partial_sum(out.begin.begin(), out.begin.end(), out.begin.begin());
  if (!ordered) {
    std::vector<int32_t> next(out.begin.begin(), out.begin.end() - 1);
    out.rows.resize(num_rows);
    for (int32_t i = 0; i < num_rows; ++i) {
      out.rows[next[codes[i]]++] = i;
    }
  }
  return out;
}

/*! \brief Multiplier (a power of two) after subtracting shift. */
struct Column {
  double shift, scale;
  double operator()(double value) const { return (value - shift) * scale; }
};

/*!
 * \brief Units that keep the moments away from overflow, underflow and cancellation. RMSE uses the errors as columns A
 * and B and has no label column.
 */
struct Columns {
  double weight_scale;
  Column y, a, b;
};

struct Range {
  double lo = std::numeric_limits<double>::infinity(), hi = -std::numeric_limits<double>::infinity();
  void Add(double value) {
    lo = std::min(lo, value);
    hi = std::max(hi, value);
  }
  void Add(const Range& other) {
    lo = std::min(lo, other.lo);
    hi = std::max(hi, other.hi);
  }
  Column Shifted() const {
    const double shift = pooled_pearson::ExactShift(lo, hi);
    return {shift, pooled_pearson::UnitScale(std::max(std::fabs(lo - shift), std::fabs(hi - shift)))};
  }
  Column Unshifted() const { return {0.0, pooled_pearson::UnitScale(std::max(std::fabs(lo), std::fabs(hi)))}; }
};

/*! \brief Validates the rows that count (those with a positive weight) and finds the units. */
Columns CheckInput(const Input& in, bool rmse, [[maybe_unused]] int threads) {
  struct Extremes {
    Range w, y, a, b;
    int64_t bad_weight = 0, bad_value = 0;
  } all;
  // OpenMP 2.0 (MSVC) has no max reduction
#pragma omp parallel num_threads(threads)
  {
    Extremes mine;
#pragma omp for schedule(static) nowait
    for (int32_t i = 0; i < in.num_rows; ++i) {
      const double w = in.weight == nullptr ? 1.0 : in.weight[i];
      if (!std::isfinite(w) || w < 0.0) {
        ++mine.bad_weight;
      } else if (w > 0.0) {
        const double y = in.label[i], base = rmse ? y : 0.0, a = in.pred_a[i] - base, b = in.pred_b[i] - base;
        if (!std::isfinite(y) || !std::isfinite(a) || !std::isfinite(b)) {
          ++mine.bad_value;
        } else {
          mine.w.Add(w);
          mine.y.Add(y);
          mine.a.Add(a);
          mine.b.Add(b);
        }
      }
    }
#pragma omp critical
    {
      all.w.Add(mine.w);
      all.y.Add(mine.y);
      all.a.Add(mine.a);
      all.b.Add(mine.b);
      all.bad_weight += mine.bad_weight;
      all.bad_value += mine.bad_value;
    }
  }
  if (all.bad_weight > 0) {
    Log::Fatal("Paired group bootstrap: %lld weights are negative or not finite", static_cast<long long>(all.bad_weight));  // NOLINT(runtime/int)
  }
  if (all.bad_value > 0) {
    Log::Fatal("Paired group bootstrap: %lld rows with a positive weight have a label, prediction or error that is not "
               "finite", static_cast<long long>(all.bad_value));  // NOLINT(runtime/int)
  }
  if (!(all.w.hi > 0.0)) {
    Log::Fatal("Paired group bootstrap: every row has weight zero");
  }
  const double weight_scale = pooled_pearson::UnitScale(all.w.hi);
  if (!(all.w.lo * weight_scale > 0.0)) {
    Log::Fatal("Paired group bootstrap: the weights %g and %g are too far apart", all.w.lo, all.w.hi);
  }
  return rmse ? Columns{weight_scale, {0.0, 1.0}, all.a.Unshifted(), all.b.Unshifted()}
              : Columns{weight_scale, all.y.Shifted(), all.a.Shifted(), all.b.Shifted()};
}

/*! \brief Calls visit(row, scaled weight) for the rows of a group that have weight. */
template <typename VISIT>
void ForEachRow(const Input& in, const Grouping& grouping, const Columns& columns, int32_t g, const VISIT& visit) {
  for (int32_t i = grouping.begin[g]; i < grouping.begin[g + 1]; ++i) {
    const int32_t row = grouping.row(i);
    const double w = in.weight == nullptr ? 1.0 : in.weight[row];
    if (w > 0.0) {
      visit(row, w * columns.weight_scale);
    }
  }
}

void Summarize(const Input& in, const Grouping& grouping, const Columns& columns, int32_t g, ErrorGroup* out) {
  ErrorGroup s{0.0, 0.0, 0.0};
  ForEachRow(in, grouping, columns, g, [&](int32_t row, double w) {
    const double a = columns.a(in.pred_a[row] - in.label[row]), b = columns.b(in.pred_b[row] - in.label[row]);
    s.w += w;
    s.a += w * a * a;
    s.b += w * b * b;
  });
  *out = s;
}

void Summarize(const Input& in, const Grouping& grouping, const Columns& columns, int32_t g, MomentGroup* out) {
  MomentGroup s{};
  bool any = false;
  double y0 = 0.0, a0 = 0.0, b0 = 0.0, dy = 0.0, da = 0.0, db = 0.0;
  // means relative to the first row, so that a constant column is reproduced exactly
  ForEachRow(in, grouping, columns, g, [&](int32_t row, double w) {
    const double y = columns.y(in.label[row]), a = columns.a(in.pred_a[row]), b = columns.b(in.pred_b[row]);
    if (!any) {
      any = true;
      y0 = y;
      a0 = a;
      b0 = b;
    }
    s.w += w;
    dy += w * (y - y0);
    da += w * (a - a0);
    db += w * (b - b0);
  });
  if (any) {
    s.y = y0 + dy / s.w;
    s.a = a0 + da / s.w;
    s.b = b0 + db / s.w;
    double ry = 0.0, ra = 0.0, rb = 0.0;
    ForEachRow(in, grouping, columns, g, [&](int32_t row, double w) {
      const double ey = columns.y(in.label[row]) - s.y, ea = columns.a(in.pred_a[row]) - s.a,
                   eb = columns.b(in.pred_b[row]) - s.b;
      s.yy += w * ey * ey;
      s.aa += w * ea * ea;
      s.bb += w * eb * eb;
      s.ya += w * ey * ea;
      s.yb += w * ey * eb;
      ry += w * ey;
      ra += w * ea;
      rb += w * eb;
    });
    // the means are rounded, so take the moments about the true ones
    s.yy = std::max(0.0, pooled_pearson::CenteredSum(s.w, ry, ry, s.yy));
    s.aa = std::max(0.0, pooled_pearson::CenteredSum(s.w, ra, ra, s.aa));
    s.bb = std::max(0.0, pooled_pearson::CenteredSum(s.w, rb, rb, s.bb));
    s.ya = pooled_pearson::CenteredSum(s.w, ry, ra, s.ya);
    s.yb = pooled_pearson::CenteredSum(s.w, ry, rb, s.yb);
  }
  *out = s;
}

template <typename GROUP>
std::vector<GROUP> SummarizeGroups(const Input& in, const Grouping& grouping, const Columns& columns,
                                   [[maybe_unused]] int threads) {
  const int32_t num_groups = grouping.num_groups();
  std::vector<GROUP> groups(num_groups);
#pragma omp parallel for num_threads(threads) schedule(dynamic, 4096)
  for (int32_t g = 0; g < num_groups; ++g) {
    Summarize(in, grouping, columns, g, &groups[g]);
  }
  return groups;
}

template <typename GROUP>
class DrawSummerCPU : public DrawSummer<GROUP> {
 public:
  DrawSummerCPU(const std::vector<GROUP>& groups, uint64_t seed, int threads)
      : groups_(groups), seed_(seed), threads_(threads) {}

  void Sum(const std::vector<int32_t>& ids, const std::vector<Centers>& centers, double* sums) override {
    const int32_t num_groups = static_cast<int32_t>(groups_.size()), count = static_cast<int32_t>(ids.size());
#pragma omp parallel for num_threads(threads_) schedule(dynamic)
    for (int32_t k = 0; k < count; ++k) {
      const uint64_t key = ReplicateKey(seed_, ids[k]);
      const Centers center = centers[k];
      double total[GROUP::kNumSums] = {};
      int32_t drawn[kBatch];
      for (int32_t begin = 0; begin < num_groups;) {
        const int32_t size = std::min(kBatch, num_groups - begin);
        for (int32_t i = 0; i < size; ++i) {
          drawn[i] = DrawGroup(key, begin + i, num_groups);
          FLC_BOOTSTRAP_PREFETCH(&groups_[drawn[i]]);
          FLC_BOOTSTRAP_PREFETCH(reinterpret_cast<const char*>(&groups_[drawn[i]] + 1) - 1);
        }
        for (int32_t i = 0; i < size; ++i) {
          groups_[drawn[i]].AddTo(center, total);
        }
        begin += size;
      }
      std::copy(total, total + GROUP::kNumSums, sums + static_cast<size_t>(k) * GROUP::kNumSums);
    }
  }

 private:
  static constexpr int32_t kBatch = 64;
  const std::vector<GROUP>& groups_;
  const uint64_t seed_;
  const int threads_;
};

enum class Status : uint8_t { kValid, kZeroWeight, kConstantLabel, kConstantPrediction };

struct Scores {
  Status status = Status::kValid;
  double a = kNaN, b = kNaN;
};

bool WellCentered(const double* s) {
  return pooled_pearson::WellCentered(s[kW], s[kY], s[kYY]) && pooled_pearson::WellCentered(s[kW], s[kA], s[kAA]) &&
         pooled_pearson::WellCentered(s[kW], s[kB], s[kBB]);
}

Scores CorrelationsFromSums(const double* s) {
  const double yy = pooled_pearson::CenteredSum(s[kW], s[kY], s[kY], s[kYY]);
  const double aa = pooled_pearson::CenteredSum(s[kW], s[kA], s[kA], s[kAA]);
  const double bb = pooled_pearson::CenteredSum(s[kW], s[kB], s[kB], s[kBB]);
  Scores out;
  if (!(yy > 0.0)) {
    out.status = Status::kConstantLabel;
  } else if (!(aa > 0.0) || !(bb > 0.0)) {
    out.status = Status::kConstantPrediction;
  } else {
    out.a = pooled_pearson::Correlation(yy, aa, pooled_pearson::CenteredSum(s[kW], s[kY], s[kA], s[kYA]));
    out.b = pooled_pearson::Correlation(yy, bb, pooled_pearson::CenteredSum(s[kW], s[kY], s[kB], s[kYB]));
  }
  return out;
}

/*!
 * \brief Scores of every replicate from moments about one global centre, which suffices unless a replicate happens to
 * miss the groups that dominate the variance. Those few are summed again: first about one of their own values, which
 * makes a constant column show exactly zero moments, then about their own mean.
 */
std::vector<Scores> Score(DrawSummer<MomentGroup>* summer, const std::vector<MomentGroup>& groups,
                          const Centers& global, const Options& options) {
  constexpr int kSums = MomentGroup::kNumSums;
  const int32_t num_groups = static_cast<int32_t>(groups.size());
  std::vector<Scores> out(options.num_replicates);
  std::vector<int32_t> ids(options.num_replicates);
  std::iota(ids.begin(), ids.end(), 0);
  std::vector<Centers> centers(ids.size(), global);
  std::vector<double> sums(ids.size() * kSums);
  for (int pass = 0; !ids.empty(); ++pass) {
    summer->Sum(ids, centers, sums.data());
    std::vector<int32_t> again;
    std::vector<Centers> again_centers;
    for (size_t k = 0; k < ids.size(); ++k) {
      const double* s = sums.data() + k * kSums;
      const int32_t r = ids[k];
      if (!(s[kW] > 0.0)) {
        out[r].status = Status::kZeroWeight;
      } else if (pass == 1 && s[kYY] == 0.0) {
        out[r].status = Status::kConstantLabel;
      } else if (pass == 1 && (s[kAA] == 0.0 || s[kBB] == 0.0)) {
        out[r].status = Status::kConstantPrediction;
      } else if (pass == 2 || WellCentered(s)) {
        out[r] = CorrelationsFromSums(s);
      } else if (pass == 1) {
        again.push_back(r);
        again_centers.push_back(
            {centers[k].y + s[kY] / s[kW], centers[k].a + s[kA] / s[kW], centers[k].b + s[kB] / s[kW]});
      } else {
        const uint64_t key = ReplicateKey(options.seed, r);
        int32_t i = 0;
        while (!(groups[DrawGroup(key, i, num_groups)].w > 0.0)) {
          ++i;
        }
        const MomentGroup& first = groups[DrawGroup(key, i, num_groups)];
        again.push_back(r);
        again_centers.push_back({first.y, first.a, first.b});
      }
    }
    ids.swap(again);
    centers.swap(again_centers);
  }
  return out;
}

std::vector<Scores> Score(DrawSummer<ErrorGroup>* summer, const std::vector<ErrorGroup>&, const Centers& global,
                          const Options& options) {
  std::vector<Scores> out(options.num_replicates);
  std::vector<int32_t> ids(options.num_replicates);
  std::iota(ids.begin(), ids.end(), 0);
  std::vector<double> sums(ids.size() * ErrorGroup::kNumSums);
  summer->Sum(ids, std::vector<Centers>(ids.size(), global), sums.data());
  for (size_t r = 0; r < out.size(); ++r) {
    const double* s = sums.data() + r * ErrorGroup::kNumSums;
    if (s[0] > 0.0) {
      out[r].a = std::sqrt(s[1] / s[0]);
      out[r].b = std::sqrt(s[2] / s[0]);
    } else {
      out[r].status = Status::kZeroWeight;
    }
  }
  return out;
}

/*! \brief The scores on the data itself, every group counted once. */
Scores PointScores(const std::vector<ErrorGroup>& groups, Centers* global) {
  *global = {0.0, 0.0, 0.0};
  double s[ErrorGroup::kNumSums] = {};
  for (const auto& group : groups) {
    group.AddTo(*global, s);
  }
  Scores out;
  out.a = std::sqrt(s[1] / s[0]);
  out.b = std::sqrt(s[2] / s[0]);
  return out;
}

Scores PointScores(const std::vector<MomentGroup>& groups, Centers* global) {
  const auto first = std::find_if(groups.begin(), groups.end(), [](const MomentGroup& g) { return g.w > 0.0; });
  *global = {first->y, first->a, first->b};
  Scores out;
  for (int pass = 0; pass < 3; ++pass) {
    double s[MomentGroup::kNumSums] = {};
    for (const auto& group : groups) {
      group.AddTo(*global, s);
    }
    if (pass == 0) {
      if (s[kYY] == 0.0) {
        Log::Fatal("Paired group bootstrap: the Pearson correlation is undefined because the label is constant");
      }
      if (s[kAA] == 0.0 || s[kBB] == 0.0) {
        Log::Fatal("Paired group bootstrap: the Pearson correlation is undefined because prediction %s is constant",
                   s[kAA] == 0.0 ? "A" : "B");
      }
    } else {
      out = CorrelationsFromSums(s);
      if (WellCentered(s)) {
        break;
      }
    }
    *global = {global->y + s[kY] / s[kW], global->a + s[kA] / s[kW], global->b + s[kB] / s[kW]};
  }
  if (out.status != Status::kValid) {
    Log::Fatal("Paired group bootstrap: the Pearson correlation is undefined because the label or a prediction is "
               "constant up to rounding");
  }
  return out;
}

template <typename GROUP>
std::unique_ptr<DrawSummer<GROUP>> CreateDrawSummer(const std::vector<GROUP>& groups, const Options& options,
                                                    int threads) {
  [[maybe_unused]] SpecializedDevice device = ResolveSpecializedDevice(options.device_mode, "Paired group bootstrap");
#ifdef USE_METAL
  if (device == SpecializedDevice::kMetal) {
    const bool explicit_metal = (options.device_mode == static_cast<int>(SpecializedDevice::kMetal));
    if (explicit_metal ||
        ShouldUseMetalGroupBootstrap(static_cast<int32_t>(groups.size()), options.num_replicates)) {
      return CreateDrawSummerMetal(groups, options.seed, threads, explicit_metal);
    }
    device = SpecializedDevice::kCPU;
  }
#endif
#ifdef USE_CUDA
  if (device == SpecializedDevice::kCUDA) {
    return CreateDrawSummerCUDA(groups, options.seed, options.gpu_device_id);
  }
#endif
  return std::unique_ptr<DrawSummer<GROUP>>(new DrawSummerCPU<GROUP>(groups, options.seed, threads));
}

/*! \brief NaN when fewer than two replicates are valid. */
void Spread(const std::vector<Scores>& scores, double confidence_level, Result* result) {
  result->standard_error = result->lower = result->upper = kNaN;
  std::vector<double> diffs;
  diffs.reserve(scores.size());
  for (const auto& s : scores) {
    if (s.status == Status::kValid) {
      diffs.push_back(s.b - s.a);
    }
  }
  if (diffs.size() < 2) {
    return;
  }
  double largest = 0.0;
  for (const double d : diffs) {
    largest = std::max(largest, std::fabs(d));
  }
  const double scale = pooled_pearson::UnitScale(largest);
  for (double& d : diffs) {
    d *= scale;
  }
  const double count = static_cast<double>(diffs.size()), first = diffs[0];
  double shift = 0.0, squares = 0.0;
  for (const double d : diffs) {
    shift += d - first;
  }
  const double mean = first + shift / count;
  for (const double d : diffs) {
    squares += (d - mean) * (d - mean);
  }
  result->standard_error = std::sqrt(squares / (count - 1.0)) / scale;
  // Linear interpolation between order statistics (NumPy's default). Both ends count inwards by the same amount, so
  // swapping the predictions mirrors the interval exactly.
  std::sort(diffs.begin(), diffs.end());
  const double position = (count - 1.0) * (0.5 * (1.0 - confidence_level));
  const size_t k = std::min(static_cast<size_t>(position), diffs.size() - 2), last = diffs.size() - 1;
  const double fraction = position - static_cast<double>(k);
  result->lower = (diffs[k] + fraction * (diffs[k + 1] - diffs[k])) / scale;
  result->upper = (diffs[last - k] + fraction * (diffs[last - k - 1] - diffs[last - k])) / scale;
}

template <typename GROUP>
Result Run(const Input& input, const Options& options, int threads, double* replicate_scores) {
  const bool rmse = options.metric == Metric::kRMSE;
  const Columns columns = CheckInput(input, rmse, threads);
  const Grouping grouping = GroupRows(input.group, input.num_rows, threads);
  if (grouping.num_groups() < 2) {
    Log::Fatal("Paired group bootstrap needs at least 2 groups");
  }
  const std::vector<GROUP> groups = SummarizeGroups<GROUP>(input, grouping, columns, threads);
  Centers global;
  const Scores point = PointScores(groups, &global);
  std::vector<Scores> scores =
      Score(CreateDrawSummer(groups, options, threads).get(), groups, global, options);

  Result result{};
  // RMSE goes back to the units of the errors
  const double scale_a = rmse ? columns.a.scale : 1.0, scale_b = rmse ? columns.b.scale : 1.0;
  result.score_a = point.a / scale_a;
  result.score_b = point.b / scale_b;
  result.difference = result.score_b - result.score_a;
  result.num_groups = grouping.num_groups();
  result.num_zero_weight_groups =
      std::count_if(groups.begin(), groups.end(), [](const GROUP& g) { return !(g.w > 0.0); });
  for (size_t r = 0; r < scores.size(); ++r) {
    scores[r].a /= scale_a;
    scores[r].b /= scale_b;
    if (replicate_scores != nullptr) {
      replicate_scores[2 * r] = scores[r].a;
      replicate_scores[2 * r + 1] = scores[r].b;
    }
    switch (scores[r].status) {
      case Status::kValid: ++result.num_valid; break;
      case Status::kZeroWeight: ++result.num_zero_weight; break;
      case Status::kConstantLabel: ++result.num_constant_label; break;
      case Status::kConstantPrediction: ++result.num_constant_prediction; break;
    }
  }
  Spread(scores, options.confidence_level, &result);
  if (result.num_valid < options.num_replicates) {
    Log::Warning("Paired group bootstrap: %d of %d replicates have an undefined score and are left out",
                 static_cast<int>(options.num_replicates - result.num_valid), options.num_replicates);
  }
  return result;
}

}  // namespace

Result PairedGroupBootstrap(const Input& input, const Options& options, double* replicate_scores) {
  if (input.num_rows < 1) {
    Log::Fatal("Paired group bootstrap needs at least one row");
  }
  if (options.num_replicates < 1) {
    Log::Fatal("Paired group bootstrap: num_replicates must be positive, got %d", options.num_replicates);
  }
  if (!(options.confidence_level > 0.0 && options.confidence_level < 1.0)) {
    Log::Fatal("Paired group bootstrap: confidence_level must lie in (0, 1), got %g", options.confidence_level);
  }
  int threads = options.num_threads > 0 ? options.num_threads : OMP_NUM_THREADS();
  const int max_cap = OMP_GET_MAX_NUM_THREADS();
  if (max_cap > 0) {
    threads = std::min(threads, max_cap);
  }
  return options.metric == Metric::kRMSE ? Run<ErrorGroup>(input, options, threads, replicate_scores)
                                         : Run<MomentGroup>(input, options, threads, replicate_scores);
}

}  // namespace group_bootstrap
}  // namespace Falcata
