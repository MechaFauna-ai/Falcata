/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "worker_sample_check.hpp"

#include <Falcata/network.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include <Falcata/utils/feistel_permute.hpp>

namespace Falcata {

namespace worker_sample {

namespace {

// Features per exchange, so that the block of all machines stays far below the size limit of one message.
constexpr int kFeaturesPerExchange = 32768;
// Features named in the warning, and the limits of the names and of the text: the Python logger passes on 511 bytes.
constexpr size_t kMaxNamed = 8;
constexpr size_t kMaxNameLength = 48;
constexpr size_t kMaxTextLength = 470;
constexpr uint64_t kGoldenGamma = 0x9E3779B97F4A7C15ULL;

// Puts the values of the ascending ranks `ranks[begin, end)` at their places in sorted order within
// values[lo, hi): quickselect with branch-free partitions (the values are random, so branches would mispredict
// half of the time) and a three-way split, so that many equal values cost nothing extra.
void SelectRanks(double* values, int lo, int hi, const int* ranks, int begin, int end) {
  while (begin < end) {
    if (hi - lo <= 16) {
      for (int i = lo + 1; i < hi; ++i) {
        const double v = values[i];
        int j = i;
        for (; j > lo && values[j - 1] > v; --j) {
          values[j] = values[j - 1];
        }
        values[j] = v;
      }
      return;
    }
    const double x = values[lo];
    const double y = values[lo + (hi - lo) / 2];
    const double z = values[hi - 1];
    const double pivot = std::max(std::min(x, y), std::min(std::max(x, y), z));
    int below = lo;
    for (int i = lo; i < hi; ++i) {
      const double v = values[i];
      values[i] = values[below];
      values[below] = v;
      below += v < pivot ? 1 : 0;
    }
    int equal = below;
    for (int i = below; i < hi; ++i) {
      const double v = values[i];
      values[i] = values[equal];
      values[equal] = v;
      equal += v <= pivot ? 1 : 0;
    }
    const int left_end = static_cast<int>(std::lower_bound(ranks + begin, ranks + end, below) - ranks);
    const int right_begin = static_cast<int>(std::lower_bound(ranks + left_end, ranks + end, equal) - ranks);
    SelectRanks(values, lo, below, ranks, begin, left_end);
    lo = equal;
    begin = right_begin;
  }
}

// A distribution is described by kLevels quantiles, which puts its distribution function off by at most half a
// level; the distance between two such descriptions can exceed that of the samples by one level.
constexpr double kRounding = 1.0 / kLevels;

// ln(2 / level) of one contrast, at the level kFamilyLevel shared by all features, machines, both tests (values,
// missing) and both tries of a test (see Judged).
double LogInverseLevel(double num_tests) { return std::log(8.0 * num_tests / kFamilyLevel); }

// Margin of one machine's share or distribution against the average of the others': the Kolmogorov-Smirnov bound
// sqrt(ln(2 / level) * sum_of_squared_ranges / 2), the machine's own observations weighing 1 / effective and
// those of each of the others 1 / ((others) * effective). `weakest` is the smallest effective number among them.
double Margin(double weakest, int num_others, double log_inverse_level) {
  const double squared_ranges = (1.0 + 1.0 / num_others) / weakest;
  return std::sqrt(0.5 * log_inverse_level * squared_ranges);
}

struct Contrast {
  double distance = 0.0;
  int who = 0;
};

// Per record: the machine, and what the contrast needs. Machines with too little evidence are left out. If none of
// the others stands out and some have less than half the strongest effective count, it is tried once more with
// only those that have at least half of it.
template <typename Judge>
bool Judged(const std::vector<std::pair<int, const double*>>& machines, int effective_slot, double log_inverse_level,
            double rounding, Judge judge, SkewedFeature* out) {
  std::vector<std::pair<int, const double*>> kept;
  double strongest = 0.0;
  for (const auto& m : machines) {
    strongest = std::max(strongest, m.second[effective_slot]);
  }
  for (double keep_from : {kMinEffective, std::max(kMinEffective, 0.5 * strongest)}) {
    kept.clear();
    double weakest = strongest;
    for (const auto& m : machines) {
      if (m.second[effective_slot] >= keep_from) {
        kept.push_back(m);
        weakest = std::min(weakest, m.second[effective_slot]);
      }
    }
    if (kept.size() < 2) {
      return false;
    }
    const Contrast contrast = judge(kept);
    const double margin = Margin(weakest, static_cast<int>(kept.size()) - 1, log_inverse_level);
    if (contrast.distance >= kMinDistance && contrast.distance > margin + rounding) {
      out->distance = contrast.distance;
      out->machine = kept[contrast.who].first;
      return true;
    }
    if (weakest >= 0.5 * strongest) {
      return false;
    }
  }
  return false;
}

}  // namespace

void Summarize(const double* values, int num_values, size_t total_sample_size, uint64_t seed, double* record) {
  std::fill(record, record + kRecordDoubles, 0.0);
  const double total = std::max(static_cast<double>(total_sample_size), static_cast<double>(num_values));
  if (total <= 0.0) {
    return;
  }
  thread_local std::vector<double> picked;
  // Up to kMaxPoints different values, one from each of equal stretches of the sample, so that a sample sorted or
  // periodic in row order is covered evenly; the share of missing values is estimated from them.
  const bool exact = num_values <= kMaxPoints;
  if (exact) {
    picked.assign(values, values + num_values);
  } else {
    picked.resize(kMaxPoints);
    for (int j = 0; j < kMaxPoints; ++j) {
      const int64_t first = static_cast<int64_t>(j) * num_values / kMaxPoints;
      const int64_t next = static_cast<int64_t>(j + 1) * num_values / kMaxPoints;
      const uint64_t bits = SplitMix64Mix(seed + static_cast<uint64_t>(j) * kGoldenGamma) >> 11;
      const double u = static_cast<double>(bits) * (1.0 / 9007199254740992.0);
      picked[j] = values[first + static_cast<int64_t>(u * static_cast<double>(next - first))];
    }
  }
  const size_t num_drawn = picked.size();
  picked.erase(std::remove_if(picked.begin(), picked.end(), [](double v) { return std::isnan(v); }), picked.end());
  const int num_picked = static_cast<int>(picked.size());
  const double missing = num_drawn > 0 ? static_cast<double>(num_values) * (num_drawn - num_picked) / num_drawn : 0.0;
  const double explicit_values = num_values - missing;
  record[0] = missing / total;
  // A share estimated from kMaxPoints draws of the n entries is as noisy as that many rows, times (rows / n)^2 less.
  record[1] = exact || num_values == 0 ? total : kMaxPoints * (total / num_values) * (total / num_values);
  const double zeros = total - num_values;
  const double population = explicit_values + zeros;
  if (population <= 0.0) {
    return;
  }
  // every picked value stands for `weight` values of the sample, every zero for itself
  const double weight = num_picked > 0 ? explicit_values / num_picked : 1.0;
  const double squared_weights = num_picked > 0 ? explicit_values * explicit_values / num_picked : 0.0;
  record[2] = population * population / (zeros + squared_weights);
  const int num_negative =
      static_cast<int>(std::count_if(picked.begin(), picked.end(), [](double v) { return v < 0.0; }));
  const double negative_mass = num_negative * weight;
  // the rank of each level's quantile among the picked values in sorted order; -1 where it is a zero
  int rank_of_level[kLevels];
  int ranks[kLevels];
  int num_ranks = 0;
  for (int level = 0; level < kLevels; ++level) {
    const double target = (level + 0.5) / kLevels * population;
    int rank = -1;
    if (target <= negative_mass) {
      rank = std::max(0, std::min(static_cast<int>(std::ceil(target / weight)) - 1, num_negative - 1));
    } else if (target > negative_mass + zeros) {
      const int at = num_negative + static_cast<int>(std::ceil((target - negative_mass - zeros) / weight)) - 1;
      rank = std::max(num_negative, std::min(at, num_picked - 1));
    }
    rank_of_level[level] = rank;
    if (rank >= 0 && (num_ranks == 0 || ranks[num_ranks - 1] != rank)) {
      ranks[num_ranks++] = rank;
    }
  }
  SelectRanks(picked.data(), 0, num_picked, ranks, 0, num_ranks);
  for (int level = 0; level < kLevels; ++level) {
    record[3 + level] = rank_of_level[level] >= 0 ? picked[rank_of_level[level]] : 0.0;
  }
}

void FindSkewed(const double* gathered, int num_machines, int num_features, int first_feature, double num_tests,
                std::vector<SkewedFeature>* skewed) {
  std::vector<SkewedFeature> found(num_features);
  std::vector<char> is_skewed(num_features, 0);
  const double log_inverse_level = LogInverseLevel(num_tests);
  #pragma omp parallel num_threads(OMP_NUM_THREADS())
  {
  std::vector<std::pair<int, const double*>> sampled;
  std::vector<std::pair<int, const double*>> valued;
  std::vector<std::pair<double, int>> events;
  std::vector<int> reached;
  std::vector<int> machines_at;
  #pragma omp for schedule(static)
  for (int i = 0; i < num_features; ++i) {
    sampled.clear();
    valued.clear();
    for (int r = 0; r < num_machines; ++r) {
      const double* record = gathered + (static_cast<size_t>(r) * num_features + i) * kRecordDoubles;
      sampled.emplace_back(r, record);
      valued.emplace_back(r, record);
    }
    // share of missing values: one machine against the average of the others
    auto judge_missing = [](const std::vector<std::pair<int, const double*>>& machines) {
      const int count = static_cast<int>(machines.size());
      double sum = 0.0;
      for (const auto& m : machines) {
        sum += m.second[0];
      }
      Contrast best;
      for (int k = 0; k < count; ++k) {
        const double d = std::fabs(machines[k].second[0] - sum / count) * count / (count - 1);
        if (d > best.distance) {
          best = {d, k};
        }
      }
      return best;
    };
    // values: the distance between the distribution functions that the quantiles describe, one machine
    // against the average of the others; swept over all quantiles in order
    auto judge_values = [&](const std::vector<std::pair<int, const double*>>& machines) {
      const int count = static_cast<int>(machines.size());
      events.clear();
      for (int k = 0; k < count; ++k) {
        for (int level = 0; level < kLevels; ++level) {
          events.emplace_back(machines[k].second[3 + level], k);
        }
      }
      std::sort(events.begin(), events.end());
      reached.assign(count, 0);
      machines_at.assign(kLevels + 1, 0);
      machines_at[0] = count;
      int highest = 0;
      int highest_k = 0;
      int lowest = 0;
      int64_t total_reached = 0;
      Contrast best;
      for (size_t e = 0; e < events.size(); ++e) {
        const int k = events[e].second;
        --machines_at[reached[k]];
        ++reached[k];
        ++machines_at[reached[k]];
        ++total_reached;
        if (reached[k] > highest) {
          highest = reached[k];
          highest_k = k;
        }
        while (machines_at[lowest] == 0) {
          ++lowest;
        }
        if (e + 1 < events.size() && events[e + 1].first == events[e].first) {
          continue;
        }
        const double mean = static_cast<double>(total_reached) / (static_cast<double>(count) * kLevels);
        const double above = static_cast<double>(highest) / kLevels - mean;
        const double below = mean - static_cast<double>(lowest) / kLevels;
        const double d = std::max(above, below) * count / (count - 1);
        if (d > best.distance) {
          best.distance = d;
          best.who = below > above ? static_cast<int>(std::find(reached.begin(), reached.end(), lowest) -
                                                      reached.begin())
                                   : highest_k;
        }
      }
      return best;
    };
    SkewedFeature by_values{first_feature + i, 0.0, 0, false};
    SkewedFeature by_missing{first_feature + i, 0.0, 0, true};
    const bool values_differ = Judged(valued, 2, log_inverse_level, kRounding, judge_values, &by_values);
    const bool missing_differs = Judged(sampled, 1, log_inverse_level, 0.0, judge_missing, &by_missing);
    if (values_differ || missing_differs) {
      found[i] = values_differ && (!missing_differs || by_values.distance >= by_missing.distance) ? by_values
                                                                                                   : by_missing;
      is_skewed[i] = 1;
    }
  }
  }
  for (int i = 0; i < num_features; ++i) {
    if (is_skewed[i]) {
      skewed->push_back(found[i]);
    }
  }
}

std::string Describe(const std::vector<SkewedFeature>& skewed, const std::vector<std::string>& feature_names) {
  std::vector<SkewedFeature> order(skewed);
  std::stable_sort(order.begin(), order.end(),
                   [](const SkewedFeature& a, const SkewedFeature& b) { return a.distance > b.distance; });
  auto name_of = [&feature_names](int feature) {
    return static_cast<size_t>(feature) < feature_names.size() ? feature_names[feature]
                                                                 : "Column_" + std::to_string(feature);
  };
  char buffer[96];
  std::string text = "The machines' samples of " + std::to_string(order.size()) +
      " feature(s) differ strongly, as with rows sorted or grouped before the split; this can cost accuracy. "
      "Shuffle the rows (for ranking, whole queries with their group sizes) unless the split is intended. "
      "Difference (0 = alike, 1 = no overlap): ";
  size_t named = 0;
  for (; named < order.size() && named < kMaxNamed; ++named) {
    std::string name = name_of(order[named].feature);
    if (name.size() > kMaxNameLength) {
      size_t end = kMaxNameLength;
      while (end > 0 && (static_cast<unsigned char>(name[end]) & 0xC0) == 0x80) {
        --end;  // do not cut a UTF-8 character in two
      }
      name = name.substr(0, end) + "...";
    }
    std::snprintf(buffer, sizeof(buffer), "feature %d '", order[named].feature);
    std::string item = (named == 0 ? "" : ", ") + std::string(buffer) + name;
    std::snprintf(buffer, sizeof(buffer), "' (%.2f, machine %d%s)", order[named].distance, order[named].machine,
                  order[named].missing ? ", missing" : "");
    item += buffer;
    if (named > 0 && text.size() + item.size() > kMaxTextLength) {
      break;
    }
    text += item;
  }
  if (order.size() > named) {
    text += ", and " + std::to_string(order.size() - named) + " more";
  }
  text += ".";
  return text;
}

void WarnOnSkewedSamples(double* const* sample_values, const int* num_per_col, int num_col, int num_total_features,
                         size_t total_sample_size, const std::unordered_set<int>& ignore_features,
                         const std::vector<std::string>& feature_names, uint64_t seed) {
  const int num_machines = Network::num_machines();
  const int rank = Network::rank();
  const auto start = std::chrono::high_resolution_clock::now();
  const double num_tests =
      static_cast<double>(std::max<int>(1, num_total_features - static_cast<int>(ignore_features.size()))) *
      num_machines;
  std::vector<SkewedFeature> skewed;
  std::vector<double> mine;
  std::vector<double> gathered;
  std::chrono::duration<double> exchange{0.0};
  for (int first = 0; first < num_total_features; first += kFeaturesPerExchange) {
    const int count = std::min(kFeaturesPerExchange, num_total_features - first);
    mine.assign(static_cast<size_t>(count) * kRecordDoubles, 0.0);
    gathered.resize(mine.size() * num_machines);
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(guided)
    for (int i = 0; i < count; ++i) {
      const int feature = first + i;
      if (ignore_features.count(feature) > 0) {
        continue;
      }
      const double* values = feature < num_col ? sample_values[feature] : nullptr;
      const int num_values = feature < num_col ? num_per_col[feature] : 0;
      Summarize(values, num_values, total_sample_size, seed + static_cast<uint64_t>(feature) * kGoldenGamma,
                mine.data() + static_cast<size_t>(i) * kRecordDoubles);
    }
    const auto exchange_start = std::chrono::high_resolution_clock::now();
    Network::Allgather(reinterpret_cast<char*>(mine.data()), static_cast<comm_size_t>(mine.size() * sizeof(double)),
                       reinterpret_cast<char*>(gathered.data()));
    exchange += std::chrono::high_resolution_clock::now() - exchange_start;
    FindSkewed(gathered.data(), num_machines, count, first, num_tests, &skewed);
  }
  if (!skewed.empty()) {
    Log::Warning("%s", Describe(skewed, feature_names).c_str());
  }
  const std::chrono::duration<double> total = std::chrono::high_resolution_clock::now() - start;
  Log::Debug("Compared the samples of %d features on %d machines (machine %d): %.4f s of computation, "
             "%.4f s in the exchange",
             num_total_features, num_machines, rank, (total - exchange).count(), exchange.count());
}

}  // namespace worker_sample

}  // namespace Falcata
