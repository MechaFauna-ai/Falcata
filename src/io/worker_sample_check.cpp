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
#include <utility>

namespace Falcata {

namespace worker_sample {

namespace {

// Features per exchange, so that a block of all machines stays far below the size limit of one message.
constexpr int kFeaturesPerExchange = 32768;
// Features named in the warning, and the limits of the names and of the whole text (the log writes 1024 bytes).
constexpr size_t kMaxNamed = 8;
constexpr size_t kMaxNameLength = 48;
constexpr size_t kMaxTextLength = 900;

uint64_t NextRandom(uint64_t* state) {
  uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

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

double CriticalDistance(double sample_size, double num_tests) {
  // Two-sided Kolmogorov-Smirnov bound for two samples of `sample_size` each, at the level
  // kFamilyFalseAlarm / num_tests: P(D > d) <= 2 exp(-d^2 * sample_size).
  return std::sqrt(std::log(2.0 * num_tests / kFamilyFalseAlarm) / sample_size);
}

}  // namespace

void Summarize(const double* values, int num_values, size_t total_sample_size, uint64_t seed, float* record) {
  std::fill(record, record + kRecordFloats, 0.0f);
  const double total = std::max(static_cast<double>(total_sample_size), static_cast<double>(num_values));
  if (total <= 0.0) {
    return;
  }
  record[1] = static_cast<float>(total);
  thread_local std::vector<double> picked;
  // up to kMaxPoints values, one random value from each of equal stretches of the sample, so that a sample
  // sorted or periodic in row order is covered evenly; the share of missing values is estimated from them
  if (num_values <= kMaxPoints) {
    picked.assign(values, values + num_values);
  } else {
    picked.resize(kMaxPoints);
    uint64_t state = seed;
    const double stretch = static_cast<double>(num_values) / kMaxPoints;
    for (int j = 0; j < kMaxPoints; ++j) {
      const double u = static_cast<double>(NextRandom(&state) >> 40) * (1.0 / 16777216.0);
      const int at = std::min(static_cast<int>((j + u) * stretch), num_values - 1);
      picked[j] = values[at];
    }
  }
  const size_t num_drawn = picked.size();
  picked.erase(std::remove_if(picked.begin(), picked.end(), [](double v) { return std::isnan(v); }), picked.end());
  const int num_picked = static_cast<int>(picked.size());
  const double missing = num_drawn > 0 ? static_cast<double>(num_values) * (num_drawn - num_picked) / num_drawn : 0.0;
  const double explicit_values = num_values - missing;
  record[0] = static_cast<float>(missing / total);
  const double zeros = total - num_values;
  const double population = explicit_values + zeros;
  if (population <= 0.0) {
    return;
  }
  // every picked value stands for `weight` values of the sample, every zero for itself
  const double weight = num_picked > 0 ? explicit_values / num_picked : 1.0;
  const double squared_weights = num_picked > 0 ? explicit_values * explicit_values / num_picked : 0.0;
  record[2] = static_cast<float>(population * population / (zeros + squared_weights));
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
    record[3 + level] = rank_of_level[level] >= 0 ? static_cast<float>(picked[rank_of_level[level]]) : 0.0f;
  }
}

void FindSkewed(const float* gathered, int num_machines, int num_features, int first_feature,
                double num_tests, std::vector<SkewedFeature>* skewed) {
  std::vector<SkewedFeature> found(num_features);
  std::vector<char> is_skewed(num_features, 0);
  const double quantization = 1.0 / kLevels;
  #pragma omp parallel num_threads(OMP_NUM_THREADS())
  {
  std::vector<const float*> sampled;
  std::vector<const float*> valued;
  std::vector<int> sampled_machine;
  std::vector<int> valued_machine;
  std::vector<std::pair<float, int>> events;
  std::vector<int> reached;
  std::vector<int> machines_at;
  #pragma omp for schedule(static)
  for (int i = 0; i < num_features; ++i) {
    sampled.clear();
    valued.clear();
    sampled_machine.clear();
    valued_machine.clear();
    for (int r = 0; r < num_machines; ++r) {
      const float* record = gathered + (static_cast<size_t>(r) * num_features + i) * kRecordFloats;
      if (record[1] > 0.0f) {
        sampled.push_back(record);
        sampled_machine.push_back(r);
        if (record[2] > 0.0f) {
          valued.push_back(record);
          valued_machine.push_back(r);
        }
      }
    }
    // share of missing values: one machine against the average of the others
    double miss_distance = 0.0;
    int miss_machine = 0;
    const int num_sampled = static_cast<int>(sampled.size());
    double smallest_sample = 0.0;
    if (num_sampled >= 2) {
      double sum = 0.0;
      smallest_sample = sampled[0][1];
      for (const float* record : sampled) {
        sum += record[0];
        smallest_sample = std::min<double>(smallest_sample, record[1]);
      }
      for (int k = 0; k < num_sampled; ++k) {
        const double d = std::fabs(sampled[k][0] - sum / num_sampled) * num_sampled / (num_sampled - 1);
        if (d > miss_distance) {
          miss_distance = d;
          miss_machine = sampled_machine[k];
        }
      }
    }
    // values: the distance between the distribution functions the quantiles describe, one machine
    // against the average of the others
    double value_distance = 0.0;
    int value_machine = 0;
    double smallest_effective = 0.0;
    const int num_valued = static_cast<int>(valued.size());
    if (num_valued >= 2) {
      events.clear();
      smallest_effective = valued[0][2];
      for (int k = 0; k < num_valued; ++k) {
        smallest_effective = std::min<double>(smallest_effective, valued[k][2]);
        for (int level = 0; level < kLevels; ++level) {
          events.emplace_back(valued[k][3 + level], k);
        }
      }
      std::sort(events.begin(), events.end());
      reached.assign(num_valued, 0);
      machines_at.assign(kLevels + 1, 0);
      machines_at[0] = num_valued;
      int highest = 0;
      int highest_k = 0;
      int lowest = 0;
      long total_reached = 0;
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
        const double mean = static_cast<double>(total_reached) / (static_cast<double>(num_valued) * kLevels);
        const double above = static_cast<double>(highest) / kLevels - mean;
        const double below = mean - static_cast<double>(lowest) / kLevels;
        const double d = std::max(above, below) * num_valued / (num_valued - 1);
        if (d > value_distance) {
          value_distance = d;
          int who = highest_k;
          if (below > above) {
            who = static_cast<int>(std::find(reached.begin(), reached.end(), lowest) - reached.begin());
          }
          value_machine = valued_machine[who];
        }
      }
    }
    const bool values_differ = num_valued >= 2 && value_distance >= kMinDistance &&
        value_distance > CriticalDistance(smallest_effective, num_tests) + quantization;
    const bool missing_differs = num_sampled >= 2 && miss_distance >= kMinDistance &&
        miss_distance > CriticalDistance(smallest_sample, num_tests);
    if (values_differ) {
      found[i] = {first_feature + i, value_distance, value_machine, false};
      is_skewed[i] = 1;
    } else if (missing_differs) {
      found[i] = {first_feature + i, miss_distance, miss_machine, true};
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

std::string Describe(const std::vector<SkewedFeature>& skewed, const std::vector<std::string>& feature_names,
                     int num_machines) {
  std::vector<SkewedFeature> order(skewed);
  std::stable_sort(order.begin(), order.end(),
                   [](const SkewedFeature& a, const SkewedFeature& b) { return a.distance > b.distance; });
  auto name_of = [&feature_names](int feature) {
    return static_cast<size_t>(feature) < feature_names.size() ? feature_names[feature]
                                                                 : "Column_" + std::to_string(feature);
  };
  char buffer[160];
  std::string text = "The rows are not distributed alike over the " + std::to_string(num_machines) +
      " machines: the samples of " + std::to_string(order.size()) + " feature(s) differ strongly. " +
      "In distributed training the bins of a feature come from the rows of one machine only, so the " +
      "model can be much less accurate. Shuffle the rows before dividing them among the machines. " +
      "Largest differences (0 = alike, 1 = no overlap; the machine that differs most): ";
  size_t named = 0;
  for (; named < order.size() && named < kMaxNamed; ++named) {
    std::string name = name_of(order[named].feature);
    if (name.size() > kMaxNameLength) {
      name = name.substr(0, kMaxNameLength) + "...";
    }
    std::snprintf(buffer, sizeof(buffer), "feature %d '", order[named].feature);
    std::string item = (named == 0 ? "" : ", ") + std::string(buffer) + name;
    std::snprintf(buffer, sizeof(buffer), "' (%.2f, machine %d%s)", order[named].distance, order[named].machine,
                  order[named].missing ? ", missing values" : "");
    item += buffer;
    if (text.size() + item.size() > kMaxTextLength) {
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
  std::vector<float> mine;
  std::vector<float> gathered;
  std::chrono::duration<double> exchange{0.0};
  for (int first = 0; first < num_total_features; first += kFeaturesPerExchange) {
    const int count = std::min(kFeaturesPerExchange, num_total_features - first);
    mine.assign(static_cast<size_t>(count) * kRecordFloats, 0.0f);
    gathered.resize(mine.size() * num_machines);
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(guided)
    for (int i = 0; i < count; ++i) {
      const int feature = first + i;
      if (ignore_features.count(feature) > 0) {
        continue;
      }
      const double* values = feature < num_col ? sample_values[feature] : nullptr;
      const int num_values = feature < num_col ? num_per_col[feature] : 0;
      Summarize(values, num_values, total_sample_size, seed + static_cast<uint64_t>(feature) * 0x2545F4914F6CDD1DULL,
                mine.data() + static_cast<size_t>(i) * kRecordFloats);
    }
    const auto exchange_start = std::chrono::high_resolution_clock::now();
    Network::Allgather(reinterpret_cast<char*>(mine.data()), static_cast<comm_size_t>(mine.size() * sizeof(float)),
                       reinterpret_cast<char*>(gathered.data()));
    exchange += std::chrono::high_resolution_clock::now() - exchange_start;
    FindSkewed(gathered.data(), num_machines, count, first, num_tests, &skewed);
  }
  if (!skewed.empty()) {
    Log::Warning("%s", Describe(skewed, feature_names, num_machines).c_str());
  }
  const std::chrono::duration<double> total = std::chrono::high_resolution_clock::now() - start;
  Log::Debug("Compared the samples of %d features on %d machines (machine %d): %.4f s of computation, "
             "%.4f s in the exchange",
             num_total_features, num_machines, rank, (total - exchange).count(), exchange.count());
}

}  // namespace worker_sample

}  // namespace Falcata
