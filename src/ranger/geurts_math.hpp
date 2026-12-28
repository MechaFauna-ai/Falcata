/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_SRC_RANGER_GEURTS_MATH_HPP_
#define FALCATA_SRC_RANGER_GEURTS_MATH_HPP_

#include <cstdint>
#include <memory>
#include <vector>

#include "ranger_internal.hpp"
#include "ranger_math.hpp"

namespace Falcata {

// The CPU and CUDA growers of split_rule=geurts give the same trees. Three things make that hold:
//  * every sum is a 64-bit integer (fixed-point targets and weights), so the order of addition does not matter;
//  * the random draws of a node depend on its path from the root (GeurtsChildKey), not on when it was grown;
//  * the few floating-point formulas are the functions below, written so that no compiler fuses a product into an
//    addition (GeurtsMul).
RF_HD double GeurtsMul(double a, double b) {
#ifdef __CUDA_ARCH__
  return __dmul_rn(a, b);
#else
  return a * b;
#endif
}

RF_HD uint64_t GeurtsMix(uint64_t x) {  // SplitMix64
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

RF_HD uint64_t GeurtsRootKey(uint32_t seed, int32_t tree_id) {
  return GeurtsMix((static_cast<uint64_t>(seed) << 32) | static_cast<uint32_t>(tree_id));
}

RF_HD uint64_t GeurtsChildKey(uint64_t key, bool right) {
  return GeurtsMix(key ^ (right ? 0xA0761D6478BD642Full : 0xE7037ED1A0B428DBull));
}

// Random bits for cut point k of one feature with split_rule=extratrees. ``key`` is that of SampleCandidateFeatures.
RF_HD uint32_t RFCutBits(bool sklearn_rules, uint64_t key, int32_t tree_id, int32_t feature, int32_t k, uint32_t seed) {
  const uint32_t low = static_cast<uint32_t>(key);
  if (sklearn_rules) {
    return RFPhilox4x32_10(static_cast<uint32_t>(feature), low, static_cast<uint32_t>(key >> 32),
                           static_cast<uint32_t>(k), seed, 0x9E3779B9u).x;
  }
  return RFPhilox4x32_10(static_cast<uint32_t>(feature), low, static_cast<uint32_t>(tree_id * 131 + k), 0xE77A7EE5u,
                         seed, 0x9E3779B9u).x;
}

// Uniform in [0, 1) for one feature of one node.
RF_HD double GeurtsUniform(uint64_t key, int32_t feature) {
  const uint64_t h = GeurtsMix(key + static_cast<uint64_t>(feature) * 0xD6E8FEB86659FD93ull);
  return static_cast<double>(h >> 11) * (1.0 / 9007199254740992.0);
}

// The k-th feature of the node's random order over all features.
RF_HD int32_t GeurtsFeature(uint64_t key, int32_t k, int32_t n_features, int32_t feistel_bits) {
  const auto below = [key](int32_t salt, int32_t n) {  // uniform in [0, n)
    const uint64_t h = GeurtsMix(key ^ (static_cast<uint64_t>(salt + 1) * 0x9FB21C651E98DF25ull));
    return static_cast<int32_t>(((h >> 32) * static_cast<uint64_t>(n)) >> 32);
  };
  if (n_features <= 32) {
    // Element k of a Fisher-Yates shuffle, whose step i swaps positions i and i + below(i, n - i), traced backwards.
    // Exact for all k-tuples (singletons, pairs, etc.) and cheaper for typical sqrt(p) draws on small p.
    int32_t pos = k + below(k, n_features - k);
    for (int32_t i = k - 1; i >= 0; --i) {
      const int32_t j = i + below(i, n_features - i);
      pos = (pos == i) ? j : ((pos == j) ? i : pos);
    }
    return pos;
  }
  // A 12-round Feistel network on feistel_bits bits, repeated until the result is a feature, then rotated.
  const int32_t half_l = feistel_bits / 2;
  const int32_t half_r = feistel_bits - half_l;
  const uint64_t mask_l = (uint64_t{1} << half_l) - 1;
  const uint64_t mask_r = (uint64_t{1} << half_r) - 1;
  uint64_t x = static_cast<uint64_t>(k);
  do {
    uint64_t l = x >> half_r;
    uint64_t r = x & mask_r;
    for (uint64_t round = 0; round < 12; round += 2) {
      l = (l ^ (GeurtsMix(key + ((r << 4) | round)) >> 40)) & mask_l;
      r = (r ^ (GeurtsMix(key + ((l << 4) | (round + 1))) >> 40)) & mask_r;
    }
    x = (l << half_r) | r;
  } while (x >= static_cast<uint64_t>(n_features));
  return static_cast<int32_t>((x + static_cast<uint64_t>(below(0, n_features))) % static_cast<uint64_t>(n_features));
}

RF_HD double GeurtsBinCenter(const float* bin_lo, const float* bin_hi, int32_t b) {
  return GeurtsMul(0.5, static_cast<double>(bin_lo[b]) + static_cast<double>(bin_hi[b]));
}

struct GeurtsCut {
  int32_t bin;       // rows with a bin <= this one go left
  double threshold;  // the same rule on raw values: value <= threshold goes left
};

// Draws the threshold between the smallest (lo) and largest (hi) occupied bins of the node, lo < hi. A bin stands for
// the middle of the values it holds, so with one value per bin this is scikit-learn's uniform draw. (Drawing between the
// inner edges of the two bins instead costs accuracy: 3% more error on California housing.) A draw that lands inside a
// bin is moved to the nearer edge of that bin: a histogram cannot separate the values within it.
RF_HD GeurtsCut GeurtsDrawCut(const float* bin_lo, const float* bin_hi, int32_t lo, int32_t hi, double u) {
  const double c_lo = GeurtsBinCenter(bin_lo, bin_hi, lo);
  const double c_hi = GeurtsBinCenter(bin_lo, bin_hi, hi);
  const double t = c_lo + GeurtsMul(c_hi - c_lo, u);
  int32_t a = lo;
  int32_t b = hi - 1;
  while (a < b) {  // last bin in [lo, hi - 1] whose centre is <= t
    const int32_t m = a + ((b - a + 1) >> 1);
    if (GeurtsBinCenter(bin_lo, bin_hi, m) <= t) {
      a = m;
    } else {
      b = m - 1;
    }
  }
  const double left_max = static_cast<double>(bin_hi[a]);
  const double right_min = static_cast<double>(bin_lo[a + 1]);
  GeurtsCut cut;
  cut.bin = a;
  cut.threshold = (t >= left_max && t < right_min) ? t : GeurtsMul(0.5, left_max + right_min);
  return cut;
}

// Whether a split replaces the best one so far (gain -1: none yet). Gains that differ only by rounding are ties, which
// go to the feature drawn first; otherwise a weight of 2 and a repeated row could grow different trees. Targets are at
// most 1 in size, so the rounding error of a gain is about 1e-32 of the node's weight.
RF_HD bool GeurtsBetter(double gain, double best, int64_t node_weight) {
  return best < 0.0 || gain > best + GeurtsMul(1e-9, best) + GeurtsMul(1e-26, static_cast<double>(node_weight));
}

// Squared difference between the children's means of a target or a class share. A split's gain is their sum times
// GeurtsGainFactor. Unlike a difference of scores, this keeps small gains in nodes far from the global mean.
RF_HD double GeurtsMeanDiff2(int64_t left, int64_t left_weight, int64_t right, int64_t right_weight) {
  const double d = static_cast<double>(left) / static_cast<double>(left_weight) -
                   static_cast<double>(right) / static_cast<double>(right_weight);
  return GeurtsMul(d, d);
}

RF_HD double GeurtsGainFactor(int64_t left_weight, int64_t right_weight) {
  const double l = static_cast<double>(left_weight);
  const double r = static_cast<double>(right_weight);
  return GeurtsMul(l, r / static_cast<double>(left_weight + right_weight));
}

// Mean of the standardized target. ``rest`` holds what rounding took from the targets, in units of rest_scale.
RF_HD double GeurtsMean(int64_t target, int64_t rest, double rest_scale, int64_t weight) {
  const double sum = static_cast<double>(target) + GeurtsMul(static_cast<double>(rest), rest_scale);
  return sum / static_cast<double>(weight);
}

namespace ranger_detail {

struct GeurtsData {
  BinnedRangerData binned;
  std::vector<int32_t> value_offsets;  // [n_features + 1] into bin_lo / bin_hi
  std::vector<float> bin_lo;           // smallest and largest training value in each bin
  std::vector<float> bin_hi;
  std::vector<uint8_t> has_missing;    // [n_features]
  std::vector<int32_t> pool;           // rows a tree may use (positive weight, finite target)
  std::vector<float> draw_weight;      // [n_rows] probability weight of a row in the draw, 0 outside the pool
  std::vector<int64_t> q_weight;       // [n_rows] fixed-point sample weight * class weight; empty: every row weighs 1
  std::vector<int64_t> q_target;       // regression: [n_rows] fixed-point standardized target * weight
  std::vector<int64_t> q_rest;         // regression with weights: what rounding took from q_target, / rest_scale
  std::vector<int32_t> cls;            // classification: [n_rows] class
  double unit = 1.0;                   // fixed-point value of weight 1 (1 when q_weight and q_target are empty)
  double rest_scale = 0.0;
  double sample_fraction = 1.0;        // draws per drawable row
  double y_mean = 0.0;                 // regression: the target is stored as (y - y_mean) / y_scale
  double y_scale = 1.0;
  double weight_scale = 1.0;           // the largest weight, divided out of q_weight
  int32_t n_classes = 1;
  int32_t mtry = 1;
  int32_t min_split = 2;
  int32_t min_bucket = 1;
  double min_weight_fraction = 0.0;    // of the tree's total weight, for each child
  int32_t max_depth = 0;
  int32_t n_threads = 1;
  bool sampled = false;                // false: every tree sees the whole pool
};

// Validates the parameters and prepares everything both growers share.
GeurtsData PrepareGeurts(const RangerFitInput& input, const RangerParams& params);

// An empty model with the metadata of ``data``.
std::unique_ptr<RangerForestModel> NewGeurtsModel(const RangerFitInput& input, const RangerParams& params,
                                                  const GeurtsData& data, bool used_cuda);

// In-bag draw of one tree: multiplicity per row and the distinct rows (only when data.sampled).
void SampleGeurtsRows(const RangerFitInput& input, const RangerParams& params, const GeurtsData& data,
                      int32_t tree_id, std::vector<uint16_t>* inbag, std::vector<int32_t>* rows);

// Smallest fixed-point weight of a child in a tree grown from ``rows`` (``inbag`` is read only when data.sampled).
int64_t GeurtsMinWeight(const GeurtsData& data, const std::vector<int32_t>& rows, const std::vector<uint16_t>& inbag);

// Importances (sum over trees, in tree order, of data-unit gains), OOB predictions and in-bag counts.
void FinishGeurtsModel(const RangerFitInput& input, const RangerParams& params, const GeurtsData& data,
                       const std::vector<std::vector<double>>& tree_importance,
                       std::vector<uint16_t>&& inbag_all, RangerForestModel* model);

}  // namespace ranger_detail
}  // namespace Falcata

#endif  // FALCATA_SRC_RANGER_GEURTS_MATH_HPP_
