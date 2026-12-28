/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_EVALUATION_GROUP_BOOTSTRAP_HPP_
#define FALCATA_SRC_EVALUATION_GROUP_BOOTSTRAP_HPP_

#include <cstdint>
#include <memory>
#include <vector>

#ifdef __CUDACC__
#define FLC_BOOTSTRAP_HD __host__ __device__ inline
#else
#define FLC_BOOTSTRAP_HD inline
#endif

namespace Falcata {
namespace group_bootstrap {

/*
 * The random draws. Draw i of replicate r is a pure function of (seed, r, i), so every device and every number of
 * threads resamples the same groups.
 */
FLC_BOOTSTRAP_HD uint64_t Mix(uint64_t x) {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

FLC_BOOTSTRAP_HD uint64_t ReplicateKey(uint64_t seed, int32_t replicate) {
  return Mix(Mix(seed + 0x9e3779b97f4a7c15ULL) + 0xd1342543de82ef95ULL * (static_cast<uint64_t>(replicate) + 1));
}

/*! \brief The group in [0, num_groups) at position i of a replicate: floor(hash * num_groups / 2^64). */
FLC_BOOTSTRAP_HD int32_t DrawGroup(uint64_t replicate_key, int32_t i, int32_t num_groups) {
  const uint64_t hash = Mix(replicate_key + 0x9e3779b97f4a7c15ULL * (static_cast<uint64_t>(i) + 1));
  const uint64_t n = static_cast<uint64_t>(num_groups);
#ifdef __CUDA_ARCH__
  return static_cast<int32_t>(__umul64hi(hash, n));
#else
  return static_cast<int32_t>(((hash >> 32) * n + (((hash & 0xffffffffULL) * n) >> 32)) >> 32);
#endif
}

/*! \brief Where a replicate's moments are taken about. */
struct Centers {
  double y, a, b;
};

/*! \brief Sufficient statistics of one group for RMSE: weight and weighted squared errors of both predictions. */
struct ErrorGroup {
  static constexpr int kNumSums = 3;
  double w, a, b;
  FLC_BOOTSTRAP_HD void AddTo(const Centers&, double* sums) const {
    sums[0] += w;
    sums[1] += a;
    sums[2] += b;
  }
};

/*! \brief Indices into the sums that MomentGroup::AddTo accumulates. */
enum MomentSum : int { kW, kY, kA, kB, kYY, kAA, kBB, kYA, kYB };

/*!
 * \brief Sufficient statistics of one group for Pearson: weight, weighted means, and the second moments about those
 * means. A column that is constant within the group has exactly that constant as its mean and exactly 0 as its moment.
 */
struct MomentGroup {
  static constexpr int kNumSums = 9;
  double w, y, a, b, yy, aa, bb, ya, yb;
  FLC_BOOTSTRAP_HD void AddTo(const Centers& c, double* sums) const {
    const double dy = y - c.y, da = a - c.a, db = b - c.b;
    const double wy = w * dy, wa = w * da, wb = w * db;
    sums[kW] += w;
    sums[kY] += wy;
    sums[kA] += wa;
    sums[kB] += wb;
    sums[kYY] += yy + wy * dy;
    sums[kAA] += aa + wa * da;
    sums[kBB] += bb + wb * db;
    sums[kYA] += ya + wy * da;
    sums[kYB] += yb + wy * db;
  }
};

/*! \brief Sums a replicate's drawn groups. One implementation per device. */
template <typename GROUP>
class DrawSummer {
 public:
  virtual ~DrawSummer() {}
  /*! \brief sums[k * kNumSums ...] = totals over the draws of replicate ids[k], taken about centers[k]. */
  virtual void Sum(const std::vector<int32_t>& ids, const std::vector<Centers>& centers, double* sums) = 0;
};

#ifdef USE_CUDA
template <typename GROUP>
std::unique_ptr<DrawSummer<GROUP>> CreateDrawSummerCUDA(const std::vector<GROUP>& groups, uint64_t seed,
                                                        int gpu_device_id);
#endif
#ifdef USE_METAL
bool ShouldUseMetalGroupBootstrap(int32_t num_groups, int32_t num_replicates);
template <typename GROUP>
std::unique_ptr<DrawSummer<GROUP>> CreateDrawSummerMetal(const std::vector<GROUP>& groups, uint64_t seed, int threads,
                                                         bool explicit_metal);
#endif

enum class Metric { kRMSE, kPearson };

struct Input {
  const double* label;
  const double* pred_a;
  const double* pred_b;
  const double* weight;   // null: all 1
  const int64_t* group;   // null: every row is its own group
  int32_t num_rows;
};

struct Options {
  Metric metric = Metric::kRMSE;
  int32_t num_replicates = 0;
  double confidence_level = 0.95;
  uint64_t seed = 0;
  int device_mode = 0;  // SpecializedDevice
  int gpu_device_id = 0;
  int num_threads = 0;
};

struct Result {
  double score_a, score_b, difference, standard_error, lower, upper;
  int64_t num_groups, num_zero_weight_groups;
  int64_t num_valid, num_zero_weight, num_constant_label, num_constant_prediction;
};

/*! \brief replicate_scores: null, or [2 * num_replicates] for the scores of A and B, NaN in degenerate replicates. */
Result PairedGroupBootstrap(const Input& input, const Options& options, double* replicate_scores);

}  // namespace group_bootstrap
}  // namespace Falcata

#endif  // FALCATA_SRC_EVALUATION_GROUP_BOOTSTRAP_HPP_
