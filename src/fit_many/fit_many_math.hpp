/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_SRC_FIT_MANY_FIT_MANY_MATH_HPP_
#define FALCATA_SRC_FIT_MANY_FIT_MANY_MATH_HPP_

#include <Falcata/fit_many.h>

#include <cmath>
#include <cstdint>

namespace Falcata {

#ifdef __CUDACC__
#define FM_HD __host__ __device__ __forceinline__
#else
#define FM_HD inline
#endif

// ---------------------------------------------------------------------------
// Deterministic Philox4x32-10 PRNG (exact CPU == CUDA bit-for-bit)
// ---------------------------------------------------------------------------
struct FMUint4 {
  uint32_t x, y, z, w;
};

FM_HD FMUint4 FMPhilox4x32_10(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
                              uint32_t k0, uint32_t k1) {
  constexpr uint32_t kM0 = 0xD2511F53u;
  constexpr uint32_t kM1 = 0xCD9E8D57u;
  constexpr uint32_t kW0 = 0x9E3779B9u;
  constexpr uint32_t kW1 = 0xBB67AE85u;
  for (int r = 0; r < 10; ++r) {
    const uint64_t p0 = static_cast<uint64_t>(kM0) * c0;
    const uint64_t p1 = static_cast<uint64_t>(kM1) * c2;
    const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
    const uint32_t lo0 = static_cast<uint32_t>(p0);
    const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
    const uint32_t lo1 = static_cast<uint32_t>(p1);
    const uint32_t nc0 = hi1 ^ c1 ^ k0;
    const uint32_t nc1 = lo1;
    const uint32_t nc2 = hi0 ^ c3 ^ k1;
    const uint32_t nc3 = lo0;
    c0 = nc0;
    c1 = nc1;
    c2 = nc2;
    c3 = nc3;
    k0 += kW0;
    k1 += kW1;
  }
  return FMUint4{c0, c1, c2, c3};
}

FM_HD double FMUint32ToUniform01(uint32_t u) {
  // Open-closed [0, 1) with exact 2^-32 spacing.
  return static_cast<double>(u) * (1.0 / 4294967296.0);
}

// ---------------------------------------------------------------------------
// Zero-copy cycle-walking 4-round Feistel bijection over [0, n)
// Exact 1-to-1 permutation, O(1) registers, zero extra memory, CPU == CUDA.
// ---------------------------------------------------------------------------
FM_HD uint32_t FMFeistelHash(uint32_t val, uint32_t seed, uint32_t tag, uint32_t round) {
  uint32_t h = val ^ (seed * 0x9E3779B9u) ^ (tag * 0x85EBCA6Bu) ^ (round * 0xC2B2AE35u);
  h ^= h >> 16;
  h *= 0x7FEB352Du;
  h ^= h >> 15;
  h *= 0x846CA68Bu;
  h ^= h >> 16;
  return h;
}

FM_HD int32_t FMComputeFeistelBits(int32_t n) {
  if (n <= 1) return 1;
  uint32_t v = static_cast<uint32_t>(n - 1);
  int32_t bits = 0;
  while (v > 0u) {
    v >>= 1;
    ++bits;
  }
  return bits < 2 ? 2 : bits;
}

FM_HD int32_t FMFeistelPermute(int32_t idx, int32_t n, int32_t total_bits,
                               uint32_t seed, uint32_t tag) {
  if (n <= 1) return 0;
  const int32_t half_l = total_bits / 2;
  const int32_t half_r = total_bits - half_l;
  const uint32_t mask_l = (1u << half_l) - 1u;
  const uint32_t mask_r = (1u << half_r) - 1u;
  uint32_t x = static_cast<uint32_t>(idx);
  do {
    uint32_t l = (x >> half_r) & mask_l;
    uint32_t r = x & mask_r;
    for (uint32_t rd = 0u; rd < 4u; ++rd) {
      if (half_l == half_r) {
        const uint32_t f = FMFeistelHash(r, seed, tag, rd);
        const uint32_t nl = r & mask_l;
        const uint32_t nr = (l ^ f) & mask_r;
        l = nl;
        r = nr;
      } else {
        // Odd total_bits: alternate updating l from hash(r) and r from hash(l) — exact bijection on 2^(half_l + half_r).
        if ((rd & 1u) == 0u) {
          l = (l ^ FMFeistelHash(r, seed, tag, rd)) & mask_l;
        } else {
          r = (r ^ FMFeistelHash(l, seed, tag, rd)) & mask_r;
        }
      }
    }
    x = (l << half_r) | r;
  } while (x >= static_cast<uint32_t>(n));
  return static_cast<int32_t>(x);
}

// ---------------------------------------------------------------------------
// Deterministic per-tree row multiplicity (exact CPU == CUDA)
// ---------------------------------------------------------------------------
FM_HD uint8_t FMSampleRowMult(int32_t row, int32_t n_rows, int32_t feistel_bits,
                              double subsample, int bootstrap,
                              uint32_t model_seed, int32_t tree_id) {
  if (bootstrap != 0) {
    // Poisson(subsample) exact approximation to multinomial bootstrap with rate = subsample (1.0 for standard bootstrap).
    // Deterministic per (model_seed, tree_id, row) so batch size never affects row draws.
    const double lambda = (subsample > 0.0 && subsample <= 1.0) ? subsample : 1.0;
    const double L = std::exp(-lambda);
    double prod = 1.0;
    uint8_t k = 0u;
    for (uint32_t ctr = 0u; ctr < 4u; ++ctr) {
      const FMUint4 u = FMPhilox4x32_10(static_cast<uint32_t>(row), static_cast<uint32_t>(tree_id),
                                        ctr, 0xB00757A9u, model_seed, 0x517CC1B7u);
      const uint32_t vals[4] = {u.x, u.y, u.z, u.w};
      for (int j = 0; j < 4; ++j) {
        // Map to (0, 1]
        const double uv = (static_cast<double>(vals[j]) + 1.0) * (1.0 / 4294967297.0);
        prod *= uv;
        if (prod <= L) {
          return k;
        }
        if (k < 254u) {
          ++k;
        }
      }
    }
    return k;
  }
  if (subsample >= 1.0) {
    return 1u;
  }
  // Exact without-replacement subsample of size floor(subsample * n_rows) (at least 1) via Feistel permutation!
  int32_t k_sub = static_cast<int32_t>(std::floor(subsample * static_cast<double>(n_rows) + 1e-9));
  if (k_sub < 1) k_sub = 1;
  if (k_sub >= n_rows) return 1u;
  const int32_t p = FMFeistelPermute(row, n_rows, feistel_bits, model_seed,
                                     static_cast<uint32_t>(tree_id) * 2654435761u + 0x50B5A11u);
  return (p < k_sub) ? 1u : 0u;
}

// ---------------------------------------------------------------------------
// Deterministic per-node without-replacement feature selection via Feistel
// ---------------------------------------------------------------------------
FM_HD int32_t FMResolveMtry(double max_features, int32_t n_avail) {
  if (n_avail <= 1) return n_avail;
  if (max_features <= 0.0) {
    int32_t m = static_cast<int32_t>(std::sqrt(static_cast<double>(n_avail)));
    return m < 1 ? 1 : m;
  }
  if (max_features <= 1.0) {
    int32_t m = static_cast<int32_t>(std::floor(max_features * static_cast<double>(n_avail) + 1e-9));
    if (m < 1) m = 1;
    return m > n_avail ? n_avail : m;
  }
  int32_t m = static_cast<int32_t>(std::floor(max_features + 0.5));
  if (m < 1) m = 1;
  return m > n_avail ? n_avail : m;
}

FM_HD int32_t FMSampleNodeFeatureSlot(int32_t cand_k, int32_t n_avail, int32_t mtry,
                                      uint32_t model_seed, int32_t tree_id, int32_t node_id) {
  if (mtry >= n_avail) {
    return cand_k;
  }
  const int32_t bits = FMComputeFeistelBits(n_avail);
  const uint32_t tag = (static_cast<uint32_t>(tree_id) * 0x9E3779B1u) ^
                       (static_cast<uint32_t>(node_id) * 0x85EBCA77u) ^ 0xF3A71234u;
  return FMFeistelPermute(cand_k, n_avail, bits, model_seed, tag);
}

// Deterministic Efraimidis-Spirakis weighted without-replacement key: smallest mtry keys
// form an exact weighted sample proportional to feature_weights[feat_out], bit-identical CPU == CUDA.
FM_HD double FMWeightedFeatKey(int32_t feat_out, double weight,
                               uint32_t model_seed, int32_t tree_id, int32_t node_id) {
  if (!(weight > 0.0)) {
    return 1e300;
  }
  const FMUint4 u4 = FMPhilox4x32_10(static_cast<uint32_t>(feat_out), static_cast<uint32_t>(tree_id),
                                     static_cast<uint32_t>(node_id), 0x1AF5EED0u, model_seed, 0x9E3779B9u);
  const double u = (static_cast<double>(u4.x) + 0.5) * (1.0 / 4294967296.0);
  return -std::log(u) / weight;
}

// ---------------------------------------------------------------------------
// Sigmoid and binary logloss helpers
// ---------------------------------------------------------------------------
FM_HD double FMSigmoid(double x) {
  if (x >= 0.0) {
    return 1.0 / (1.0 + std::exp(-x));
  }
  const double e = std::exp(x);
  return e / (1.0 + e);
}

FM_HD double FMBinaryLoglossPoint(double raw_score, double y) {
  // Stable log(1 + exp(s)) - y * s
  if (raw_score >= 0.0) {
    return raw_score + std::log1p(std::exp(-raw_score)) - y * raw_score;
  }
  return std::log1p(std::exp(raw_score)) - y * raw_score;
}

// ---------------------------------------------------------------------------
// Split evaluation from 256-bin histogram (exact CPU == CUDA)
// ---------------------------------------------------------------------------
struct FMCandSplit {
  double gain;
  int32_t feat_out;     // feature index in [0, n_features_out)
  uint8_t bin_thr;
  uint8_t default_left;
  double left_g;
  double left_h;
  int32_t left_cnt;
};

FM_HD double FMLeafScore(double sum_g, double sum_h, double reg_lambda) {
  const double denom = sum_h + reg_lambda;
  if (!(denom > 1e-12)) return 0.0;
  return (sum_g * sum_g) / denom;
}

FM_HD FMCandSplit FMEvalHistBestSplit(const double* hist_g,
                                      const double* hist_h,
                                      const uint32_t* hist_cnt,
                                      int32_t num_bins,
                                      double miss_g,
                                      double miss_h,
                                      uint32_t miss_cnt,
                                      double parent_g,
                                      double parent_h,
                                      int32_t parent_cnt,
                                      int32_t min_child_samples,
                                      double reg_lambda,
                                      double min_split_gain,
                                      int32_t feat_out,
                                      int32_t learner_type,
                                      uint32_t model_seed,
                                      int32_t tree_id,
                                      int32_t node_id) {
  FMCandSplit best;
  best.gain = -1.0;
  best.feat_out = feat_out;
  best.bin_thr = 0u;
  best.default_left = 1u;
  best.left_g = 0.0;
  best.left_h = 0.0;
  best.left_cnt = 0;

  if (num_bins <= 1 || parent_cnt < 2 * min_child_samples) {
    return best;
  }

  const double parent_score = FMLeafScore(parent_g, parent_h, reg_lambda);

  // Extra-trees: pick ONE uniform random threshold bin in [min_active_bin, max_active_bin - 1].
  int32_t start_bin = 0;
  int32_t end_bin = num_bins - 2;  // inclusive
  if (learner_type == kFitManyLearnerExtraTrees) {
    int32_t min_b = num_bins;
    int32_t max_b = -1;
    for (int32_t b = 0; b < num_bins; ++b) {
      if (hist_cnt[b] > 0u) {
        if (b < min_b) min_b = b;
        if (b > max_b) max_b = b;
      }
    }
    if (min_b >= max_b) {
      return best;
    }
    const FMUint4 u = FMPhilox4x32_10(static_cast<uint32_t>(feat_out), static_cast<uint32_t>(node_id),
                                      static_cast<uint32_t>(tree_id), 0xE77A7EE5u, model_seed, 0x9E3779B9u);
    const int32_t span = max_b - min_b;
    const int32_t chosen = min_b + static_cast<int32_t>(u.x % static_cast<uint32_t>(span));
    start_bin = chosen;
    end_bin = chosen;
  }

  double acc_g = 0.0;
  double acc_h = 0.0;
  uint32_t acc_cnt = 0u;
  for (int32_t b = 0; b <= end_bin; ++b) {
    acc_g += hist_g[b];
    acc_h += hist_h[b];
    acc_cnt += hist_cnt[b];
    if (b < start_bin) {
      continue;
    }
    // Option A: missing values go RIGHT (left = acc)
    {
      const int32_t l_cnt = static_cast<int32_t>(acc_cnt);
      const int32_t r_cnt = parent_cnt - l_cnt;
      if (l_cnt >= min_child_samples && r_cnt >= min_child_samples) {
        const double l_g = acc_g;
        const double l_h = acc_h;
        const double r_g = parent_g - l_g;
        const double r_h = parent_h - l_h;
        if (l_h > 1e-12 && r_h > 1e-12) {
          const double gain = 0.5 * (FMLeafScore(l_g, l_h, reg_lambda) +
                                     FMLeafScore(r_g, r_h, reg_lambda) - parent_score);
          if (gain > min_split_gain && gain > best.gain) {
            best.gain = gain;
            best.bin_thr = static_cast<uint8_t>(b);
            best.default_left = 0u;
            best.left_g = l_g;
            best.left_h = l_h;
            best.left_cnt = l_cnt;
          }
        }
      }
    }
    // Option B: missing values go LEFT (only if missing rows exist)
    if (miss_cnt > 0u) {
      const int32_t l_cnt = static_cast<int32_t>(acc_cnt + miss_cnt);
      const int32_t r_cnt = parent_cnt - l_cnt;
      if (l_cnt >= min_child_samples && r_cnt >= min_child_samples) {
        const double l_g = acc_g + miss_g;
        const double l_h = acc_h + miss_h;
        const double r_g = parent_g - l_g;
        const double r_h = parent_h - l_h;
        if (l_h > 1e-12 && r_h > 1e-12) {
          const double gain = 0.5 * (FMLeafScore(l_g, l_h, reg_lambda) +
                                     FMLeafScore(r_g, r_h, reg_lambda) - parent_score);
          if (gain > min_split_gain && gain > best.gain) {
            best.gain = gain;
            best.bin_thr = static_cast<uint8_t>(b);
            best.default_left = 1u;
            best.left_g = l_g;
            best.left_h = l_h;
            best.left_cnt = l_cnt;
          }
        }
      }
    }
  }
  return best;
}

}  // namespace Falcata

#endif  // FALCATA_SRC_FIT_MANY_FIT_MANY_MATH_HPP_
