/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_INCLUDE_FALCATA_UTILS_FEISTEL_PERMUTE_HPP_
#define FALCATA_INCLUDE_FALCATA_UTILS_FEISTEL_PERMUTE_HPP_

#include <cstdint>

namespace Falcata {

#ifdef __CUDACC__
#define FALCATA_PERMUTE_HD __host__ __device__ __forceinline__
#else
#define FALCATA_PERMUTE_HD inline
#endif

FALCATA_PERMUTE_HD uint64_t SplitMix64Mix(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

FALCATA_PERMUTE_HD int32_t ComputeUniformFeistelBits(int32_t n) {
  if (n <= 1) return 1;
  uint32_t v = static_cast<uint32_t>(n - 1);
  int32_t bits = 0;
  while (v > 0u) {
    v >>= 1;
    ++bits;
  }
  return bits < 2 ? 2 : bits;
}

FALCATA_PERMUTE_HD int32_t UniformBijectionRotation(uint64_t key, int32_t n) {
  if (n <= 1) return 0;
  const uint64_t h = SplitMix64Mix(key ^ 0x9FB21C651E98DF25ull);
  return static_cast<int32_t>(((h >> 32) * static_cast<uint64_t>(n)) >> 32);
}

// Element k of a deterministic uniform bijection on [0, n), bit-identical on CPU and CUDA,
// given a precomputed rotation `rot = UniformBijectionRotation(key, n)` (for n > 32).
FALCATA_PERMUTE_HD int32_t UniformBijectionPermuteWithRot(uint64_t key, int32_t k, int32_t n,
                                                          int32_t feistel_bits, int32_t rot) {
  if (n <= 1) return 0;
  if (n <= 32) {
    const auto below = [key](int32_t salt, int32_t bound) {  // uniform in [0, bound)
      const uint64_t h = SplitMix64Mix(key ^ (static_cast<uint64_t>(salt + 1) * 0x9FB21C651E98DF25ull));
      return static_cast<int32_t>(((h >> 32) * static_cast<uint64_t>(bound)) >> 32);
    };
    // Element k of a Fisher-Yates shuffle, whose step i swaps positions i and i + below(i, n - i), traced backwards.
    // Exact for all k-tuples (singletons, pairs, etc.) and cheaper for typical sqrt(p) draws on small p.
    int32_t pos = k + below(k, n - k);
    for (int32_t i = k - 1; i >= 0; --i) {
      const int32_t j = i + below(i, n - i);
      pos = (pos == i) ? j : ((pos == j) ? i : pos);
    }
    return pos;
  }
  // A 12-round Feistel network on feistel_bits bits, repeated until the result is in [0, n), then rotated.
  const int32_t half_l = feistel_bits / 2;
  const int32_t half_r = feistel_bits - half_l;
  const uint64_t mask_l = (uint64_t{1} << half_l) - 1;
  const uint64_t mask_r = (uint64_t{1} << half_r) - 1;
  uint64_t x = static_cast<uint64_t>(k);
  do {
    uint64_t l = x >> half_r;
    uint64_t r = x & mask_r;
    for (uint64_t round = 0; round < 12; round += 2) {
      l = (l ^ (SplitMix64Mix(key + ((r << 4) | round)) >> 40)) & mask_l;
      r = (r ^ (SplitMix64Mix(key + ((l << 4) | (round + 1))) >> 40)) & mask_r;
    }
    x = (l << half_r) | r;
  } while (x >= static_cast<uint64_t>(n));
  const uint64_t shifted = x + static_cast<uint64_t>(rot);
  return static_cast<int32_t>(shifted >= static_cast<uint64_t>(n) ? (shifted - static_cast<uint64_t>(n)) : shifted);
}

// Element k of a deterministic uniform bijection on [0, n), bit-identical on CPU and CUDA.
// Uses exact backward-traced Fisher-Yates for n <= 32 and a cycle-walking 12-round Feistel
// network with a random rotation for n > 32.
FALCATA_PERMUTE_HD int32_t UniformBijectionPermute(uint64_t key, int32_t k, int32_t n, int32_t feistel_bits) {
  if (n <= 1) return 0;
  const int32_t rot = (n <= 32) ? 0 : UniformBijectionRotation(key, n);
  return UniformBijectionPermuteWithRot(key, k, n, feistel_bits, rot);
}

#undef FALCATA_PERMUTE_HD

}  // namespace Falcata

#endif  // FALCATA_INCLUDE_FALCATA_UTILS_FEISTEL_PERMUTE_HPP_
