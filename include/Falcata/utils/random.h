/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_INCLUDE_FALCATA_UTILS_RANDOM_H_
#define FALCATA_INCLUDE_FALCATA_UTILS_RANDOM_H_

#include <Falcata/utils/log.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

namespace Falcata {

/*!
* \brief A wrapper for random generator
*/
class Random {
 public:
  /*!
  * \brief Constructor, with random seed
  */
  Random() {
    std::random_device rd;
    auto generator = std::mt19937(rd());
    std::uniform_int_distribution<int> distribution(0, x);
    x = distribution(generator);
  }
  /*!
  * \brief Constructor, with specific seed
  */
  explicit Random(int seed) {
    x = seed;
  }
  /*! \brief Current state: a device that draws the same numbers starts from it */
  uint32_t state() const { return x; }
  /*!
  * \brief The factor and the summand that advance a state by n draws at once. The period is 2^32, so that
  *        2^32 - n (that is, -n) goes back by n draws.
  */
  static std::pair<uint32_t, uint32_t> Jump(uint32_t n) {
    uint32_t factor = 1u, summand = 0u, step_factor = 214013u, step_summand = 2531011u;
    for (; n != 0u; n >>= 1) {
      if ((n & 1u) != 0u) {
        factor *= step_factor;
        summand = summand * step_factor + step_summand;
      }
      step_summand *= step_factor + 1u;
      step_factor *= step_factor;
    }
    return {factor, summand};
  }
  /*! \brief Advance by one Jump() */
  void Skip(const std::pair<uint32_t, uint32_t>& jump) { x = x * jump.first + jump.second; }
  /*!
  * \brief Generate random integer from a 15-bit draw (RandInt16 returns [0, 32767]).
  *        The range upper_bound - lower_bound must be in [1, 32768].
  * \param lower_bound lower bound
  * \param upper_bound upper bound
  * \return The random integer between [lower_bound, upper_bound); uniform only when upper_bound - lower_bound
  *         divides 32768, and never above lower_bound + 32767
  */
  inline int NextShort(int lower_bound, int upper_bound) {
    return (RandInt16()) % Range(lower_bound, upper_bound) + lower_bound;
  }

  /*!
  * \brief Generate random integer from a 31-bit source.
  *        The range upper_bound - lower_bound must be positive.
  * \param lower_bound lower bound
  * \param upper_bound upper bound
  * \return The random integer between [lower_bound, upper_bound)
  */
  inline int NextInt(int lower_bound, int upper_bound) {
    return (RandInt32()) % Range(lower_bound, upper_bound) + lower_bound;
  }

  /*!
  * \brief Generate random float data
  * \return The random float between [0.0, 1.0)
  */
  inline float NextFloat() {
    // get random float in [0,1)
    return static_cast<float>(RandInt16()) / (32768.0f);
  }
  /*!
  * \brief Sample K data from {0,1,...,N-1}
  * \param N
  * \param K
  * \return K Ordered sampled data from {0,1,...,N-1}
  */
  inline std::vector<int> Sample(int N, int K) {
    std::vector<int> ret;
    if (K > N || K <= 0) {
      return ret;
    }
    ret.reserve(K);
    if (K == N) {
      for (int i = 0; i < N; ++i) {
        ret.push_back(i);
      }
    } else if (K > 1 && K > (N / std::log2(K))) {
      for (int i = 0; i < N; ++i) {
        double prob = (K - ret.size()) / static_cast<double>(N - i);
        if (NextFloat() < prob) {
          ret.push_back(i);
        }
      }
    } else if (K == 1) {
      ret.push_back(NextInt(0, N));
    } else if (K <= 16) {
      for (int r = N - K; r < N; ++r) {
        int v = NextInt(0, r + 1);
        bool found = false;
        for (int existing : ret) {
          if (existing == v) {
            found = true;
            break;
          }
        }
        ret.push_back(found ? r : v);
      }
      std::sort(ret.begin(), ret.end());
    } else if (static_cast<uint64_t>(N) <= static_cast<uint64_t>(K) * 256ULL &&
               N <= (64 << 20)) {
      const size_t num_words = (static_cast<size_t>(N) + 63) / 64;
      std::vector<uint64_t> bits(num_words, 0);
      for (int r = N - K; r < N; ++r) {
        int v = NextInt(0, r + 1);
        uint64_t& w = bits[static_cast<size_t>(v) >> 6];
        const uint64_t mask = 1ULL << (v & 63);
        if ((w & mask) == 0) {
          w |= mask;
        } else {
          bits[static_cast<size_t>(r) >> 6] |= 1ULL << (r & 63);
        }
      }
      for (size_t wi = 0; wi < num_words; ++wi) {
        uint64_t w = bits[wi];
        const int base = static_cast<int>(wi << 6);
        while (w != 0) {
          ret.push_back(base + CountTrailingZeros64(w));
          w &= (w - 1);
        }
      }
    } else {
      // Flat open-addressed power-of-2 hash table (load factor <= 0.5)
      // replacing std::set<int> to eliminate per-element RB-tree allocations.
      size_t cap = 64;
      unsigned int bits = 6;
      const size_t min_cap = static_cast<size_t>(K) * 2;
      while (cap < min_cap) {
        cap <<= 1;
        ++bits;
      }
      const size_t mask = cap - 1;
      const unsigned int shift = 32 - bits;
      std::vector<int> table(cap, -1);
      for (int r = N - K; r < N; ++r) {
        int v = NextInt(0, r + 1);
        size_t pos = static_cast<size_t>(
            (static_cast<uint32_t>(v) * 2654435761u) >> shift);
        bool found = false;
        while (true) {
          const int cur = table[pos];
          if (cur == -1) {
            table[pos] = v;
            ret.push_back(v);
            break;
          }
          if (cur == v) {
            found = true;
            break;
          }
          pos = (pos + 1) & mask;
        }
        if (found) {
          size_t rpos = static_cast<size_t>(
              (static_cast<uint32_t>(r) * 2654435761u) >> shift);
          while (table[rpos] != -1) {
            rpos = (rpos + 1) & mask;
          }
          table[rpos] = r;
          ret.push_back(r);
        }
      }
      std::sort(ret.begin(), ret.end());
    }
    return ret;
  }

  /*!
  * \brief Return the current internal RNG state word without mutating it.
  */
  inline unsigned int State() const { return x; }

 private:
  static inline int CountTrailingZeros64(uint64_t v) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctzll(v);
#else
    static constexpr uint8_t kDeBruijn64[64] = {
        0, 1, 48, 2, 57, 49, 28, 3, 61, 58, 50, 42, 38, 29, 17, 4,
        62, 55, 59, 36, 53, 51, 43, 22, 45, 39, 33, 30, 24, 18, 12, 5,
        63, 47, 56, 27, 60, 41, 37, 16, 54, 35, 52, 21, 44, 32, 23, 11,
        46, 26, 40, 15, 34, 20, 31, 10, 25, 14, 19, 9, 13, 8, 7, 6};
    return kDeBruijn64[((v & (0ULL - v)) * 0x03f79d71b4cb0a89ULL) >> 58];
#endif
  }
  // upper_bound - lower_bound, which must be in [1, INT_MAX]
  static inline int Range(int lower_bound, int upper_bound) {
    const int64_t range = static_cast<int64_t>(upper_bound) - lower_bound;
    if (range <= 0 || range > INT32_MAX) {
      Log::Fatal("Random: invalid range [%d, %d)", lower_bound, upper_bound);
    }
    return static_cast<int>(range);
  }

  inline int RandInt16() {
    x = (214013 * x + 2531011);
    return static_cast<int>((x >> 16) & 0x7FFF);
  }

  inline int RandInt32() {
    x = (214013 * x + 2531011);
    return static_cast<int>(x & 0x7FFFFFFF);
  }

  unsigned int x = 123456789;
};


}  // namespace Falcata

#endif   // FALCATA_INCLUDE_FALCATA_UTILS_RANDOM_H_
