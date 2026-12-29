/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_SRC_IO_DENSE_SUBBYTE_BIN_HPP_
#define FALCATA_SRC_IO_DENSE_SUBBYTE_BIN_HPP_

#include <Falcata/bin.h>
#include <Falcata/cuda/vector_cudahost.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

#if defined(_MSC_VER)
#define FALCATA_SB_RESTRICT __restrict
#elif defined(__GNUC__) || defined(__clang__)
#define FALCATA_SB_RESTRICT __restrict__
#else
#define FALCATA_SB_RESTRICT
#endif

namespace Falcata {

namespace subbyte_detail {

inline void AtomicOrByte(uint8_t* addr, uint8_t mask) {
#if defined(_MSC_VER)
  _InterlockedOr8(reinterpret_cast<volatile char*>(addr), static_cast<char>(mask));
#else
  __atomic_fetch_or(addr, mask, __ATOMIC_RELAXED);
#endif
}

inline int Popcount64(uint64_t x) {
#if defined(_MSC_VER) && defined(_M_X64)
  return static_cast<int>(__popcnt64(x));
#elif defined(__GNUC__) || defined(__clang__)
  return __builtin_popcountll(x);
#else
  int c = 0;
  while (x != 0ULL) {
    x &= x - 1ULL;
    ++c;
  }
  return c;
#endif
}

inline int Ctz64(uint64_t x) {
#if defined(_MSC_VER) && defined(_M_X64)
  unsigned long idx = 0;  // NOLINT(runtime/int)
  _BitScanForward64(&idx, x);
  return static_cast<int>(idx);
#elif defined(__GNUC__) || defined(__clang__)
  return __builtin_ctzll(x);
#else
  int c = 0;
  while ((x & 1ULL) == 0ULL) {
    x >>= 1;
    ++c;
  }
  return c;
#endif
}

// Toggle for empirically benchmarking the 1-bit bitmask/popcount histogram kernel
// against plain 1-bit extraction (default OFF after A/B showed plain extraction is faster
// on both CPU and RTX 5090; set FALCATA_BIT1_POPCOUNT=1 to enable for A/B comparison).
inline bool UseBit1Popcount() {
  static const bool enabled = []() {
    const char* env = std::getenv("FALCATA_BIT1_POPCOUNT");
    return env != nullptr && std::strcmp(env, "1") == 0;
  }();
  return enabled;
}

}  // namespace subbyte_detail

template <int BITS>
class DenseSubByteBin;

template <int BITS>
class DenseSubByteBinIterator : public BinIterator {
 public:
  explicit DenseSubByteBinIterator(const DenseSubByteBin<BITS>* bin_data,
                                   uint32_t min_bin, uint32_t max_bin,
                                   uint32_t most_freq_bin)
      : bin_data_(bin_data),
        min_bin_(static_cast<uint8_t>(min_bin)),
        max_bin_(static_cast<uint8_t>(max_bin)),
        most_freq_bin_(static_cast<uint8_t>(most_freq_bin)),
        offset_(most_freq_bin == 0 ? 1u : 0u) {}

  inline uint32_t RawGet(data_size_t idx) override;
  inline uint32_t Get(data_size_t idx) override;
  inline void Reset(data_size_t) override {}

 private:
  const DenseSubByteBin<BITS>* bin_data_;
  uint8_t min_bin_;
  uint8_t max_bin_;
  uint8_t most_freq_bin_;
  uint8_t offset_;
};

/*!
 * \brief Dense sub-byte bin storage for 1-bit (num_bin <= 2) and 2-bit (num_bin <= 4) features.
 *        BITS=1 stores 8 rows per byte (0.125 B/val); BITS=2 stores 4 rows per byte (0.25 B/val).
 *        Preserves exact ascending accumulation order for bit-identical trees vs 8-bit DenseBin.
 */
template <int BITS>
class DenseSubByteBin : public Bin {
 public:
  static_assert(BITS == 1 || BITS == 2, "DenseSubByteBin supports BITS == 1 or BITS == 2");
  static constexpr int kValsPerByte = 8 / BITS;
  static constexpr int kByteShift = (BITS == 1) ? 3 : 2;
  static constexpr uint32_t kLaneMask = static_cast<uint32_t>(kValsPerByte - 1);
  static constexpr int kBitShiftLog2 = (BITS == 1) ? 0 : 1;
  static constexpr uint8_t kValMask = static_cast<uint8_t>((1u << BITS) - 1u);
  static constexpr int kNumBinsCap = 1 << BITS;

  friend DenseSubByteBinIterator<BITS>;

  static inline size_t PackedBytes(data_size_t num_data) {
    return (static_cast<size_t>(num_data) + static_cast<size_t>(kValsPerByte - 1)) >> kByteShift;
  }

  static inline uint8_t ReadBinPtr(const uint8_t* ptr, data_size_t idx) {
    const uint32_t shift = (static_cast<uint32_t>(idx) & kLaneMask) << kBitShiftLog2;
    return static_cast<uint8_t>((ptr[idx >> kByteShift] >> shift) & kValMask);
  }

  explicit DenseSubByteBin(data_size_t num_data, bool zero_init = true)
      : num_data_(num_data), loading_(zero_init) {
    CHECK_GE(num_data_, 0);
    data_.Allocate(PackedBytes(num_data_), zero_init);
  }

  ~DenseSubByteBin() override = default;

  void Push(int, data_size_t idx, uint32_t value) override {
    const uint8_t v = static_cast<uint8_t>(value) & kValMask;
    const size_t byte_idx = static_cast<size_t>(idx) >> kByteShift;
    const uint32_t shift = (static_cast<uint32_t>(idx) & kLaneMask) << kBitShiftLog2;
    if (loading_) {
      if (v != 0u) {
        subbyte_detail::AtomicOrByte(&data_[byte_idx], static_cast<uint8_t>(v << shift));
      }
    } else {
      const uint8_t clear_mask = static_cast<uint8_t>(~(static_cast<uint32_t>(kValMask) << shift));
      data_[byte_idx] = static_cast<uint8_t>((data_[byte_idx] & clear_mask) | (v << shift));
    }
  }

  void PushBlock(int tid, data_size_t start_idx, data_size_t count, const uint32_t* bins) override {
    if (count <= 0) {
      return;
    }
    data_size_t i = 0;
    // Handle leading unaligned rows atomically/individually.
    while (i < count && ((static_cast<uint32_t>(start_idx + i) & kLaneMask) != 0u)) {
      if (bins[i] != kSkipBin) {
        DenseSubByteBin<BITS>::Push(tid, start_idx + i, bins[i]);
      }
      ++i;
    }
    // Pack whole aligned bytes in registers to eliminate per-row atomics.
    if (loading_) {
      while (i + kValsPerByte <= count) {
        uint8_t packed = 0u;
        for (int lane = 0; lane < kValsPerByte; ++lane) {
          const uint32_t b = bins[i + lane];
          if (b != kSkipBin) {
            packed = static_cast<uint8_t>(packed | ((static_cast<uint8_t>(b) & kValMask) << (lane << kBitShiftLog2)));
          }
        }
        if (packed != 0u) {
          const size_t byte_idx = static_cast<size_t>(start_idx + i) >> kByteShift;
          data_[byte_idx] = static_cast<uint8_t>(data_[byte_idx] | packed);
        }
        i += kValsPerByte;
      }
    }
    for (; i < count; ++i) {
      if (bins[i] != kSkipBin) {
        DenseSubByteBin<BITS>::Push(tid, start_idx + i, bins[i]);
      }
    }
  }

  void PushIndexedBlock(int tid, data_size_t count,
                        const data_size_t* indices, const uint32_t* bins) override {
    for (data_size_t i = 0; i < count; ++i) {
      if (bins[i] != kSkipBin) {
        DenseSubByteBin<BITS>::Push(tid, indices[i], bins[i]);
      }
    }
  }

  void ReSize(data_size_t num_data) override {
    if (num_data_ != num_data) {
      num_data_ = num_data;
      data_.resize(PackedBytes(num_data_), static_cast<uint8_t>(0));
      const uint32_t rem = static_cast<uint32_t>(num_data_) & kLaneMask;
      if (rem != 0u) {
        const uint8_t keep = static_cast<uint8_t>((1u << (rem << kBitShiftLog2)) - 1u);
        data_[static_cast<size_t>(num_data_) >> kByteShift] &= keep;
      }
    }
  }

  void SetLoadedFromRawData() override {
    loading_ = false;
  }

  void ZeroData() override {
    if (data_.size() > 0) {
      std::memset(data_.data(), 0, data_.size());
    }
    loading_ = true;
  }

  BinIterator* GetIterator(uint32_t min_bin, uint32_t max_bin,
                           uint32_t most_freq_bin) const override {
    return new DenseSubByteBinIterator<BITS>(this, min_bin, max_bin, most_freq_bin);
  }

  inline uint8_t data(data_size_t idx) const {
    return ReadBinPtr(data_.data(), idx);
  }

  // -------------------------------------------------------------------------
  // CPU Histogram Construction:
  //   BITS=1: bitmask + popcount + masked ascending gradient sums (exact bit-identity)
  //   BITS=2: 4-bin register accumulators, 4 rows/byte (exact bit-identity)
  // -------------------------------------------------------------------------

  /*!
   * \brief Add the sums of one bin to the histogram, unless the bin is empty.
   *        A column can have fewer bins than its bit width allows (genotypes without missing values use 3 of 4), and
   *        its histogram has only those bins: the entry behind them belongs to the next feature, which another thread
   *        may be building, or lies past the buffer. Such bins hold no rows. Adding an all-zero bin changes nothing.
   */
  template <bool USE_HESSIAN, bool DOUBLE_COUNT>
  static inline void AddBinToHistogram(int bin, hist_t grad, hist_t hess, hist_cnt_t cnt, hist_t* out) {
    if constexpr (USE_HESSIAN) {
      if (grad != 0.0 || hess != 0.0) {
        out[bin * 2] += grad;
        out[bin * 2 + 1] += hess;
      }
    } else if (cnt != 0) {
      out[bin * 2] += grad;
      if constexpr (DOUBLE_COUNT) {
        out[bin * 2 + 1] += static_cast<hist_t>(cnt);
      } else {
        reinterpret_cast<hist_cnt_t*>(out + 1)[bin * 2] += cnt;
      }
    }
  }

  template <bool USE_INDICES, bool USE_HESSIAN, bool DOUBLE_COUNT = false>
  void ConstructHistogramInner(const data_size_t* data_indices,
                               data_size_t start, data_size_t end,
                               const score_t* ordered_gradients,
                               const score_t* ordered_hessians,
                               hist_t* out) const {
    const uint8_t* FALCATA_SB_RESTRICT data_ptr = data_.data();
    const score_t* FALCATA_SB_RESTRICT grad_ptr = ordered_gradients;
    const score_t* FALCATA_SB_RESTRICT hess_ptr = ordered_hessians;

    if constexpr (BITS == 1) {
      hist_t g0 = 0.0;
      hist_t g1 = 0.0;
      hist_t h0 = 0.0;
      hist_t h1 = 0.0;
      hist_cnt_t c0 = 0;
      hist_cnt_t c1 = 0;

      if constexpr (!USE_INDICES) {
        data_size_t i = start;
        if (subbyte_detail::UseBit1Popcount()) {
          // Leading rows before 64-row (8-byte) alignment.
          const data_size_t aligned_start = std::min<data_size_t>(end, (start + 63) & ~static_cast<data_size_t>(63));
          for (; i < aligned_start; ++i) {
            const uint32_t b = ReadBinPtr(data_ptr, i);
            if (b == 0u) {
              g0 += grad_ptr[i];
              if constexpr (USE_HESSIAN) {
                h0 += hess_ptr[i];
              } else {
                ++c0;
              }
            } else {
              g1 += grad_ptr[i];
              if constexpr (USE_HESSIAN) {
                h1 += hess_ptr[i];
              } else {
                ++c1;
              }
            }
          }
          // 64-row word loop with hardware popcount & masked bit-scan sums.
          const data_size_t aligned_end = end & ~static_cast<data_size_t>(63);
          for (; i < aligned_end; i += 64) {
            uint64_t w = 0ULL;
            std::memcpy(&w, data_ptr + (static_cast<size_t>(i) >> 3), sizeof(uint64_t));
            if constexpr (!USE_HESSIAN) {
              const hist_cnt_t n1 = static_cast<hist_cnt_t>(subbyte_detail::Popcount64(w));
              c1 += n1;
              c0 += static_cast<hist_cnt_t>(64) - n1;
            }
            if (w == 0ULL) {
              for (int bit = 0; bit < 64; ++bit) {
                g0 += grad_ptr[i + bit];
                if constexpr (USE_HESSIAN) {
                  h0 += hess_ptr[i + bit];
                }
              }
            } else if (w == ~0ULL) {
              for (int bit = 0; bit < 64; ++bit) {
                g1 += grad_ptr[i + bit];
                if constexpr (USE_HESSIAN) {
                  h1 += hess_ptr[i + bit];
                }
              }
            } else {
              uint64_t m1 = w;
              while (m1 != 0ULL) {
                const int bit = subbyte_detail::Ctz64(m1);
                g1 += grad_ptr[i + bit];
                if constexpr (USE_HESSIAN) {
                  h1 += hess_ptr[i + bit];
                }
                m1 &= m1 - 1ULL;
              }
              uint64_t m0 = ~w;
              while (m0 != 0ULL) {
                const int bit = subbyte_detail::Ctz64(m0);
                g0 += grad_ptr[i + bit];
                if constexpr (USE_HESSIAN) {
                  h0 += hess_ptr[i + bit];
                }
                m0 &= m0 - 1ULL;
              }
            }
          }
        }
        // Remaining rows (or all rows when FALCATA_BIT1_POPCOUNT=0).
        for (; i < end; ++i) {
          const uint32_t b = ReadBinPtr(data_ptr, i);
          if (b == 0u) {
            g0 += grad_ptr[i];
            if constexpr (USE_HESSIAN) {
              h0 += hess_ptr[i];
            } else {
              ++c0;
            }
          } else {
            g1 += grad_ptr[i];
            if constexpr (USE_HESSIAN) {
              h1 += hess_ptr[i];
            } else {
              ++c1;
            }
          }
        }
      } else {
        const data_size_t* FALCATA_SB_RESTRICT idx_ptr = data_indices;
        constexpr data_size_t pf_offset = 32;
        const data_size_t pf_end = end - pf_offset;
        data_size_t i = start;
        for (; i < pf_end; ++i) {
          PREFETCH_T0(data_ptr + (idx_ptr[i + pf_offset] >> 3));
          const uint32_t b = ReadBinPtr(data_ptr, idx_ptr[i]);
          if (b == 0u) {
            g0 += grad_ptr[i];
            if constexpr (USE_HESSIAN) {
              h0 += hess_ptr[i];
            } else {
              ++c0;
            }
          } else {
            g1 += grad_ptr[i];
            if constexpr (USE_HESSIAN) {
              h1 += hess_ptr[i];
            } else {
              ++c1;
            }
          }
        }
        for (; i < end; ++i) {
          const uint32_t b = ReadBinPtr(data_ptr, idx_ptr[i]);
          if (b == 0u) {
            g0 += grad_ptr[i];
            if constexpr (USE_HESSIAN) {
              h0 += hess_ptr[i];
            } else {
              ++c0;
            }
          } else {
            g1 += grad_ptr[i];
            if constexpr (USE_HESSIAN) {
              h1 += hess_ptr[i];
            } else {
              ++c1;
            }
          }
        }
      }

      AddBinToHistogram<USE_HESSIAN, DOUBLE_COUNT>(0, g0, h0, c0, out);
      AddBinToHistogram<USE_HESSIAN, DOUBLE_COUNT>(1, g1, h1, c1, out);
      return;
    } else {
      // BITS == 2: 4-bin register accumulators (genotypes 0/1/2/missing).
      hist_t g[4] = {0.0, 0.0, 0.0, 0.0};
      hist_t h[4] = {0.0, 0.0, 0.0, 0.0};
      hist_cnt_t c[4] = {0, 0, 0, 0};

      if constexpr (!USE_INDICES) {
        data_size_t i = start;
        const data_size_t aligned_start = std::min<data_size_t>(end, (start + 3) & ~static_cast<data_size_t>(3));
        for (; i < aligned_start; ++i) {
          const uint32_t b = ReadBinPtr(data_ptr, i);
          g[b] += grad_ptr[i];
          if constexpr (USE_HESSIAN) {
            h[b] += hess_ptr[i];
          } else {
            ++c[b];
          }
        }
        const data_size_t aligned_end = end & ~static_cast<data_size_t>(3);
        for (; i < aligned_end; i += 4) {
          const uint8_t packed = data_ptr[static_cast<size_t>(i) >> 2];
          const uint32_t b0 = packed & 3u;
          const uint32_t b1 = (packed >> 2) & 3u;
          const uint32_t b2 = (packed >> 4) & 3u;
          const uint32_t b3 = (packed >> 6) & 3u;
          g[b0] += grad_ptr[i];
          g[b1] += grad_ptr[i + 1];
          g[b2] += grad_ptr[i + 2];
          g[b3] += grad_ptr[i + 3];
          if constexpr (USE_HESSIAN) {
            h[b0] += hess_ptr[i];
            h[b1] += hess_ptr[i + 1];
            h[b2] += hess_ptr[i + 2];
            h[b3] += hess_ptr[i + 3];
          } else {
            ++c[b0];
            ++c[b1];
            ++c[b2];
            ++c[b3];
          }
        }
        for (; i < end; ++i) {
          const uint32_t b = ReadBinPtr(data_ptr, i);
          g[b] += grad_ptr[i];
          if constexpr (USE_HESSIAN) {
            h[b] += hess_ptr[i];
          } else {
            ++c[b];
          }
        }
      } else {
        const data_size_t* FALCATA_SB_RESTRICT idx_ptr = data_indices;
        constexpr data_size_t pf_offset = 32;
        const data_size_t pf_end = end - pf_offset;
        data_size_t i = start;
        for (; i < pf_end; ++i) {
          PREFETCH_T0(data_ptr + (idx_ptr[i + pf_offset] >> 2));
          const uint32_t b = ReadBinPtr(data_ptr, idx_ptr[i]);
          g[b] += grad_ptr[i];
          if constexpr (USE_HESSIAN) {
            h[b] += hess_ptr[i];
          } else {
            ++c[b];
          }
        }
        for (; i < end; ++i) {
          const uint32_t b = ReadBinPtr(data_ptr, idx_ptr[i]);
          g[b] += grad_ptr[i];
          if constexpr (USE_HESSIAN) {
            h[b] += hess_ptr[i];
          } else {
            ++c[b];
          }
        }
      }

      for (int b = 0; b < 4; ++b) {
        AddBinToHistogram<USE_HESSIAN, DOUBLE_COUNT>(b, g[b], h[b], c[b], out);
      }
    }
  }

  void ConstructHistogram(const data_size_t* data_indices, data_size_t start,
                          data_size_t end, const score_t* ordered_gradients,
                          const score_t* ordered_hessians,
                          hist_t* out) const override {
    ConstructHistogramInner<true, true>(data_indices, start, end, ordered_gradients, ordered_hessians, out);
  }

  void ConstructHistogram(data_size_t start, data_size_t end,
                          const score_t* ordered_gradients,
                          const score_t* ordered_hessians,
                          hist_t* out) const override {
    ConstructHistogramInner<false, true>(nullptr, start, end, ordered_gradients, ordered_hessians, out);
  }

  void ConstructHistogram(const data_size_t* data_indices, data_size_t start,
                          data_size_t end, const score_t* ordered_gradients,
                          hist_t* out) const override {
    ConstructHistogramInner<true, false>(data_indices, start, end, ordered_gradients, nullptr, out);
  }

  void ConstructHistogram(data_size_t start, data_size_t end,
                          const score_t* ordered_gradients,
                          hist_t* out) const override {
    ConstructHistogramInner<false, false>(nullptr, start, end, ordered_gradients, nullptr, out);
  }

  bool ConstructHistogramDoubleCount(const data_size_t* data_indices,
                                     data_size_t start, data_size_t end,
                                     const score_t* ordered_gradients,
                                     hist_t* out) const override {
    ConstructHistogramInner<true, false, true>(data_indices, start, end, ordered_gradients, nullptr, out);
    return true;
  }

  bool ConstructHistogramDoubleCount(data_size_t start, data_size_t end,
                                     const score_t* ordered_gradients,
                                     hist_t* out) const override {
    ConstructHistogramInner<false, false, true>(nullptr, start, end, ordered_gradients, nullptr, out);
    return true;
  }

  template <bool USE_INDICES, bool USE_HESSIAN, typename PACKED_HIST_T, int HIST_BITS>
  void ConstructHistogramIntInner(const data_size_t* data_indices,
                                  data_size_t start, data_size_t end,
                                  const score_t* ordered_gradients,
                                  hist_t* out) const {
    PACKED_HIST_T* out_ptr = reinterpret_cast<PACKED_HIST_T*>(out);
    const int16_t* gradients_ptr = reinterpret_cast<const int16_t*>(ordered_gradients);
    const uint8_t* data_ptr = data_.data();
    for (data_size_t i = start; i < end; ++i) {
      const data_size_t idx = USE_INDICES ? data_indices[i] : i;
      const uint32_t ti = static_cast<uint32_t>(ReadBinPtr(data_ptr, idx));
      const int16_t gradient_16 = gradients_ptr[i];
      if constexpr (USE_HESSIAN) {
        const PACKED_HIST_T packed = HIST_BITS == 8
            ? static_cast<PACKED_HIST_T>(gradient_16)
            : (static_cast<PACKED_HIST_T>(static_cast<int8_t>(gradient_16 >> 8)) << HIST_BITS) | (gradient_16 & 0xff);
        out_ptr[ti] += packed;
      } else {
        const PACKED_HIST_T packed = HIST_BITS == 8
            ? static_cast<PACKED_HIST_T>(gradient_16)
            : (static_cast<PACKED_HIST_T>(static_cast<int8_t>(gradient_16 >> 8)) << HIST_BITS) | 1;
        out_ptr[ti] += packed;
      }
    }
  }

  void ConstructHistogramInt8(const data_size_t* data_indices, data_size_t start,
                              data_size_t end, const score_t* ordered_gradients,
                              const score_t* /*ordered_hessians*/, hist_t* out) const override {
    ConstructHistogramIntInner<true, true, int16_t, 8>(data_indices, start, end, ordered_gradients, out);
  }
  void ConstructHistogramInt8(data_size_t start, data_size_t end,
                              const score_t* ordered_gradients,
                              const score_t* /*ordered_hessians*/, hist_t* out) const override {
    ConstructHistogramIntInner<false, true, int16_t, 8>(nullptr, start, end, ordered_gradients, out);
  }
  void ConstructHistogramInt8(const data_size_t* data_indices, data_size_t start,
                              data_size_t end, const score_t* ordered_gradients, hist_t* out) const override {
    ConstructHistogramIntInner<true, false, int16_t, 8>(data_indices, start, end, ordered_gradients, out);
  }
  void ConstructHistogramInt8(data_size_t start, data_size_t end,
                              const score_t* ordered_gradients, hist_t* out) const override {
    ConstructHistogramIntInner<false, false, int16_t, 8>(nullptr, start, end, ordered_gradients, out);
  }

  void ConstructHistogramInt16(const data_size_t* data_indices, data_size_t start,
                               data_size_t end, const score_t* ordered_gradients,
                               const score_t* /*ordered_hessians*/, hist_t* out) const override {
    ConstructHistogramIntInner<true, true, int32_t, 16>(data_indices, start, end, ordered_gradients, out);
  }
  void ConstructHistogramInt16(data_size_t start, data_size_t end,
                               const score_t* ordered_gradients,
                               const score_t* /*ordered_hessians*/, hist_t* out) const override {
    ConstructHistogramIntInner<false, true, int32_t, 16>(nullptr, start, end, ordered_gradients, out);
  }
  void ConstructHistogramInt16(const data_size_t* data_indices, data_size_t start,
                               data_size_t end, const score_t* ordered_gradients, hist_t* out) const override {
    ConstructHistogramIntInner<true, false, int32_t, 16>(data_indices, start, end, ordered_gradients, out);
  }
  void ConstructHistogramInt16(data_size_t start, data_size_t end,
                               const score_t* ordered_gradients, hist_t* out) const override {
    ConstructHistogramIntInner<false, false, int32_t, 16>(nullptr, start, end, ordered_gradients, out);
  }

  void ConstructHistogramInt32(const data_size_t* data_indices, data_size_t start,
                               data_size_t end, const score_t* ordered_gradients,
                               const score_t* /*ordered_hessians*/, hist_t* out) const override {
    ConstructHistogramIntInner<true, true, int64_t, 32>(data_indices, start, end, ordered_gradients, out);
  }
  void ConstructHistogramInt32(data_size_t start, data_size_t end,
                               const score_t* ordered_gradients,
                               const score_t* /*ordered_hessians*/, hist_t* out) const override {
    ConstructHistogramIntInner<false, true, int64_t, 32>(nullptr, start, end, ordered_gradients, out);
  }
  void ConstructHistogramInt32(const data_size_t* data_indices, data_size_t start,
                               data_size_t end, const score_t* ordered_gradients, hist_t* out) const override {
    ConstructHistogramIntInner<true, false, int64_t, 32>(data_indices, start, end, ordered_gradients, out);
  }
  void ConstructHistogramInt32(data_size_t start, data_size_t end,
                               const score_t* ordered_gradients, hist_t* out) const override {
    ConstructHistogramIntInner<false, false, int64_t, 32>(nullptr, start, end, ordered_gradients, out);
  }

  // -------------------------------------------------------------------------
  // Split partitioning (identical semantics to DenseBin<uint8_t, IS_4BIT>)
  // -------------------------------------------------------------------------
  template <bool MISS_IS_ZERO, bool MISS_IS_NA, bool MFB_IS_ZERO,
            bool MFB_IS_NA, bool USE_MIN_BIN>
  data_size_t SplitInner(uint32_t min_bin, uint32_t max_bin,
                         uint32_t default_bin, uint32_t most_freq_bin,
                         bool default_left, uint32_t threshold,
                         const data_size_t* data_indices, data_size_t cnt,
                         data_size_t* lte_indices,
                         data_size_t* gt_indices) const {
    auto th = static_cast<uint8_t>(threshold + min_bin);
    auto t_zero_bin = static_cast<uint8_t>(min_bin + default_bin);
    if (most_freq_bin == 0) {
      --th;
      --t_zero_bin;
    }
    const auto minb = static_cast<uint8_t>(min_bin);
    const auto maxb = static_cast<uint8_t>(max_bin);
    const uint8_t* FALCATA_SB_RESTRICT data_ptr = data_.data();
    data_size_t* lte_out = lte_indices;
    data_size_t* FALCATA_SB_RESTRICT gt_out = gt_indices;
    data_size_t lte_count = 0;
    data_size_t gt_count = 0;
    const bool mfb_goes_left = (most_freq_bin <= threshold);
    const bool missing_goes_left = (MISS_IS_ZERO || MISS_IS_NA) && default_left;
    const bool mfb_branch_left =
        ((MISS_IS_NA && MFB_IS_NA) || (MISS_IS_ZERO && MFB_IS_ZERO)) ? missing_goes_left : mfb_goes_left;

    // Precompute tiny 2- or 4-entry LUT: zero branches inside the row loop!
    bool go_left_lut[kNumBinsCap];
    for (uint8_t bin = 0; bin < static_cast<uint8_t>(kNumBinsCap); ++bin) {
      if (min_bin < max_bin) {
        if ((MISS_IS_ZERO && !MFB_IS_ZERO && bin == t_zero_bin) ||
            (MISS_IS_NA && !MFB_IS_NA && bin == maxb)) {
          go_left_lut[bin] = missing_goes_left;
        } else if ((USE_MIN_BIN && (bin < minb || bin > maxb)) ||
                   (!USE_MIN_BIN && bin == 0)) {
          go_left_lut[bin] = mfb_branch_left;
        } else {
          go_left_lut[bin] = (bin <= th);
        }
      } else {
        const bool max_bin_goes_left = (maxb <= th);
        const bool maxb_branch_left = (MISS_IS_NA && !MFB_IS_NA) ? missing_goes_left : max_bin_goes_left;
        if (MISS_IS_ZERO && !MFB_IS_ZERO && bin == t_zero_bin) {
          go_left_lut[bin] = missing_goes_left;
        } else if (bin != maxb) {
          go_left_lut[bin] = mfb_branch_left;
        } else {
          go_left_lut[bin] = maxb_branch_left;
        }
      }
    }

    constexpr data_size_t pf_offset = 32;
    const data_size_t pf_end = cnt - pf_offset;
    data_size_t i = 0;
    for (; i < pf_end; ++i) {
      PREFETCH_T0(data_ptr + (data_indices[i + pf_offset] >> kByteShift));
      const data_size_t idx = data_indices[i];
      const bool go_left = go_left_lut[ReadBinPtr(data_ptr, idx)];
      lte_out[lte_count] = idx;
      gt_out[gt_count] = idx;
      lte_count += static_cast<data_size_t>(go_left);
      gt_count += static_cast<data_size_t>(!go_left);
    }
    for (; i < cnt; ++i) {
      const data_size_t idx = data_indices[i];
      const bool go_left = go_left_lut[ReadBinPtr(data_ptr, idx)];
      lte_out[lte_count] = idx;
      gt_out[gt_count] = idx;
      lte_count += static_cast<data_size_t>(go_left);
      gt_count += static_cast<data_size_t>(!go_left);
    }
    return lte_count;
  }

  data_size_t Split(uint32_t min_bin, uint32_t max_bin, uint32_t default_bin,
                    uint32_t most_freq_bin, MissingType missing_type,
                    bool default_left, uint32_t threshold,
                    const data_size_t* data_indices, data_size_t cnt,
                    data_size_t* lte_indices,
                    data_size_t* gt_indices) const override {
#define SB_ARGS min_bin, max_bin, default_bin, most_freq_bin, default_left, threshold, data_indices, cnt, lte_indices, gt_indices
    if (missing_type == MissingType::None) {
      return SplitInner<false, false, false, false, true>(SB_ARGS);
    } else if (missing_type == MissingType::Zero) {
      if (default_bin == most_freq_bin) {
        return SplitInner<true, false, true, false, true>(SB_ARGS);
      } else {
        return SplitInner<true, false, false, false, true>(SB_ARGS);
      }
    } else {
      if (max_bin == most_freq_bin + min_bin && most_freq_bin > 0) {
        return SplitInner<false, true, false, true, true>(SB_ARGS);
      } else {
        return SplitInner<false, true, false, false, true>(SB_ARGS);
      }
    }
#undef SB_ARGS
  }

  data_size_t Split(uint32_t max_bin, uint32_t default_bin,
                    uint32_t most_freq_bin, MissingType missing_type,
                    bool default_left, uint32_t threshold,
                    const data_size_t* data_indices, data_size_t cnt,
                    data_size_t* lte_indices,
                    data_size_t* gt_indices) const override {
#define SB_ARGS 1, max_bin, default_bin, most_freq_bin, default_left, threshold, data_indices, cnt, lte_indices, gt_indices
    if (missing_type == MissingType::None) {
      return SplitInner<false, false, false, false, false>(SB_ARGS);
    } else if (missing_type == MissingType::Zero) {
      if (default_bin == most_freq_bin) {
        return SplitInner<true, false, true, false, false>(SB_ARGS);
      } else {
        return SplitInner<true, false, false, false, false>(SB_ARGS);
      }
    } else {
      if (max_bin == most_freq_bin + 1 && most_freq_bin > 0) {
        return SplitInner<false, true, false, true, false>(SB_ARGS);
      } else {
        return SplitInner<false, true, false, false, false>(SB_ARGS);
      }
    }
#undef SB_ARGS
  }

  template <bool USE_MIN_BIN>
  data_size_t SplitCategoricalInner(uint32_t min_bin, uint32_t max_bin,
                                    uint32_t most_freq_bin,
                                    const uint32_t* threshold, int num_threshold,
                                    const data_size_t* data_indices, data_size_t cnt,
                                    data_size_t* lte_indices, data_size_t* gt_indices) const {
    const size_t n_threshold = num_threshold > 0 ? static_cast<size_t>(num_threshold) : 0;
    const uint32_t offset = (most_freq_bin == 0) ? 1u : 0u;
    const bool default_goes_left =
        (most_freq_bin > 0 && Common::FindInBitset(threshold, n_threshold, most_freq_bin));
    bool go_left_lut[kNumBinsCap];
    for (uint32_t bin = 0; bin < static_cast<uint32_t>(kNumBinsCap); ++bin) {
      const bool is_default = USE_MIN_BIN ? (bin < min_bin || bin > max_bin) : (bin == 0);
      go_left_lut[bin] = is_default
                             ? default_goes_left
                             : Common::FindInBitset(threshold, n_threshold, bin - min_bin + offset);
    }
    const uint8_t* FALCATA_SB_RESTRICT data_ptr = data_.data();
    data_size_t lte_count = 0;
    data_size_t gt_count = 0;
    for (data_size_t i = 0; i < cnt; ++i) {
      const data_size_t idx = data_indices[i];
      const bool go_left = go_left_lut[ReadBinPtr(data_ptr, idx)];
      lte_indices[lte_count] = idx;
      gt_indices[gt_count] = idx;
      lte_count += static_cast<data_size_t>(go_left);
      gt_count += static_cast<data_size_t>(!go_left);
    }
    return lte_count;
  }

  data_size_t SplitCategorical(uint32_t min_bin, uint32_t max_bin,
                               uint32_t most_freq_bin,
                               const uint32_t* threshold, int num_threshold,
                               const data_size_t* data_indices, data_size_t cnt,
                               data_size_t* lte_indices,
                               data_size_t* gt_indices) const override {
    return SplitCategoricalInner<true>(min_bin, max_bin, most_freq_bin, threshold, num_threshold,
                                       data_indices, cnt, lte_indices, gt_indices);
  }

  data_size_t SplitCategorical(uint32_t max_bin, uint32_t most_freq_bin,
                               const uint32_t* threshold, int num_threshold,
                               const data_size_t* data_indices, data_size_t cnt,
                               data_size_t* lte_indices,
                               data_size_t* gt_indices) const override {
    return SplitCategoricalInner<false>(1, max_bin, most_freq_bin, threshold, num_threshold,
                                        data_indices, cnt, lte_indices, gt_indices);
  }

  data_size_t num_data() const override { return num_data_; }

  void* get_data() override { return data_.data(); }

  void FinishLoad() override { loading_ = false; }

  void LoadFromMemory(const void* memory,
                      const std::vector<data_size_t>& local_used_indices) override {
    loading_ = false;
    const uint8_t* mem_data = reinterpret_cast<const uint8_t*>(memory);
    const size_t nbytes = PackedBytes(num_data_);
    uint8_t seen = 0u;
    for (size_t b = 0; b < nbytes; ++b) {
      uint8_t packed = 0u;
      const data_size_t base = static_cast<data_size_t>(b << kByteShift);
      for (int lane = 0; lane < kValsPerByte && (base + lane) < num_data_; ++lane) {
        const data_size_t src_idx = local_used_indices.empty()
            ? base + lane : local_used_indices[static_cast<size_t>(base + lane)];
        const uint8_t v = static_cast<uint8_t>((mem_data[src_idx >> 1] >> ((src_idx & 1) << 2)) & 0xfu);
        seen = static_cast<uint8_t>(seen | v);
        packed = static_cast<uint8_t>(packed | ((v & (kNumBinsCap - 1)) << (lane << kBitShiftLog2)));
      }
      data_[b] = packed;
    }
    if (seen >= kNumBinsCap) {
      Log::Fatal("Binary dataset is corrupt: a %d-bit feature stores a bin beyond its %d bins", BITS, kNumBinsCap);
    }
  }

  void CopySubrow(const Bin* full_bin, const data_size_t* used_indices,
                  data_size_t num_used_indices) override {
    loading_ = false;
    auto other_bin = dynamic_cast<const DenseSubByteBin<BITS>*>(full_bin);
    CHECK_NOTNULL(other_bin);
    const uint8_t* src = other_bin->data_.data();
    const size_t used_bytes = PackedBytes(num_used_indices);
    for (size_t b = 0; b < used_bytes; ++b) {
      uint8_t packed = 0u;
      const data_size_t base = static_cast<data_size_t>(b << kByteShift);
      for (int lane = 0; lane < kValsPerByte && (base + lane) < num_used_indices; ++lane) {
        const uint8_t v = ReadBinPtr(src, used_indices[base + lane]);
        packed = static_cast<uint8_t>(packed | (v << (lane << kBitShiftLog2)));
      }
      data_[b] = packed;
    }
    if (used_bytes < data_.size()) {
      std::memset(data_.data() + used_bytes, 0, data_.size() - used_bytes);
    }
  }

  // Binary dataset files hold a feature of at most 16 bins in 4 bits (DenseBin<uint8_t, true>), whatever its
  // width in memory, so that files from before 1-bit and 2-bit storage load, and older versions read new ones.
  static size_t SerializedBytes(data_size_t num_data) { return (static_cast<size_t>(num_data) + 1) / 2; }

  void SaveBinaryToFile(BinaryWriter* writer) const override {
    std::vector<uint8_t> nibbles(SerializedBytes(num_data_), 0);
    const uint8_t* src = data_.data();
    for (data_size_t i = 0; i < num_data_; ++i) {
      nibbles[static_cast<size_t>(i >> 1)] |= static_cast<uint8_t>(ReadBinPtr(src, i) << ((i & 1) << 2));
    }
    writer->AlignedWrite(nibbles.data(), nibbles.size());
  }

  size_t SizesInByte() const override {
    return VirtualFileWriter::AlignedSize(SerializedBytes(num_data_));
  }

  uint32_t MaxStoredBin() const override {
    const uint8_t* ptr = data_.data();
    const size_t n = data_.size();
    uint32_t mx = 0u;
    if constexpr (BITS == 1) {
      for (size_t i = 0; i < n; ++i) {
        if (ptr[i] != 0u) return 1u;
      }
      return 0u;
    } else {
      for (size_t i = 0; i < n; ++i) {
        const uint8_t b = ptr[i];
        mx = std::max<uint32_t>(mx, b & 3u);
        mx = std::max<uint32_t>(mx, (b >> 2) & 3u);
        mx = std::max<uint32_t>(mx, (b >> 4) & 3u);
        mx = std::max<uint32_t>(mx, (b >> 6) & 3u);
        if (mx == 3u) return 3u;
      }
      return mx;
    }
  }

  size_t SerializedSize(const void*, size_t available, data_size_t num_all_data) const override {
    const size_t need = VirtualFileWriter::AlignedSize(SerializedBytes(num_all_data));
    if (num_all_data < 0 || need > available) {
      Log::Fatal("Binary dataset is corrupt: %d-bit dense bin data of %d rows needs %zu bytes, %zu left",
                 BITS, num_all_data, need, available);
    }
    return need;
  }

  DenseSubByteBin<BITS>* Clone() override {
    return new DenseSubByteBin<BITS>(*this);
  }

  const void* GetColWiseData(uint8_t* bit_type, bool* is_sparse,
                             std::vector<BinIterator*>* bin_iterator,
                             const int /*num_threads*/) const override {
    *is_sparse = false;
    *bit_type = static_cast<uint8_t>(BITS);
    bin_iterator->clear();
    return reinterpret_cast<const void*>(data_.data());
  }

  const void* GetColWiseData(uint8_t* bit_type, bool* is_sparse,
                             BinIterator** bin_iterator) const override {
    *is_sparse = false;
    *bit_type = static_cast<uint8_t>(BITS);
    *bin_iterator = nullptr;
    return reinterpret_cast<const void*>(data_.data());
  }

  const void* DenseData(uint8_t* bit_type) const override {
    *bit_type = static_cast<uint8_t>(BITS);
    return data_.data();
  }

 private:
#ifdef USE_CUDA
  using DataAllocator = CHAllocator<uint8_t>;
#else
  using DataAllocator = Common::AlignmentAllocator<uint8_t, kAlignedSize>;
#endif

  class DataBuffer {
   public:
    DataBuffer() = default;
    DataBuffer(const DataBuffer& other) {
      if (other.size_ > 0) {
        Allocate(other.size_, false);
        std::memcpy(ptr_, other.ptr_, other.size_);
      }
    }
    DataBuffer& operator=(const DataBuffer& other) {
      if (this != &other) {
        DataBuffer tmp(other);
        Swap(tmp);
      }
      return *this;
    }
    DataBuffer(DataBuffer&& other) noexcept
        : ptr_(other.ptr_), size_(other.size_), capacity_(other.capacity_) {
      other.ptr_ = nullptr;
      other.size_ = 0;
      other.capacity_ = 0;
    }
    DataBuffer& operator=(DataBuffer&& other) noexcept {
      if (this != &other) {
        Reset();
        ptr_ = other.ptr_;
        size_ = other.size_;
        capacity_ = other.capacity_;
        other.ptr_ = nullptr;
        other.size_ = 0;
        other.capacity_ = 0;
      }
      return *this;
    }
    ~DataBuffer() { Reset(); }

    void Allocate(size_t count, bool zero_init) {
      Reset();
      if (count == 0) return;
      ptr_ = DataAllocator().allocate(count);
      size_ = count;
      capacity_ = count;
      if (zero_init) {
        std::memset(ptr_, 0, count);
      }
    }
    void resize(size_t new_size, uint8_t fill_value) {
      if (new_size <= capacity_) {
        if (new_size > size_) {
          std::memset(ptr_ + size_, fill_value, new_size - size_);
        }
        size_ = new_size;
        return;
      }
      uint8_t* new_ptr = DataAllocator().allocate(new_size);
      if (size_ > 0) {
        std::memcpy(new_ptr, ptr_, size_);
      }
      if (new_size > size_) {
        std::memset(new_ptr + size_, fill_value, new_size - size_);
      }
      Reset();
      ptr_ = new_ptr;
      size_ = new_size;
      capacity_ = new_size;
    }
    uint8_t* data() { return ptr_; }
    const uint8_t* data() const { return ptr_; }
    size_t size() const { return size_; }
    uint8_t& operator[](size_t idx) { return ptr_[idx]; }
    const uint8_t& operator[](size_t idx) const { return ptr_[idx]; }

   private:
    void Reset() {
      if (ptr_ != nullptr) {
        DataAllocator().deallocate(ptr_, capacity_);
        ptr_ = nullptr;
        size_ = 0;
        capacity_ = 0;
      }
    }
    void Swap(DataBuffer& other) noexcept {
      std::swap(ptr_, other.ptr_);
      std::swap(size_, other.size_);
      std::swap(capacity_, other.capacity_);
    }
    uint8_t* ptr_ = nullptr;
    size_t size_ = 0;
    size_t capacity_ = 0;
  };

  data_size_t num_data_;
  bool loading_ = true;
  DataBuffer data_;
};

template <int BITS>
inline uint32_t DenseSubByteBinIterator<BITS>::RawGet(data_size_t idx) {
  return static_cast<uint32_t>(bin_data_->data(idx));
}

template <int BITS>
inline uint32_t DenseSubByteBinIterator<BITS>::Get(data_size_t idx) {
  const uint8_t ret = bin_data_->data(idx);
  if (ret >= min_bin_ && ret <= max_bin_) {
    return static_cast<uint32_t>(ret - min_bin_ + offset_);
  }
  return static_cast<uint32_t>(most_freq_bin_);
}

}  // namespace Falcata

#endif  // FALCATA_SRC_IO_DENSE_SUBBYTE_BIN_HPP_
