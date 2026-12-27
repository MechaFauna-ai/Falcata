/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_SRC_IO_DENSE_BIN_HPP_
#define FALCATA_SRC_IO_DENSE_BIN_HPP_

#include <Falcata/bin.h>
#include <Falcata/cuda/vector_cudahost.h>
#include <Falcata/utils/sse2_neon.h>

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

#if (defined(__SSE2__) || (defined(_M_X64) && !defined(_M_ARM64EC)) || \
     (defined(_M_IX86_FP) && _M_IX86_FP >= 2)) && !defined(SCORE_T_USE_DOUBLE)
#include <emmintrin.h>
#define FALCATA_DB_USE_SSE2 1
#elif FALCATA_SSE2_NEON && !defined(SCORE_T_USE_DOUBLE)
#define FALCATA_DB_USE_SSE2 1
#else
#define FALCATA_DB_USE_SSE2 0
#endif

#if defined(_MSC_VER)
#define FALCATA_DB_RESTRICT __restrict
#elif defined(__GNUC__) || defined(__clang__)
#define FALCATA_DB_RESTRICT __restrict__
#else
#define FALCATA_DB_RESTRICT
#endif

namespace Falcata {

template <typename VAL_T, bool IS_4BIT>
class DenseBin;

template <typename VAL_T, bool IS_4BIT>
class DenseBinIterator : public BinIterator {
 public:
  explicit DenseBinIterator(const DenseBin<VAL_T, IS_4BIT>* bin_data,
                            uint32_t min_bin, uint32_t max_bin,
                            uint32_t most_freq_bin)
      : bin_data_(bin_data),
        min_bin_(static_cast<VAL_T>(min_bin)),
        max_bin_(static_cast<VAL_T>(max_bin)),
        most_freq_bin_(static_cast<VAL_T>(most_freq_bin)) {
    if (most_freq_bin_ == 0) {
      offset_ = 1;
    } else {
      offset_ = 0;
    }
  }
  inline uint32_t RawGet(data_size_t idx) override;
  inline uint32_t Get(data_size_t idx) override;
  inline void Reset(data_size_t) override {}

 private:
  const DenseBin<VAL_T, IS_4BIT>* bin_data_;
  VAL_T min_bin_;
  VAL_T max_bin_;
  VAL_T most_freq_bin_;
  uint8_t offset_;
};
/*!
 * \brief Used to store bins for dense feature
 * Use template to reduce memory cost
 */
template <typename VAL_T, bool IS_4BIT>
class DenseBin : public Bin {
 public:
  friend DenseBinIterator<VAL_T, IS_4BIT>;
  explicit DenseBin(data_size_t num_data, bool zero_init = true)
      : num_data_(num_data) {
    CHECK_GE(num_data_, 0);
    // data_ must start zeroed for incremental Push (rows in the most-frequent bin
    // are never pushed). Callers that immediately overwrite every entry (LoadFromMemory,
    // CopySubrow) pass zero_init=false to avoid a wasted memset and unused 4-bit buf_.
    if (IS_4BIT) {
      CHECK_EQ(sizeof(VAL_T), 1);
      const size_t packed_bytes = (static_cast<size_t>(num_data_) + 1) / 2;
      data_.Allocate(packed_bytes, zero_init);
      if (zero_init) {
        // buf_ (the odd-nibble buffer) is zeroed by calloc: the kernel supplies the zero pages on first touch,
        // and a construct that never writes the odd nibbles (the GPU binner
        // writes the packed bins itself) never touches them
        buf_.reset(static_cast<uint8_t*>(std::calloc(packed_bytes, 1)));
        if (buf_ == nullptr && packed_bytes > 0) {
          throw std::bad_alloc();
        }
      }
    } else {
      data_.Allocate(static_cast<size_t>(num_data_), zero_init);
    }
  }

  ~DenseBin() {}

  void Push(int, data_size_t idx, uint32_t value) override {
    if (IS_4BIT) {
      const int i1 = idx >> 1;
      const int i2 = (idx & 1) << 2;
      const uint8_t val = static_cast<uint8_t>(value) << i2;
      if (buf_ == nullptr) {
        // loading has finished (FinishLoad / SetLoadedFromRawData merged the
        // odd nibbles into data_): update this row's nibble in place
        data_[i1] = static_cast<uint8_t>((data_[i1] & ~(0xf << i2)) | val);
      } else if (i2 == 0) {
        data_[i1] = val;
      } else {
        buf_.get()[i1] = val;
      }
    } else {
      data_[idx] = static_cast<VAL_T>(value);
    }
  }

  void PushBlock(int tid, data_size_t start_idx, data_size_t count, const uint32_t* bins) override {
    for (data_size_t i = 0; i < count; ++i) {
      if (bins[i] != kSkipBin) {
        // qualified call devirtualizes and inlines the per-record push
        DenseBin<VAL_T, IS_4BIT>::Push(tid, start_idx + i, bins[i]);
      }
    }
  }

  void PushIndexedBlock(int tid, data_size_t count,
                        const data_size_t* indices, const uint32_t* bins) override {
    for (data_size_t i = 0; i < count; ++i) {
      if (bins[i] != kSkipBin) {
        DenseBin<VAL_T, IS_4BIT>::Push(tid, indices[i], bins[i]);
      }
    }
  }

  void ReSize(data_size_t num_data) override {
    if (num_data_ != num_data) {
      const size_t old_bytes = (static_cast<size_t>(num_data_) + 1) / 2;
      num_data_ = num_data;
      if (IS_4BIT) {
        data_.resize((num_data_ + 1) / 2, static_cast<VAL_T>(0));
        if ((num_data_ & 1) != 0) {
          data_[num_data_ >> 1] &= static_cast<VAL_T>(0x0f);
        }
        if (buf_ != nullptr) {
          // still loading: the odd-nibble buffer follows the new size
          buf_ = CopyOddNibbles(buf_.get(), old_bytes, (static_cast<size_t>(num_data_) + 1) / 2);
        }
      } else {
        data_.resize(num_data_);
      }
    }
  }

  void SetLoadedFromRawData() override {
    if (IS_4BIT) {
      // both nibbles were written directly into data_; drop the odd-nibble
      // accumulation buffer so FinishLoad skips the merge
      buf_.reset();
    }
  }

  void ZeroData() override {
    if (data_.size() > 0) {
      std::memset(data_.data(), 0, data_.size() * sizeof(VAL_T));
    }
    if (IS_4BIT && buf_ != nullptr) {
      const size_t packed_bytes = (static_cast<size_t>(num_data_) + 1) / 2;
      std::memset(buf_.get(), 0, packed_bytes);
    }
  }

  BinIterator* GetIterator(uint32_t min_bin, uint32_t max_bin,
                           uint32_t most_freq_bin) const override;

  static inline VAL_T ReadBinPtr(const VAL_T* data_ptr, data_size_t idx) {
    if (IS_4BIT) {
      return (data_ptr[idx >> 1] >> ((idx & 1) << 2)) & 0xf;
    } else {
      return data_ptr[idx];
    }
  }

  template <bool USE_INDICES, bool USE_PREFETCH, bool USE_HESSIAN,
            bool DOUBLE_COUNT = false>
  void ConstructHistogramInner(const data_size_t* data_indices,
                               data_size_t start, data_size_t end,
                               const score_t* ordered_gradients,
                               const score_t* ordered_hessians,
                               hist_t* out) const {
    data_size_t i = start;
    const VAL_T* FALCATA_DB_RESTRICT data_ptr = data_.data();
    const data_size_t* FALCATA_DB_RESTRICT idx_ptr = data_indices;
    const score_t* FALCATA_DB_RESTRICT grad_ptr = ordered_gradients;
    const score_t* FALCATA_DB_RESTRICT hess_ptr = ordered_hessians;
    hist_t* out_ptr = out;
    hist_cnt_t* cnt = reinterpret_cast<hist_cnt_t*>(out + 1);

#if FALCATA_DB_USE_SSE2
    if constexpr (std::is_same<hist_t, double>::value &&
                  (USE_HESSIAN || DOUBLE_COUNT)) {
      const __m128d one = _mm_set1_pd(1.0);
      auto acc4 = [=](const data_size_t base_i,
                      const uint32_t ti0, const uint32_t ti1,
                      const uint32_t ti2, const uint32_t ti3) {
        if constexpr (USE_HESSIAN) {
          hist_t* FALCATA_DB_RESTRICT hist_out = out_ptr;
          const __m128 g4 = _mm_loadu_ps(grad_ptr + base_i);
          const __m128 h4 = _mm_loadu_ps(hess_ptr + base_i);
          const __m128 gh_lo = _mm_unpacklo_ps(g4, h4);
          const __m128 gh_hi = _mm_unpackhi_ps(g4, h4);
          const __m128d gh0 = _mm_cvtps_pd(gh_lo);
          const __m128d gh1 = _mm_cvtps_pd(_mm_movehl_ps(gh_lo, gh_lo));
          const __m128d gh2 = _mm_cvtps_pd(gh_hi);
          const __m128d gh3 = _mm_cvtps_pd(_mm_movehl_ps(gh_hi, gh_hi));
          _mm_storeu_pd(hist_out + ti0, _mm_add_pd(_mm_loadu_pd(hist_out + ti0), gh0));
          _mm_storeu_pd(hist_out + ti1, _mm_add_pd(_mm_loadu_pd(hist_out + ti1), gh1));
          _mm_storeu_pd(hist_out + ti2, _mm_add_pd(_mm_loadu_pd(hist_out + ti2), gh2));
          _mm_storeu_pd(hist_out + ti3, _mm_add_pd(_mm_loadu_pd(hist_out + ti3), gh3));
        } else {
          hist_t* FALCATA_DB_RESTRICT hist_out = out_ptr;
          const __m128 g4 = _mm_loadu_ps(grad_ptr + base_i);
          const __m128d g01 = _mm_cvtps_pd(g4);
          const __m128d g23 = _mm_cvtps_pd(_mm_movehl_ps(g4, g4));
          const __m128d gc0 = _mm_unpacklo_pd(g01, one);
          const __m128d gc1 = _mm_unpackhi_pd(g01, one);
          const __m128d gc2 = _mm_unpacklo_pd(g23, one);
          const __m128d gc3 = _mm_unpackhi_pd(g23, one);
          _mm_storeu_pd(hist_out + ti0, _mm_add_pd(_mm_loadu_pd(hist_out + ti0), gc0));
          _mm_storeu_pd(hist_out + ti1, _mm_add_pd(_mm_loadu_pd(hist_out + ti1), gc1));
          _mm_storeu_pd(hist_out + ti2, _mm_add_pd(_mm_loadu_pd(hist_out + ti2), gc2));
          _mm_storeu_pd(hist_out + ti3, _mm_add_pd(_mm_loadu_pd(hist_out + ti3), gc3));
        }
      };
      auto acc1 = [=](const data_size_t cur_i, const uint32_t ti) {
        if constexpr (USE_HESSIAN) {
          const __m128d gh = _mm_set_pd(static_cast<double>(hess_ptr[cur_i]),
                                        static_cast<double>(grad_ptr[cur_i]));
          _mm_storeu_pd(out_ptr + ti, _mm_add_pd(_mm_loadu_pd(out_ptr + ti), gh));
        } else {
          const __m128d gc = _mm_set_pd(1.0, static_cast<double>(grad_ptr[cur_i]));
          _mm_storeu_pd(out_ptr + ti, _mm_add_pd(_mm_loadu_pd(out_ptr + ti), gc));
        }
      };
      if constexpr (IS_4BIT && !USE_INDICES) {
        if ((i & 1) != 0 && i < end) {
          acc1(i, static_cast<uint32_t>(ReadBinPtr(data_ptr, i)) << 1);
          ++i;
        }
        for (; i < end - 3; i += 4) {
          const uint8_t b0 = static_cast<uint8_t>(data_ptr[i >> 1]);
          const uint8_t b1 = static_cast<uint8_t>(data_ptr[(i >> 1) + 1]);
          acc4(i,
               static_cast<uint32_t>(b0 & 0xf) << 1,
               static_cast<uint32_t>(b0 >> 4) << 1,
               static_cast<uint32_t>(b1 & 0xf) << 1,
               static_cast<uint32_t>(b1 >> 4) << 1);
        }
      } else {
        if (USE_PREFETCH) {
          const data_size_t pf_offset = 64 / sizeof(VAL_T);
          const data_size_t pf_end = end - pf_offset;
          for (; i < pf_end - 3; i += 4) {
            const auto pf0 = USE_INDICES ? idx_ptr[i + pf_offset] : (i + pf_offset);
            const auto pf1 = USE_INDICES ? idx_ptr[i + pf_offset + 1] : (i + pf_offset + 1);
            const auto pf2 = USE_INDICES ? idx_ptr[i + pf_offset + 2] : (i + pf_offset + 2);
            const auto pf3 = USE_INDICES ? idx_ptr[i + pf_offset + 3] : (i + pf_offset + 3);
            if (IS_4BIT) {
              PREFETCH_T0(data_ptr + (pf0 >> 1));
              PREFETCH_T0(data_ptr + (pf1 >> 1));
              PREFETCH_T0(data_ptr + (pf2 >> 1));
              PREFETCH_T0(data_ptr + (pf3 >> 1));
            } else {
              PREFETCH_T0(data_ptr + pf0);
              PREFETCH_T0(data_ptr + pf1);
              PREFETCH_T0(data_ptr + pf2);
              PREFETCH_T0(data_ptr + pf3);
            }
            const auto idx0 = USE_INDICES ? idx_ptr[i] : i;
            const auto idx1 = USE_INDICES ? idx_ptr[i + 1] : (i + 1);
            const auto idx2 = USE_INDICES ? idx_ptr[i + 2] : (i + 2);
            const auto idx3 = USE_INDICES ? idx_ptr[i + 3] : (i + 3);
            acc4(i,
                 static_cast<uint32_t>(ReadBinPtr(data_ptr, idx0)) << 1,
                 static_cast<uint32_t>(ReadBinPtr(data_ptr, idx1)) << 1,
                 static_cast<uint32_t>(ReadBinPtr(data_ptr, idx2)) << 1,
                 static_cast<uint32_t>(ReadBinPtr(data_ptr, idx3)) << 1);
          }
        }
        for (; i < end - 3; i += 4) {
          const auto idx0 = USE_INDICES ? idx_ptr[i] : i;
          const auto idx1 = USE_INDICES ? idx_ptr[i + 1] : (i + 1);
          const auto idx2 = USE_INDICES ? idx_ptr[i + 2] : (i + 2);
          const auto idx3 = USE_INDICES ? idx_ptr[i + 3] : (i + 3);
          acc4(i,
               static_cast<uint32_t>(ReadBinPtr(data_ptr, idx0)) << 1,
               static_cast<uint32_t>(ReadBinPtr(data_ptr, idx1)) << 1,
               static_cast<uint32_t>(ReadBinPtr(data_ptr, idx2)) << 1,
               static_cast<uint32_t>(ReadBinPtr(data_ptr, idx3)) << 1);
        }
      }
      for (; i < end; ++i) {
        const auto idx = USE_INDICES ? idx_ptr[i] : i;
        acc1(i, static_cast<uint32_t>(ReadBinPtr(data_ptr, idx)) << 1);
      }
      return;
    }
#endif
    {
      if (USE_PREFETCH) {
        const data_size_t pf_offset = 64 / sizeof(VAL_T);
        const data_size_t pf_end = end - pf_offset;
        for (; i < pf_end; ++i) {
          const auto idx = USE_INDICES ? idx_ptr[i] : i;
          const auto pf_idx =
              USE_INDICES ? idx_ptr[i + pf_offset] : i + pf_offset;
          if (IS_4BIT) {
            PREFETCH_T0(data_ptr + (pf_idx >> 1));
          } else {
            PREFETCH_T0(data_ptr + pf_idx);
          }
          const auto ti = static_cast<uint32_t>(ReadBinPtr(data_ptr, idx)) << 1;
          if (USE_HESSIAN) {
            out_ptr[ti] += grad_ptr[i];
            out_ptr[ti + 1] += hess_ptr[i];
          } else if constexpr (DOUBLE_COUNT) {
            out_ptr[ti] += grad_ptr[i];
            out_ptr[ti + 1] += 1.0;
          } else {
            out_ptr[ti] += grad_ptr[i];
            ++cnt[ti];
          }
        }
      }
      for (; i < end; ++i) {
        const auto idx = USE_INDICES ? idx_ptr[i] : i;
        const auto ti = static_cast<uint32_t>(ReadBinPtr(data_ptr, idx)) << 1;
        if (USE_HESSIAN) {
          out_ptr[ti] += grad_ptr[i];
          out_ptr[ti + 1] += hess_ptr[i];
        } else if constexpr (DOUBLE_COUNT) {
          out_ptr[ti] += grad_ptr[i];
          out_ptr[ti + 1] += 1.0;
        } else {
          out_ptr[ti] += grad_ptr[i];
          ++cnt[ti];
        }
      }
    }
  }

  void ConstructHistogram(const data_size_t* data_indices, data_size_t start,
                          data_size_t end, const score_t* ordered_gradients,
                          const score_t* ordered_hessians,
                          hist_t* out) const override {
    ConstructHistogramInner<true, true, true>(
        data_indices, start, end, ordered_gradients, ordered_hessians, out);
  }

  void ConstructHistogram(data_size_t start, data_size_t end,
                          const score_t* ordered_gradients,
                          const score_t* ordered_hessians,
                          hist_t* out) const override {
    ConstructHistogramInner<false, false, true>(
        nullptr, start, end, ordered_gradients, ordered_hessians, out);
  }

  void ConstructHistogram(const data_size_t* data_indices, data_size_t start,
                          data_size_t end, const score_t* ordered_gradients,
                          hist_t* out) const override {
    ConstructHistogramInner<true, true, false>(data_indices, start, end,
                                               ordered_gradients, nullptr, out);
  }

  void ConstructHistogram(data_size_t start, data_size_t end,
                          const score_t* ordered_gradients,
                          hist_t* out) const override {
    ConstructHistogramInner<false, false, false>(
        nullptr, start, end, ordered_gradients, nullptr, out);
  }

  bool ConstructHistogramDoubleCount(const data_size_t* data_indices,
                                     data_size_t start, data_size_t end,
                                     const score_t* ordered_gradients,
                                     hist_t* out) const override {
#if FALCATA_DB_USE_SSE2
    // Not for 4-bit bins: with at most 16 bins, consecutive gathered rows often
    // hit the same bin, and the 128-bit read-modify-write chain through the
    // histogram is ~25% slower than the scalar int-count loop on the E-cores of
    // a hybrid CPU (Core Ultra 9 285K). Returning false keeps master's path.
    if constexpr (std::is_same<hist_t, double>::value && !IS_4BIT) {
      ConstructHistogramInner<true, true, false, true>(
          data_indices, start, end, ordered_gradients, nullptr, out);
      return true;
    }
#endif
    (void)data_indices;
    (void)start;
    (void)end;
    (void)ordered_gradients;
    (void)out;
    return false;
  }

  bool ConstructHistogramDoubleCount(data_size_t start, data_size_t end,
                                     const score_t* ordered_gradients,
                                     hist_t* out) const override {
#if FALCATA_DB_USE_SSE2
    if constexpr (std::is_same<hist_t, double>::value) {
      ConstructHistogramInner<false, false, false, true>(
          nullptr, start, end, ordered_gradients, nullptr, out);
      return true;
    }
#endif
    (void)start;
    (void)end;
    (void)ordered_gradients;
    (void)out;
    return false;
  }


  template <bool USE_INDICES, bool USE_PREFETCH, bool USE_HESSIAN, typename PACKED_HIST_T, int HIST_BITS>
  void ConstructHistogramIntInner(const data_size_t* data_indices,
                               data_size_t start, data_size_t end,
                               const score_t* ordered_gradients,
                               hist_t* out) const {
    data_size_t i = start;
    PACKED_HIST_T* out_ptr = reinterpret_cast<PACKED_HIST_T*>(out);
    const int16_t* gradients_ptr = reinterpret_cast<const int16_t*>(ordered_gradients);
    const VAL_T* data_ptr_base = data_.data();
    if (USE_PREFETCH) {
      const data_size_t pf_offset = 64 / sizeof(VAL_T);
      const data_size_t pf_end = end - pf_offset;
      for (; i < pf_end; ++i) {
        const auto idx = USE_INDICES ? data_indices[i] : i;
        const auto pf_idx =
            USE_INDICES ? data_indices[i + pf_offset] : i + pf_offset;
        if (IS_4BIT) {
          PREFETCH_T0(data_ptr_base + (pf_idx >> 1));
        } else {
          PREFETCH_T0(data_ptr_base + pf_idx);
        }
        const auto ti = static_cast<uint32_t>(data(idx));
        const int16_t gradient_16 = gradients_ptr[i];
        if (USE_HESSIAN) {
          const PACKED_HIST_T gradient_packed = HIST_BITS == 8 ? gradient_16 :
            (static_cast<PACKED_HIST_T>(static_cast<int8_t>(gradient_16 >> 8)) << HIST_BITS) | (gradient_16 & 0xff);
          out_ptr[ti] += gradient_packed;
        } else {
          const PACKED_HIST_T gradient_packed = HIST_BITS == 8 ? gradient_16 :
            (static_cast<PACKED_HIST_T>(static_cast<int8_t>(gradient_16 >> 8)) << HIST_BITS) | (1);
          out_ptr[ti] += gradient_packed;
        }
      }
    }
    for (; i < end; ++i) {
      const auto idx = USE_INDICES ? data_indices[i] : i;
      const auto ti = static_cast<uint32_t>(data(idx));
      const int16_t gradient_16 = gradients_ptr[i];
      if (USE_HESSIAN) {
        const PACKED_HIST_T gradient_packed = HIST_BITS == 8 ? gradient_16 :
            (static_cast<PACKED_HIST_T>(static_cast<int8_t>(gradient_16 >> 8)) << HIST_BITS) | (gradient_16 & 0xff);
        out_ptr[ti] += gradient_packed;
      } else {
        const PACKED_HIST_T gradient_packed = HIST_BITS == 8 ? gradient_16 :
            (static_cast<PACKED_HIST_T>(static_cast<int8_t>(gradient_16 >> 8)) << HIST_BITS) | (1);
        out_ptr[ti] += gradient_packed;
      }
    }
  }

  void ConstructHistogramInt8(const data_size_t* data_indices, data_size_t start,
                          data_size_t end, const score_t* ordered_gradients,
                          const score_t* /*ordered_hessians*/,
                          hist_t* out) const override {
    ConstructHistogramIntInner<true, true, true, int16_t, 8>(
        data_indices, start, end, ordered_gradients, out);
  }

  void ConstructHistogramInt8(data_size_t start, data_size_t end,
                          const score_t* ordered_gradients,
                          const score_t* /*ordered_hessians*/,
                          hist_t* out) const override {
    ConstructHistogramIntInner<false, false, true, int16_t, 8>(
        nullptr, start, end, ordered_gradients, out);
  }

  void ConstructHistogramInt8(const data_size_t* data_indices, data_size_t start,
                          data_size_t end, const score_t* ordered_gradients,
                          hist_t* out) const override {
    ConstructHistogramIntInner<true, true, false, int16_t, 8>(
      data_indices, start, end, ordered_gradients, out);
  }

  void ConstructHistogramInt8(data_size_t start, data_size_t end,
                          const score_t* ordered_gradients,
                          hist_t* out) const override {
    ConstructHistogramIntInner<false, false, false, int16_t, 8>(
        nullptr, start, end, ordered_gradients, out);
  }

  void ConstructHistogramInt16(const data_size_t* data_indices, data_size_t start,
                          data_size_t end, const score_t* ordered_gradients,
                          const score_t* /*ordered_hessians*/,
                          hist_t* out) const override {
    ConstructHistogramIntInner<true, true, true, int32_t, 16>(
        data_indices, start, end, ordered_gradients, out);
  }

  void ConstructHistogramInt16(data_size_t start, data_size_t end,
                          const score_t* ordered_gradients,
                          const score_t* /*ordered_hessians*/,
                          hist_t* out) const override {
    ConstructHistogramIntInner<false, false, true, int32_t, 16>(
        nullptr, start, end, ordered_gradients, out);
  }

  void ConstructHistogramInt16(const data_size_t* data_indices, data_size_t start,
                          data_size_t end, const score_t* ordered_gradients,
                          hist_t* out) const override {
    ConstructHistogramIntInner<true, true, false, int32_t, 16>(
      data_indices, start, end, ordered_gradients, out);
  }

  void ConstructHistogramInt16(data_size_t start, data_size_t end,
                          const score_t* ordered_gradients,
                          hist_t* out) const override {
    ConstructHistogramIntInner<false, false, false, int32_t, 16>(
        nullptr, start, end, ordered_gradients, out);
  }

  void ConstructHistogramInt32(const data_size_t* data_indices, data_size_t start,
                          data_size_t end, const score_t* ordered_gradients,
                          const score_t* /*ordered_hessians*/,
                          hist_t* out) const override {
    ConstructHistogramIntInner<true, true, true, int64_t, 32>(
        data_indices, start, end, ordered_gradients, out);
  }

  void ConstructHistogramInt32(data_size_t start, data_size_t end,
                          const score_t* ordered_gradients,
                          const score_t* /*ordered_hessians*/,
                          hist_t* out) const override {
    ConstructHistogramIntInner<false, false, true, int64_t, 32>(
        nullptr, start, end, ordered_gradients, out);
  }

  void ConstructHistogramInt32(const data_size_t* data_indices, data_size_t start,
                          data_size_t end, const score_t* ordered_gradients,
                          hist_t* out) const override {
    ConstructHistogramIntInner<true, true, false, int64_t, 32>(
      data_indices, start, end, ordered_gradients, out);
  }

  void ConstructHistogramInt32(data_size_t start, data_size_t end,
                          const score_t* ordered_gradients,
                          hist_t* out) const override {
    ConstructHistogramIntInner<false, false, false, int64_t, 32>(
        nullptr, start, end, ordered_gradients, out);
  }

  template <bool MISS_IS_ZERO, bool MISS_IS_NA, bool MFB_IS_ZERO,
            bool MFB_IS_NA, bool USE_MIN_BIN>
  data_size_t SplitInner(uint32_t min_bin, uint32_t max_bin,
                         uint32_t default_bin, uint32_t most_freq_bin,
                         bool default_left, uint32_t threshold,
                         const data_size_t* data_indices, data_size_t cnt,
                         data_size_t* lte_indices,
                         data_size_t* gt_indices) const {
    auto th = static_cast<VAL_T>(threshold + min_bin);
    auto t_zero_bin = static_cast<VAL_T>(min_bin + default_bin);
    if (most_freq_bin == 0) {
      --th;
      --t_zero_bin;
    }
    const auto minb = static_cast<VAL_T>(min_bin);
    const auto maxb = static_cast<VAL_T>(max_bin);
    const VAL_T* FALCATA_DB_RESTRICT data_ptr = data_.data();
    // lte_out may alias data_indices (in-place single-block partition, lte_count <= i).
    data_size_t* lte_out = lte_indices;
    data_size_t* FALCATA_DB_RESTRICT gt_out = gt_indices;
    data_size_t lte_count = 0;
    data_size_t gt_count = 0;
    const bool mfb_goes_left = (most_freq_bin <= threshold);
    const bool missing_goes_left = (MISS_IS_ZERO || MISS_IS_NA) && default_left;
    const bool mfb_branch_left =
        ((MISS_IS_NA && MFB_IS_NA) || (MISS_IS_ZERO && MFB_IS_ZERO)) ? missing_goes_left : mfb_goes_left;
    constexpr data_size_t pf_offset =
        (sizeof(VAL_T) == 1) ? 32 : static_cast<data_size_t>(64 / sizeof(VAL_T));
    const data_size_t pf_end = cnt - pf_offset;
    if (min_bin < max_bin) {
      auto step = [&](const data_size_t idx) {
        const auto bin = ReadBinPtr(data_ptr, idx);
        bool go_left;
        if ((MISS_IS_ZERO && !MFB_IS_ZERO && bin == t_zero_bin) ||
            (MISS_IS_NA && !MFB_IS_NA && bin == maxb)) {
          go_left = missing_goes_left;
        } else if ((USE_MIN_BIN && (bin < minb || bin > maxb)) ||
                   (!USE_MIN_BIN && bin == 0)) {
          go_left = mfb_branch_left;
        } else {
          go_left = (bin <= th);
        }
        lte_out[lte_count] = idx;
        gt_out[gt_count] = idx;
        lte_count += static_cast<data_size_t>(go_left);
        gt_count += static_cast<data_size_t>(!go_left);
      };
      data_size_t i = 0;
      for (; i < pf_end; ++i) {
        const data_size_t pf_idx = data_indices[i + pf_offset];
        if constexpr (IS_4BIT) {
          PREFETCH_T0(data_ptr + (pf_idx >> 1));
        } else {
          PREFETCH_T0(data_ptr + pf_idx);
        }
        step(data_indices[i]);
      }
      for (; i < cnt; ++i) {
        step(data_indices[i]);
      }
    } else {
      const bool max_bin_goes_left = (maxb <= th);
      const bool maxb_branch_left = (MISS_IS_NA && !MFB_IS_NA) ? missing_goes_left : max_bin_goes_left;
      auto step = [&](const data_size_t idx) {
        const auto bin = ReadBinPtr(data_ptr, idx);
        bool go_left;
        if (MISS_IS_ZERO && !MFB_IS_ZERO && bin == t_zero_bin) {
          go_left = missing_goes_left;
        } else if (bin != maxb) {
          go_left = mfb_branch_left;
        } else {
          go_left = maxb_branch_left;
        }
        lte_out[lte_count] = idx;
        gt_out[gt_count] = idx;
        lte_count += static_cast<data_size_t>(go_left);
        gt_count += static_cast<data_size_t>(!go_left);
      };
      data_size_t i = 0;
      for (; i < pf_end; ++i) {
        const data_size_t pf_idx = data_indices[i + pf_offset];
        if constexpr (IS_4BIT) {
          PREFETCH_T0(data_ptr + (pf_idx >> 1));
        } else {
          PREFETCH_T0(data_ptr + pf_idx);
        }
        step(data_indices[i]);
      }
      for (; i < cnt; ++i) {
        step(data_indices[i]);
      }
    }
    return lte_count;
  }

  data_size_t Split(uint32_t min_bin, uint32_t max_bin, uint32_t default_bin,
                    uint32_t most_freq_bin, MissingType missing_type,
                    bool default_left, uint32_t threshold,
                    const data_size_t* data_indices, data_size_t cnt,
                    data_size_t* lte_indices,
                    data_size_t* gt_indices) const override {
#define ARGUMENTS                                                        \
  min_bin, max_bin, default_bin, most_freq_bin, default_left, threshold, \
      data_indices, cnt, lte_indices, gt_indices
    if (missing_type == MissingType::None) {
      return SplitInner<false, false, false, false, true>(ARGUMENTS);
    } else if (missing_type == MissingType::Zero) {
      if (default_bin == most_freq_bin) {
        return SplitInner<true, false, true, false, true>(ARGUMENTS);
      } else {
        return SplitInner<true, false, false, false, true>(ARGUMENTS);
      }
    } else {
      if (max_bin == most_freq_bin + min_bin && most_freq_bin > 0) {
        return SplitInner<false, true, false, true, true>(ARGUMENTS);
      } else {
        return SplitInner<false, true, false, false, true>(ARGUMENTS);
      }
    }
#undef ARGUMENTS
  }

  data_size_t Split(uint32_t max_bin, uint32_t default_bin,
                    uint32_t most_freq_bin, MissingType missing_type,
                    bool default_left, uint32_t threshold,
                    const data_size_t* data_indices, data_size_t cnt,
                    data_size_t* lte_indices,
                    data_size_t* gt_indices) const override {
#define ARGUMENTS                                                  \
  1, max_bin, default_bin, most_freq_bin, default_left, threshold, \
      data_indices, cnt, lte_indices, gt_indices
    if (missing_type == MissingType::None) {
      return SplitInner<false, false, false, false, false>(ARGUMENTS);
    } else if (missing_type == MissingType::Zero) {
      if (default_bin == most_freq_bin) {
        return SplitInner<true, false, true, false, false>(ARGUMENTS);
      } else {
        return SplitInner<true, false, false, false, false>(ARGUMENTS);
      }
    } else {
      if (max_bin == most_freq_bin + 1 && most_freq_bin > 0) {
        return SplitInner<false, true, false, true, false>(ARGUMENTS);
      } else {
        return SplitInner<false, true, false, false, false>(ARGUMENTS);
      }
    }
#undef ARGUMENTS
  }

  template <bool USE_MIN_BIN>
  data_size_t SplitCategoricalInner(uint32_t min_bin, uint32_t max_bin,
                                    uint32_t most_freq_bin,
                                    const uint32_t* threshold,
                                    int num_threshold,
                                    const data_size_t* data_indices,
                                    data_size_t cnt, data_size_t* lte_indices,
                                    data_size_t* gt_indices) const {
    const VAL_T* FALCATA_DB_RESTRICT data_ptr = data_.data();
    // lte_out may alias data_indices (in-place single-block partition, lte_count <= i).
    data_size_t* lte_out = lte_indices;
    data_size_t* FALCATA_DB_RESTRICT gt_out = gt_indices;
    data_size_t lte_count = 0;
    data_size_t gt_count = 0;
    const size_t n_threshold =
        num_threshold > 0 ? static_cast<size_t>(num_threshold) : 0;
    const uint32_t offset = (most_freq_bin == 0) ? 1u : 0u;
    const bool default_goes_left =
        (most_freq_bin > 0 &&
         Common::FindInBitset(threshold, n_threshold, most_freq_bin));
    constexpr data_size_t pf_offset =
        (sizeof(VAL_T) == 1) ? 32 : static_cast<data_size_t>(64 / sizeof(VAL_T));
    const data_size_t pf_end = cnt - pf_offset;

    auto run_loop = [&](auto&& classify) {
      data_size_t i = 0;
      for (; i < pf_end; ++i) {
        const data_size_t pf_idx = data_indices[i + pf_offset];
        if constexpr (IS_4BIT) {
          PREFETCH_T0(data_ptr + (pf_idx >> 1));
        } else {
          PREFETCH_T0(data_ptr + pf_idx);
        }
        const data_size_t idx = data_indices[i];
        const bool go_left = classify(static_cast<uint32_t>(ReadBinPtr(data_ptr, idx)));
        lte_out[lte_count] = idx;
        gt_out[gt_count] = idx;
        lte_count += static_cast<data_size_t>(go_left);
        gt_count += static_cast<data_size_t>(!go_left);
      }
      for (; i < cnt; ++i) {
        const data_size_t idx = data_indices[i];
        const bool go_left = classify(static_cast<uint32_t>(ReadBinPtr(data_ptr, idx)));
        lte_out[lte_count] = idx;
        gt_out[gt_count] = idx;
        lte_count += static_cast<data_size_t>(go_left);
        gt_count += static_cast<data_size_t>(!go_left);
      }
    };

    if (n_threshold <= 2) {
      const uint64_t words01 =
          (n_threshold >= 1 ? static_cast<uint64_t>(threshold[0]) : 0ull) |
          (n_threshold == 2 ? (static_cast<uint64_t>(threshold[1]) << 32) : 0ull);
      run_loop([min_bin, max_bin, offset, default_goes_left, words01](const uint32_t bin) {
        const bool is_default =
            USE_MIN_BIN ? (bin < min_bin || bin > max_bin) : (bin == 0);
        const uint32_t shifted = bin - min_bin + offset;
        const bool in_bitset =
            (shifted < 64u) & (((words01 >> (shifted & 63u)) & 1ull) != 0ull);
        return is_default ? default_goes_left : in_bitset;
      });
    } else if (n_threshold <= 8) {
      uint32_t bits[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      std::memcpy(bits, threshold, n_threshold * sizeof(uint32_t));
      run_loop([min_bin, max_bin, offset, default_goes_left, &bits](const uint32_t bin) {
        const bool is_default =
            USE_MIN_BIN ? (bin < min_bin || bin > max_bin) : (bin == 0);
        const uint32_t shifted = bin - min_bin + offset;
        const uint32_t word = bits[(shifted >> 5) & 7u];
        const bool in_bitset =
            (shifted < 256u) & (((word >> (shifted & 31u)) & 1u) != 0u);
        return is_default ? default_goes_left : in_bitset;
      });
    } else {
      run_loop([min_bin, max_bin, offset, default_goes_left, threshold, n_threshold](
                   const uint32_t bin) {
        const bool is_default =
            USE_MIN_BIN ? (bin < min_bin || bin > max_bin) : (bin == 0);
        return is_default
                   ? default_goes_left
                   : Common::FindInBitset(threshold, n_threshold,
                                          bin - min_bin + offset);
      });
    }
    return lte_count;
  }

  data_size_t SplitCategorical(uint32_t min_bin, uint32_t max_bin,
                               uint32_t most_freq_bin,
                               const uint32_t* threshold, int num_threshold,
                               const data_size_t* data_indices, data_size_t cnt,
                               data_size_t* lte_indices,
                               data_size_t* gt_indices) const override {
    return SplitCategoricalInner<true>(min_bin, max_bin, most_freq_bin,
                                       threshold, num_threshold, data_indices,
                                       cnt, lte_indices, gt_indices);
  }

  data_size_t SplitCategorical(uint32_t max_bin, uint32_t most_freq_bin,
                               const uint32_t* threshold, int num_threshold,
                               const data_size_t* data_indices, data_size_t cnt,
                               data_size_t* lte_indices,
                               data_size_t* gt_indices) const override {
    return SplitCategoricalInner<false>(1, max_bin, most_freq_bin, threshold,
                                        num_threshold, data_indices, cnt,
                                        lte_indices, gt_indices);
  }

  data_size_t num_data() const override { return num_data_; }

  void* get_data() override { return data_.data(); }

  void FinishLoad() override {
    if (IS_4BIT) {
      if (buf_ == nullptr) {
        return;
      }
      int len = (num_data_ + 1) / 2;
      for (int i = 0; i < len; ++i) {
        data_[i] |= buf_.get()[i];
      }
      buf_.reset();
    }
  }

  void LoadFromMemory(
      const void* memory,
      const std::vector<data_size_t>& local_used_indices) override {
    if (IS_4BIT) {
      // LoadFromMemory writes both nibbles directly into data_; release any staging buffer.
      buf_.reset();
    }
    const VAL_T* mem_data = reinterpret_cast<const VAL_T*>(memory);
    if (!local_used_indices.empty()) {
      if (IS_4BIT) {
        const data_size_t rest = num_data_ & 1;
        for (int i = 0; i < num_data_ - rest; i += 2) {
          // get old bins
          data_size_t idx = local_used_indices[i];
          const auto bin1 = static_cast<uint8_t>(
              (mem_data[idx >> 1] >> ((idx & 1) << 2)) & 0xf);
          idx = local_used_indices[i + 1];
          const auto bin2 = static_cast<uint8_t>(
              (mem_data[idx >> 1] >> ((idx & 1) << 2)) & 0xf);
          // add
          const int i1 = i >> 1;
          data_[i1] = (bin1 | (bin2 << 4));
        }
        if (rest) {
          data_size_t idx = local_used_indices[num_data_ - 1];
          data_[num_data_ >> 1] =
              (mem_data[idx >> 1] >> ((idx & 1) << 2)) & 0xf;
        }
      } else {
        for (int i = 0; i < num_data_; ++i) {
          data_[i] = mem_data[local_used_indices[i]];
        }
      }
    } else if (data_.size() > 0) {
      std::memcpy(data_.data(), mem_data, sizeof(VAL_T) * data_.size());
    }
  }

  inline VAL_T data(data_size_t idx) const {
    if (IS_4BIT) {
      return (data_[idx >> 1] >> ((idx & 1) << 2)) & 0xf;
    } else {
      return data_[idx];
    }
  }

  void CopySubrow(const Bin* full_bin, const data_size_t* used_indices,
                  data_size_t num_used_indices) override {
    auto other_bin = dynamic_cast<const DenseBin<VAL_T, IS_4BIT>*>(full_bin);
    if (IS_4BIT) {
      buf_.reset();
      const data_size_t rest = num_used_indices & 1;
      for (int i = 0; i < num_used_indices - rest; i += 2) {
        data_size_t idx = used_indices[i];
        const auto bin1 = static_cast<uint8_t>(
            (other_bin->data_[idx >> 1] >> ((idx & 1) << 2)) & 0xf);
        idx = used_indices[i + 1];
        const auto bin2 = static_cast<uint8_t>(
            (other_bin->data_[idx >> 1] >> ((idx & 1) << 2)) & 0xf);
        const int i1 = i >> 1;
        data_[i1] = (bin1 | (bin2 << 4));
      }
      if (rest) {
        data_size_t idx = used_indices[num_used_indices - 1];
        data_[num_used_indices >> 1] =
            (other_bin->data_[idx >> 1] >> ((idx & 1) << 2)) & 0xf;
      }
      const size_t used_bytes = (static_cast<size_t>(num_used_indices) + 1) / 2;
      if (used_bytes < data_.size()) {
        std::memset(data_.data() + used_bytes, 0, data_.size() - used_bytes);
      }
    } else {
      for (int i = 0; i < num_used_indices; ++i) {
        data_[i] = other_bin->data_[used_indices[i]];
      }
      const size_t used_elems = static_cast<size_t>(num_used_indices);
      if (used_elems < data_.size()) {
        std::memset(data_.data() + used_elems, 0,
                    (data_.size() - used_elems) * sizeof(VAL_T));
      }
    }
  }

  void SaveBinaryToFile(BinaryWriter* writer) const override {
    writer->AlignedWrite(data_.data(), sizeof(VAL_T) * data_.size());
  }

  size_t SizesInByte() const override {
    return VirtualFileWriter::AlignedSize(sizeof(VAL_T) * data_.size());
  }

  uint32_t MaxStoredBin() const override {
    // Every loaded binary dataset scans all of its stored bins once (FeatureGroup::CheckLoadedBins), i.e. the whole
    // file. The maximum is kept in VAL_T (the low and the high nibble apart for 4-bit rows), so the vectorized loop
    // takes 16 one-byte bins per 16-byte vector; widening each byte to uint32_t first took 4. Same result.
    const VAL_T* data = data_.data();
    const size_t n = data_.size();
    VAL_T low = 0;
    VAL_T high = 0;
    for (size_t i = 0; i < n; ++i) {
      if (IS_4BIT) {
        low = std::max<VAL_T>(low, static_cast<VAL_T>(data[i] & 0xf));
        high = std::max<VAL_T>(high, static_cast<VAL_T>(data[i] >> 4));
      } else {
        low = std::max<VAL_T>(low, data[i]);
      }
    }
    return std::max<uint32_t>(low, IS_4BIT ? (static_cast<uint32_t>(high) & 0xf) : 0u);
  }

  size_t SerializedSize(const void*, size_t available, data_size_t num_all_data) const override {
    const size_t n = static_cast<size_t>(num_all_data);
    const size_t need = VirtualFileWriter::AlignedSize(IS_4BIT ? (n + 1) / 2 : sizeof(VAL_T) * n);
    if (num_all_data < 0 || need > available) {
      Log::Fatal("Binary dataset is corrupt: dense bin data of %d rows needs %zu bytes, %zu left",
                 num_all_data, need, available);
    }
    return need;
  }

  DenseBin<VAL_T, IS_4BIT>* Clone() override;

  const void* GetColWiseData(uint8_t* bit_type, bool* is_sparse, std::vector<BinIterator*>* bin_iterator, const int num_threads) const override;

  const void* GetColWiseData(uint8_t* bit_type, bool* is_sparse, BinIterator** bin_iterator) const override;

  const void* DenseData(uint8_t* bit_type) const override {
    if (IS_4BIT) {
      *bit_type = 4;
    } else {
      *bit_type = static_cast<uint8_t>(sizeof(VAL_T) * 8);
    }
    return data_.data();
  }

 private:
#ifdef USE_CUDA
  using DataAllocator = CHAllocator<VAL_T>;
#else
  using DataAllocator = Common::AlignmentAllocator<VAL_T, kAlignedSize>;
#endif

  // Minimal RAII buffer over DataAllocator that supports skipping zero-fill on
  // overwrite-immediately paths (LoadFromMemory, CopySubrow) without changing
  // allocator semantics (pinning, huge-page hints, alignment).
  class DataBuffer {
   public:
    DataBuffer() = default;

    DataBuffer(const DataBuffer& other) {
      if (other.size_ > 0) {
        Allocate(other.size_, false);
        std::memcpy(ptr_, other.ptr_, other.size_ * sizeof(VAL_T));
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
        Release();
        ptr_ = other.ptr_;
        size_ = other.size_;
        capacity_ = other.capacity_;
        other.ptr_ = nullptr;
        other.size_ = 0;
        other.capacity_ = 0;
      }
      return *this;
    }

    ~DataBuffer() { Release(); }

    void Allocate(size_t count, bool zero_init) {
      Release();
      if (count == 0) {
        return;
      }
      if (count > std::numeric_limits<size_t>::max() - kAlignedSize ||
          SIZE_ALIGNED(count) > std::numeric_limits<size_t>::max() / sizeof(VAL_T)) {
        throw std::bad_alloc();
      }
      DataAllocator alloc;
      VAL_T* p = alloc.allocate(count);
      if (p == nullptr) {
        throw std::bad_alloc();
      }
      if (zero_init) {
        std::memset(p, 0, count * sizeof(VAL_T));
      }
      ptr_ = p;
      size_ = count;
      capacity_ = count;
    }

    void resize(size_t new_size, VAL_T fill_value = static_cast<VAL_T>(0)) {
      if (new_size == size_) {
        return;
      }
      if (new_size <= capacity_) {
        if (new_size > size_) {
          if (fill_value == static_cast<VAL_T>(0)) {
            std::memset(ptr_ + size_, 0, (new_size - size_) * sizeof(VAL_T));
          } else {
            std::fill(ptr_ + size_, ptr_ + new_size, fill_value);
          }
        }
        size_ = new_size;
        return;
      }
      DataBuffer next;
      next.Allocate(new_size, false);
      if (size_ > 0) {
        std::memcpy(next.ptr_, ptr_, size_ * sizeof(VAL_T));
      }
      if (fill_value == static_cast<VAL_T>(0)) {
        std::memset(next.ptr_ + size_, 0, (new_size - size_) * sizeof(VAL_T));
      } else {
        std::fill(next.ptr_ + size_, next.ptr_ + new_size, fill_value);
      }
      Swap(next);
    }

    VAL_T* data() noexcept { return ptr_; }
    const VAL_T* data() const noexcept { return ptr_; }
    size_t size() const noexcept { return size_; }
    VAL_T& operator[](size_t idx) noexcept { return ptr_[idx]; }
    const VAL_T& operator[](size_t idx) const noexcept { return ptr_[idx]; }

   private:
    void Release() {
      if (ptr_ != nullptr) {
        VAL_T* p = ptr_;
        const size_t cap = capacity_;
        ptr_ = nullptr;
        size_ = 0;
        capacity_ = 0;
        DataAllocator alloc;
        alloc.deallocate(p, cap);
      }
    }

    void Swap(DataBuffer& other) noexcept {
      std::swap(ptr_, other.ptr_);
      std::swap(size_, other.size_);
      std::swap(capacity_, other.capacity_);
    }

    VAL_T* ptr_ = nullptr;
    size_t size_ = 0;
    size_t capacity_ = 0;
  };

  data_size_t num_data_;
  DataBuffer data_;
  // odd-nibble accumulation (4-bit only), calloc'd: see the constructor
  std::unique_ptr<uint8_t, void (*)(void*)> buf_{nullptr, std::free};

  // a calloc'd copy of the first min(old_bytes, new_bytes) bytes of src, zero beyond
  static std::unique_ptr<uint8_t, void (*)(void*)> CopyOddNibbles(const uint8_t* src, size_t old_bytes,
                                                                  size_t new_bytes) {
    std::unique_ptr<uint8_t, void (*)(void*)> copy(static_cast<uint8_t*>(std::calloc(new_bytes, 1)), std::free);
    if (copy == nullptr && new_bytes > 0) {
      throw std::bad_alloc();
    }
    if (new_bytes > 0) {
      std::memcpy(copy.get(), src, std::min(old_bytes, new_bytes));
    }
    return copy;
  }

  // copies the odd-nibble buffer too, so a clone taken before FinishLoad keeps the odd rows
  DenseBin(const DenseBin<VAL_T, IS_4BIT>& other)
      : num_data_(other.num_data_), data_(other.data_) {
    if (IS_4BIT && other.buf_ != nullptr) {
      const size_t bytes = (static_cast<size_t>(num_data_) + 1) / 2;
      buf_ = CopyOddNibbles(other.buf_.get(), bytes, bytes);
    }
  }
};

template <typename VAL_T, bool IS_4BIT>
DenseBin<VAL_T, IS_4BIT>* DenseBin<VAL_T, IS_4BIT>::Clone() {
  return new DenseBin<VAL_T, IS_4BIT>(*this);
}

template <typename VAL_T, bool IS_4BIT>
uint32_t DenseBinIterator<VAL_T, IS_4BIT>::Get(data_size_t idx) {
  auto ret = bin_data_->data(idx);
  if (ret >= min_bin_ && ret <= max_bin_) {
    return ret - min_bin_ + offset_;
  } else {
    return most_freq_bin_;
  }
}

template <typename VAL_T, bool IS_4BIT>
inline uint32_t DenseBinIterator<VAL_T, IS_4BIT>::RawGet(data_size_t idx) {
  return bin_data_->data(idx);
}

template <typename VAL_T, bool IS_4BIT>
BinIterator* DenseBin<VAL_T, IS_4BIT>::GetIterator(
    uint32_t min_bin, uint32_t max_bin, uint32_t most_freq_bin) const {
  return new DenseBinIterator<VAL_T, IS_4BIT>(this, min_bin, max_bin,
                                              most_freq_bin);
}

}  // namespace Falcata
#endif  // FALCATA_SRC_IO_DENSE_BIN_HPP_
