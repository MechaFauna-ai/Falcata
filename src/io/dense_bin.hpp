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

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <type_traits>
#include <vector>

#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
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
  explicit DenseBin(data_size_t num_data)
      : num_data_(num_data) {
    // data_ must start zeroed: rows in the most-frequent bin are never pushed.
    if (IS_4BIT) {
      CHECK_EQ(sizeof(VAL_T), 1);
      data_.resize((num_data_ + 1) / 2, static_cast<uint8_t>(0));
      // buf_ (the odd-nibble buffer) is zeroed by calloc: the kernel supplies the zero pages on first touch,
      // and a construct that never writes the odd nibbles (the GPU binner
      // writes the packed bins itself) never touches them
      const size_t buf_bytes = (static_cast<size_t>(num_data_) + 1) / 2;
      buf_.reset(static_cast<uint8_t*>(std::calloc(buf_bytes, 1)));
      if (buf_ == nullptr && buf_bytes > 0) {
        throw std::bad_alloc();
      }
    } else {
      data_.resize(num_data_, static_cast<VAL_T>(0));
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

  void ReSize(data_size_t num_data) override {
    if (num_data_ != num_data) {
      const size_t old_bytes = (static_cast<size_t>(num_data_) + 1) / 2;
      num_data_ = num_data;
      if (IS_4BIT) {
        data_.resize((num_data_ + 1) / 2, static_cast<VAL_T>(0));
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

  BinIterator* GetIterator(uint32_t min_bin, uint32_t max_bin,
                           uint32_t most_freq_bin) const override;

  static inline VAL_T ReadBinPtr(const VAL_T* data_ptr, data_size_t idx) {
    if (IS_4BIT) {
      return (data_ptr[idx >> 1] >> ((idx & 1) << 2)) & 0xf;
    } else {
      return data_ptr[idx];
    }
  }

  template <bool USE_INDICES, bool USE_PREFETCH, bool USE_HESSIAN>
  void ConstructHistogramInner(const data_size_t* data_indices,
                               data_size_t start, data_size_t end,
                               const score_t* ordered_gradients,
                               const score_t* ordered_hessians,
                               hist_t* out) const {
    data_size_t i = start;
    const VAL_T* FALCATA_DB_RESTRICT data_ptr = data_.data();
    hist_t* FALCATA_DB_RESTRICT out_ptr = out;
    hist_cnt_t* FALCATA_DB_RESTRICT cnt = reinterpret_cast<hist_cnt_t*>(out + 1);

#if FALCATA_DB_USE_SSE2
    if constexpr (USE_HESSIAN && std::is_same<hist_t, double>::value && std::is_same<score_t, float>::value) {
      auto acc4 = [&](const data_size_t base_i,
                      const uint32_t ti0, const uint32_t ti1,
                      const uint32_t ti2, const uint32_t ti3) {
        const __m128 g4 = _mm_loadu_ps(ordered_gradients + base_i);
        const __m128 h4 = _mm_loadu_ps(ordered_hessians + base_i);
        const __m128 gh_lo = _mm_unpacklo_ps(g4, h4);
        const __m128 gh_hi = _mm_unpackhi_ps(g4, h4);
        const __m128d gh0 = _mm_cvtps_pd(gh_lo);
        const __m128d gh1 = _mm_cvtps_pd(_mm_movehl_ps(gh_lo, gh_lo));
        const __m128d gh2 = _mm_cvtps_pd(gh_hi);
        const __m128d gh3 = _mm_cvtps_pd(_mm_movehl_ps(gh_hi, gh_hi));
        _mm_storeu_pd(out_ptr + ti0, _mm_add_pd(_mm_loadu_pd(out_ptr + ti0), gh0));
        _mm_storeu_pd(out_ptr + ti1, _mm_add_pd(_mm_loadu_pd(out_ptr + ti1), gh1));
        _mm_storeu_pd(out_ptr + ti2, _mm_add_pd(_mm_loadu_pd(out_ptr + ti2), gh2));
        _mm_storeu_pd(out_ptr + ti3, _mm_add_pd(_mm_loadu_pd(out_ptr + ti3), gh3));
      };
      if (USE_PREFETCH) {
        const data_size_t pf_offset = 64 / sizeof(VAL_T);
        const data_size_t pf_end = end - pf_offset;
        for (; i + 3 < pf_end; i += 4) {
          const auto pf0 = USE_INDICES ? data_indices[i + pf_offset] : (i + pf_offset);
          const auto pf1 = USE_INDICES ? data_indices[i + pf_offset + 1] : (i + pf_offset + 1);
          const auto pf2 = USE_INDICES ? data_indices[i + pf_offset + 2] : (i + pf_offset + 2);
          const auto pf3 = USE_INDICES ? data_indices[i + pf_offset + 3] : (i + pf_offset + 3);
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
          const auto idx0 = USE_INDICES ? data_indices[i] : i;
          const auto idx1 = USE_INDICES ? data_indices[i + 1] : (i + 1);
          const auto idx2 = USE_INDICES ? data_indices[i + 2] : (i + 2);
          const auto idx3 = USE_INDICES ? data_indices[i + 3] : (i + 3);
          acc4(i,
               static_cast<uint32_t>(ReadBinPtr(data_ptr, idx0)) << 1,
               static_cast<uint32_t>(ReadBinPtr(data_ptr, idx1)) << 1,
               static_cast<uint32_t>(ReadBinPtr(data_ptr, idx2)) << 1,
               static_cast<uint32_t>(ReadBinPtr(data_ptr, idx3)) << 1);
        }
      }
      for (; i + 3 < end; i += 4) {
        const auto idx0 = USE_INDICES ? data_indices[i] : i;
        const auto idx1 = USE_INDICES ? data_indices[i + 1] : (i + 1);
        const auto idx2 = USE_INDICES ? data_indices[i + 2] : (i + 2);
        const auto idx3 = USE_INDICES ? data_indices[i + 3] : (i + 3);
        acc4(i,
             static_cast<uint32_t>(ReadBinPtr(data_ptr, idx0)) << 1,
             static_cast<uint32_t>(ReadBinPtr(data_ptr, idx1)) << 1,
             static_cast<uint32_t>(ReadBinPtr(data_ptr, idx2)) << 1,
             static_cast<uint32_t>(ReadBinPtr(data_ptr, idx3)) << 1);
      }
      for (; i < end; ++i) {
        const auto idx = USE_INDICES ? data_indices[i] : i;
        const auto ti = static_cast<uint32_t>(ReadBinPtr(data_ptr, idx)) << 1;
        const __m128d gh = _mm_set_pd(static_cast<double>(ordered_hessians[i]),
                                      static_cast<double>(ordered_gradients[i]));
        _mm_storeu_pd(out_ptr + ti, _mm_add_pd(_mm_loadu_pd(out_ptr + ti), gh));
      }
    } else {
      if (USE_PREFETCH) {
        const data_size_t pf_offset = 64 / sizeof(VAL_T);
        const data_size_t pf_end = end - pf_offset;
        for (; i < pf_end; ++i) {
          const auto idx = USE_INDICES ? data_indices[i] : i;
          const auto pf_idx =
              USE_INDICES ? data_indices[i + pf_offset] : i + pf_offset;
          if (IS_4BIT) {
            PREFETCH_T0(data_ptr + (pf_idx >> 1));
          } else {
            PREFETCH_T0(data_ptr + pf_idx);
          }
          const auto ti = static_cast<uint32_t>(ReadBinPtr(data_ptr, idx)) << 1;
          if (USE_HESSIAN) {
            out_ptr[ti] += ordered_gradients[i];
            out_ptr[ti + 1] += ordered_hessians[i];
          } else {
            out_ptr[ti] += ordered_gradients[i];
            ++cnt[ti];
          }
        }
      }
      for (; i < end; ++i) {
        const auto idx = USE_INDICES ? data_indices[i] : i;
        const auto ti = static_cast<uint32_t>(ReadBinPtr(data_ptr, idx)) << 1;
        if (USE_HESSIAN) {
          out_ptr[ti] += ordered_gradients[i];
          out_ptr[ti + 1] += ordered_hessians[i];
        } else {
          out_ptr[ti] += ordered_gradients[i];
          ++cnt[ti];
        }
      }
    }
#else
    if (USE_PREFETCH) {
      const data_size_t pf_offset = 64 / sizeof(VAL_T);
      const data_size_t pf_end = end - pf_offset;
      for (; i < pf_end; ++i) {
        const auto idx = USE_INDICES ? data_indices[i] : i;
        const auto pf_idx =
            USE_INDICES ? data_indices[i + pf_offset] : i + pf_offset;
        if (IS_4BIT) {
          PREFETCH_T0(data_ptr + (pf_idx >> 1));
        } else {
          PREFETCH_T0(data_ptr + pf_idx);
        }
        const auto ti = static_cast<uint32_t>(ReadBinPtr(data_ptr, idx)) << 1;
        if (USE_HESSIAN) {
          out_ptr[ti] += ordered_gradients[i];
          out_ptr[ti + 1] += ordered_hessians[i];
        } else {
          out_ptr[ti] += ordered_gradients[i];
          ++cnt[ti];
        }
      }
    }
    for (; i < end; ++i) {
      const auto idx = USE_INDICES ? data_indices[i] : i;
      const auto ti = static_cast<uint32_t>(ReadBinPtr(data_ptr, idx)) << 1;
      if (USE_HESSIAN) {
        out_ptr[ti] += ordered_gradients[i];
        out_ptr[ti + 1] += ordered_hessians[i];
      } else {
        out_ptr[ti] += ordered_gradients[i];
        ++cnt[ti];
      }
    }
#endif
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
    data_size_t* FALCATA_DB_RESTRICT lte_out = lte_indices;
    data_size_t* FALCATA_DB_RESTRICT gt_out = gt_indices;
    data_size_t lte_count = 0;
    data_size_t gt_count = 0;
    const bool mfb_goes_left = (most_freq_bin <= threshold);
    const bool missing_goes_left = (MISS_IS_ZERO || MISS_IS_NA) && default_left;
    const bool mfb_branch_left =
        ((MISS_IS_NA && MFB_IS_NA) || (MISS_IS_ZERO && MFB_IS_ZERO)) ? missing_goes_left : mfb_goes_left;
    if (min_bin < max_bin) {
      for (data_size_t i = 0; i < cnt; ++i) {
        const data_size_t idx = data_indices[i];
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
      }
    } else {
      const bool max_bin_goes_left = (maxb <= th);
      const bool maxb_branch_left = (MISS_IS_NA && !MFB_IS_NA) ? missing_goes_left : max_bin_goes_left;
      for (data_size_t i = 0; i < cnt; ++i) {
        const data_size_t idx = data_indices[i];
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
    data_size_t lte_count = 0;
    data_size_t gt_count = 0;
    data_size_t* default_indices = gt_indices;
    data_size_t* default_count = &gt_count;
    int8_t offset = most_freq_bin == 0 ? 1 : 0;
    if (most_freq_bin > 0 &&
        Common::FindInBitset(threshold, num_threshold, most_freq_bin)) {
      default_indices = lte_indices;
      default_count = &lte_count;
    }
    for (data_size_t i = 0; i < cnt; ++i) {
      const data_size_t idx = data_indices[i];
      const uint32_t bin = data(idx);
      if (USE_MIN_BIN && (bin < min_bin || bin > max_bin)) {
        default_indices[(*default_count)++] = idx;
      } else if (!USE_MIN_BIN && bin == 0) {
        default_indices[(*default_count)++] = idx;
      } else if (Common::FindInBitset(threshold, num_threshold,
                                      bin - min_bin + offset)) {
        lte_indices[lte_count++] = idx;
      } else {
        gt_indices[gt_count++] = idx;
      }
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
    } else {
      for (size_t i = 0; i < data_.size(); ++i) {
        data_[i] = mem_data[i];
      }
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
    } else {
      for (int i = 0; i < num_used_indices; ++i) {
        data_[i] = other_bin->data_[used_indices[i]];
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

 private:
  data_size_t num_data_;
#ifdef USE_CUDA
  std::vector<VAL_T, CHAllocator<VAL_T>> data_;
#else
  std::vector<VAL_T, Common::AlignmentAllocator<VAL_T, kAlignedSize>> data_;
#endif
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
