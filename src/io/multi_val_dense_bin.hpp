/*!
 * Copyright (c) 2020-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2020-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_IO_MULTI_VAL_DENSE_BIN_HPP_
#define FALCATA_SRC_IO_MULTI_VAL_DENSE_BIN_HPP_

#include <Falcata/bin.h>
#include <Falcata/utils/openmp_wrapper.h>
#include <Falcata/utils/threading.h>
#include <Falcata/utils/sse2_neon.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

#if defined(__SSE2__) || (defined(_M_X64) && !defined(_M_ARM64EC)) || \
    (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#define FALCATA_MVDB_USE_SSE2 1
#elif FALCATA_SSE2_NEON
#define FALCATA_MVDB_USE_SSE2 1
#else
#define FALCATA_MVDB_USE_SSE2 0
#endif

#if defined(_MSC_VER)
#define FALCATA_MVDB_RESTRICT __restrict
#elif defined(__GNUC__) || defined(__clang__)
#define FALCATA_MVDB_RESTRICT __restrict__
#else
#define FALCATA_MVDB_RESTRICT
#endif

namespace Falcata {

template <typename VAL_T>
class MultiValDenseBin : public MultiValBin {
 public:
  explicit MultiValDenseBin(data_size_t num_data, int num_bin, int num_feature,
    const std::vector<uint32_t>& offsets)
    : num_data_(num_data), num_bin_(num_bin), num_feature_(num_feature),
      offsets_(offsets) {
    data_.resize(static_cast<size_t>(num_data_) * num_feature_, static_cast<VAL_T>(0));
  }

  ~MultiValDenseBin() {
  }

  data_size_t num_data() const override {
    return num_data_;
  }

  int num_bin() const override {
    return num_bin_;
  }

  double num_element_per_row() const override { return num_feature_; }

  const std::vector<uint32_t>& offsets() const override { return offsets_; }

  void PushOneRow(int , data_size_t idx, const std::vector<uint32_t>& values) override {
    auto start = RowPtr(idx);
    for (auto i = 0; i < num_feature_; ++i) {
      data_[start + i] = static_cast<VAL_T>(values[i]);
    }
  }

  void FinishLoad() override {
  }

  bool IsSparse() override {
    return false;
  }

  template<bool USE_INDICES, bool USE_PREFETCH, bool ORDERED>
  void ConstructHistogramInner(const data_size_t* data_indices, data_size_t start, data_size_t end,
    const score_t* gradients, const score_t* hessians, hist_t* out) const {
    data_size_t i = start;
    const VAL_T* FALCATA_MVDB_RESTRICT base_data = data_.data();
    const uint32_t* FALCATA_MVDB_RESTRICT offsets_ptr = offsets_.data();
    hist_t* FALCATA_MVDB_RESTRICT out_ptr = out;
    const int n_feat = num_feature_;
#if FALCATA_MVDB_USE_SSE2
    const int n_feat_unroll = n_feat & ~3;
#endif

    auto acc_row = [&](const VAL_T* FALCATA_MVDB_RESTRICT data_ptr,
                       const score_t gradient, const score_t hessian) {
#if FALCATA_MVDB_USE_SSE2
      if constexpr (std::is_same<hist_t, double>::value) {
        const __m128d gh = _mm_set_pd(static_cast<double>(hessian), static_cast<double>(gradient));
        int j = 0;
        for (; j < n_feat_unroll; j += 4) {
          const size_t ti0 = static_cast<size_t>(static_cast<uint32_t>(data_ptr[j]) + offsets_ptr[j]) << 1;
          const size_t ti1 = static_cast<size_t>(static_cast<uint32_t>(data_ptr[j + 1]) + offsets_ptr[j + 1]) << 1;
          const size_t ti2 = static_cast<size_t>(static_cast<uint32_t>(data_ptr[j + 2]) + offsets_ptr[j + 2]) << 1;
          const size_t ti3 = static_cast<size_t>(static_cast<uint32_t>(data_ptr[j + 3]) + offsets_ptr[j + 3]) << 1;
          _mm_storeu_pd(out_ptr + ti0, _mm_add_pd(_mm_loadu_pd(out_ptr + ti0), gh));
          _mm_storeu_pd(out_ptr + ti1, _mm_add_pd(_mm_loadu_pd(out_ptr + ti1), gh));
          _mm_storeu_pd(out_ptr + ti2, _mm_add_pd(_mm_loadu_pd(out_ptr + ti2), gh));
          _mm_storeu_pd(out_ptr + ti3, _mm_add_pd(_mm_loadu_pd(out_ptr + ti3), gh));
        }
        for (; j < n_feat; ++j) {
          const size_t ti = static_cast<size_t>(static_cast<uint32_t>(data_ptr[j]) + offsets_ptr[j]) << 1;
          _mm_storeu_pd(out_ptr + ti, _mm_add_pd(_mm_loadu_pd(out_ptr + ti), gh));
        }
      } else {
        const hist_t g_val = static_cast<hist_t>(gradient);
        const hist_t h_val = static_cast<hist_t>(hessian);
        for (int j = 0; j < n_feat; ++j) {
          const size_t ti = static_cast<size_t>(static_cast<uint32_t>(data_ptr[j]) + offsets_ptr[j]) << 1;
          out_ptr[ti] += g_val;
          out_ptr[ti + 1] += h_val;
        }
      }
#else
      const hist_t g_val = static_cast<hist_t>(gradient);
      const hist_t h_val = static_cast<hist_t>(hessian);
      for (int j = 0; j < n_feat; ++j) {
        const size_t ti = static_cast<size_t>(static_cast<uint32_t>(data_ptr[j]) + offsets_ptr[j]) << 1;
        out_ptr[ti] += g_val;
        out_ptr[ti + 1] += h_val;
      }
#endif
    };

    if (USE_PREFETCH) {
      const data_size_t pf_offset = 32 / sizeof(VAL_T);
      const data_size_t pf_end = end - pf_offset;

      for (; i < pf_end; ++i) {
        const auto idx = USE_INDICES ? data_indices[i] : i;
        const auto pf_idx = USE_INDICES ? data_indices[i + pf_offset] : i + pf_offset;
        if (!ORDERED) {
          PREFETCH_T0(gradients + pf_idx);
          PREFETCH_T0(hessians + pf_idx);
        }
        PREFETCH_T0(base_data + RowPtr(pf_idx));
        const VAL_T* data_ptr = base_data + RowPtr(idx);
        const score_t gradient = ORDERED ? gradients[i] : gradients[idx];
        const score_t hessian = ORDERED ? hessians[i] : hessians[idx];
        acc_row(data_ptr, gradient, hessian);
      }
    }
    for (; i < end; ++i) {
      const auto idx = USE_INDICES ? data_indices[i] : i;
      const VAL_T* data_ptr = base_data + RowPtr(idx);
      const score_t gradient = ORDERED ? gradients[i] : gradients[idx];
      const score_t hessian = ORDERED ? hessians[i] : hessians[idx];
      acc_row(data_ptr, gradient, hessian);
    }
  }

  void ConstructHistogram(const data_size_t* data_indices, data_size_t start,
                          data_size_t end, const score_t* gradients,
                          const score_t* hessians, hist_t* out) const override {
    ConstructHistogramInner<true, true, false>(data_indices, start, end,
                                               gradients, hessians, out);
  }

  void ConstructHistogram(data_size_t start, data_size_t end,
                          const score_t* gradients, const score_t* hessians,
                          hist_t* out) const override {
    ConstructHistogramInner<false, false, false>(
        nullptr, start, end, gradients, hessians, out);
  }

  void ConstructHistogramOrdered(const data_size_t* data_indices,
                                 data_size_t start, data_size_t end,
                                 const score_t* gradients,
                                 const score_t* hessians,
                                 hist_t* out) const override {
    ConstructHistogramInner<true, true, true>(data_indices, start, end,
                                              gradients, hessians, out);
  }

  template<bool USE_INDICES, bool USE_PREFETCH, bool ORDERED, typename PACKED_HIST_T, int HIST_BITS>
  void ConstructHistogramIntInner(const data_size_t* data_indices, data_size_t start, data_size_t end,
    const score_t* gradients_and_hessians, hist_t* out) const {
    data_size_t i = start;
    const VAL_T* data_ptr_base = data_.data();
    const int16_t* gradients_and_hessians_ptr = reinterpret_cast<const int16_t*>(gradients_and_hessians);
    PACKED_HIST_T* out_ptr = reinterpret_cast<PACKED_HIST_T*>(out);

    if (USE_PREFETCH) {
      const data_size_t pf_offset = 32 / sizeof(VAL_T);
      const data_size_t pf_end = end - pf_offset;

      for (; i < pf_end; ++i) {
        const auto idx = USE_INDICES ? data_indices[i] : i;
        const auto pf_idx = USE_INDICES ? data_indices[i + pf_offset] : i + pf_offset;
        if (!ORDERED) {
          PREFETCH_T0(gradients_and_hessians_ptr + pf_idx);
        }
        PREFETCH_T0(data_ptr_base + RowPtr(pf_idx));
        const auto j_start = RowPtr(idx);
        const VAL_T* data_ptr = data_ptr_base + j_start;
        const int16_t gradient_16 = ORDERED ? gradients_and_hessians_ptr[i] : gradients_and_hessians_ptr[idx];
        const PACKED_HIST_T gradient_packed = (HIST_BITS == 8) ? gradient_16 :
          ((static_cast<PACKED_HIST_T>(static_cast<int8_t>(gradient_16 >> 8)) * (PACKED_HIST_T{1} << HIST_BITS)) |
          static_cast<PACKED_HIST_T>(gradient_16 & 0xff));
        for (int j = 0; j < num_feature_; ++j) {
          const uint32_t bin = static_cast<uint32_t>(data_ptr[j]);
          const auto ti = (bin + offsets_[j]);
          out_ptr[ti] += gradient_packed;
        }
      }
    }
    for (; i < end; ++i) {
      const auto idx = USE_INDICES ? data_indices[i] : i;
      const auto j_start = RowPtr(idx);
      const VAL_T* data_ptr = data_ptr_base + j_start;
      const int16_t gradient_16 = ORDERED ? gradients_and_hessians_ptr[i] : gradients_and_hessians_ptr[idx];
      const PACKED_HIST_T gradient_packed = (HIST_BITS == 8) ? gradient_16 :
          ((static_cast<PACKED_HIST_T>(static_cast<int8_t>(gradient_16 >> 8)) * (PACKED_HIST_T{1} << HIST_BITS)) |
          static_cast<PACKED_HIST_T>(gradient_16 & 0xff));
      for (int j = 0; j < num_feature_; ++j) {
        const uint32_t bin = static_cast<uint32_t>(data_ptr[j]);
        const auto ti = (bin + offsets_[j]);
        out_ptr[ti] += gradient_packed;
      }
    }
  }

  void ConstructHistogramInt32(const data_size_t* data_indices, data_size_t start,
                          data_size_t end, const score_t* gradients,
                          const score_t* /*hessians*/, hist_t* out) const override {
    ConstructHistogramIntInner<true, true, false, int64_t, 32>(data_indices, start, end,
                                                               gradients, out);
  }

  void ConstructHistogramInt32(data_size_t start, data_size_t end,
                          const score_t* gradients, const score_t* /*hessians*/,
                          hist_t* out) const override {
    ConstructHistogramIntInner<false, false, false, int64_t, 32>(
        nullptr, start, end, gradients, out);
  }

  void ConstructHistogramOrderedInt32(const data_size_t* data_indices,
                                 data_size_t start, data_size_t end,
                                 const score_t* gradients,
                                 const score_t* /*hessians*/,
                                 hist_t* out) const override {
    ConstructHistogramIntInner<true, true, true, int64_t, 32>(data_indices, start, end,
                                                              gradients, out);
  }

  void ConstructHistogramInt16(const data_size_t* data_indices, data_size_t start,
                          data_size_t end, const score_t* gradients,
                          const score_t* /*hessians*/, hist_t* out) const override {
    ConstructHistogramIntInner<true, true, false, int32_t, 16>(data_indices, start, end,
                                                               gradients, out);
  }

  void ConstructHistogramInt16(data_size_t start, data_size_t end,
                          const score_t* gradients, const score_t* /*hessians*/,
                          hist_t* out) const override {
    ConstructHistogramIntInner<false, false, false, int32_t, 16>(
        nullptr, start, end, gradients, out);
  }

  void ConstructHistogramOrderedInt16(const data_size_t* data_indices,
                                 data_size_t start, data_size_t end,
                                 const score_t* gradients,
                                 const score_t* /*hessians*/,
                                 hist_t* out) const override {
    ConstructHistogramIntInner<true, true, true, int32_t, 16>(data_indices, start, end,
                                                              gradients, out);
  }

  void ConstructHistogramInt8(const data_size_t* data_indices, data_size_t start,
                          data_size_t end, const score_t* gradients,
                          const score_t* /*hessians*/, hist_t* out) const override {
    ConstructHistogramIntInner<true, true, false, int16_t, 8>(data_indices, start, end,
                                                               gradients, out);
  }

  void ConstructHistogramInt8(data_size_t start, data_size_t end,
                          const score_t* gradients, const score_t* /*hessians*/,
                          hist_t* out) const override {
    ConstructHistogramIntInner<false, false, false, int16_t, 8>(
        nullptr, start, end, gradients, out);
  }

  void ConstructHistogramOrderedInt8(const data_size_t* data_indices,
                                 data_size_t start, data_size_t end,
                                 const score_t* gradients,
                                 const score_t* /*hessians*/,
                                 hist_t* out) const override {
    ConstructHistogramIntInner<true, true, true, int16_t, 8>(data_indices, start, end,
                                                              gradients, out);
  }

  MultiValBin* CreateLike(data_size_t num_data, int num_bin, int num_feature, double,
    const std::vector<uint32_t>& offsets) const override {
    return new MultiValDenseBin<VAL_T>(num_data, num_bin, num_feature, offsets);
  }

  void ReSize(data_size_t num_data, int num_bin, int num_feature,
              double, const std::vector<uint32_t>& offsets) override {
    num_data_ = num_data;
    num_bin_ = num_bin;
    num_feature_ = num_feature;
    offsets_ = offsets;
    size_t new_size = static_cast<size_t>(num_feature_) * num_data_;
    if (data_.size() < new_size) {
      data_.resize(new_size, 0);
    }
  }

  template <bool SUBROW, bool SUBCOL>
  void CopyInner(const MultiValBin* full_bin, const data_size_t* used_indices,
                 data_size_t num_used_indices,
                 const std::vector<int>& used_feature_index) {
    const auto other_bin =
        reinterpret_cast<const MultiValDenseBin<VAL_T>*>(full_bin);
    if (SUBROW) {
      CHECK_EQ(num_data_, num_used_indices);
    }
    if (num_data_ <= 0 || num_feature_ <= 0) {
      return;
    }
    int n_block = 1;
    data_size_t block_size = num_data_;
    Threading::BlockInfo<data_size_t>(num_data_, 1024, &n_block,
                                      &block_size);
    VAL_T* dst_base = data_.data();
    const VAL_T* src_base = other_bin->data_.data();
    const size_t row_bytes = static_cast<size_t>(num_feature_) * sizeof(VAL_T);
    const int* used_fidx = SUBCOL ? used_feature_index.data() : nullptr;

    auto copy_range = [&](data_size_t start, data_size_t end) {
      if constexpr (!SUBCOL) {
        for (data_size_t i = start; i < end; ++i) {
          const auto j_start = RowPtr(i);
          const auto other_j_start =
              SUBROW ? other_bin->RowPtr(used_indices[i]) : other_bin->RowPtr(i);
          std::memcpy(dst_base + j_start, src_base + other_j_start, row_bytes);
        }
      } else {
        for (data_size_t i = start; i < end; ++i) {
          VAL_T* FALCATA_MVDB_RESTRICT dst_row = dst_base + RowPtr(i);
          const VAL_T* FALCATA_MVDB_RESTRICT src_row =
              src_base + (SUBROW ? other_bin->RowPtr(used_indices[i]) : other_bin->RowPtr(i));
          for (int j = 0; j < num_feature_; ++j) {
            const VAL_T val = src_row[used_fidx[j]];
            if constexpr (std::is_unsigned<VAL_T>::value) {
              dst_row[j] = val;
            } else {
              dst_row[j] = val > 0 ? val : static_cast<VAL_T>(0);
            }
          }
        }
      }
    };

    if (n_block <= 1) {
      copy_range(0, num_data_);
    } else {
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 1)
      for (int tid = 0; tid < n_block; ++tid) {
        data_size_t start = tid * block_size;
        data_size_t end = std::min(num_data_, start + block_size);
        if (start < end) {
          copy_range(start, end);
        }
      }
    }
  }


  void CopySubrow(const MultiValBin* full_bin, const data_size_t* used_indices,
                  data_size_t num_used_indices) override {
    CopyInner<true, false>(full_bin, used_indices, num_used_indices,
                           std::vector<int>());
  }

  void CopySubcol(const MultiValBin* full_bin,
                  const std::vector<int>& used_feature_index,
                  const std::vector<uint32_t>&,
                  const std::vector<uint32_t>&,
                  const std::vector<uint32_t>&) override {
    CopyInner<false, true>(full_bin, nullptr, num_data_, used_feature_index);
  }

  void CopySubrowAndSubcol(const MultiValBin* full_bin,
                           const data_size_t* used_indices,
                           data_size_t num_used_indices,
                           const std::vector<int>& used_feature_index,
                           const std::vector<uint32_t>&,
                           const std::vector<uint32_t>&,
                           const std::vector<uint32_t>&) override {
    CopyInner<true, true>(full_bin, used_indices, num_used_indices,
                          used_feature_index);
  }

  inline size_t RowPtr(data_size_t idx) const {
    return static_cast<size_t>(idx) * num_feature_;
  }

  MultiValDenseBin<VAL_T>* Clone() override;

  #ifdef USE_CUDA
  const void* GetRowWiseData(uint8_t* bit_type,
    size_t* total_size,
    bool* is_sparse,
    const void** out_data_ptr,
    uint8_t* data_ptr_bit_type) const override;
  #endif  // USE_CUDA

 private:
  data_size_t num_data_;
  int num_bin_;
  int num_feature_;
  std::vector<uint32_t> offsets_;
  std::vector<VAL_T, Common::AlignmentAllocator<VAL_T, 32>> data_;

  MultiValDenseBin(const MultiValDenseBin<VAL_T>& other)
    : num_data_(other.num_data_), num_bin_(other.num_bin_), num_feature_(other.num_feature_),
      offsets_(other.offsets_), data_(other.data_) {
  }
};

template<typename VAL_T>
MultiValDenseBin<VAL_T>* MultiValDenseBin<VAL_T>::Clone() {
  return new MultiValDenseBin<VAL_T>(*this);
}

}  // namespace Falcata

#endif   // FALCATA_SRC_IO_MULTI_VAL_DENSE_BIN_HPP_
