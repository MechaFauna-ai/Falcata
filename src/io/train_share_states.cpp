/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */

#include <Falcata/train_share_states.h>
#include <Falcata/utils/sse2_neon.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <type_traits>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#define FALCATA_TSS_USE_AVX2_STATIC 1
#define FALCATA_TSS_USE_AVX2_RUNTIME 0
#define FALCATA_TSS_USE_SSE2 1
#elif (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__) && !defined(_WIN32)
#include <immintrin.h>
#define FALCATA_TSS_USE_AVX2_STATIC 0
#define FALCATA_TSS_USE_AVX2_RUNTIME 1
#define FALCATA_TSS_USE_SSE2 1
#elif defined(__SSE2__) || (defined(_M_X64) && !defined(_M_ARM64EC)) || \
    (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#define FALCATA_TSS_USE_AVX2_STATIC 0
#define FALCATA_TSS_USE_AVX2_RUNTIME 0
#define FALCATA_TSS_USE_SSE2 1
#elif FALCATA_SSE2_NEON
#define FALCATA_TSS_USE_AVX2_STATIC 0
#define FALCATA_TSS_USE_AVX2_RUNTIME 0
#define FALCATA_TSS_USE_SSE2 1
#else
#define FALCATA_TSS_USE_AVX2_STATIC 0
#define FALCATA_TSS_USE_AVX2_RUNTIME 0
#define FALCATA_TSS_USE_SSE2 0
#endif

#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(__ARM_BIG_ENDIAN)
static_assert(FALCATA_SSE2_NEON == 1 && FALCATA_TSS_USE_SSE2 == 1,
              "ARM64 NEON SIMD path must be enabled for HistMergeDoubleRange");
#endif

#if defined(_MSC_VER)
#define FALCATA_TSS_RESTRICT __restrict
#elif defined(__GNUC__) || defined(__clang__)
#define FALCATA_TSS_RESTRICT __restrict__
#else
#define FALCATA_TSS_RESTRICT
#endif

namespace Falcata {

namespace {

// 512 doubles = 4 KiB (256 bins) per tile keeps dst hot in L1d while streaming
// up to 4 source blocks sequentially in exact ascending tid order.
constexpr int kHistMergeTileDoubles = 512;
constexpr int kHistMergeTileIntBins = 512;

#if FALCATA_TSS_USE_AVX2_STATIC || FALCATA_TSS_USE_AVX2_RUNTIME
#if FALCATA_TSS_USE_AVX2_RUNTIME
__attribute__((target("avx2")))
#endif
void HistMergeDoubleRangeAVX2(double* FALCATA_TSS_RESTRICT dst,
                              const double* FALCATA_TSS_RESTRICT base_src,
                              size_t stride,
                              int n_src,
                              int start_elem,
                              int end_elem) {
  for (int tile_start = start_elem; tile_start < end_elem; tile_start += kHistMergeTileDoubles) {
    const int tile_end = std::min(tile_start + kHistMergeTileDoubles, end_elem);
    int s = 0;
    for (; s + 3 < n_src; s += 4) {
      const double* FALCATA_TSS_RESTRICT src0 = base_src + stride * static_cast<size_t>(s);
      const double* FALCATA_TSS_RESTRICT src1 = base_src + stride * static_cast<size_t>(s + 1);
      const double* FALCATA_TSS_RESTRICT src2 = base_src + stride * static_cast<size_t>(s + 2);
      const double* FALCATA_TSS_RESTRICT src3 = base_src + stride * static_cast<size_t>(s + 3);
      int i = tile_start;
      for (; i + 16 <= tile_end; i += 16) {
        __m256d v0 = _mm256_loadu_pd(dst + i);
        __m256d v1 = _mm256_loadu_pd(dst + i + 4);
        __m256d v2 = _mm256_loadu_pd(dst + i + 8);
        __m256d v3 = _mm256_loadu_pd(dst + i + 12);

        v0 = _mm256_add_pd(v0, _mm256_loadu_pd(src0 + i));
        v1 = _mm256_add_pd(v1, _mm256_loadu_pd(src0 + i + 4));
        v2 = _mm256_add_pd(v2, _mm256_loadu_pd(src0 + i + 8));
        v3 = _mm256_add_pd(v3, _mm256_loadu_pd(src0 + i + 12));

        v0 = _mm256_add_pd(v0, _mm256_loadu_pd(src1 + i));
        v1 = _mm256_add_pd(v1, _mm256_loadu_pd(src1 + i + 4));
        v2 = _mm256_add_pd(v2, _mm256_loadu_pd(src1 + i + 8));
        v3 = _mm256_add_pd(v3, _mm256_loadu_pd(src1 + i + 12));

        v0 = _mm256_add_pd(v0, _mm256_loadu_pd(src2 + i));
        v1 = _mm256_add_pd(v1, _mm256_loadu_pd(src2 + i + 4));
        v2 = _mm256_add_pd(v2, _mm256_loadu_pd(src2 + i + 8));
        v3 = _mm256_add_pd(v3, _mm256_loadu_pd(src2 + i + 12));

        v0 = _mm256_add_pd(v0, _mm256_loadu_pd(src3 + i));
        v1 = _mm256_add_pd(v1, _mm256_loadu_pd(src3 + i + 4));
        v2 = _mm256_add_pd(v2, _mm256_loadu_pd(src3 + i + 8));
        v3 = _mm256_add_pd(v3, _mm256_loadu_pd(src3 + i + 12));

        _mm256_storeu_pd(dst + i, v0);
        _mm256_storeu_pd(dst + i + 4, v1);
        _mm256_storeu_pd(dst + i + 8, v2);
        _mm256_storeu_pd(dst + i + 12, v3);
      }
      for (; i + 4 <= tile_end; i += 4) {
        __m256d v0 = _mm256_loadu_pd(dst + i);
        v0 = _mm256_add_pd(v0, _mm256_loadu_pd(src0 + i));
        v0 = _mm256_add_pd(v0, _mm256_loadu_pd(src1 + i));
        v0 = _mm256_add_pd(v0, _mm256_loadu_pd(src2 + i));
        v0 = _mm256_add_pd(v0, _mm256_loadu_pd(src3 + i));
        _mm256_storeu_pd(dst + i, v0);
      }
      for (; i < tile_end; ++i) {
        double acc = dst[i];
        acc += src0[i];
        acc += src1[i];
        acc += src2[i];
        acc += src3[i];
        dst[i] = acc;
      }
    }
    if (s + 1 < n_src) {
      const double* FALCATA_TSS_RESTRICT src0 = base_src + stride * static_cast<size_t>(s);
      const double* FALCATA_TSS_RESTRICT src1 = base_src + stride * static_cast<size_t>(s + 1);
      int i = tile_start;
      for (; i + 16 <= tile_end; i += 16) {
        __m256d v0 = _mm256_loadu_pd(dst + i);
        __m256d v1 = _mm256_loadu_pd(dst + i + 4);
        __m256d v2 = _mm256_loadu_pd(dst + i + 8);
        __m256d v3 = _mm256_loadu_pd(dst + i + 12);

        v0 = _mm256_add_pd(v0, _mm256_loadu_pd(src0 + i));
        v1 = _mm256_add_pd(v1, _mm256_loadu_pd(src0 + i + 4));
        v2 = _mm256_add_pd(v2, _mm256_loadu_pd(src0 + i + 8));
        v3 = _mm256_add_pd(v3, _mm256_loadu_pd(src0 + i + 12));

        v0 = _mm256_add_pd(v0, _mm256_loadu_pd(src1 + i));
        v1 = _mm256_add_pd(v1, _mm256_loadu_pd(src1 + i + 4));
        v2 = _mm256_add_pd(v2, _mm256_loadu_pd(src1 + i + 8));
        v3 = _mm256_add_pd(v3, _mm256_loadu_pd(src1 + i + 12));

        _mm256_storeu_pd(dst + i, v0);
        _mm256_storeu_pd(dst + i + 4, v1);
        _mm256_storeu_pd(dst + i + 8, v2);
        _mm256_storeu_pd(dst + i + 12, v3);
      }
      for (; i + 4 <= tile_end; i += 4) {
        __m256d v0 = _mm256_loadu_pd(dst + i);
        v0 = _mm256_add_pd(v0, _mm256_loadu_pd(src0 + i));
        v0 = _mm256_add_pd(v0, _mm256_loadu_pd(src1 + i));
        _mm256_storeu_pd(dst + i, v0);
      }
      for (; i < tile_end; ++i) {
        double acc = dst[i];
        acc += src0[i];
        acc += src1[i];
        dst[i] = acc;
      }
      s += 2;
    }
    if (s < n_src) {
      const double* FALCATA_TSS_RESTRICT src = base_src + stride * static_cast<size_t>(s);
      int i = tile_start;
      for (; i + 16 <= tile_end; i += 16) {
        _mm256_storeu_pd(dst + i, _mm256_add_pd(_mm256_loadu_pd(dst + i), _mm256_loadu_pd(src + i)));
        _mm256_storeu_pd(dst + i + 4, _mm256_add_pd(_mm256_loadu_pd(dst + i + 4), _mm256_loadu_pd(src + i + 4)));
        _mm256_storeu_pd(dst + i + 8, _mm256_add_pd(_mm256_loadu_pd(dst + i + 8), _mm256_loadu_pd(src + i + 8)));
        _mm256_storeu_pd(dst + i + 12, _mm256_add_pd(_mm256_loadu_pd(dst + i + 12), _mm256_loadu_pd(src + i + 12)));
      }
      for (; i + 4 <= tile_end; i += 4) {
        _mm256_storeu_pd(dst + i, _mm256_add_pd(_mm256_loadu_pd(dst + i), _mm256_loadu_pd(src + i)));
      }
      for (; i < tile_end; ++i) {
        dst[i] += src[i];
      }
    }
  }
}
#endif

#if FALCATA_TSS_USE_SSE2 && !FALCATA_TSS_USE_AVX2_STATIC
void HistMergeDoubleRangeSSE2(double* FALCATA_TSS_RESTRICT dst,
                              const double* FALCATA_TSS_RESTRICT base_src,
                              size_t stride,
                              int n_src,
                              int start_elem,
                              int end_elem) {
  for (int tile_start = start_elem; tile_start < end_elem; tile_start += kHistMergeTileDoubles) {
    const int tile_end = std::min(tile_start + kHistMergeTileDoubles, end_elem);
    int s = 0;
    for (; s + 3 < n_src; s += 4) {
      const double* FALCATA_TSS_RESTRICT src0 = base_src + stride * static_cast<size_t>(s);
      const double* FALCATA_TSS_RESTRICT src1 = base_src + stride * static_cast<size_t>(s + 1);
      const double* FALCATA_TSS_RESTRICT src2 = base_src + stride * static_cast<size_t>(s + 2);
      const double* FALCATA_TSS_RESTRICT src3 = base_src + stride * static_cast<size_t>(s + 3);
      int i = tile_start;
      for (; i + 8 <= tile_end; i += 8) {
        __m128d v0 = _mm_loadu_pd(dst + i);
        __m128d v1 = _mm_loadu_pd(dst + i + 2);
        __m128d v2 = _mm_loadu_pd(dst + i + 4);
        __m128d v3 = _mm_loadu_pd(dst + i + 6);

        v0 = _mm_add_pd(v0, _mm_loadu_pd(src0 + i));
        v1 = _mm_add_pd(v1, _mm_loadu_pd(src0 + i + 2));
        v2 = _mm_add_pd(v2, _mm_loadu_pd(src0 + i + 4));
        v3 = _mm_add_pd(v3, _mm_loadu_pd(src0 + i + 6));

        v0 = _mm_add_pd(v0, _mm_loadu_pd(src1 + i));
        v1 = _mm_add_pd(v1, _mm_loadu_pd(src1 + i + 2));
        v2 = _mm_add_pd(v2, _mm_loadu_pd(src1 + i + 4));
        v3 = _mm_add_pd(v3, _mm_loadu_pd(src1 + i + 6));

        v0 = _mm_add_pd(v0, _mm_loadu_pd(src2 + i));
        v1 = _mm_add_pd(v1, _mm_loadu_pd(src2 + i + 2));
        v2 = _mm_add_pd(v2, _mm_loadu_pd(src2 + i + 4));
        v3 = _mm_add_pd(v3, _mm_loadu_pd(src2 + i + 6));

        v0 = _mm_add_pd(v0, _mm_loadu_pd(src3 + i));
        v1 = _mm_add_pd(v1, _mm_loadu_pd(src3 + i + 2));
        v2 = _mm_add_pd(v2, _mm_loadu_pd(src3 + i + 4));
        v3 = _mm_add_pd(v3, _mm_loadu_pd(src3 + i + 6));

        _mm_storeu_pd(dst + i, v0);
        _mm_storeu_pd(dst + i + 2, v1);
        _mm_storeu_pd(dst + i + 4, v2);
        _mm_storeu_pd(dst + i + 6, v3);
      }
      for (; i + 2 <= tile_end; i += 2) {
        __m128d v0 = _mm_loadu_pd(dst + i);
        v0 = _mm_add_pd(v0, _mm_loadu_pd(src0 + i));
        v0 = _mm_add_pd(v0, _mm_loadu_pd(src1 + i));
        v0 = _mm_add_pd(v0, _mm_loadu_pd(src2 + i));
        v0 = _mm_add_pd(v0, _mm_loadu_pd(src3 + i));
        _mm_storeu_pd(dst + i, v0);
      }
      for (; i < tile_end; ++i) {
        double acc = dst[i];
        acc += src0[i];
        acc += src1[i];
        acc += src2[i];
        acc += src3[i];
        dst[i] = acc;
      }
    }
    if (s + 1 < n_src) {
      const double* FALCATA_TSS_RESTRICT src0 = base_src + stride * static_cast<size_t>(s);
      const double* FALCATA_TSS_RESTRICT src1 = base_src + stride * static_cast<size_t>(s + 1);
      int i = tile_start;
      for (; i + 8 <= tile_end; i += 8) {
        __m128d v0 = _mm_loadu_pd(dst + i);
        __m128d v1 = _mm_loadu_pd(dst + i + 2);
        __m128d v2 = _mm_loadu_pd(dst + i + 4);
        __m128d v3 = _mm_loadu_pd(dst + i + 6);

        v0 = _mm_add_pd(v0, _mm_loadu_pd(src0 + i));
        v1 = _mm_add_pd(v1, _mm_loadu_pd(src0 + i + 2));
        v2 = _mm_add_pd(v2, _mm_loadu_pd(src0 + i + 4));
        v3 = _mm_add_pd(v3, _mm_loadu_pd(src0 + i + 6));

        v0 = _mm_add_pd(v0, _mm_loadu_pd(src1 + i));
        v1 = _mm_add_pd(v1, _mm_loadu_pd(src1 + i + 2));
        v2 = _mm_add_pd(v2, _mm_loadu_pd(src1 + i + 4));
        v3 = _mm_add_pd(v3, _mm_loadu_pd(src1 + i + 6));

        _mm_storeu_pd(dst + i, v0);
        _mm_storeu_pd(dst + i + 2, v1);
        _mm_storeu_pd(dst + i + 4, v2);
        _mm_storeu_pd(dst + i + 6, v3);
      }
      for (; i + 2 <= tile_end; i += 2) {
        __m128d v0 = _mm_loadu_pd(dst + i);
        v0 = _mm_add_pd(v0, _mm_loadu_pd(src0 + i));
        v0 = _mm_add_pd(v0, _mm_loadu_pd(src1 + i));
        _mm_storeu_pd(dst + i, v0);
      }
      for (; i < tile_end; ++i) {
        double acc = dst[i];
        acc += src0[i];
        acc += src1[i];
        dst[i] = acc;
      }
      s += 2;
    }
    if (s < n_src) {
      const double* FALCATA_TSS_RESTRICT src = base_src + stride * static_cast<size_t>(s);
      int i = tile_start;
      for (; i + 8 <= tile_end; i += 8) {
        _mm_storeu_pd(dst + i, _mm_add_pd(_mm_loadu_pd(dst + i), _mm_loadu_pd(src + i)));
        _mm_storeu_pd(dst + i + 2, _mm_add_pd(_mm_loadu_pd(dst + i + 2), _mm_loadu_pd(src + i + 2)));
        _mm_storeu_pd(dst + i + 4, _mm_add_pd(_mm_loadu_pd(dst + i + 4), _mm_loadu_pd(src + i + 4)));
        _mm_storeu_pd(dst + i + 6, _mm_add_pd(_mm_loadu_pd(dst + i + 6), _mm_loadu_pd(src + i + 6)));
      }
      for (; i + 2 <= tile_end; i += 2) {
        _mm_storeu_pd(dst + i, _mm_add_pd(_mm_loadu_pd(dst + i), _mm_loadu_pd(src + i)));
      }
      for (; i < tile_end; ++i) {
        dst[i] += src[i];
      }
    }
  }
}
#endif

#if !FALCATA_TSS_USE_SSE2
void HistMergeDoubleRangeScalar(double* FALCATA_TSS_RESTRICT dst,
                                const double* FALCATA_TSS_RESTRICT base_src,
                                size_t stride,
                                int n_src,
                                int start_elem,
                                int end_elem) {
  for (int tile_start = start_elem; tile_start < end_elem; tile_start += kHistMergeTileDoubles) {
    const int tile_end = std::min(tile_start + kHistMergeTileDoubles, end_elem);
    int s = 0;
    for (; s + 3 < n_src; s += 4) {
      const double* FALCATA_TSS_RESTRICT src0 = base_src + stride * static_cast<size_t>(s);
      const double* FALCATA_TSS_RESTRICT src1 = base_src + stride * static_cast<size_t>(s + 1);
      const double* FALCATA_TSS_RESTRICT src2 = base_src + stride * static_cast<size_t>(s + 2);
      const double* FALCATA_TSS_RESTRICT src3 = base_src + stride * static_cast<size_t>(s + 3);
      for (int i = tile_start; i < tile_end; ++i) {
        double acc = dst[i];
        acc += src0[i];
        acc += src1[i];
        acc += src2[i];
        acc += src3[i];
        dst[i] = acc;
      }
    }
    for (; s < n_src; ++s) {
      const double* FALCATA_TSS_RESTRICT src = base_src + stride * static_cast<size_t>(s);
      for (int i = tile_start; i < tile_end; ++i) {
        dst[i] += src[i];
      }
    }
  }
}
#endif

#if FALCATA_TSS_USE_AVX2_RUNTIME
bool CpuSupportsAVX2() {
  static const bool supported = []() {
#if defined(__GNUC__) && !defined(__clang__)
    __builtin_cpu_init();
#endif
    return __builtin_cpu_supports("avx2") != 0;
  }();
  return supported;
}
#endif

inline void HistMergeDoubleRange(double* dst,
                                 const double* base_src,
                                 size_t stride,
                                 int n_src,
                                 int start_elem,
                                 int end_elem) {
#if FALCATA_TSS_USE_AVX2_STATIC
  HistMergeDoubleRangeAVX2(dst, base_src, stride, n_src, start_elem, end_elem);
#elif FALCATA_TSS_USE_AVX2_RUNTIME
  if (CpuSupportsAVX2()) {
    HistMergeDoubleRangeAVX2(dst, base_src, stride, n_src, start_elem, end_elem);
  } else {
    HistMergeDoubleRangeSSE2(dst, base_src, stride, n_src, start_elem, end_elem);
  }
#elif FALCATA_TSS_USE_SSE2
  HistMergeDoubleRangeSSE2(dst, base_src, stride, n_src, start_elem, end_elem);
#else
  HistMergeDoubleRangeScalar(dst, base_src, stride, n_src, start_elem, end_elem);
#endif
}

template <typename INT_T>
void HistMergeIntRange(INT_T* FALCATA_TSS_RESTRICT dst,
                       const INT_T* FALCATA_TSS_RESTRICT base_src,
                       size_t stride,
                       int n_src,
                       int start,
                       int end) {
  for (int tile_start = start; tile_start < end; tile_start += kHistMergeTileIntBins) {
    const int tile_end = std::min(tile_start + kHistMergeTileIntBins, end);
    for (int s = 0; s < n_src; ++s) {
      const INT_T* FALCATA_TSS_RESTRICT src = base_src + stride * static_cast<size_t>(s);
      for (int i = tile_start; i < tile_end; ++i) {
        dst[i] += src[i];
      }
    }
  }
}

}  // namespace

MultiValBinWrapper::MultiValBinWrapper(MultiValBin* bin, data_size_t num_data,
  const std::vector<int>& feature_groups_contained, const int num_grad_quant_bins):
    feature_groups_contained_(feature_groups_contained) {
  num_threads_ = OMP_NUM_THREADS();
  num_data_ = num_data;
  multi_val_bin_.reset(bin);
  if (bin == nullptr) {
    return;
  }
  num_bin_ = bin->num_bin();
  num_bin_aligned_ = (num_bin_ + kAlignedSize - 1) / kAlignedSize * kAlignedSize;
  num_grad_quant_bins_ = num_grad_quant_bins;
}

void MultiValBinWrapper::InitTrain(const std::vector<int>& group_feature_start,
  const std::vector<std::unique_ptr<FeatureGroup>>& feature_groups,
  const std::vector<int8_t>& is_feature_used,
  const data_size_t* bagging_use_indices,
  data_size_t bagging_indices_cnt) {
  is_use_subcol_ = false;
  if (multi_val_bin_ == nullptr) {
    return;
  }
  CopyMultiValBinSubset(group_feature_start, feature_groups,
    is_feature_used, bagging_use_indices, bagging_indices_cnt);
  const auto cur_multi_val_bin = (is_use_subcol_ || is_use_subrow_)
        ? multi_val_bin_subset_.get()
        : multi_val_bin_.get();
  if (cur_multi_val_bin != nullptr) {
    num_bin_ = cur_multi_val_bin->num_bin();
    num_bin_aligned_ = (num_bin_ + kAlignedSize - 1) / kAlignedSize * kAlignedSize;
    auto num_element_per_row = cur_multi_val_bin->num_element_per_row();
    // Guard against float-to-int overflow when num_element_per_row is 0 (e.g. empty tree sample).
    const double raw_block_size = 0.3 * static_cast<double>(num_bin_) /
      (num_element_per_row + kZeroThreshold);
    min_block_size_ = (raw_block_size >= 1023.0)
        ? 1024
        : std::max<int>(static_cast<int>(raw_block_size) + 1, 32);
  }
}

template <bool USE_QUANT_GRAD, int HIST_BITS, int INNER_HIST_BITS>
void MultiValBinWrapper::HistMoveSerial(const std::vector<hist_t,
  Common::AlignmentAllocator<hist_t, kAlignedSize>>& hist_buf) {
  if (!is_use_subcol_ && INNER_HIST_BITS != 8) {
    return;
  }
  if (USE_QUANT_GRAD && HIST_BITS == 16 && !is_use_subcol_) {
    CHECK_EQ(INNER_HIST_BITS, 8);
    const int32_t* src = reinterpret_cast<const int32_t*>(hist_buf.data()) + hist_buf.size() / 2;
    if (num_bin_ > 0) {
      std::memcpy(origin_hist_data_, src, static_cast<size_t>(num_bin_) * sizeof(int32_t));
    }
    return;
  }
  const int move_cnt = static_cast<int>(hist_move_src_.size());
  for (int i = 0; i < move_cnt; ++i) {
    HistMoveSubcolItem<USE_QUANT_GRAD, HIST_BITS>(hist_buf, i);
  }
}

template void MultiValBinWrapper::HistMoveSerial<false, 0, 0>(const std::vector<hist_t,
  Common::AlignmentAllocator<hist_t, kAlignedSize>>& hist_buf);

template void MultiValBinWrapper::HistMoveSerial<false, 0, 8>(const std::vector<hist_t,
  Common::AlignmentAllocator<hist_t, kAlignedSize>>& hist_buf);

template void MultiValBinWrapper::HistMoveSerial<true, 16, 8>(const std::vector<hist_t,
  Common::AlignmentAllocator<hist_t, kAlignedSize>>& hist_buf);

template void MultiValBinWrapper::HistMoveSerial<true, 16, 16>(const std::vector<hist_t,
  Common::AlignmentAllocator<hist_t, kAlignedSize>>& hist_buf);

template void MultiValBinWrapper::HistMoveSerial<true, 32, 8>(const std::vector<hist_t,
  Common::AlignmentAllocator<hist_t, kAlignedSize>>& hist_buf);

template void MultiValBinWrapper::HistMoveSerial<true, 32, 32>(const std::vector<hist_t,
  Common::AlignmentAllocator<hist_t, kAlignedSize>>& hist_buf);

template <bool USE_QUANT_GRAD, int HIST_BITS, int INNER_HIST_BITS>
void MultiValBinWrapper::HistMove(const std::vector<hist_t,
  Common::AlignmentAllocator<hist_t, kAlignedSize>>& hist_buf) {
  if (!is_use_subcol_ && INNER_HIST_BITS != 8) {
    return;
  }
  if (USE_QUANT_GRAD && HIST_BITS == 16 && !is_use_subcol_) {
    CHECK_EQ(INNER_HIST_BITS, 8);
    const int32_t* src = reinterpret_cast<const int32_t*>(hist_buf.data()) + hist_buf.size() / 2;
    int32_t* orig_ptr = reinterpret_cast<int32_t*>(origin_hist_data_);
    const int eff_threads = OMP_CLAMP_THREADS(num_threads_);
    #pragma omp parallel for schedule(static) num_threads(eff_threads)
    for (int i = 0; i < num_bin_; ++i) {
      orig_ptr[i] = src[i];
    }
    return;
  }
  const int move_cnt = static_cast<int>(hist_move_src_.size());
  const int eff_threads = OMP_CLAMP_THREADS(num_threads_);
  #pragma omp parallel for schedule(static) num_threads(eff_threads)
  for (int i = 0; i < move_cnt; ++i) {
    HistMoveSubcolItem<USE_QUANT_GRAD, HIST_BITS>(hist_buf, i);
  }
}

template void MultiValBinWrapper::HistMove<false, 0, 0>(const std::vector<hist_t,
  Common::AlignmentAllocator<hist_t, kAlignedSize>>& hist_buf);

template void MultiValBinWrapper::HistMove<false, 0, 8>(const std::vector<hist_t,
  Common::AlignmentAllocator<hist_t, kAlignedSize>>& hist_buf);

template void MultiValBinWrapper::HistMove<true, 16, 8>(const std::vector<hist_t,
  Common::AlignmentAllocator<hist_t, kAlignedSize>>& hist_buf);

template void MultiValBinWrapper::HistMove<true, 16, 16>(const std::vector<hist_t,
  Common::AlignmentAllocator<hist_t, kAlignedSize>>& hist_buf);

template void MultiValBinWrapper::HistMove<true, 32, 8>(const std::vector<hist_t,
  Common::AlignmentAllocator<hist_t, kAlignedSize>>& hist_buf);

template void MultiValBinWrapper::HistMove<true, 32, 32>(const std::vector<hist_t,
  Common::AlignmentAllocator<hist_t, kAlignedSize>>& hist_buf);

template <bool USE_QUANT_GRAD, int HIST_BITS, int INNER_HIST_BITS>
void MultiValBinWrapper::HistMergeRange(std::vector<hist_t,
  Common::AlignmentAllocator<hist_t, kAlignedSize>>* hist_buf,
  int start, int end) {
  if (start >= end) {
    return;
  }
  if (USE_QUANT_GRAD) {
    if (HIST_BITS == 32) {
      const int n_src = n_data_block_ - 1;
      if (n_src <= 0) {
        return;
      }
      int64_t* dst = reinterpret_cast<int64_t*>(origin_hist_data_);
      if (is_use_subcol_) {
        dst = reinterpret_cast<int64_t*>(hist_buf->data()) + hist_buf->size() / 2 - static_cast<size_t>(num_bin_aligned_);
      }
      const int64_t* base_src = reinterpret_cast<const int64_t*>(hist_buf->data());
      HistMergeIntRange<int64_t>(dst, base_src, static_cast<size_t>(num_bin_aligned_), n_src, start, end);
    } else if (HIST_BITS == 16 && INNER_HIST_BITS == 16) {
      const int n_src = n_data_block_ - 1;
      if (n_src <= 0) {
        return;
      }
      int32_t* dst = reinterpret_cast<int32_t*>(origin_hist_data_);
      if (is_use_subcol_) {
        dst = reinterpret_cast<int32_t*>(hist_buf->data()) + hist_buf->size() / 2 - static_cast<size_t>(num_bin_aligned_);
      }
      const int32_t* base_src = reinterpret_cast<const int32_t*>(hist_buf->data());
      HistMergeIntRange<int32_t>(dst, base_src, static_cast<size_t>(num_bin_aligned_), n_src, start, end);
    } else if (HIST_BITS == 16 && INNER_HIST_BITS == 8) {
      int32_t* dst = reinterpret_cast<int32_t*>(hist_buf->data()) + hist_buf->size() / 2;
      std::memset(reinterpret_cast<void*>(dst + start), 0,
                  static_cast<size_t>(end - start) * kInt16HistBufferEntrySize);
      const int16_t* base_src = reinterpret_cast<const int16_t*>(hist_buf->data());
      const size_t stride = static_cast<size_t>(num_bin_aligned_);
      for (int tile_start = start; tile_start < end; tile_start += kHistMergeTileIntBins) {
        const int tile_end = std::min(tile_start + kHistMergeTileIntBins, end);
        for (int tid = 0; tid < n_data_block_; ++tid) {
          const int16_t* src_ptr = base_src + stride * static_cast<size_t>(tid);
          for (int i = tile_start; i < tile_end; ++i) {
            const int16_t packed_hist = src_ptr[i];
            // Multiply, not <<: left-shifting a negative value is undefined in C++17.
            const int32_t packed_hist_int32 =
                (static_cast<int32_t>(static_cast<int8_t>(packed_hist >> 8)) * (int32_t{1} << 16)) |
                static_cast<int32_t>(packed_hist & 0x00ff);
            dst[i] += packed_hist_int32;
          }
        }
      }
    }
  } else {
    const int n_src = n_data_block_ - 1;
    if (n_src <= 0) {
      return;
    }
    hist_t* dst = origin_hist_data_;
    if (is_use_subcol_) {
      dst = hist_buf->data() + hist_buf->size() - 2 * static_cast<size_t>(num_bin_aligned_);
    }
    const hist_t* base_src = hist_buf->data();
    const size_t stride = static_cast<size_t>(num_bin_aligned_) * 2;
    if constexpr (std::is_same<hist_t, double>::value) {
      HistMergeDoubleRange(dst, base_src, stride, n_src, start * 2, end * 2);
    } else {
      for (int tile_start = start * 2; tile_start < end * 2; tile_start += kHistMergeTileDoubles) {
        const int tile_end = std::min(tile_start + kHistMergeTileDoubles, end * 2);
        for (int s = 0; s < n_src; ++s) {
          const hist_t* src_ptr = base_src + stride * static_cast<size_t>(s);
          for (int i = tile_start; i < tile_end; ++i) {
            dst[i] += src_ptr[i];
          }
        }
      }
    }
  }
}

template void MultiValBinWrapper::HistMergeRange<false, 0, 0>(std::vector<hist_t,
  Common::AlignmentAllocator<hist_t, kAlignedSize>>* hist_buf, int start, int end);

template void MultiValBinWrapper::HistMergeRange<false, 0, 8>(std::vector<hist_t,
  Common::AlignmentAllocator<hist_t, kAlignedSize>>* hist_buf, int start, int end);

template void MultiValBinWrapper::HistMergeRange<true, 16, 8>(std::vector<hist_t,
  Common::AlignmentAllocator<hist_t, kAlignedSize>>* hist_buf, int start, int end);

template void MultiValBinWrapper::HistMergeRange<true, 16, 16>(std::vector<hist_t,
  Common::AlignmentAllocator<hist_t, kAlignedSize>>* hist_buf, int start, int end);

template void MultiValBinWrapper::HistMergeRange<true, 32, 8>(std::vector<hist_t,
  Common::AlignmentAllocator<hist_t, kAlignedSize>>* hist_buf, int start, int end);

template void MultiValBinWrapper::HistMergeRange<true, 32, 32>(std::vector<hist_t,
  Common::AlignmentAllocator<hist_t, kAlignedSize>>* hist_buf, int start, int end);

template <bool USE_QUANT_GRAD, int HIST_BITS, int INNER_HIST_BITS>
void MultiValBinWrapper::HistMerge(std::vector<hist_t,
  Common::AlignmentAllocator<hist_t, kAlignedSize>>* hist_buf) {
  if (n_data_block_ <= 1 && !(USE_QUANT_GRAD && HIST_BITS == 16 && INNER_HIST_BITS == 8)) {
    return;
  }
  const int eff_threads = OMP_CLAMP_THREADS(num_threads_);
  int n_bin_block = 1;
  int bin_block_size = num_bin_;
  Threading::BlockInfo<data_size_t>(eff_threads, num_bin_, 256, &n_bin_block,
                                  &bin_block_size);
  if (n_bin_block > 1 && bin_block_size > 0) {
    const int64_t needed_bin_blocks =
        (static_cast<int64_t>(num_bin_) + bin_block_size - 1) / bin_block_size;
    if (needed_bin_blocks < n_bin_block) {
      n_bin_block = static_cast<int>(needed_bin_blocks);
    }
  }
  if (n_bin_block <= 1) {
    HistMergeRange<USE_QUANT_GRAD, HIST_BITS, INNER_HIST_BITS>(hist_buf, 0, num_bin_);
    return;
  }
  #pragma omp parallel for schedule(static, 1) num_threads(eff_threads)
  for (int t = 0; t < n_bin_block; ++t) {
    const int start = t * bin_block_size;
    const int end = std::min(start + bin_block_size, num_bin_);
    if (start < end) {
      HistMergeRange<USE_QUANT_GRAD, HIST_BITS, INNER_HIST_BITS>(hist_buf, start, end);
    }
  }
}

template void MultiValBinWrapper::HistMerge<false, 0, 0>(std::vector<hist_t,
  Common::AlignmentAllocator<hist_t, kAlignedSize>>* hist_buf);

template void MultiValBinWrapper::HistMerge<false, 0, 8>(std::vector<hist_t,
  Common::AlignmentAllocator<hist_t, kAlignedSize>>* hist_buf);

template void MultiValBinWrapper::HistMerge<true, 16, 8>(std::vector<hist_t,
  Common::AlignmentAllocator<hist_t, kAlignedSize>>* hist_buf);

template void MultiValBinWrapper::HistMerge<true, 16, 16>(std::vector<hist_t,
  Common::AlignmentAllocator<hist_t, kAlignedSize>>* hist_buf);

template void MultiValBinWrapper::HistMerge<true, 32, 8>(std::vector<hist_t,
  Common::AlignmentAllocator<hist_t, kAlignedSize>>* hist_buf);

template void MultiValBinWrapper::HistMerge<true, 32, 32>(std::vector<hist_t,
  Common::AlignmentAllocator<hist_t, kAlignedSize>>* hist_buf);

void MultiValBinWrapper::ResizeHistBuf(std::vector<hist_t,
  Common::AlignmentAllocator<hist_t, kAlignedSize>>* hist_buf,
  MultiValBin* sub_multi_val_bin,
  hist_t* origin_hist_data) {
  num_bin_ = sub_multi_val_bin->num_bin();
  num_bin_aligned_ = (num_bin_ + kAlignedSize - 1) / kAlignedSize * kAlignedSize;
  origin_hist_data_ = origin_hist_data;
  size_t new_buf_size = static_cast<size_t>(n_data_block_) * static_cast<size_t>(num_bin_aligned_) * 2;
  if (hist_buf->size() < new_buf_size) {
    hist_buf->resize(new_buf_size);
  }
}

void MultiValBinWrapper::CopyMultiValBinSubset(
  const std::vector<int>& group_feature_start,
  const std::vector<std::unique_ptr<FeatureGroup>>& feature_groups,
  const std::vector<int8_t>& is_feature_used,
  const data_size_t* bagging_use_indices,
  data_size_t bagging_indices_cnt) {
  double sum_used_dense_ratio = 0.0;
  double sum_dense_ratio = 0.0;
  int num_used = 0;
  int total = 0;
  std::vector<int> used_feature_index;
  for (int i : feature_groups_contained_) {
    int f_start = group_feature_start[i];
    if (feature_groups[i]->is_multi_val_) {
      for (int j = 0; j < feature_groups[i]->num_feature_; ++j) {
        const auto dense_rate =
            1.0 - feature_groups[i]->bin_mappers_[j]->sparse_rate();
        if (is_feature_used[f_start + j]) {
          ++num_used;
          used_feature_index.push_back(total);
          sum_used_dense_ratio += dense_rate;
        }
        sum_dense_ratio += dense_rate;
        ++total;
      }
    } else {
      bool is_group_used = false;
      double dense_rate = 0;
      for (int j = 0; j < feature_groups[i]->num_feature_; ++j) {
        if (is_feature_used[f_start + j]) {
          is_group_used = true;
        }
        dense_rate += 1.0 - feature_groups[i]->bin_mappers_[j]->sparse_rate();
      }
      if (is_group_used) {
        ++num_used;
        used_feature_index.push_back(total);
        sum_used_dense_ratio += dense_rate;
      }
      sum_dense_ratio += dense_rate;
      ++total;
    }
  }
  const double k_subfeature_threshold = 0.6;
  if (sum_used_dense_ratio >= sum_dense_ratio * k_subfeature_threshold) {
    // only need to copy subset
    if (is_use_subrow_ && !is_subrow_copied_) {
      if (multi_val_bin_subset_ == nullptr) {
        multi_val_bin_subset_.reset(multi_val_bin_->CreateLike(
            bagging_indices_cnt, multi_val_bin_->num_bin(), total,
            multi_val_bin_->num_element_per_row(), multi_val_bin_->offsets()));
      } else {
        multi_val_bin_subset_->ReSize(
            bagging_indices_cnt, multi_val_bin_->num_bin(), total,
            multi_val_bin_->num_element_per_row(), multi_val_bin_->offsets());
      }
      multi_val_bin_subset_->CopySubrow(
          multi_val_bin_.get(), bagging_use_indices,
          bagging_indices_cnt);
      // avoid to copy subset many times
      is_subrow_copied_ = true;
    }
  } else {
    is_use_subcol_ = true;
    std::vector<uint32_t> upper_bound;
    std::vector<uint32_t> lower_bound;
    std::vector<uint32_t> delta;
    std::vector<uint32_t> offsets;
    hist_move_src_.clear();
    hist_move_dest_.clear();
    hist_move_size_.clear();

    const int offset = multi_val_bin_->IsSparse() ? 1 : 0;
    int num_total_bin = offset;
    int new_num_total_bin = offset;
    offsets.push_back(static_cast<uint32_t>(new_num_total_bin));
    for (int i : feature_groups_contained_) {
      int f_start = group_feature_start[i];
      if (feature_groups[i]->is_multi_val_) {
        for (int j = 0; j < feature_groups[i]->num_feature_; ++j) {
          const auto& bin_mapper = feature_groups[i]->bin_mappers_[j];
          if (i == 0 && j == 0 && bin_mapper->GetMostFreqBin() > 0) {
            num_total_bin = 1;
          }
          int cur_num_bin = bin_mapper->num_bin();
          if (bin_mapper->GetMostFreqBin() == 0) {
            cur_num_bin -= offset;
          }
          num_total_bin += cur_num_bin;
          if (is_feature_used[f_start + j]) {
            new_num_total_bin += cur_num_bin;
            offsets.push_back(static_cast<uint32_t>(new_num_total_bin));
            lower_bound.push_back(num_total_bin - cur_num_bin);
            upper_bound.push_back(num_total_bin);

            hist_move_src_.push_back(
                (new_num_total_bin - cur_num_bin) * 2);
            hist_move_dest_.push_back((num_total_bin - cur_num_bin) *
                                                2);
            hist_move_size_.push_back(cur_num_bin * 2);
            delta.push_back(num_total_bin - new_num_total_bin);
          }
        }
      } else {
        bool is_group_used = false;
        for (int j = 0; j < feature_groups[i]->num_feature_; ++j) {
          if (is_feature_used[f_start + j]) {
            is_group_used = true;
            break;
          }
        }
        int cur_num_bin = feature_groups[i]->bin_offsets_.back() - offset;
        num_total_bin += cur_num_bin;
        if (is_group_used) {
          new_num_total_bin += cur_num_bin;
          offsets.push_back(static_cast<uint32_t>(new_num_total_bin));
          lower_bound.push_back(num_total_bin - cur_num_bin);
          upper_bound.push_back(num_total_bin);

          hist_move_src_.push_back(
              (new_num_total_bin - cur_num_bin) * 2);
          hist_move_dest_.push_back((num_total_bin - cur_num_bin) *
                                              2);
          hist_move_size_.push_back(cur_num_bin * 2);
          delta.push_back(num_total_bin - new_num_total_bin);
        }
      }
    }
    // avoid out of range
    lower_bound.push_back(num_total_bin);
    upper_bound.push_back(num_total_bin);
    data_size_t num_data = is_use_subrow_ ? bagging_indices_cnt : num_data_;
    // expected entries per row of the column subset: the selected columns' summed
    // densities, the counterpart of num_element_per_row() in the row-only branch
    if (multi_val_bin_subset_ == nullptr) {
      multi_val_bin_subset_.reset(multi_val_bin_->CreateLike(
          num_data, new_num_total_bin, num_used, sum_used_dense_ratio, offsets));
    } else {
      multi_val_bin_subset_->ReSize(num_data, new_num_total_bin,
                                              num_used, sum_used_dense_ratio, offsets);
    }
    if (is_use_subrow_) {
      multi_val_bin_subset_->CopySubrowAndSubcol(
          multi_val_bin_.get(), bagging_use_indices,
          bagging_indices_cnt, used_feature_index, lower_bound,
          upper_bound, delta);
      // may need to recopy subset
      is_subrow_copied_ = false;
    } else {
      multi_val_bin_subset_->CopySubcol(
          multi_val_bin_.get(), used_feature_index, lower_bound, upper_bound, delta);
    }
  }
}

void TrainingShareStates::CalcBinOffsets(const std::vector<std::unique_ptr<FeatureGroup>>& feature_groups,
  std::vector<uint32_t>* offsets, bool in_is_col_wise,
  double row_wise_sparse_threshold) {
  offsets->clear();
  feature_hist_offsets_.clear();
  if (in_is_col_wise) {
    uint32_t cur_num_bin = 0;
    uint32_t hist_cur_num_bin = 0;
    for (int group = 0; group < static_cast<int>(feature_groups.size()); ++group) {
      const std::unique_ptr<FeatureGroup>& feature_group = feature_groups[group];
      if (feature_group->is_multi_val_) {
        if (feature_group->is_dense_multi_val_) {
          for (int i = 0; i < feature_group->num_feature_; ++i) {
            const std::unique_ptr<BinMapper>& bin_mapper = feature_group->bin_mappers_[i];
            if (group == 0 && i == 0 && bin_mapper->GetMostFreqBin() > 0) {
              cur_num_bin += 1;
              hist_cur_num_bin += 1;
            }
            offsets->push_back(cur_num_bin);
            feature_hist_offsets_.push_back(hist_cur_num_bin);
            int num_bin = bin_mapper->num_bin();
            hist_cur_num_bin += num_bin;
            if (bin_mapper->GetMostFreqBin() == 0) {
              feature_hist_offsets_.back() += 1;
            }
            cur_num_bin += num_bin;
          }
          offsets->push_back(cur_num_bin);
          CHECK(cur_num_bin == feature_group->bin_offsets_.back());
        } else {
          cur_num_bin += 1;
          hist_cur_num_bin += 1;
          for (int i = 0; i < feature_group->num_feature_; ++i) {
            offsets->push_back(cur_num_bin);
            feature_hist_offsets_.push_back(hist_cur_num_bin);
            const std::unique_ptr<BinMapper>& bin_mapper = feature_group->bin_mappers_[i];
            int num_bin = bin_mapper->num_bin();
            if (bin_mapper->GetMostFreqBin() == 0) {
              num_bin -= 1;
            }
            hist_cur_num_bin += num_bin;
            cur_num_bin += num_bin;
          }
          offsets->push_back(cur_num_bin);
          CHECK(cur_num_bin == feature_group->bin_offsets_.back());
        }
      } else {
        for (int i = 0; i < feature_group->num_feature_; ++i) {
          feature_hist_offsets_.push_back(hist_cur_num_bin + feature_group->bin_offsets_[i]);
        }
        hist_cur_num_bin += feature_group->bin_offsets_.back();
      }
    }
    feature_hist_offsets_.push_back(hist_cur_num_bin);
    num_hist_total_bin_ = static_cast<int>(feature_hist_offsets_.back());
  } else {
    double sum_dense_ratio = 0.0f;
    int ncol = 0;
    for (int gid = 0; gid < static_cast<int>(feature_groups.size()); ++gid) {
      if (feature_groups[gid]->is_multi_val_) {
        ncol += feature_groups[gid]->num_feature_;
      } else {
        ++ncol;
      }
      for (int fid = 0; fid < feature_groups[gid]->num_feature_; ++fid) {
        const auto& bin_mapper = feature_groups[gid]->bin_mappers_[fid];
        sum_dense_ratio += 1.0f - bin_mapper->sparse_rate();
      }
    }
    sum_dense_ratio /= ncol;
    const bool is_sparse_row_wise = (1.0f - sum_dense_ratio) >=
      row_wise_sparse_threshold ? 1 : 0;
    if (is_sparse_row_wise) {
      int cur_num_bin = 1;
      uint32_t hist_cur_num_bin = 1;
      for (int group = 0; group < static_cast<int>(feature_groups.size()); ++group) {
        const std::unique_ptr<FeatureGroup>& feature_group = feature_groups[group];
        if (feature_group->is_multi_val_) {
          for (int i = 0; i < feature_group->num_feature_; ++i) {
            offsets->push_back(cur_num_bin);
            feature_hist_offsets_.push_back(hist_cur_num_bin);
            const std::unique_ptr<BinMapper>& bin_mapper = feature_group->bin_mappers_[i];
            int num_bin = bin_mapper->num_bin();
            if (bin_mapper->GetMostFreqBin() == 0) {
              num_bin -= 1;
            }
            cur_num_bin += num_bin;
            hist_cur_num_bin += num_bin;
          }
        } else {
          offsets->push_back(cur_num_bin);
          cur_num_bin += feature_group->bin_offsets_.back() - 1;
          for (int i = 0; i < feature_group->num_feature_; ++i) {
            feature_hist_offsets_.push_back(hist_cur_num_bin + feature_group->bin_offsets_[i] - 1);
          }
          hist_cur_num_bin += feature_group->bin_offsets_.back() - 1;
        }
      }
      offsets->push_back(cur_num_bin);
      feature_hist_offsets_.push_back(hist_cur_num_bin);
    } else {
      int cur_num_bin = 0;
      uint32_t hist_cur_num_bin = 0;
      for (int group = 0; group < static_cast<int>(feature_groups.size()); ++group) {
        const std::unique_ptr<FeatureGroup>& feature_group = feature_groups[group];
        if (feature_group->is_multi_val_) {
          for (int i = 0; i < feature_group->num_feature_; ++i) {
            const std::unique_ptr<BinMapper>& bin_mapper = feature_group->bin_mappers_[i];
            if (group == 0 && i == 0 && bin_mapper->GetMostFreqBin() > 0) {
              cur_num_bin += 1;
              hist_cur_num_bin += 1;
            }
            offsets->push_back(cur_num_bin);
            feature_hist_offsets_.push_back(hist_cur_num_bin);
            int num_bin = bin_mapper->num_bin();
            cur_num_bin += num_bin;
            hist_cur_num_bin += num_bin;
            if (bin_mapper->GetMostFreqBin() == 0) {
              feature_hist_offsets_.back() += 1;
            }
          }
        } else {
          offsets->push_back(cur_num_bin);
          cur_num_bin += feature_group->bin_offsets_.back();
          for (int i = 0; i < feature_group->num_feature_; ++i) {
            feature_hist_offsets_.push_back(hist_cur_num_bin + feature_group->bin_offsets_[i]);
          }
          hist_cur_num_bin += feature_group->bin_offsets_.back();
        }
      }
      offsets->push_back(cur_num_bin);
      feature_hist_offsets_.push_back(hist_cur_num_bin);
    }
    num_hist_total_bin_ = static_cast<int>(feature_hist_offsets_.back());
  }
  #ifdef USE_CUDA
  column_hist_offsets_ = *offsets;
  #endif  // USE_CUDA
}

void TrainingShareStates::SetMultiValBin(MultiValBin* bin, data_size_t num_data,
  const std::vector<std::unique_ptr<FeatureGroup>>& feature_groups,
  bool dense_only, bool sparse_only, const int num_grad_quant_bins) {
  num_threads = OMP_NUM_THREADS();
  if (bin == nullptr) {
    return;
  }
  std::vector<int> feature_groups_contained;
  for (int group = 0; group < static_cast<int>(feature_groups.size()); ++group) {
    const auto& feature_group = feature_groups[group];
    if (feature_group->is_multi_val_) {
      if (!dense_only) {
        feature_groups_contained.push_back(group);
      }
    } else if (!sparse_only) {
      feature_groups_contained.push_back(group);
    }
  }
  num_total_bin_ += bin->num_bin();
  multi_val_bin_wrapper_.reset(new MultiValBinWrapper(
    bin, num_data, feature_groups_contained, num_grad_quant_bins));
}

}  // namespace Falcata
