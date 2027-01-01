/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_TREELEARNER_VECTOR_LEAF_HISTOGRAM_HPP_
#define FALCATA_SRC_TREELEARNER_VECTOR_LEAF_HISTOGRAM_HPP_

#include <Falcata/bin.h>
#include <Falcata/dataset.h>
#include <Falcata/meta.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__) && !defined(_WIN32)
#include <immintrin.h>
#define FALCATA_VLH_AVX2 1
#else
#define FALCATA_VLH_AVX2 0
#endif

namespace Falcata {

namespace vector_leaf_cpu {

/*! \brief Largest histogram entry: one shared Hessian, 16 (sketched) gradients and, with missing labels, up to 16
 *  Hessians of single targets */
constexpr int kMaxHistEntryWidth = 33;

/*! \brief Adds rows [0, cnt) of the row-major buffer gh (width doubles per entry) into hist, in row order */
using AccumulateFn = void (*)(const uint32_t* bins, const score_t* gh, data_size_t cnt, double* hist);

template <int WIDTH>
void AccumulateRows(const uint32_t* bins, const score_t* gh, data_size_t cnt, double* hist) {
  for (data_size_t j = 0; j < cnt; ++j) {
    double* entry = hist + static_cast<size_t>(bins[j]) * WIDTH;
    const score_t* row = gh + static_cast<size_t>(j) * WIDTH;
    for (int k = 0; k < WIDTH; ++k) {
      entry[k] += static_cast<double>(row[k]);
    }
  }
}

#if FALCATA_VLH_AVX2
/*! \brief Same additions as AccumulateRows, four at a time. Each histogram cell still sees the same sequence. */
template <int WIDTH>
__attribute__((target("avx2")))
void AccumulateRowsAVX2(const uint32_t* bins, const float* gh, data_size_t cnt, double* hist) {
  for (data_size_t j = 0; j < cnt; ++j) {
    double* entry = hist + static_cast<size_t>(bins[j]) * WIDTH;
    const float* row = gh + static_cast<size_t>(j) * WIDTH;
    int k = 0;
    for (; k + 4 <= WIDTH; k += 4) {
      _mm256_storeu_pd(entry + k, _mm256_add_pd(_mm256_loadu_pd(entry + k),
                                                _mm256_cvtps_pd(_mm_loadu_ps(row + k))));
    }
    for (; k < WIDTH; ++k) {
      entry[k] += static_cast<double>(row[k]);
    }
  }
}
#endif  // FALCATA_VLH_AVX2

template <int WIDTH>
AccumulateFn SelectAccumulateFn(int width) {
  if constexpr (WIDTH > kMaxHistEntryWidth) {
    return nullptr;
  } else {
    if (width != WIDTH) {
      return SelectAccumulateFn<WIDTH + 1>(width);
    }
#if FALCATA_VLH_AVX2
    if constexpr (sizeof(score_t) == sizeof(float)) {
      if (__builtin_cpu_supports("avx2")) {
        return reinterpret_cast<AccumulateFn>(&AccumulateRowsAVX2<WIDTH>);
      }
    }
#endif  // FALCATA_VLH_AVX2
    return &AccumulateRows<WIDTH>;
  }
}

/*!
 * \brief Histogram construction for CPU vector-leaf trees.
 *
 * An entry is [hess, grad_0, ..., grad_{K-1}]. Rows are handled in blocks: a block's Hessian and K gradients are first
 * gathered into one contiguous row-major buffer, which every feature then reads. That replaces K + 1 strided loads and
 * a virtual bin lookup per row and feature. Every histogram cell receives its rows in leaf order, so the sums do not
 * depend on the block size, the instruction set or the number of threads.
 */
class VectorHistogramBuilder {
 public:
  /*! \brief Rows per block. At K = 16 the gathered block takes about 0.5 MB, which fits the L2 cache. */
  static constexpr data_size_t kBlockRows = 8192;

  /*! \brief Bind the active features (inner indices) of one tree and the bin offset of each */
  void Init(const Dataset* train_data, const std::vector<int>& features, const std::vector<size_t>& bin_offsets,
            int num_grad_planes, int num_threads) {
    width_ = num_grad_planes + 1;
    num_threads_ = num_threads;
    bin_offsets_ = bin_offsets;
    accumulate_ = SelectAccumulateFn<2>(width_);
    CHECK_NOTNULL(accumulate_);
    columns_.clear();
    columns_.resize(features.size());
    for (size_t i = 0; i < features.size(); ++i) {
      Column& col = columns_[i];
      col.dense = train_data->GetDenseFeatureData(features[i], &col.bit_type, &col.min_bin, &col.max_bin,
                                                  &col.most_freq_bin);
      if (col.dense != nullptr && col.bit_type != 1 && col.bit_type != 2 && col.bit_type != 4 && col.bit_type != 8 &&
          col.bit_type != 16 && col.bit_type != 32) {
        col.dense = nullptr;
      }
      if (col.dense == nullptr) {
        col.iterator.reset(train_data->FeatureIterator(features[i]));
      }
    }
  }

  /*!
   * \brief Set *out, which may hold an old histogram, to the histogram of rows idx[0, cnt)
   * \param grad K gradient planes of plane_stride rows each
   * \param out_counts Optional per-bin exact row counts [total_bins]
   */
  void Build(const data_size_t* idx, data_size_t cnt, const score_t* hess, const score_t* grad, size_t plane_stride,
             std::vector<double>* out, std::vector<data_size_t>* out_counts = nullptr) {
    const size_t total_bins = bin_offsets_.back();
    const bool is_zero = Acquire(total_bins * static_cast<size_t>(width_), out);
    double* hist = out->data();
    data_size_t* counts = nullptr;
    if (out_counts != nullptr) {
      out_counts->resize(total_bins);
      counts = out_counts->data();
    }
    const int num_features = static_cast<int>(columns_.size());
    const size_t block_rows = static_cast<size_t>(std::min(std::max(cnt, 1), kBlockRows));
    if (gathered_.size() < block_rows * static_cast<size_t>(width_)) {
      gathered_.resize(block_rows * static_cast<size_t>(width_));
    }
    // The full team or none: another team size than the learner's other loops use would make libgomp end and restart
    // threads at every split. One feature is one unit of work, for which a team would only wait.
    const int eff_threads = OMP_CLAMP_THREADS(num_threads_);
    const bool parallel [[maybe_unused]] = eff_threads > 1 && num_features > 1 &&
                                           static_cast<int64_t>(cnt) * num_features * width_ >= kMinParallelWork;
#pragma omp parallel num_threads(eff_threads) if (parallel)
    {
      uint32_t bins[kBlockRows];
#pragma omp for schedule(static)
      for (int fi = 0; fi < num_features; ++fi) {
        const size_t bin_begin = bin_offsets_[static_cast<size_t>(fi)];
        const size_t bin_end = bin_offsets_[static_cast<size_t>(fi) + 1];
        if (!is_zero) {
          std::fill(hist + bin_begin * static_cast<size_t>(width_),
                    hist + bin_end * static_cast<size_t>(width_), 0.0);
        }
        if (counts != nullptr) {
          std::fill(counts + bin_begin, counts + bin_end, static_cast<data_size_t>(0));
        }
        if (columns_[static_cast<size_t>(fi)].iterator != nullptr) {
          columns_[static_cast<size_t>(fi)].iterator->Reset(0);
        }
      }
      for (int64_t begin = 0; begin < cnt; begin += kBlockRows) {
        const data_size_t rows = static_cast<data_size_t>(std::min<int64_t>(kBlockRows, cnt - begin));
        const data_size_t* block_idx = idx + begin;
#pragma omp for schedule(static)
        for (data_size_t j = 0; j < rows; ++j) {
          const size_t row = static_cast<size_t>(block_idx[j]);
          score_t* dst = gathered_.data() + static_cast<size_t>(j) * static_cast<size_t>(width_);
          dst[0] = hess[row];
          for (int k = 1; k < width_; ++k) {
            dst[k] = grad[static_cast<size_t>(k - 1) * plane_stride + row];
          }
        }
#pragma omp for schedule(dynamic, 1)
        for (int fi = 0; fi < num_features; ++fi) {
          const size_t bin_begin = bin_offsets_[static_cast<size_t>(fi)];
          DecodeBins(columns_[static_cast<size_t>(fi)], block_idx, rows, bins);
          accumulate_(bins, gathered_.data(), rows,
                      hist + bin_begin * static_cast<size_t>(width_));
          if (counts != nullptr) {
            data_size_t* feat_counts = counts + bin_begin;
            for (data_size_t j = 0; j < rows; ++j) {
              ++feat_counts[bins[j]];
            }
          }
        }
      }
    }
  }

  /*! \brief Hand a histogram buffer back, leaving *buffer empty */
  void Release(std::vector<double>* buffer) {
    if (!buffer->empty()) {
      pool_.push_back(std::move(*buffer));
    }
    buffer->clear();
  }

  /*! \brief Free released buffers until at most max_bytes stay */
  void Trim(size_t max_bytes) {
    size_t bytes = 0;
    size_t keep = 0;
    while (keep < pool_.size() && bytes + pool_[keep].capacity() * sizeof(double) <= max_bytes) {
      bytes += pool_[keep].capacity() * sizeof(double);
      ++keep;
    }
    pool_.resize(keep);
  }

 private:
  /*! \brief Make *buffer size long, from a released buffer when one is large enough; true if it is all zero */
  bool Acquire(size_t size, std::vector<double>* buffer) {
    Release(buffer);
    if (!pool_.empty() && pool_.back().capacity() >= size) {
      *buffer = std::move(pool_.back());
      pool_.pop_back();
      buffer->resize(size);
      return false;
    }
    if (!pool_.empty()) {
      pool_.pop_back();  // too small: the new buffer takes its place, now that trees need more bins
    }
    *buffer = std::vector<double>(size);
    return true;
  }

  /*! \brief Smallest number of histogram additions for which starting a thread team pays off */
  static constexpr int64_t kMinParallelWork = 1 << 14;

  struct Column {
    const void* dense = nullptr;
    uint8_t bit_type = 0;
    uint32_t min_bin = 0;
    uint32_t max_bin = 0;
    uint32_t most_freq_bin = 0;
    std::unique_ptr<BinIterator> iterator;
  };

  template <typename Read>
  static void DecodeWith(const Column& col, const data_size_t* idx, data_size_t cnt, uint32_t* out, Read&& read) {
    // the mapping of DenseBinIterator::Get
    const uint32_t min_bin = col.min_bin;
    const uint32_t max_bin = col.max_bin;
    const uint32_t most_freq_bin = col.most_freq_bin;
    const uint32_t offset = most_freq_bin == 0 ? 1 : 0;
    for (data_size_t j = 0; j < cnt; ++j) {
      const uint32_t raw = read(idx[j]);
      out[j] = (raw >= min_bin && raw <= max_bin) ? raw - min_bin + offset : most_freq_bin;
    }
  }

  static void DecodeBins(const Column& col, const data_size_t* idx, data_size_t cnt, uint32_t* out) {
    if (col.dense == nullptr) {
      for (data_size_t j = 0; j < cnt; ++j) {
        out[j] = col.iterator->Get(idx[j]);
      }
      return;
    }
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(col.dense);
    switch (col.bit_type) {
      case 1:
        DecodeWith(col, idx, cnt, out, [bytes](data_size_t r) { return (bytes[r >> 3] >> (r & 7)) & 0x1u; });
        break;
      case 2:
        DecodeWith(col, idx, cnt, out, [bytes](data_size_t r) { return (bytes[r >> 2] >> ((r & 3) << 1)) & 0x3u; });
        break;
      case 4:
        DecodeWith(col, idx, cnt, out, [bytes](data_size_t r) { return (bytes[r >> 1] >> ((r & 1) << 2)) & 0xfu; });
        break;
      case 8:
        DecodeWith(col, idx, cnt, out, [bytes](data_size_t r) { return static_cast<uint32_t>(bytes[r]); });
        break;
      case 16: {
        const uint16_t* values = reinterpret_cast<const uint16_t*>(col.dense);
        DecodeWith(col, idx, cnt, out, [values](data_size_t r) { return static_cast<uint32_t>(values[r]); });
        break;
      }
      default: {  // 32 bits: Init sends every other width to the iterator
        const uint32_t* values = reinterpret_cast<const uint32_t*>(col.dense);
        DecodeWith(col, idx, cnt, out, [values](data_size_t r) { return values[r]; });
        break;
      }
    }
  }

  int width_ = 0;
  int num_threads_ = 1;
  AccumulateFn accumulate_ = nullptr;
  std::vector<size_t> bin_offsets_;
  std::vector<Column> columns_;
  std::vector<score_t> gathered_;
  std::vector<std::vector<double>> pool_;
};

}  // namespace vector_leaf_cpu

}  // namespace Falcata

#undef FALCATA_VLH_AVX2

#endif  // FALCATA_SRC_TREELEARNER_VECTOR_LEAF_HISTOGRAM_HPP_
