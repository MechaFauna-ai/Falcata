/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_METRIC_BINARY_METRIC_HPP_
#define FALCATA_SRC_METRIC_BINARY_METRIC_HPP_

#include <Falcata/metric.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>
#include <Falcata/utils/threading.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace Falcata {

namespace binary_metric_detail {

// Below this many rows the metrics keep the comparison sort (Common::ParallelSort):
// it is cheap there, and at 4,096 rows the radix sort did not make training faster.
constexpr data_size_t kRadixSortThreshold = 8192;

struct UnweightedRankEntry {
  uint64_t key;
  uint32_t flags;  // bit 0: label > 0, bit 1: label <= 0
};

struct WeightedRankEntry {
  uint64_t key;
  label_t weight;
  uint32_t flags;  // bit 0: label > 0, bit 1: label <= 0
};

inline uint32_t EncodeBinaryLabelFlags(label_t label) {
  return (label > 0 ? uint32_t{1} : uint32_t{0}) | (label <= 0 ? uint32_t{2} : uint32_t{0});
}

inline int CountTrailingZeros32(uint32_t x) {
#if defined(_MSC_VER) && !defined(__clang__)
  unsigned long idx = 0;  // NOLINT(runtime/int)
  _BitScanForward(&idx, x);
  return static_cast<int>(idx);
#elif defined(__GNUC__) || defined(__clang__)
  return __builtin_ctz(x);
#else
  int count = 0;
  while ((x & 1u) == 0u) {
    x >>= 1;
    ++count;
  }
  return count;
#endif
}

// Converts any non-NaN IEEE-754 double to an ascending uint64_t key that preserves
// descending float order (a > b <=> key(a) < key(b), and a == b <=> key(a) == key(b)).
inline uint64_t DoubleToDescendingKey(double raw) {
  // Normalize -0.0 to +0.0 so -0.0 and +0.0 share the exact same key and tie group.
  const double s = (raw == 0.0) ? 0.0 : raw;
  uint64_t bits = 0;
  std::memcpy(&bits, &s, sizeof(bits));
  const uint64_t mask = (static_cast<uint64_t>(bits >> 63) - uint64_t{1}) >> 1;
  return bits ^ mask;
}

// Computes exact baseline sum_weights and returns true iff every partial sum of any
// subset of weights in any summation order is guaranteed mathematically exact in
// IEEE-754 double (zero rounding error), preserving 100% bit-identity across tie orders.
inline bool ComputeSumWeightsAndCheckOrderIndependence(
    const label_t* weights, data_size_t num_data, double* out_sum_weights) {
  double sum_weights = 0.0f;
  bool exact_candidate =
      std::numeric_limits<double>::is_iec559 &&
      sizeof(double) == sizeof(uint64_t) &&
      std::is_same<label_t, float>::value &&
      std::numeric_limits<float>::is_iec559 &&
      sizeof(float) == sizeof(uint32_t);
  int min_lsb_exp = std::numeric_limits<int>::max();
  for (data_size_t i = 0; i < num_data; ++i) {
    const label_t w = weights[i];
    sum_weights += w;
    if (exact_candidate) {
      const float wf = static_cast<float>(w);
      if (!std::isfinite(wf) || wf < 0.0f || std::signbit(wf)) {
        exact_candidate = false;
      } else if (wf > 0.0f) {
        uint32_t bits = 0;
        std::memcpy(&bits, &wf, sizeof(bits));
        const int exp_field = static_cast<int>((bits >> 23) & 0xFFu);
        const uint32_t mant = bits & 0x7FFFFFu;
        const int lsb_exp =
            (exp_field == 0)
                ? (-149 + CountTrailingZeros32(mant))
                : (exp_field - 150 + CountTrailingZeros32(mant | (uint32_t{1} << 23)));
        if (lsb_exp < min_lsb_exp) {
          min_lsb_exp = lsb_exp;
        }
      }
    }
  }
  *out_sum_weights = sum_weights;
  if (!exact_candidate) {
    return false;
  }
  if (min_lsb_exp == std::numeric_limits<int>::max()) {
    return true;
  }
  if (!std::isfinite(sum_weights) || sum_weights <= 0.0) {
    return false;
  }
  uint64_t sum_bits = 0;
  std::memcpy(&sum_bits, &sum_weights, sizeof(sum_bits));
  const int sum_exp = static_cast<int>((sum_bits >> 52) & 0x7FFu) - 1023;
  return sum_exp < min_lsb_exp + 52;
}

template <typename Entry>
struct BinaryRankBuffers {
  static_assert(std::is_trivially_copyable<Entry>::value, "Entry must be trivially copyable");
  std::unique_ptr<Entry[]> buf_a;
  std::unique_ptr<Entry[]> buf_b;

  bool Allocate(size_t n) {
    buf_a.reset(new (std::nothrow) Entry[n]);
    if (!buf_a) {
      return false;
    }
    buf_b.reset(new (std::nothrow) Entry[n]);
    if (!buf_b) {
      buf_a.reset();
      return false;
    }
    return true;
  }
};

// Ranges shorter than this are sorted with std::sort instead of eight radix passes.
constexpr data_size_t kSmallRangeSort = 256;
// Keys sampled per bucket when choosing the splitters of the parallel sort.
constexpr int kSamplesPerBucket = 64;

// Sorts a[0, n) by ascending key with an 8-bit LSD radix sort that uses b[0, n)
// as scratch and leaves the result in a. Byte positions on which every key
// agrees are skipped. The order inside a group of equal keys is unspecified:
// callers only need equal keys to be contiguous (see EvalBinaryRankingMetric).
template <typename Entry>
inline void RadixSortRangeByKey(Entry* a, Entry* b, data_size_t n) {
  if (n < 2) {
    return;
  }
  if (n < kSmallRangeSort) {
    std::sort(a, a + n, [](const Entry& x, const Entry& y) { return x.key < y.key; });
    return;
  }
  // The byte histograms do not depend on the order of the entries, so all
  // eight are built in one sweep and each pass only scatters.
  data_size_t hist[8][256];
  std::memset(hist, 0, sizeof(hist));
  const uint64_t first_key = a[0].key;
  uint64_t diff_mask = 0;
  for (data_size_t i = 0; i < n; ++i) {
    const uint64_t key = a[i].key;
    diff_mask |= key ^ first_key;
    for (int pass = 0; pass < 8; ++pass) {
      ++hist[pass][(key >> (pass * 8)) & 0xFFu];
    }
  }
  Entry* src = a;
  Entry* dst = b;
  for (int pass = 0; pass < 8; ++pass) {
    const int shift = pass * 8;
    if (((diff_mask >> shift) & 0xFFu) == 0u) {
      continue;
    }
    data_size_t running = 0;
    for (int d = 0; d < 256; ++d) {
      const data_size_t c = hist[pass][d];
      hist[pass][d] = running;
      running += c;
    }
    for (data_size_t i = 0; i < n; ++i) {
      const Entry e = src[i];
      dst[hist[pass][(e.key >> shift) & 0xFFu]++] = e;
    }
    std::swap(src, dst);
  }
  if (src != a) {
    std::memcpy(a, src, static_cast<size_t>(n) * sizeof(Entry));
  }
}

// Index of the bucket that holds `key`: the number of splitters <= key, so
// equal keys always land in the same bucket.
inline int BucketOfKey(const uint64_t* splitters, int num_splitters, uint64_t key) {
  // Branch-free upper-bound search: the comparisons are unpredictable.
  if (num_splitters == 0) {
    return 0;
  }
  const uint64_t* base = splitters;
  int len = num_splitters;
  while (len > 1) {
    const int half = len / 2;
    base = (base[half] <= key) ? base + half : base;
    len -= half;
  }
  return static_cast<int>(base - splitters) + (base[0] <= key ? 1 : 0);
}

// Sorts the entries for score[0, num_data) by descending score into buffers->buf_a.
// Returns that array, or nullptr if a score is NaN or the buffers cannot be allocated
// (the caller then falls back to the comparison sort).
//
// team <= 1: serial radix sort, no OpenMP region.
// team > 1: one parallel region with two barriers. Splitters taken from a strided
// sample of the keys cut the key range into `team` buckets; every thread converts
// and counts its slice of rows, scatters it into the buckets, and then radix-sorts
// one bucket on its own.
template <typename Entry, typename BuildEntryFn>
inline const Entry* SortEntriesByDescendingScore(
    const double* score,
    data_size_t num_data,
    BinaryRankBuffers<Entry>* buffers,
    BuildEntryFn build_entry,
    int team) {
  if (!buffers->Allocate(static_cast<size_t>(num_data))) {
    return nullptr;
  }
  Entry* buf_a = buffers->buf_a.get();
  Entry* buf_b = buffers->buf_b.get();

  if (team <= 1) {
    for (data_size_t i = 0; i < num_data; ++i) {
      const double raw = score[i];
      if (std::isnan(raw)) {
        return nullptr;
      }
      buf_a[i] = build_entry(DoubleToDescendingKey(raw), i);
    }
    RadixSortRangeByKey(buf_a, buf_b, num_data);
    return buf_a;
  }

  // Splitters from a strided sample. A NaN anywhere sends the caller to the
  // fallback, so finding one here can stop early.
  const int num_samples = static_cast<int>(
      std::min<int64_t>(num_data, static_cast<int64_t>(team) * kSamplesPerBucket));
  std::vector<uint64_t> sample(static_cast<size_t>(num_samples));
  for (int s = 0; s < num_samples; ++s) {
    const double raw = score[(static_cast<int64_t>(s) * num_data) / num_samples];
    if (std::isnan(raw)) {
      return nullptr;
    }
    sample[s] = DoubleToDescendingKey(raw);
  }
  std::sort(sample.begin(), sample.end());
  const int num_splitters = team - 1;
  std::vector<uint64_t> splitters(static_cast<size_t>(num_splitters));
  for (int t = 0; t < num_splitters; ++t) {
    splitters[t] = sample[(static_cast<int64_t>(t + 1) * num_samples) / team];
  }

  // Per-thread rows, each starting on its own 64-byte cache line so that the
  // threads' increments do not contend: counts row t holds how many rows of
  // thread t's slice fall in each bucket, offsets row t where they go next.
  constexpr size_t kLine = 64 / sizeof(data_size_t);
  const size_t stride = (static_cast<size_t>(team) + kLine - 1) / kLine * kLine;
  std::vector<data_size_t> row_storage(2 * static_cast<size_t>(team) * stride + kLine, 0);
  data_size_t* rows = row_storage.data();
  while (reinterpret_cast<uintptr_t>(rows) % 64 != 0) {
    ++rows;
  }
  data_size_t* counts = rows;
  data_size_t* offsets = rows + static_cast<size_t>(team) * stride;
  std::atomic<bool> any_nan(false);

  #pragma omp parallel num_threads(team)
  {
    const int tid = omp_get_thread_num();
#ifdef _OPENMP
    const int nthreads = omp_get_num_threads();
#else
    const int nthreads = 1;
#endif
    const data_size_t start = static_cast<data_size_t>(
        (static_cast<int64_t>(tid) * num_data) / nthreads);
    const data_size_t end = static_cast<data_size_t>(
        (static_cast<int64_t>(tid + 1) * num_data) / nthreads);
    const uint64_t* spl = splitters.data();
    data_size_t* my_counts = counts + static_cast<size_t>(tid) * stride;
    data_size_t* my_offsets = offsets + static_cast<size_t>(tid) * stride;

    for (data_size_t i = start; i < end; ++i) {
      const double raw = score[i];
      if (std::isnan(raw)) {
        any_nan.store(true, std::memory_order_relaxed);
        break;
      }
      const uint64_t key = DoubleToDescendingKey(raw);
      buf_b[i] = build_entry(key, i);
      ++my_counts[BucketOfKey(spl, num_splitters, key)];
    }

    #pragma omp barrier

    if (!any_nan.load(std::memory_order_relaxed)) {
      // Bucket k starts after all rows of buckets < k; inside bucket k, thread t's
      // rows follow those of threads < t.
      data_size_t base = 0;
      data_size_t my_bucket_begin = 0;
      data_size_t my_bucket_end = 0;
      for (int k = 0; k < team; ++k) {
        data_size_t before_me = 0;
        data_size_t total = 0;
        for (int t = 0; t < nthreads; ++t) {
          const data_size_t c = counts[static_cast<size_t>(t) * stride + k];
          if (t < tid) {
            before_me += c;
          }
          total += c;
        }
        my_offsets[k] = base + before_me;
        if (k == tid) {
          my_bucket_begin = base;
          my_bucket_end = base + total;
        }
        base += total;
      }
      for (data_size_t i = start; i < end; ++i) {
        const Entry e = buf_b[i];
        buf_a[my_offsets[BucketOfKey(spl, num_splitters, e.key)]++] = e;
      }

      #pragma omp barrier

      RadixSortRangeByKey(buf_a + my_bucket_begin, buf_b + my_bucket_begin,
                          my_bucket_end - my_bucket_begin);
      // With fewer threads than buckets (the runtime may shrink the team),
      // the last thread also sorts the buckets nobody owns.
      if (tid == nthreads - 1) {
        data_size_t b2 = my_bucket_end;
        for (int k = tid + 1; k < team; ++k) {
          data_size_t total = 0;
          for (int t = 0; t < nthreads; ++t) {
            total += counts[static_cast<size_t>(t) * stride + k];
          }
          RadixSortRangeByKey(buf_a + b2, buf_b + b2, total);
          b2 += total;
        }
      }
    }
  }

  if (any_nan.load(std::memory_order_relaxed)) {
    return nullptr;
  }
  return buf_a;
}

struct AUCAccumulator {
  double sum_pos = 0.0f;
  double accum = 0.0f;

  inline void AddGroup(double cur_pos, double cur_neg) {
    accum += cur_neg * (cur_pos * 0.5f + sum_pos);
    sum_pos += cur_pos;
  }

  inline double Finalize(double sum_weights) const {
    double auc = 1.0f;
    if (sum_pos > 0.0f && sum_pos != sum_weights) {
      auc = accum / (sum_pos * (sum_weights - sum_pos));
    }
    return auc;
  }
};

struct APAccumulator {
  double sum_actual_pos = 0.0f;
  double sum_pred_pos = 0.0f;
  double accum = 0.0f;

  inline void AddGroup(double cur_actual_pos, double cur_neg) {
    sum_actual_pos += cur_actual_pos;
    sum_pred_pos += cur_actual_pos + cur_neg;
    const double accum_prec = sum_pred_pos > 0.0 ? sum_actual_pos / sum_pred_pos : 0.0;
    accum += cur_actual_pos * accum_prec;
  }

  inline double Finalize(double sum_weights) const {
    double ap = 1.0f;
    if (sum_actual_pos > 0.0f && sum_actual_pos != sum_weights) {
      ap = accum / sum_actual_pos;
    }
    return ap;
  }
};

template <typename Accumulator>
inline double EvalBinaryRankingMetricFallback(
    const double* score,
    const label_t* label,
    const label_t* weights,
    data_size_t num_data,
    double sum_weights) {
  std::vector<data_size_t> sorted_idx(num_data);
  std::iota(sorted_idx.begin(), sorted_idx.end(), 0);
  Common::ParallelSort(sorted_idx.begin(), sorted_idx.end(),
                       [score](data_size_t a, data_size_t b) { return score[a] > score[b]; });
  Accumulator acc;
  double cur_pos = 0.0f;
  double cur_neg = 0.0f;
  double threshold = score[sorted_idx[0]];
  if (weights == nullptr) {
    for (data_size_t i = 0; i < num_data; ++i) {
      const label_t cur_label = label[sorted_idx[i]];
      const double cur_score = score[sorted_idx[i]];
      if (cur_score != threshold) {
        threshold = cur_score;
        acc.AddGroup(cur_pos, cur_neg);
        cur_neg = cur_pos = 0.0f;
      }
      cur_neg += (cur_label <= 0);
      cur_pos += (cur_label > 0);
    }
  } else {
    for (data_size_t i = 0; i < num_data; ++i) {
      const label_t cur_label = label[sorted_idx[i]];
      const double cur_score = score[sorted_idx[i]];
      const label_t cur_weight = weights[sorted_idx[i]];
      if (cur_score != threshold) {
        threshold = cur_score;
        acc.AddGroup(cur_pos, cur_neg);
        cur_neg = cur_pos = 0.0f;
      }
      cur_neg += (cur_label <= 0) * cur_weight;
      cur_pos += (cur_label > 0) * cur_weight;
    }
  }
  acc.AddGroup(cur_pos, cur_neg);
  return acc.Finalize(sum_weights);
}

// The team Common::ParallelSort uses for num_data rows: one thread per chunk of at
// least 1,024 rows, at most OMP_NUM_THREADS(). The radix sort asks for the same team
// as the comparison sort it replaces, so libgomp's thread pool goes through the same
// changes as before: a different num_threads() would make libgomp retire or re-create
// pool threads where the comparison sort does not.
inline int ComparisonSortTeamSize(data_size_t num_data) {
  constexpr int64_t kMinInnerLen = 1024;
  const int64_t max_threads = std::max(1, OMP_NUM_THREADS());
  const int64_t n = num_data;
  if (n <= kMinInnerLen || max_threads <= 1) {
    return 1;
  }
  const int64_t inner = std::max((n + max_threads - 1) / max_threads, kMinInnerLen);
  return static_cast<int>((n + inner - 1) / inner);
}

template <typename Accumulator>
inline double EvalBinaryRankingMetric(
    const double* score,
    const label_t* label,
    const label_t* weights,
    data_size_t num_data,
    double sum_weights,
    bool weights_order_independent) {
  if (std::numeric_limits<double>::is_iec559 &&
      sizeof(double) == sizeof(uint64_t) &&
      num_data >= kRadixSortThreshold) {
    const int team = ComparisonSortTeamSize(num_data);
    if (weights == nullptr) {
      BinaryRankBuffers<UnweightedRankEntry> buffers;
      const auto* sorted = SortEntriesByDescendingScore(
          score, num_data, &buffers,
          [label](uint64_t key, data_size_t i) {
            return UnweightedRankEntry{key, EncodeBinaryLabelFlags(label[i])};
          },
          team);
      if (sorted != nullptr) {
        Accumulator acc;
        int64_t cur_pos_cnt = 0;
        int64_t cur_neg_cnt = 0;
        uint64_t threshold = sorted[0].key;
        for (data_size_t i = 0; i < num_data; ++i) {
          const uint64_t cur_key = sorted[i].key;
          if (cur_key != threshold) {
            threshold = cur_key;
            acc.AddGroup(static_cast<double>(cur_pos_cnt), static_cast<double>(cur_neg_cnt));
            cur_neg_cnt = cur_pos_cnt = 0;
          }
          const uint32_t flags = sorted[i].flags;
          cur_neg_cnt += (flags >> 1);
          cur_pos_cnt += (flags & 1u);
        }
        acc.AddGroup(static_cast<double>(cur_pos_cnt), static_cast<double>(cur_neg_cnt));
        return acc.Finalize(sum_weights);
      }
    } else if (weights_order_independent) {
      BinaryRankBuffers<WeightedRankEntry> buffers;
      const auto* sorted = SortEntriesByDescendingScore(
          score, num_data, &buffers,
          [label, weights](uint64_t key, data_size_t i) {
            return WeightedRankEntry{key, weights[i], EncodeBinaryLabelFlags(label[i])};
          },
          team);
      if (sorted != nullptr) {
        Accumulator acc;
        double cur_pos = 0.0f;
        double cur_neg = 0.0f;
        uint64_t threshold = sorted[0].key;
        for (data_size_t i = 0; i < num_data; ++i) {
          const uint64_t cur_key = sorted[i].key;
          if (cur_key != threshold) {
            threshold = cur_key;
            acc.AddGroup(cur_pos, cur_neg);
            cur_neg = cur_pos = 0.0f;
          }
          const uint32_t flags = sorted[i].flags;
          const label_t cur_weight = sorted[i].weight;
          cur_neg += static_cast<label_t>(flags >> 1) * cur_weight;
          cur_pos += static_cast<label_t>(flags & 1u) * cur_weight;
        }
        acc.AddGroup(cur_pos, cur_neg);
        return acc.Finalize(sum_weights);
      }
    }
  }
  return EvalBinaryRankingMetricFallback<Accumulator>(
      score, label, weights, num_data, sum_weights);
}

}  // namespace binary_metric_detail

/*!
* \brief Metric for binary classification task.
* Use static class "PointWiseLossCalculator" to calculate loss point-wise
*/
template<typename PointWiseLossCalculator>
class BinaryMetric: public Metric {
 public:
  explicit BinaryMetric(const Config&) {
  }

  virtual ~BinaryMetric() {
  }

  void Init(const Metadata& metadata, data_size_t num_data) override {
    name_.emplace_back(PointWiseLossCalculator::Name());
    metadata.CheckNoNaNLabels("metric", name_.back().c_str());

    num_data_ = num_data;
    // get label
    label_ = metadata.label();

    // get weights
    weights_ = metadata.weights();

    if (weights_ == nullptr) {
      sum_weights_ = static_cast<double>(num_data_);
    } else {
      sum_weights_ = 0.0f;
      for (data_size_t i = 0; i < num_data; ++i) {
        sum_weights_ += weights_[i];
      }
    }
  }

  const std::vector<std::string>& GetName() const override {
    return name_;
  }

  double factor_to_bigger_better() const override {
    return -1.0f;
  }

  std::vector<double> Eval(const double* score, const ObjectiveFunction* objective) const override {
    double sum_loss = 0.0;
    if (objective == nullptr) {
      if (weights_ == nullptr) {
        sum_loss = Threading::ParallelSumFixedChunks<data_size_t>(
            num_data_, [this, score](data_size_t i) {
              return PointWiseLossCalculator::LossOnPoint(label_[i], score[i]);
            });
      } else {
        sum_loss = Threading::ParallelSumFixedChunks<data_size_t>(
            num_data_, [this, score](data_size_t i) {
              return PointWiseLossCalculator::LossOnPoint(label_[i], score[i]) * weights_[i];
            });
      }
    } else {
      if (weights_ == nullptr) {
        sum_loss = Threading::ParallelSumFixedChunks<data_size_t>(
            num_data_, [this, score, objective](data_size_t i) {
              double prob = 0;
              objective->ConvertOutput(&score[i], &prob);
              return PointWiseLossCalculator::LossOnPoint(label_[i], prob);
            });
      } else {
        sum_loss = Threading::ParallelSumFixedChunks<data_size_t>(
            num_data_, [this, score, objective](data_size_t i) {
              double prob = 0;
              objective->ConvertOutput(&score[i], &prob);
              return PointWiseLossCalculator::LossOnPoint(label_[i], prob) * weights_[i];
            });
      }
    }
    double loss = sum_loss / sum_weights_;
    return std::vector<double>(1, loss);
  }

 protected:
  /*! \brief Number of data */
  data_size_t num_data_;
  /*! \brief Pointer of label */
  const label_t* label_;
  /*! \brief Pointer of weighs */
  const label_t* weights_;
  /*! \brief Sum weights */
  double sum_weights_;
  /*! \brief Name of test set */
  std::vector<std::string> name_;
};

/*!
* \brief Log loss metric for binary classification task.
*/
class BinaryLoglossMetric: public BinaryMetric<BinaryLoglossMetric> {
 public:
  explicit BinaryLoglossMetric(const Config& config) :BinaryMetric<BinaryLoglossMetric>(config) {}

  inline static double LossOnPoint(label_t label, double prob) {
    if (label <= 0) {
      if (1.0f - prob > kEpsilon) {
        return -std::log(1.0f - prob);
      }
    } else {
      if (prob > kEpsilon) {
        return -std::log(prob);
      }
    }
    return -std::log(kEpsilon);
  }

  inline static const char* Name() {
    return "binary_logloss";
  }
};

/*!
* \brief Focal loss metric for binary classification task.
* Inherits Metric directly rather than BinaryMetric<> because per-point loss depends on
* instance parameters focal_gamma_ and focal_alpha_ rather than a static LossOnPoint.
*/
class BinaryFocalMetric: public Metric {
 public:
  explicit BinaryFocalMetric(const Config& config)
      : focal_gamma_(config.focal_gamma), focal_alpha_(config.focal_alpha) {
    if (focal_gamma_ < 0.0) {
      Log::Fatal("focal_gamma %f should be non-negative", focal_gamma_);
    }
    if (focal_alpha_ >= 0.0 && (focal_alpha_ <= 0.0 || focal_alpha_ >= 1.0)) {
      Log::Fatal("focal_alpha %f should be in (0, 1) when enabled (or negative to disable)", focal_alpha_);
    }
  }

  virtual ~BinaryFocalMetric() {}

  void Init(const Metadata& metadata, data_size_t num_data) override {
    name_.emplace_back("binary_focal");
    metadata.CheckNoNaNLabels("metric", name_.back().c_str());
    num_data_ = num_data;
    label_ = metadata.label();
    weights_ = metadata.weights();
    if (weights_ == nullptr) {
      sum_weights_ = static_cast<double>(num_data_);
    } else {
      sum_weights_ = 0.0;
      for (data_size_t i = 0; i < num_data_; ++i) {
        sum_weights_ += weights_[i];
      }
    }
  }

  const std::vector<std::string>& GetName() const override { return name_; }

  double factor_to_bigger_better() const override { return -1.0; }

  inline double LossOnPoint(label_t label, double prob) const {
    const double pt = (label > 0) ? prob : (1.0 - prob);
    const double qt = 1.0 - pt;
    const double pt_safe = (pt > kEpsilon) ? pt : kEpsilon;
    const double mod = (focal_gamma_ == 0.0) ? 1.0 :
                       (focal_gamma_ == 1.0 ? qt : (focal_gamma_ == 2.0 ? qt * qt : std::pow(qt, focal_gamma_)));
    const double alpha_w = (focal_alpha_ >= 0.0) ? ((label > 0) ? focal_alpha_ : (1.0 - focal_alpha_)) : 1.0;
    return -alpha_w * mod * std::log(pt_safe);
  }

  std::vector<double> Eval(const double* score, const ObjectiveFunction* objective) const override {
    double sum_loss = 0.0;
    if (objective == nullptr) {
      if (weights_ == nullptr) {
        sum_loss = Threading::ParallelSumFixedChunks<data_size_t>(
            num_data_, [this, score](data_size_t i) {
              return LossOnPoint(label_[i], score[i]);
            });
      } else {
        sum_loss = Threading::ParallelSumFixedChunks<data_size_t>(
            num_data_, [this, score](data_size_t i) {
              return LossOnPoint(label_[i], score[i]) * weights_[i];
            });
      }
    } else {
      if (weights_ == nullptr) {
        sum_loss = Threading::ParallelSumFixedChunks<data_size_t>(
            num_data_, [this, score, objective](data_size_t i) {
              double prob = 0.0;
              objective->ConvertOutput(&score[i], &prob);
              return LossOnPoint(label_[i], prob);
            });
      } else {
        sum_loss = Threading::ParallelSumFixedChunks<data_size_t>(
            num_data_, [this, score, objective](data_size_t i) {
              double prob = 0.0;
              objective->ConvertOutput(&score[i], &prob);
              return LossOnPoint(label_[i], prob) * weights_[i];
            });
      }
    }
    return std::vector<double>(1, sum_loss / sum_weights_);
  }

 protected:
  double focal_gamma_ = 0.0;
  double focal_alpha_ = -1.0;
  data_size_t num_data_ = 0;
  const label_t* label_ = nullptr;
  const label_t* weights_ = nullptr;
  double sum_weights_ = 0.0;
  std::vector<std::string> name_;
};
/*!
* \brief Error rate metric for binary classification task.
*/
class BinaryErrorMetric: public BinaryMetric<BinaryErrorMetric> {
 public:
  explicit BinaryErrorMetric(const Config& config) :BinaryMetric<BinaryErrorMetric>(config) {}

  inline static double LossOnPoint(label_t label, double prob) {
    if (prob <= 0.5f) {
      return label > 0;
    } else {
      return label <= 0;
    }
  }

  inline static const char* Name() {
    return "binary_error";
  }
};

/*!
* \brief Auc Metric for binary classification task.
*/
class AUCMetric: public Metric {
 public:
  explicit AUCMetric(const Config&) {
  }

  virtual ~AUCMetric() {
  }

  const std::vector<std::string>& GetName() const override {
    return name_;
  }

  double factor_to_bigger_better() const override {
    return 1.0f;
  }

  void Init(const Metadata& metadata, data_size_t num_data) override {
    CHECK_GT(num_data, 0);
    name_.emplace_back("auc");
    metadata.CheckNoNaNLabels("metric", name_.back().c_str());

    num_data_ = num_data;
    // get label
    label_ = metadata.label();
    // get weights
    weights_ = metadata.weights();

    weights_order_independent_ = false;
    if (weights_ == nullptr) {
      sum_weights_ = static_cast<double>(num_data_);
    } else {
      weights_order_independent_ =
          binary_metric_detail::ComputeSumWeightsAndCheckOrderIndependence(
              weights_, num_data_, &sum_weights_);
    }
  }

  std::vector<double> Eval(const double* score, const ObjectiveFunction*) const override {
    const double auc = binary_metric_detail::EvalBinaryRankingMetric<
        binary_metric_detail::AUCAccumulator>(
        score, label_, weights_, num_data_, sum_weights_, weights_order_independent_);
    return std::vector<double>(1, auc);
  }

 protected:
  /*! \brief Number of data */
  data_size_t num_data_;
  /*! \brief Pointer of label */
  const label_t* label_;
  /*! \brief Pointer of weighs */
  const label_t* weights_;
  /*! \brief Sum weights */
  double sum_weights_;
  /*! \brief Whether weighted tie sums are mathematically exact in double regardless of tie order */
  bool weights_order_independent_ = false;
  /*! \brief Name of test set */
  std::vector<std::string> name_;
};


/*!
* \brief Average Precision Metric for binary classification task.
*/
class AveragePrecisionMetric: public Metric {
 public:
  explicit AveragePrecisionMetric(const Config&) {
  }

  virtual ~AveragePrecisionMetric() {
  }

  const std::vector<std::string>& GetName() const override {
    return name_;
  }

  double factor_to_bigger_better() const override {
    return 1.0f;
  }

  void Init(const Metadata& metadata, data_size_t num_data) override {
    CHECK_GT(num_data, 0);
    name_.emplace_back("average_precision");
    metadata.CheckNoNaNLabels("metric", name_.back().c_str());

    num_data_ = num_data;
    // get label
    label_ = metadata.label();
    // get weights
    weights_ = metadata.weights();

    weights_order_independent_ = false;
    if (weights_ == nullptr) {
      sum_weights_ = static_cast<double>(num_data_);
    } else {
      weights_order_independent_ =
          binary_metric_detail::ComputeSumWeightsAndCheckOrderIndependence(
              weights_, num_data_, &sum_weights_);
    }
  }

  std::vector<double> Eval(const double* score, const ObjectiveFunction*) const override {
    const double ap = binary_metric_detail::EvalBinaryRankingMetric<
        binary_metric_detail::APAccumulator>(
        score, label_, weights_, num_data_, sum_weights_, weights_order_independent_);
    return std::vector<double>(1, ap);
  }

 protected:
  /*! \brief Number of data */
  data_size_t num_data_;
  /*! \brief Pointer of label */
  const label_t* label_;
  /*! \brief Pointer of weighs */
  const label_t* weights_;
  /*! \brief Sum weights */
  double sum_weights_;
  /*! \brief Whether weighted tie sums are mathematically exact in double regardless of tie order */
  bool weights_order_independent_ = false;
  /*! \brief Name of test set */
  std::vector<std::string> name_;
};

}  // namespace Falcata
#endif   // FALCATA_SRC_METRIC_BINARY_METRIC_HPP_
