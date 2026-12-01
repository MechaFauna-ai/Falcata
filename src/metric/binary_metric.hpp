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

constexpr data_size_t kRadixSortThreshold = 4096;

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

// Parallel 8-bit LSD radix sort over descending IEEE-754 double keys.
// Returns pointer to sorted Entry array inside `buffers`, or nullptr if any score is NaN
// or temporary buffer allocation fails.
template <typename Entry, typename BuildEntryFn>
inline const Entry* ParallelRadixSortEntries(
    const double* score,
    data_size_t num_data,
    BinaryRankBuffers<Entry>* buffers,
    BuildEntryFn build_entry) {
  if (!buffers->Allocate(static_cast<size_t>(num_data))) {
    return nullptr;
  }
  Entry* buf_a = buffers->buf_a.get();
  Entry* buf_b = buffers->buf_b.get();

  int max_threads = OMP_NUM_THREADS();
  if (max_threads < 1) {
    max_threads = 1;
  }
  constexpr data_size_t kMinChunkPerThread = 4096;
  // The parallel path runs only when every thread of the team gets at least
  // kMinChunkPerThread rows. A smaller num_threads() would make libgomp retire
  // the surplus pool threads on every evaluation and re-create them in the next
  // full-size region, and a full team with idle threads pays the wake-up cost of
  // all of them at each of the sort's barriers; a serial sort is cheaper than both.
  const int desired_threads =
      num_data / kMinChunkPerThread >= max_threads ? max_threads : 1;

  if (desired_threads <= 1) {
    data_size_t hist[256] = {0};
    const double first_raw = score[0];
    if (std::isnan(first_raw)) {
      return nullptr;
    }
    const uint64_t first_key = DoubleToDescendingKey(first_raw);
    uint64_t diff_mask = 0;
    for (data_size_t i = 0; i < num_data; ++i) {
      const double raw = score[i];
      if (std::isnan(raw)) {
        return nullptr;
      }
      const uint64_t key = DoubleToDescendingKey(raw);
      diff_mask |= (key ^ first_key);
      buf_a[i] = build_entry(key, i);
      ++hist[key & 0xFFu];
    }

    Entry* src = buf_a;
    Entry* dst = buf_b;
    for (int pass = 0; pass < 8; ++pass) {
      const int shift = pass * 8;
      if (((diff_mask >> shift) & 0xFFu) == 0u) {
        continue;
      }
      if (pass > 0) {
        std::memset(hist, 0, sizeof(hist));
        for (data_size_t i = 0; i < num_data; ++i) {
          ++hist[(src[i].key >> shift) & 0xFFu];
        }
      }
      data_size_t running = 0;
      for (int b = 0; b < 256; ++b) {
        const data_size_t c = hist[b];
        hist[b] = running;
        running += c;
      }
      for (data_size_t i = 0; i < num_data; ++i) {
        const Entry e = src[i];
        dst[hist[(e.key >> shift) & 0xFFu]++] = e;
      }
      std::swap(src, dst);
    }
    return src;
  }

  std::vector<data_size_t> histograms_vec(static_cast<size_t>(desired_threads) * 256);
  std::vector<uint64_t> thread_first_key_vec(static_cast<size_t>(desired_threads), 0);
  std::vector<uint64_t> thread_or_diff_vec(static_cast<size_t>(desired_threads), 0);
  data_size_t* histograms = histograms_vec.data();
  uint64_t* thread_first_key = thread_first_key_vec.data();
  uint64_t* thread_or_diff = thread_or_diff_vec.data();

  std::atomic<bool> any_nan(false);
  uint64_t global_diff_mask = 0;
  int num_executed_passes = 0;

  #pragma omp parallel num_threads(desired_threads)
  {
    const int tid = omp_get_thread_num();
#ifdef _OPENMP
    const int actual_threads = omp_get_num_threads();
#else
    const int actual_threads = 1;
#endif
    const data_size_t start = static_cast<data_size_t>(
        (static_cast<int64_t>(tid) * num_data) / actual_threads);
    const data_size_t end = static_cast<data_size_t>(
        (static_cast<int64_t>(tid + 1) * num_data) / actual_threads);
    data_size_t* my_hist = histograms + static_cast<size_t>(tid) * 256;

    std::memset(my_hist, 0, 256 * sizeof(data_size_t));
    uint64_t local_first_key = 0;
    uint64_t local_or_diff = 0;
    bool local_has_nan = false;

    if (start < end) {
      const double first_raw = score[start];
      if (std::isnan(first_raw)) {
        local_has_nan = true;
      } else {
        local_first_key = DoubleToDescendingKey(first_raw);
        for (data_size_t i = start; i < end; ++i) {
          const double raw = score[i];
          if (std::isnan(raw)) {
            local_has_nan = true;
            break;
          }
          const uint64_t key = DoubleToDescendingKey(raw);
          local_or_diff |= (key ^ local_first_key);
          buf_a[i] = build_entry(key, i);
          ++my_hist[key & 0xFFu];
        }
      }
    }
    thread_first_key[tid] = local_first_key;
    thread_or_diff[tid] = local_or_diff;
    if (local_has_nan) {
      any_nan.store(true, std::memory_order_relaxed);
    }

    #pragma omp barrier

    if (!any_nan.load(std::memory_order_relaxed)) {
      #pragma omp single
      {
        const uint64_t ref_key = thread_first_key[0];
        uint64_t diff_mask = 0;
        for (int t = 0; t < actual_threads; ++t) {
          diff_mask |= thread_or_diff[t] | (thread_first_key[t] ^ ref_key);
        }
        global_diff_mask = diff_mask;
      }

      Entry* src = buf_a;
      Entry* dst = buf_b;
      int local_passes = 0;
      for (int pass = 0; pass < 8; ++pass) {
        const int shift = pass * 8;
        if (((global_diff_mask >> shift) & 0xFFu) == 0u) {
          continue;
        }
        if (pass > 0) {
          std::memset(my_hist, 0, 256 * sizeof(data_size_t));
          for (data_size_t i = start; i < end; ++i) {
            ++my_hist[(src[i].key >> shift) & 0xFFu];
          }
          #pragma omp barrier
        }
        #pragma omp single
        {
          data_size_t running = 0;
          for (int b = 0; b < 256; ++b) {
            for (int t = 0; t < actual_threads; ++t) {
              data_size_t& slot = histograms[static_cast<size_t>(t) * 256 + b];
              const data_size_t c = slot;
              slot = running;
              running += c;
            }
          }
        }
        data_size_t local_off[256];
        std::memcpy(local_off, my_hist, 256 * sizeof(data_size_t));
        for (data_size_t i = start; i < end; ++i) {
          const Entry e = src[i];
          dst[local_off[(e.key >> shift) & 0xFFu]++] = e;
        }
        std::swap(src, dst);
        ++local_passes;
        #pragma omp barrier
      }
      if (tid == 0) {
        num_executed_passes = local_passes;
      }
    }
  }

  if (any_nan.load(std::memory_order_relaxed)) {
    return nullptr;
  }
  return (num_executed_passes & 1) ? buf_b : buf_a;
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
    if (weights == nullptr) {
      BinaryRankBuffers<UnweightedRankEntry> buffers;
      const auto* sorted = ParallelRadixSortEntries(
          score, num_data, &buffers,
          [label](uint64_t key, data_size_t i) {
            return UnweightedRankEntry{key, EncodeBinaryLabelFlags(label[i])};
          });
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
      const auto* sorted = ParallelRadixSortEntries(
          score, num_data, &buffers,
          [label, weights](uint64_t key, data_size_t i) {
            return WeightedRankEntry{key, weights[i], EncodeBinaryLabelFlags(label[i])};
          });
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
    double sum_loss = 0.0f;
    if (objective == nullptr) {
      if (weights_ == nullptr) {
        #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static) reduction(+:sum_loss)
        for (data_size_t i = 0; i < num_data_; ++i) {
          // add loss
          sum_loss += PointWiseLossCalculator::LossOnPoint(label_[i], score[i]);
        }
      } else {
        #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static) reduction(+:sum_loss)
        for (data_size_t i = 0; i < num_data_; ++i) {
          // add loss
          sum_loss += PointWiseLossCalculator::LossOnPoint(label_[i], score[i]) * weights_[i];
        }
      }
    } else {
      if (weights_ == nullptr) {
        #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static) reduction(+:sum_loss)
        for (data_size_t i = 0; i < num_data_; ++i) {
          double prob = 0;
          objective->ConvertOutput(&score[i], &prob);
          // add loss
          sum_loss += PointWiseLossCalculator::LossOnPoint(label_[i], prob);
        }
      } else {
        #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static) reduction(+:sum_loss)
        for (data_size_t i = 0; i < num_data_; ++i) {
          double prob = 0;
          objective->ConvertOutput(&score[i], &prob);
          // add loss
          sum_loss += PointWiseLossCalculator::LossOnPoint(label_[i], prob) * weights_[i];
        }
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

 private:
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

 private:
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
