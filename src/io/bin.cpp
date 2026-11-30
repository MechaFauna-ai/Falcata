/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/bin.h>

#include <Falcata/utils/array_args.h>
#include <Falcata/utils/bounded_reader.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/file_io.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include "dense_bin.hpp"
#include "multi_val_dense_bin.hpp"
#include "multi_val_sparse_bin.hpp"
#include "sparse_bin.hpp"

namespace Falcata {

namespace {

// below this many values std::stable_sort is as fast as the radix passes
constexpr int kRadixSortMinValues = 512;
// max elements retained per thread_local scratch buffer across FindBin calls
// (worst-case ~32 MB/thread if a thread touches sorted + 32-bit + 64-bit buffers)
constexpr size_t kMaxRetainedScratch = size_t{1} << 20;

// Unified integer counting range covering int8, uint8, int16, and uint16 values.
constexpr int kIntCountMin = -32768;
constexpr int kIntCountMax = 65535;
constexpr size_t kIntCountRange = static_cast<size_t>(kIntCountMax - kIntCountMin + 1);

// Releases oversized thread_local scratch vectors on every exit path (normal return,
// early fallback, or exception) so one-off huge samples do not stay pinned per thread.
template <typename T>
struct ScratchCapGuard {
  std::vector<T>* vec;
  ~ScratchCapGuard() {
    if (vec->capacity() > kMaxRetainedScratch) {
      std::vector<T>().swap(*vec);
    }
  }
};

// Returns true iff NaN-free double `v` is losslessly representable as IEEE-754 float32
// without triggering UB from finite-double-to-float overflow.
inline bool TryExactFloat32(double v, float* out) {
  static constexpr double kFltMax = static_cast<double>(std::numeric_limits<float>::max());
  if (std::isfinite(v) && std::fabs(v) > kFltMax) {
    return false;
  }
  const float f = static_cast<float>(v);
  if (static_cast<double>(f) != v) {
    return false;
  }
  *out = f;
  return true;
}

// Sorts n NaN-free doubles ascending with an LSD radix sort over order-preserving
// integer keys, skipping bytes all keys share. Uses 32-bit float keys (half the
// bandwidth, at most 4 passes) whenever every value round-trips losslessly through
// IEEE-754 float32 (all float32/float16/int8/uint8/int16/uint16 inputs), falling
// back to 64-bit double keys otherwise. Reuses thread_local scratch buffers across
// features. Returns false, leaving values untouched, if any +-0.0 is present.
bool RadixSortNonZero(double* values, int n) {
  const size_t un = static_cast<size_t>(n);

  // Fast path: 32-bit float keys when all values are exactly float32-representable.
  // Quick probe on values[0] avoids touching 32-bit scratch on true float64 columns.
  float probe_f = 0.0f;
  bool all_f32 = TryExactFloat32(values[0], &probe_f);
  if (all_f32) {
    thread_local std::vector<uint32_t> tl_keys32;
    thread_local std::vector<uint32_t> tl_buf32;
    ScratchCapGuard<uint32_t> keys32_guard{&tl_keys32};
    ScratchCapGuard<uint32_t> buf32_guard{&tl_buf32};
    if (tl_keys32.size() < un) {
      tl_keys32.resize(un);
    }
    size_t count32[4][256];
    std::memset(count32, 0, sizeof(count32));
    for (int i = 0; i < n; ++i) {
      uint64_t bits;
      std::memcpy(&bits, values + i, sizeof(bits));
      if ((bits << 1) == 0) {
        return false;
      }
      float f = 0.0f;
      if (!TryExactFloat32(values[i], &f)) {
        all_f32 = false;
        break;
      }
      uint32_t fb;
      std::memcpy(&fb, &f, sizeof(fb));
      const uint32_t key = (fb >> 31) ? ~fb : (fb | uint32_t{0x80000000u});
      tl_keys32[i] = key;
      ++count32[0][key & 255u];
      ++count32[1][(key >> 8) & 255u];
      ++count32[2][(key >> 16) & 255u];
      ++count32[3][(key >> 24) & 255u];
    }
    if (all_f32) {
      if (tl_buf32.size() < un) {
        tl_buf32.resize(un);
      }
      uint32_t* src = tl_keys32.data();
      uint32_t* dst = tl_buf32.data();
      for (int pass = 0; pass < 4; ++pass) {
        const int shift = 8 * pass;
        if (count32[pass][(src[0] >> shift) & 255u] == un) {
          continue;
        }
        size_t offset[256];
        size_t sum = 0;
        for (int b = 0; b < 256; ++b) {
          offset[b] = sum;
          sum += count32[pass][b];
        }
        for (int i = 0; i < n; ++i) {
          dst[offset[(src[i] >> shift) & 255u]++] = src[i];
        }
        std::swap(src, dst);
      }
      for (int i = 0; i < n; ++i) {
        const uint32_t key = src[i];
        const uint32_t fb = (key >> 31) ? (key & ~uint32_t{0x80000000u}) : ~key;
        float f;
        std::memcpy(&f, &fb, sizeof(f));
        values[i] = static_cast<double>(f);
      }
      return true;
    }
  }

  // General 64-bit IEEE-754 double radix sort.
  thread_local std::vector<uint64_t> tl_keys64;
  thread_local std::vector<uint64_t> tl_buf64;
  ScratchCapGuard<uint64_t> keys64_guard{&tl_keys64};
  ScratchCapGuard<uint64_t> buf64_guard{&tl_buf64};
  if (tl_keys64.size() < un) {
    tl_keys64.resize(un);
  }
  if (tl_buf64.size() < un) {
    tl_buf64.resize(un);
  }
  size_t count[8][256];
  std::memset(count, 0, sizeof(count));
  for (int i = 0; i < n; ++i) {
    uint64_t bits;
    std::memcpy(&bits, values + i, sizeof(bits));
    if ((bits << 1) == 0) {
      return false;
    }
    const uint64_t key = (bits >> 63) ? ~bits : (bits | (uint64_t{1} << 63));
    tl_keys64[i] = key;
    for (int pass = 0; pass < 8; ++pass) {
      ++count[pass][(key >> (8 * pass)) & 255];
    }
  }
  uint64_t* src = tl_keys64.data();
  uint64_t* dst = tl_buf64.data();
  for (int pass = 0; pass < 8; ++pass) {
    const int shift = 8 * pass;
    if (count[pass][(src[0] >> shift) & 255] == un) {
      continue;
    }
    size_t offset[256];
    size_t sum = 0;
    for (int b = 0; b < 256; ++b) {
      offset[b] = sum;
      sum += count[pass][b];
    }
    for (int i = 0; i < n; ++i) {
      dst[offset[(src[i] >> shift) & 255]++] = src[i];
    }
    std::swap(src, dst);
  }
  for (int i = 0; i < n; ++i) {
    const uint64_t key = src[i];
    const uint64_t bits = (key >> 63) ? (key & ~(uint64_t{1} << 63)) : ~key;
    std::memcpy(values + i, &bits, sizeof(bits));
  }
  return true;
}

// Single-pass counting path for non-zero integer samples in [-32768, 65535]
// (covers int8, uint8, int16, uint16, and discrete integer float columns).
// Produces the exact same distinct_values and counts as sorting + deduplicating,
// including inserting a (possibly zero-count) 0.0 between negative and positive
// values. Returns false immediately on the first non-integer, zero, or out-of-range
// value, always resetting any touched buckets via RAII.
bool TryCountSmallIntDistinct(const double* sample_values, int num_sample_values,
                              size_t total_sample_cnt, bool use_missing, bool zero_as_missing,
                              MissingType* missing_type_out, int* na_cnt_out,
                              std::vector<double>* distinct_values, std::vector<int>* counts) {
  if (num_sample_values < kRadixSortMinValues) {
    return false;
  }
  // Quick probe on first non-NaN value before allocating thread-local histogram.
  for (int i = 0; i < num_sample_values; ++i) {
    const double v = sample_values[i];
    if (std::isnan(v)) {
      continue;
    }
    if (!(v >= static_cast<double>(kIntCountMin) && v <= static_cast<double>(kIntCountMax))) {
      return false;
    }
    const int iv = static_cast<int>(v);
    if (iv == 0 || static_cast<double>(iv) != v) {
      return false;
    }
    break;
  }
  thread_local std::vector<int> tl_int_counts;
  if (tl_int_counts.empty()) {
    tl_int_counts.assign(kIntCountRange, 0);
  }
  int* hist = tl_int_counts.data();
  int min_iv = kIntCountMax + 1;
  int max_iv = kIntCountMin - 1;
  struct ClearGuard {
    int* hist;
    int* min_iv;
    int* max_iv;
    ~ClearGuard() {
      if (*min_iv <= *max_iv) {
        std::memset(hist + (*min_iv - kIntCountMin), 0,
                    static_cast<size_t>(*max_iv - *min_iv + 1) * sizeof(int));
      }
    }
  } guard{hist, &min_iv, &max_iv};

  int non_na_cnt = 0;
  for (int i = 0; i < num_sample_values; ++i) {
    const double v = sample_values[i];
    if (std::isnan(v)) {
      continue;
    }
    if (v >= static_cast<double>(kIntCountMin) && v <= static_cast<double>(kIntCountMax)) {
      const int iv = static_cast<int>(v);
      if (iv != 0 && static_cast<double>(iv) == v) {
        ++hist[iv - kIntCountMin];
        if (iv < min_iv) min_iv = iv;
        if (iv > max_iv) max_iv = iv;
        ++non_na_cnt;
        continue;
      }
    }
    return false;
  }

  int na_cnt = 0;
  if (!use_missing) {
    *missing_type_out = MissingType::None;
  } else if (zero_as_missing) {
    *missing_type_out = MissingType::Zero;
  } else if (non_na_cnt == num_sample_values) {
    *missing_type_out = MissingType::None;
  } else {
    *missing_type_out = MissingType::NaN;
    na_cnt = num_sample_values - non_na_cnt;
  }
  *na_cnt_out = na_cnt;

  const int zero_cnt = static_cast<int>(total_sample_cnt - non_na_cnt - na_cnt);
  distinct_values->clear();
  counts->clear();
  if (non_na_cnt == 0) {
    distinct_values->push_back(0.0f);
    counts->push_back(zero_cnt);
    return true;
  }
  if (min_iv > 0 && zero_cnt > 0) {
    distinct_values->push_back(0.0f);
    counts->push_back(zero_cnt);
  }
  if (min_iv < 0) {
    const int neg_hi = std::min(max_iv, -1);
    for (int iv = min_iv; iv <= neg_hi; ++iv) {
      const int c = hist[iv - kIntCountMin];
      if (c > 0) {
        distinct_values->push_back(static_cast<double>(iv));
        counts->push_back(c);
        hist[iv - kIntCountMin] = 0;
      }
    }
  }
  if (min_iv < 0 && max_iv > 0) {
    distinct_values->push_back(0.0f);
    counts->push_back(zero_cnt);
  }
  if (max_iv > 0) {
    const int pos_lo = std::max(min_iv, 1);
    for (int iv = pos_lo; iv <= max_iv; ++iv) {
      const int c = hist[iv - kIntCountMin];
      if (c > 0) {
        distinct_values->push_back(static_cast<double>(iv));
        counts->push_back(c);
        hist[iv - kIntCountMin] = 0;
      }
    }
  }
  if (max_iv < 0 && zero_cnt > 0) {
    distinct_values->push_back(0.0f);
    counts->push_back(zero_cnt);
  }
  // All touched buckets were cleared in-loop above.
  min_iv = kIntCountMax + 1;
  max_iv = kIntCountMin - 1;
  return true;
}

}  // namespace

BinMapper::BinMapper(): num_bin_(1), is_trivial_(true), bin_type_(BinType::NumericalBin) {
  bin_upper_bound_.clear();
  bin_upper_bound_.push_back(std::numeric_limits<double>::infinity());
}

// deep copy function for BinMapper
BinMapper::BinMapper(const BinMapper& other) {
  num_bin_ = other.num_bin_;
  missing_type_ = other.missing_type_;
  is_trivial_ = other.is_trivial_;
  sparse_rate_ = other.sparse_rate_;
  bin_type_ = other.bin_type_;
  if (bin_type_ == BinType::NumericalBin) {
    bin_upper_bound_ = other.bin_upper_bound_;
  } else {
    bin_2_categorical_ = other.bin_2_categorical_;
    categorical_2_bin_ = other.categorical_2_bin_;
  }
  min_val_ = other.min_val_;
  max_val_ = other.max_val_;
  default_bin_ = other.default_bin_;
  most_freq_bin_ = other.most_freq_bin_;
}

BinMapper::BinMapper(const void* memory) {
  CopyFrom(reinterpret_cast<const char*>(memory));
}

BinMapper::~BinMapper() {
}

bool NeedFilter(const std::vector<int>& cnt_in_bin, int total_cnt, int filter_cnt, BinType bin_type) {
  if (bin_type == BinType::NumericalBin) {
    int sum_left = 0;
    for (size_t i = 0; i < cnt_in_bin.size() - 1; ++i) {
      sum_left += cnt_in_bin[i];
      if (sum_left >= filter_cnt && total_cnt - sum_left >= filter_cnt) {
        return false;
      }
    }
  } else {
    if (cnt_in_bin.size() <= 2) {
      for (size_t i = 0; i < cnt_in_bin.size() - 1; ++i) {
        int sum_left = cnt_in_bin[i];
        if (sum_left >= filter_cnt && total_cnt - sum_left >= filter_cnt) {
          return false;
        }
      }
    } else {
      return false;
    }
  }
  return true;
}

/*!
 * \brief upper bound of the bin that ends at value a when the next bin starts at b (a < b): just above their
 *        midpoint. When the midpoint overflows -- b is +inf, or a + b overflows either way -- that bound put a and b
 *        in one bin (with +inf, the final +inf bin was left empty), so a model could never split +inf, or the
 *        largest finite values of either sign, off from the value next to them. Then the midpoint is taken finite:
 *        a / 2 + b / 2 for finite values, the largest double for b == +inf (whose upper bound would round up to
 *        +inf again). a == -inf already gets -DBL_MAX, which separates it. Every other pair keeps the exact
 *        historical bound.
 */
static double BinUpperBoundBetween(double a, double b) {
  double mid = (a + b) / 2.0;
  if (std::isinf(mid)) {
    if (std::isinf(b) && b > 0.0) {
      return std::numeric_limits<double>::max();
    }
    if (!std::isinf(a)) {
      mid = a / 2.0 + b / 2.0;
    }
  }
  const double bound = Common::GetDoubleUpperBound(mid);
  return std::isinf(bound) && bound > 0.0 ? std::numeric_limits<double>::max() : bound;
}

std::vector<double> GreedyFindBin(const double* distinct_values, const int* counts,
                                  int num_distinct_values, int max_bin,
                                  size_t total_cnt, int min_data_in_bin) {
  std::vector<double> bin_upper_bound;
  CHECK_GT(max_bin, 0);
  if (num_distinct_values <= max_bin) {
    bin_upper_bound.clear();
    int cur_cnt_inbin = 0;
    for (int i = 0; i < num_distinct_values - 1; ++i) {
      cur_cnt_inbin += counts[i];
      if (cur_cnt_inbin >= min_data_in_bin) {
        auto val = BinUpperBoundBetween(distinct_values[i], distinct_values[i + 1]);
        if (bin_upper_bound.empty() || !Common::CheckDoubleEqualOrdered(bin_upper_bound.back(), val)) {
          bin_upper_bound.push_back(val);
          cur_cnt_inbin = 0;
        }
      }
    }
    cur_cnt_inbin += counts[num_distinct_values - 1];
    bin_upper_bound.push_back(std::numeric_limits<double>::infinity());
  } else {
    if (min_data_in_bin > 0) {
      max_bin = std::min(max_bin, static_cast<int>(total_cnt / min_data_in_bin));
      max_bin = std::max(max_bin, 1);
    }
    if (max_bin == 1) {
      // one bin holds everything. The loop below opens a bin before it checks bin_cnt against max_bin - 1, so with
      // max_bin == 1 a value holding the whole count (the others empty: FindBin inserts a zero-count 0.0 between
      // negative and positive values) wrote lower_bounds[1] past its one element and returned two bounds
      bin_upper_bound.push_back(std::numeric_limits<double>::infinity());
      return bin_upper_bound;
    }
    double mean_bin_size = static_cast<double>(total_cnt) / max_bin;

    // mean size for one bin
    int rest_bin_cnt = max_bin;
    int rest_sample_cnt = static_cast<int>(total_cnt);
    std::vector<bool> is_big_count_value(num_distinct_values, false);
    for (int i = 0; i < num_distinct_values; ++i) {
      if (counts[i] >= mean_bin_size) {
        is_big_count_value[i] = true;
        --rest_bin_cnt;
        rest_sample_cnt -= counts[i];
      }
    }
    mean_bin_size = static_cast<double>(rest_sample_cnt) / rest_bin_cnt;
    std::vector<double> upper_bounds(max_bin, std::numeric_limits<double>::infinity());
    std::vector<double> lower_bounds(max_bin, std::numeric_limits<double>::infinity());

    int bin_cnt = 0;
    lower_bounds[bin_cnt] = distinct_values[0];
    int cur_cnt_inbin = 0;
    for (int i = 0; i < num_distinct_values - 1; ++i) {
      if (!is_big_count_value[i]) {
        rest_sample_cnt -= counts[i];
      }
      cur_cnt_inbin += counts[i];
      // need a new bin
      if (is_big_count_value[i] || cur_cnt_inbin >= mean_bin_size ||
        (is_big_count_value[i + 1] && cur_cnt_inbin >= std::max(1.0, mean_bin_size * 0.5f))) {
        upper_bounds[bin_cnt] = distinct_values[i];
        ++bin_cnt;
        lower_bounds[bin_cnt] = distinct_values[i + 1];
        if (bin_cnt >= max_bin - 1) {
          break;
        }
        cur_cnt_inbin = 0;
        if (!is_big_count_value[i]) {
          --rest_bin_cnt;
          mean_bin_size = rest_sample_cnt / static_cast<double>(rest_bin_cnt);
        }
      }
    }
    ++bin_cnt;
    // update bin upper bound
    bin_upper_bound.clear();
    for (int i = 0; i < bin_cnt - 1; ++i) {
      auto val = BinUpperBoundBetween(upper_bounds[i], lower_bounds[i + 1]);
      if (bin_upper_bound.empty() || !Common::CheckDoubleEqualOrdered(bin_upper_bound.back(), val)) {
        bin_upper_bound.push_back(val);
      }
    }
    // last bin upper bound
    bin_upper_bound.push_back(std::numeric_limits<double>::infinity());
  }
  return bin_upper_bound;
}

std::vector<double> FindBinWithPredefinedBin(const double* distinct_values, const int* counts,
                                              int num_distinct_values, int max_bin,
                                              size_t total_sample_cnt, int min_data_in_bin,
                                              const std::vector<double>& forced_upper_bounds) {
  std::vector<double> bin_upper_bound;

  // get number of positive and negative distinct values
  int left_cnt = -1;
  for (int i = 0; i < num_distinct_values; ++i) {
    if (distinct_values[i] > -kZeroThreshold) {
      left_cnt = i;
      break;
    }
  }
  if (left_cnt < 0) {
    left_cnt = num_distinct_values;
  }
  int right_start = -1;
  for (int i = left_cnt; i < num_distinct_values; ++i) {
    if (distinct_values[i] > kZeroThreshold) {
      right_start = i;
      break;
    }
  }

  // include zero bounds and infinity bound
  if (max_bin == 2) {
    if (left_cnt == 0) {
      bin_upper_bound.push_back(kZeroThreshold);
    } else {
      bin_upper_bound.push_back(-kZeroThreshold);
    }
  } else if (max_bin >= 3) {
    if (left_cnt > 0) {
      bin_upper_bound.push_back(-kZeroThreshold);
    }
    if (right_start >= 0) {
      bin_upper_bound.push_back(kZeroThreshold);
    }
  }
  bin_upper_bound.push_back(std::numeric_limits<double>::infinity());

  // add forced bounds, excluding zeros since we have already added zero bounds
  int max_to_insert = max_bin - static_cast<int>(bin_upper_bound.size());
  int num_inserted = 0;
  for (size_t i = 0; i < forced_upper_bounds.size(); ++i) {
    if (num_inserted >= max_to_insert) {
      break;
    }
    if (std::fabs(forced_upper_bounds[i]) > kZeroThreshold) {
      bin_upper_bound.push_back(forced_upper_bounds[i]);
      ++num_inserted;
    }
  }
  std::stable_sort(bin_upper_bound.begin(), bin_upper_bound.end());

  // find remaining bounds
  int free_bins = max_bin - static_cast<int>(bin_upper_bound.size());
  std::vector<double> bounds_to_add;
  int value_ind = 0;
  for (size_t i = 0; i < bin_upper_bound.size(); ++i) {
    int cnt_in_bin = 0;
    int distinct_cnt_in_bin = 0;
    int bin_start = value_ind;
    while ((value_ind < num_distinct_values) && (distinct_values[value_ind] < bin_upper_bound[i])) {
      cnt_in_bin += counts[value_ind];
      ++distinct_cnt_in_bin;
      ++value_ind;
    }
    int bins_remaining = max_bin - static_cast<int>(bin_upper_bound.size()) - static_cast<int>(bounds_to_add.size());
    int num_sub_bins = static_cast<int>(std::lround((static_cast<double>(cnt_in_bin) * free_bins / total_sample_cnt)));
    num_sub_bins = std::min(num_sub_bins, bins_remaining) + 1;
    if (i == bin_upper_bound.size() - 1) {
      num_sub_bins = bins_remaining + 1;
    }
    std::vector<double> new_upper_bounds = GreedyFindBin(distinct_values + bin_start, counts + bin_start, distinct_cnt_in_bin,
      num_sub_bins, cnt_in_bin, min_data_in_bin);
    bounds_to_add.insert(bounds_to_add.end(), new_upper_bounds.begin(), new_upper_bounds.end() - 1);  // last bound is infinity
  }
  bin_upper_bound.insert(bin_upper_bound.end(), bounds_to_add.begin(), bounds_to_add.end());
  std::stable_sort(bin_upper_bound.begin(), bin_upper_bound.end());
  CHECK_LE(bin_upper_bound.size(), static_cast<size_t>(max_bin));
  return bin_upper_bound;
}

std::vector<double> FindBinWithZeroAsOneBin(const double* distinct_values, const int* counts, int num_distinct_values,
                                            int max_bin, size_t total_sample_cnt, int min_data_in_bin) {
  std::vector<double> bin_upper_bound;
  int left_cnt_data = 0;
  int cnt_zero = 0;
  int right_cnt_data = 0;
  for (int i = 0; i < num_distinct_values; ++i) {
    if (distinct_values[i] <= -kZeroThreshold) {
      left_cnt_data += counts[i];
    } else if (distinct_values[i] > kZeroThreshold) {
      right_cnt_data += counts[i];
    } else {
      cnt_zero += counts[i];
    }
  }

  int left_cnt = -1;
  for (int i = 0; i < num_distinct_values; ++i) {
    if (distinct_values[i] > -kZeroThreshold) {
      left_cnt = i;
      break;
    }
  }

  if (left_cnt < 0) {
    left_cnt = num_distinct_values;
  }

  if ((left_cnt > 0) && (max_bin > 1)) {
    int left_max_bin = static_cast<int>(static_cast<double>(left_cnt_data) / (total_sample_cnt - cnt_zero) * (max_bin - 1));
    left_max_bin = std::max(1, left_max_bin);
    bin_upper_bound = GreedyFindBin(distinct_values, counts, left_cnt, left_max_bin, left_cnt_data, min_data_in_bin);
    if (bin_upper_bound.size() > 0) {
      bin_upper_bound.back() = -kZeroThreshold;
    }
  }

  int right_start = -1;
  for (int i = left_cnt; i < num_distinct_values; ++i) {
    if (distinct_values[i] > kZeroThreshold) {
      right_start = i;
      break;
    }
  }

  int right_max_bin = max_bin - 1 - static_cast<int>(bin_upper_bound.size());
  if (right_start >= 0 && right_max_bin > 0) {
    auto right_bounds = GreedyFindBin(distinct_values + right_start, counts + right_start,
      num_distinct_values - right_start, right_max_bin, right_cnt_data, min_data_in_bin);
    bin_upper_bound.push_back(kZeroThreshold);
    bin_upper_bound.insert(bin_upper_bound.end(), right_bounds.begin(), right_bounds.end());
  } else {
    bin_upper_bound.push_back(std::numeric_limits<double>::infinity());
  }
  CHECK_LE(bin_upper_bound.size(), static_cast<size_t>(max_bin));
  return bin_upper_bound;
}

std::vector<double> FindBinWithZeroAsOneBin(const double* distinct_values, const int* counts, int num_distinct_values,
                                            int max_bin, size_t total_sample_cnt, int min_data_in_bin,
                                            const std::vector<double>& forced_upper_bounds) {
  if (forced_upper_bounds.empty()) {
    return FindBinWithZeroAsOneBin(distinct_values, counts, num_distinct_values, max_bin, total_sample_cnt, min_data_in_bin);
  } else {
    return FindBinWithPredefinedBin(distinct_values, counts, num_distinct_values, max_bin, total_sample_cnt, min_data_in_bin,
                                    forced_upper_bounds);
  }
}

void BinMapper::FindBin(const double* sample_values, int num_sample_values, size_t total_sample_cnt,
                        int max_bin, int min_data_in_bin, int min_split_data, bool pre_filter, BinType bin_type,
                        bool use_missing, bool zero_as_missing,
                        const std::vector<double>& forced_upper_bounds) {
  if (static_cast<size_t>(num_sample_values) > total_sample_cnt) {
    // More sampled values than sampled rows: a row lists this feature more than once (a repeated index in a LibSVM
    // line, duplicate column indices in a CSR row). Count each value as a row of its own. Otherwise the zero count
    // below goes negative, a sparse rate exceeds 1, and when every row has the feature more than once,
    // FindBinWithZeroAsOneBin divides by a zero non-zero count and casts the infinity to int (UB).
    Log::Warning("A feature has %d sampled values in %zu sampled rows: some row lists the same feature more than "
                 "once (a repeated index in a LibSVM line or duplicate column indices in a sparse row). Each "
                 "duplicate is counted as a separate row when finding the bins.",
                 num_sample_values, total_sample_cnt);
    total_sample_cnt = static_cast<size_t>(num_sample_values);
  }
  int na_cnt = 0;
  bin_type_ = bin_type;
  default_bin_ = 0;
  most_freq_bin_ = 0;  // a trivial feature keeps it, and is still serialized
  // find distinct_values first
  std::vector<double> distinct_values;
  std::vector<int> counts;  // count of data points for each distinct feature value.

  if (!TryCountSmallIntDistinct(sample_values, num_sample_values, total_sample_cnt,
                                use_missing, zero_as_missing, &missing_type_, &na_cnt,
                                &distinct_values, &counts)) {
    int non_na_cnt = 0;
    // The caller's values stay as they are: feature bundling later pairs
    // values[j] with the sample row id of entry j (the most-frequent-bin masks),
    // so compacting and sorting them in place, as FindBin once did, handed it
    // the bins of other rows (rows of bundled columns then landed in the wrong
    // bin wherever the zero bin is not the most frequent one).
    thread_local std::vector<double> tl_sorted_values;
    ScratchCapGuard<double> sorted_guard{&tl_sorted_values};
    tl_sorted_values.clear();
    const size_t reserve_n = static_cast<size_t>(std::max(num_sample_values, 0));
    if (tl_sorted_values.capacity() < reserve_n) {
      tl_sorted_values.reserve(reserve_n);
    }
    for (int i = 0; i < num_sample_values; ++i) {
      if (!std::isnan(sample_values[i])) {
        tl_sorted_values.push_back(sample_values[i]);
        ++non_na_cnt;
      }
    }
    if (!use_missing) {
      missing_type_ = MissingType::None;
    } else if (zero_as_missing) {
      missing_type_ = MissingType::Zero;
    } else {
      if (non_na_cnt == num_sample_values) {
        missing_type_ = MissingType::None;
      } else {
        missing_type_ = MissingType::NaN;
        na_cnt = num_sample_values - non_na_cnt;
      }
    }
    num_sample_values = non_na_cnt;
    double* values = tl_sorted_values.data();

    int zero_cnt = static_cast<int>(total_sample_cnt - num_sample_values - na_cnt);

    // the samplers count zeros instead of collecting them, so the radix sort
    // nearly always applies; either sort leaves the same array
    if (num_sample_values < kRadixSortMinValues ||
        !RadixSortNonZero(values, num_sample_values)) {
      std::stable_sort(values, values + num_sample_values);
    }

    // push zero in the front
    if (num_sample_values == 0 || (values[0] > 0.0f && zero_cnt > 0)) {
      distinct_values.push_back(0.0f);
      counts.push_back(zero_cnt);
    }

    if (num_sample_values > 0) {
      distinct_values.push_back(values[0]);
      counts.push_back(1);
    }

    for (int i = 1; i < num_sample_values; ++i) {
      if (!Common::CheckDoubleEqualOrdered(values[i - 1], values[i])) {
        if (values[i - 1] < 0.0f && values[i] > 0.0f) {
          distinct_values.push_back(0.0f);
          counts.push_back(zero_cnt);
        }
        distinct_values.push_back(values[i]);
        counts.push_back(1);
      } else {
        // use the large value
        distinct_values.back() = values[i];
        ++counts.back();
      }
    }

    // push zero in the back
    if (num_sample_values > 0 && values[num_sample_values - 1] < 0.0f && zero_cnt > 0) {
      distinct_values.push_back(0.0f);
      counts.push_back(zero_cnt);
    }
  }
  min_val_ = distinct_values.front();
  max_val_ = distinct_values.back();
  std::vector<int> cnt_in_bin;  // count of data points in each bin.
  int num_distinct_values = static_cast<int>(distinct_values.size());
  if (bin_type_ == BinType::NumericalBin) {
    if (missing_type_ == MissingType::Zero) {
      bin_upper_bound_ = FindBinWithZeroAsOneBin(distinct_values.data(), counts.data(), num_distinct_values, max_bin, total_sample_cnt,
                                                  min_data_in_bin, forced_upper_bounds);
      if (bin_upper_bound_.size() == 2) {
        missing_type_ = MissingType::None;
      }
    } else if (missing_type_ == MissingType::None) {
      bin_upper_bound_ = FindBinWithZeroAsOneBin(distinct_values.data(), counts.data(), num_distinct_values, max_bin, total_sample_cnt,
                                                  min_data_in_bin, forced_upper_bounds);
    } else {
      bin_upper_bound_ = FindBinWithZeroAsOneBin(distinct_values.data(), counts.data(), num_distinct_values, max_bin - 1, total_sample_cnt - na_cnt,
                                                  min_data_in_bin, forced_upper_bounds);
      bin_upper_bound_.push_back(NaN);
    }
    num_bin_ = static_cast<int>(bin_upper_bound_.size());
    {
      cnt_in_bin.resize(num_bin_, 0);
      int i_bin = 0;
      for (int i = 0; i < num_distinct_values; ++i) {
        while (distinct_values[i] > bin_upper_bound_[i_bin] && i_bin < num_bin_ - 1) {
          ++i_bin;
        }
        cnt_in_bin[i_bin] += counts[i];
      }
      if (missing_type_ == MissingType::NaN) {
        cnt_in_bin[num_bin_ - 1] = na_cnt;
      }
    }
    CHECK_LE(num_bin_, max_bin);
  } else {
    // convert to int type first
    std::vector<int> distinct_values_int;
    std::vector<int> counts_int;
    for (size_t i = 0; i < distinct_values.size(); ++i) {
      // test the double before the cast, as ValueToBin does: casting +-inf or a value outside int's range to
      // int is undefined. Such a value cannot be a category key, and ValueToBin sends it to the NaN bin (0)
      const double value = distinct_values[i];
      if (!(value < 2147483648.0)) {
        na_cnt += counts[i];
        Log::Warning("Met categorical value %g beyond the int range, will convert it to NaN", value);
        continue;
      }
      int val = value > -1.0 ? static_cast<int>(value) : -1;
      if (val < 0) {
        na_cnt += counts[i];
        Log::Warning("Met negative value in categorical features, will convert it to NaN");
      } else {
        if (distinct_values_int.empty() || val != distinct_values_int.back()) {
          distinct_values_int.push_back(val);
          counts_int.push_back(counts[i]);
        } else {
          counts_int.back() += counts[i];
        }
      }
    }
    int rest_cnt = static_cast<int>(total_sample_cnt - na_cnt);
    if (rest_cnt > 0) {
      const int SPARSE_RATIO = 100;
      if (distinct_values_int.back() / SPARSE_RATIO > static_cast<int>(distinct_values_int.size())) {
        Log::Warning("Met categorical feature which contains sparse values. "
                      "Consider renumbering to consecutive integers started from zero");
      }
      // sort by counts in descending order
      Common::SortForPair<int, int>(&counts_int, &distinct_values_int, 0, true);
      // will ignore the categorical of small counts
      // 0.99f (float) is LightGBM's expression; kept so categorical bins match it.
      // It differs from double only for counts above ~229k.
      int cut_cnt = static_cast<int>(
          Common::RoundInt((total_sample_cnt - na_cnt) * 0.99f));
      size_t cur_cat_idx = 0;  // index of current category.
      categorical_2_bin_.clear();
      bin_2_categorical_.clear();
      int used_cnt = 0;
      int distinct_cnt = static_cast<int>(distinct_values_int.size());
      if (na_cnt > 0) {
        ++distinct_cnt;
      }
      max_bin = std::min(distinct_cnt, max_bin);
      cnt_in_bin.clear();

      // Push the dummy bin for NaN
      bin_2_categorical_.push_back(-1);
      categorical_2_bin_[-1] = 0;
      cnt_in_bin.push_back(0);
      num_bin_ = 1;
      while (cur_cat_idx < distinct_values_int.size()
              && (used_cnt < cut_cnt || num_bin_ < max_bin)) {
        if (counts_int[cur_cat_idx] < min_data_in_bin && cur_cat_idx > 1) {
          break;
        }
        bin_2_categorical_.push_back(distinct_values_int[cur_cat_idx]);
        categorical_2_bin_[distinct_values_int[cur_cat_idx]] = static_cast<unsigned int>(num_bin_);
        used_cnt += counts_int[cur_cat_idx];
        cnt_in_bin.push_back(counts_int[cur_cat_idx]);
        ++num_bin_;
        ++cur_cat_idx;
      }
      // Use MissingType::None to represent this bin contains all categoricals
      if (cur_cat_idx == distinct_values_int.size() && na_cnt == 0) {
        missing_type_ = MissingType::None;
      } else {
        missing_type_ = MissingType::NaN;
      }
      // fix count of NaN bin
      cnt_in_bin[0] = static_cast<int>(total_sample_cnt - used_cnt);
    }
  }

  // check trivial(num_bin_ == 1) feature
  if (num_bin_ <= 1) {
    is_trivial_ = true;
  } else {
    is_trivial_ = false;
  }
  // check useless bin
  if (!is_trivial_ && pre_filter && NeedFilter(cnt_in_bin, static_cast<int>(total_sample_cnt), min_split_data, bin_type_)) {
    is_trivial_ = true;
  }

  if (!is_trivial_) {
    default_bin_ = ValueToBin(0);
    most_freq_bin_ =
        static_cast<uint32_t>(ArrayArgs<int>::ArgMax(cnt_in_bin));
    const double max_sparse_rate =
        static_cast<double>(cnt_in_bin[most_freq_bin_]) / total_sample_cnt;
    // When most_freq_bin_ != default_bin_, there are some additional data loading costs.
    // so use most_freq_bin_ = default_bin_ when there is not so sparse
    if (most_freq_bin_ != default_bin_ && max_sparse_rate < kSparseThreshold) {
      most_freq_bin_ = default_bin_;
    }
    sparse_rate_ =
        static_cast<double>(cnt_in_bin[most_freq_bin_]) / total_sample_cnt;
  } else {
    sparse_rate_ = 1.0f;
  }
}

void BinMapper::CopyTo(char * buffer) const {
  std::memcpy(buffer, &num_bin_, sizeof(num_bin_));
  buffer += VirtualFileWriter::AlignedSize(sizeof(num_bin_));
  std::memcpy(buffer, &missing_type_, sizeof(missing_type_));
  buffer += VirtualFileWriter::AlignedSize(sizeof(missing_type_));
  std::memcpy(buffer, &is_trivial_, sizeof(is_trivial_));
  buffer += VirtualFileWriter::AlignedSize(sizeof(is_trivial_));
  std::memcpy(buffer, &sparse_rate_, sizeof(sparse_rate_));
  buffer += sizeof(sparse_rate_);
  std::memcpy(buffer, &bin_type_, sizeof(bin_type_));
  buffer += VirtualFileWriter::AlignedSize(sizeof(bin_type_));
  std::memcpy(buffer, &min_val_, sizeof(min_val_));
  buffer += sizeof(min_val_);
  std::memcpy(buffer, &max_val_, sizeof(max_val_));
  buffer += sizeof(max_val_);
  std::memcpy(buffer, &default_bin_, sizeof(default_bin_));
  buffer += VirtualFileWriter::AlignedSize(sizeof(default_bin_));
  std::memcpy(buffer, &most_freq_bin_, sizeof(most_freq_bin_));
  buffer += VirtualFileWriter::AlignedSize(sizeof(most_freq_bin_));
  if (bin_type_ == BinType::NumericalBin) {
    std::memcpy(buffer, bin_upper_bound_.data(), num_bin_ * sizeof(double));
  } else {
    std::memcpy(buffer, bin_2_categorical_.data(), num_bin_ * sizeof(int));
  }
}

void BinMapper::CopyFrom(const char * buffer) {
  // A trusted buffer of unstated size (bin mappers synced between machines):
  // size it from its own num_bin and bin_type, the layout CopyTo writes.
  const size_t fixed = SizesInByteFor(0, BinType::NumericalBin);
  int num_bin = 0;
  int bin_type = 0;
  std::memcpy(&num_bin, buffer, sizeof(num_bin));
  const size_t bin_type_offset = VirtualFileWriter::AlignedSize(sizeof(int)) +
                                 VirtualFileWriter::AlignedSize(sizeof(MissingType)) +
                                 VirtualFileWriter::AlignedSize(sizeof(bool)) + sizeof(double);
  std::memcpy(&bin_type, buffer + bin_type_offset, sizeof(bin_type));
  CopyFrom(buffer, num_bin > 0 ? SizesInByteFor(num_bin, static_cast<BinType>(bin_type == 1)) : fixed);
}

size_t BinMapper::CopyFrom(const char* buffer, size_t size) {
  BoundedReader reader(buffer, size, "Serialized bin mapper");
  num_bin_ = reader.ReadAligned<int>();
  const int missing_type = reader.ReadAligned<int>();
  is_trivial_ = reader.ReadAlignedBool();
  sparse_rate_ = reader.Read<double>();
  const int bin_type = reader.ReadAligned<int>();
  min_val_ = reader.Read<double>();
  max_val_ = reader.Read<double>();
  default_bin_ = reader.ReadAligned<uint32_t>();
  most_freq_bin_ = reader.ReadAligned<uint32_t>();
  static_assert(sizeof(MissingType) == sizeof(int) && sizeof(BinType) == sizeof(int),
                "enums are serialized as int");
  // the enums are range-checked before they are stored: an out-of-range
  // value in an enum object is undefined behaviour
  if (missing_type < MissingType::None || missing_type > MissingType::NaN) {
    Log::Fatal("Serialized bin mapper is corrupt: missing_type=%d", missing_type);
  }
  if (bin_type != BinType::NumericalBin && bin_type != BinType::CategoricalBin) {
    Log::Fatal("Serialized bin mapper is corrupt: bin_type=%d", bin_type);
  }
  missing_type_ = static_cast<MissingType>(missing_type);
  bin_type_ = static_cast<BinType>(bin_type);
  if (num_bin_ < 1 || default_bin_ >= static_cast<uint32_t>(num_bin_) ||
      most_freq_bin_ >= static_cast<uint32_t>(num_bin_)) {
    Log::Fatal("Serialized bin mapper is corrupt: num_bin=%d, default_bin=%u, most_freq_bin=%u",
               num_bin_, default_bin_, most_freq_bin_);
  }
  if (bin_type_ == BinType::NumericalBin) {
    const char* bounds = reader.TakeArray(static_cast<size_t>(num_bin_), sizeof(double), false);
    bin_upper_bound_ = std::vector<double>(num_bin_);
    std::memcpy(bin_upper_bound_.data(), bounds, num_bin_ * sizeof(double));
  } else {
    const char* cats = reader.TakeArray(static_cast<size_t>(num_bin_), sizeof(int), false);
    bin_2_categorical_ = std::vector<int>(num_bin_);
    std::memcpy(bin_2_categorical_.data(), cats, num_bin_ * sizeof(int));
    categorical_2_bin_.clear();
    for (int i = 0; i < num_bin_; ++i) {
      categorical_2_bin_[bin_2_categorical_[i]] = static_cast<unsigned int>(i);
    }
  }
  return static_cast<size_t>(reader.pos() - buffer);
}

void BinMapper::SaveBinaryToFile(BinaryWriter* writer) const {
  writer->AlignedWrite(&num_bin_, sizeof(num_bin_));
  writer->AlignedWrite(&missing_type_, sizeof(missing_type_));
  writer->AlignedWrite(&is_trivial_, sizeof(is_trivial_));
  writer->Write(&sparse_rate_, sizeof(sparse_rate_));
  writer->AlignedWrite(&bin_type_, sizeof(bin_type_));
  writer->Write(&min_val_, sizeof(min_val_));
  writer->Write(&max_val_, sizeof(max_val_));
  writer->AlignedWrite(&default_bin_, sizeof(default_bin_));
  writer->AlignedWrite(&most_freq_bin_, sizeof(most_freq_bin_));
  if (bin_type_ == BinType::NumericalBin) {
    writer->Write(bin_upper_bound_.data(), sizeof(double) * num_bin_);
  } else {
    writer->Write(bin_2_categorical_.data(), sizeof(int) * num_bin_);
  }
}

size_t BinMapper::SizesInByteFor(int num_bin, BinType bin_type) {
  size_t ret = VirtualFileWriter::AlignedSize(sizeof(int)) +
               VirtualFileWriter::AlignedSize(sizeof(MissingType)) +
               VirtualFileWriter::AlignedSize(sizeof(bool)) +
               sizeof(double) +
               VirtualFileWriter::AlignedSize(sizeof(BinType)) +
               sizeof(double) + sizeof(double) +
               VirtualFileWriter::AlignedSize(sizeof(uint32_t)) +
               VirtualFileWriter::AlignedSize(sizeof(uint32_t));
  ret += static_cast<size_t>(num_bin) * (bin_type == BinType::NumericalBin ? sizeof(double) : sizeof(int));
  return ret;
}

size_t BinMapper::SizesInByte() const {
  size_t ret = VirtualFileWriter::AlignedSize(sizeof(num_bin_)) +
                VirtualFileWriter::AlignedSize(sizeof(missing_type_)) +
                VirtualFileWriter::AlignedSize(sizeof(is_trivial_)) +
                sizeof(sparse_rate_) +
                VirtualFileWriter::AlignedSize(sizeof(bin_type_)) +
                sizeof(min_val_) + sizeof(max_val_) +
                VirtualFileWriter::AlignedSize(sizeof(default_bin_)) +
                VirtualFileWriter::AlignedSize(sizeof(most_freq_bin_));
  if (bin_type_ == BinType::NumericalBin) {
    ret += sizeof(double) *  num_bin_;
  } else {
    ret += sizeof(int) * num_bin_;
  }
  return ret;
}

template class DenseBin<uint8_t, true>;
template class DenseBin<uint8_t, false>;
template class DenseBin<uint16_t, false>;
template class DenseBin<uint32_t, false>;

template class SparseBin<uint8_t>;
template class SparseBin<uint16_t>;
template class SparseBin<uint32_t>;

template class MultiValDenseBin<uint8_t>;
template class MultiValDenseBin<uint16_t>;
template class MultiValDenseBin<uint32_t>;

Bin* Bin::CreateDenseBin(data_size_t num_data, int num_bin, bool zero_init) {
  if (num_bin <= 16) {
    return new DenseBin<uint8_t, true>(num_data, zero_init);
  } else if (num_bin <= 256) {
    return new DenseBin<uint8_t, false>(num_data, zero_init);
  } else if (num_bin <= 65536) {
    return new DenseBin<uint16_t, false>(num_data, zero_init);
  } else {
    return new DenseBin<uint32_t, false>(num_data, zero_init);
  }
}

Bin* Bin::CreateSparseBin(data_size_t num_data, int num_bin) {
  if (num_bin <= 256) {
    return new SparseBin<uint8_t>(num_data);
  } else if (num_bin <= 65536) {
    return new SparseBin<uint16_t>(num_data);
  } else {
    return new SparseBin<uint32_t>(num_data);
  }
}

MultiValBin* MultiValBin::CreateMultiValBin(data_size_t num_data, int num_bin, int num_feature,
  double sparse_rate, const std::vector<uint32_t>& offsets, double sparse_threshold) {
  if (sparse_rate >= sparse_threshold) {
    const double average_element_per_row = (1.0 - sparse_rate) * num_feature;
    return CreateMultiValSparseBin(num_data, num_bin,
                                    average_element_per_row);
  } else {
    return CreateMultiValDenseBin(num_data, num_bin, num_feature, offsets);
  }
}

MultiValBin* MultiValBin::CreateMultiValDenseBin(data_size_t num_data,
                                                  int num_bin,
                                                  int num_feature,
                                                  const std::vector<uint32_t>& offsets) {
  // calculate max bin of all features to select the int type in MultiValDenseBin
  int max_bin = 0;
  for (int i = 0; i < static_cast<int>(offsets.size()) - 1; ++i) {
    int feature_bin = offsets[i + 1] - offsets[i];
    if (feature_bin > max_bin) {
      max_bin = feature_bin;
    }
  }
  if (max_bin <= 256) {
    return new MultiValDenseBin<uint8_t>(num_data, num_bin, num_feature, offsets);
  } else if (max_bin <= 65536) {
    return new MultiValDenseBin<uint16_t>(num_data, num_bin, num_feature, offsets);
  } else {
    return new MultiValDenseBin<uint32_t>(num_data, num_bin, num_feature, offsets);
  }
}

MultiValBin* MultiValBin::CreateMultiValSparseBin(data_size_t num_data,
                                                  int num_bin,
                                                  double estimate_element_per_row) {
  size_t estimate_total_entries =
      static_cast<size_t>(estimate_element_per_row * 1.1 * num_data);
  if (estimate_total_entries <= std::numeric_limits<uint16_t>::max()) {
    if (num_bin <= 256) {
      return new MultiValSparseBin<uint16_t, uint8_t>(
          num_data, num_bin, estimate_element_per_row);
    } else if (num_bin <= 65536) {
      return new MultiValSparseBin<uint16_t, uint16_t>(
          num_data, num_bin, estimate_element_per_row);
    } else {
      return new MultiValSparseBin<uint16_t, uint32_t>(
          num_data, num_bin, estimate_element_per_row);
    }
  } else if (estimate_total_entries <= std::numeric_limits<uint32_t>::max()) {
    if (num_bin <= 256) {
      return new MultiValSparseBin<uint32_t, uint8_t>(
          num_data, num_bin, estimate_element_per_row);
    } else if (num_bin <= 65536) {
      return new MultiValSparseBin<uint32_t, uint16_t>(
          num_data, num_bin, estimate_element_per_row);
    } else {
      return new MultiValSparseBin<uint32_t, uint32_t>(
          num_data, num_bin, estimate_element_per_row);
    }
  } else {
    if (num_bin <= 256) {
      return new MultiValSparseBin<size_t, uint8_t>(
          num_data, num_bin, estimate_element_per_row);
    } else if (num_bin <= 65536) {
      return new MultiValSparseBin<size_t, uint16_t>(
          num_data, num_bin, estimate_element_per_row);
    } else {
      return new MultiValSparseBin<size_t, uint32_t>(
          num_data, num_bin, estimate_element_per_row);
    }
  }
}

template <>
const void* DenseBin<uint8_t, false>::GetColWiseData(
  uint8_t* bit_type,
  bool* is_sparse,
  std::vector<BinIterator*>* bin_iterator,
  const int /*num_threads*/) const {
  *is_sparse = false;
  *bit_type = 8;
  bin_iterator->clear();
  return reinterpret_cast<const void*>(data_.data());
}

template <>
const void* DenseBin<uint16_t, false>::GetColWiseData(
  uint8_t* bit_type,
  bool* is_sparse,
  std::vector<BinIterator*>* bin_iterator,
  const int /*num_threads*/) const {
  *is_sparse = false;
  *bit_type = 16;
  bin_iterator->clear();
  return reinterpret_cast<const void*>(data_.data());
}

template <>
const void* DenseBin<uint32_t, false>::GetColWiseData(
  uint8_t* bit_type,
  bool* is_sparse,
  std::vector<BinIterator*>* bin_iterator,
  const int /*num_threads*/) const {
  *is_sparse = false;
  *bit_type = 32;
  bin_iterator->clear();
  return reinterpret_cast<const void*>(data_.data());
}

template <>
const void* DenseBin<uint8_t, true>::GetColWiseData(
  uint8_t* bit_type,
  bool* is_sparse,
  std::vector<BinIterator*>* bin_iterator,
  const int /*num_threads*/) const {
  *is_sparse = false;
  *bit_type = 4;
  bin_iterator->clear();
  return reinterpret_cast<const void*>(data_.data());
}

template <>
const void* DenseBin<uint8_t, false>::GetColWiseData(
  uint8_t* bit_type,
  bool* is_sparse,
  BinIterator** bin_iterator) const {
  *is_sparse = false;
  *bit_type = 8;
  *bin_iterator = nullptr;
  return reinterpret_cast<const void*>(data_.data());
}

template <>
const void* DenseBin<uint16_t, false>::GetColWiseData(
  uint8_t* bit_type,
  bool* is_sparse,
  BinIterator** bin_iterator) const {
  *is_sparse = false;
  *bit_type = 16;
  *bin_iterator = nullptr;
  return reinterpret_cast<const void*>(data_.data());
}

template <>
const void* DenseBin<uint32_t, false>::GetColWiseData(
  uint8_t* bit_type,
  bool* is_sparse,
  BinIterator** bin_iterator) const {
  *is_sparse = false;
  *bit_type = 32;
  *bin_iterator = nullptr;
  return reinterpret_cast<const void*>(data_.data());
}

template <>
const void* DenseBin<uint8_t, true>::GetColWiseData(
  uint8_t* bit_type,
  bool* is_sparse,
  BinIterator** bin_iterator) const {
  *is_sparse = false;
  *bit_type = 4;
  *bin_iterator = nullptr;
  return reinterpret_cast<const void*>(data_.data());
}

template <>
const void* SparseBin<uint8_t>::GetColWiseData(
  uint8_t* bit_type,
  bool* is_sparse,
  std::vector<BinIterator*>* bin_iterator,
  const int num_threads) const {
  *is_sparse = true;
  *bit_type = 8;
  bin_iterator->clear();
  for (int thread_index = 0; thread_index < num_threads; ++thread_index) {
    bin_iterator->emplace_back(new SparseBinIterator<uint8_t>(this, 0));
  }
  return nullptr;
}

template <>
const void* SparseBin<uint16_t>::GetColWiseData(
  uint8_t* bit_type,
  bool* is_sparse,
  std::vector<BinIterator*>* bin_iterator,
  const int num_threads) const {
  *is_sparse = true;
  *bit_type = 16;
  bin_iterator->clear();
  for (int thread_index = 0; thread_index < num_threads; ++thread_index) {
    bin_iterator->emplace_back(new SparseBinIterator<uint16_t>(this, 0));
  }
  return nullptr;
}

template <>
const void* SparseBin<uint32_t>::GetColWiseData(
  uint8_t* bit_type,
  bool* is_sparse,
  std::vector<BinIterator*>* bin_iterator,
  const int num_threads) const {
  *is_sparse = true;
  *bit_type = 32;
  bin_iterator->clear();
  for (int thread_index = 0; thread_index < num_threads; ++thread_index) {
    bin_iterator->emplace_back(new SparseBinIterator<uint32_t>(this, 0));
  }
  return nullptr;
}

template <>
const void* SparseBin<uint8_t>::GetColWiseData(
  uint8_t* bit_type,
  bool* is_sparse,
  BinIterator** bin_iterator) const {
  *is_sparse = true;
  *bit_type = 8;
  *bin_iterator = new SparseBinIterator<uint8_t>(this, 0);
  return nullptr;
}

template <>
const void* SparseBin<uint16_t>::GetColWiseData(
  uint8_t* bit_type,
  bool* is_sparse,
  BinIterator** bin_iterator) const {
  *is_sparse = true;
  *bit_type = 16;
  *bin_iterator = new SparseBinIterator<uint16_t>(this, 0);
  return nullptr;
}

template <>
const void* SparseBin<uint32_t>::GetColWiseData(
  uint8_t* bit_type,
  bool* is_sparse,
  BinIterator** bin_iterator) const {
  *is_sparse = true;
  *bit_type = 32;
  *bin_iterator = new SparseBinIterator<uint32_t>(this, 0);
  return nullptr;
}

#ifdef USE_CUDA
template <>
const void* MultiValDenseBin<uint8_t>::GetRowWiseData(uint8_t* bit_type,
    size_t* total_size,
    bool* is_sparse,
    const void** out_data_ptr,
    uint8_t* data_ptr_bit_type) const {
  const uint8_t* to_return = data_.data();
  *bit_type = 8;
  *total_size = static_cast<size_t>(num_data_) * static_cast<size_t>(num_feature_);
  CHECK_EQ(*total_size, data_.size());
  *is_sparse = false;
  *out_data_ptr = nullptr;
  *data_ptr_bit_type = 0;
  return to_return;
}

template <>
const void* MultiValDenseBin<uint16_t>::GetRowWiseData(uint8_t* bit_type,
  size_t* total_size,
  bool* is_sparse,
  const void** out_data_ptr,
  uint8_t* data_ptr_bit_type) const {
  const uint16_t* data_ptr = data_.data();
  const uint8_t* to_return = reinterpret_cast<const uint8_t*>(data_ptr);
  *bit_type = 16;
  *total_size = static_cast<size_t>(num_data_) * static_cast<size_t>(num_feature_);
  CHECK_EQ(*total_size, data_.size());
  *is_sparse = false;
  *out_data_ptr = nullptr;
  *data_ptr_bit_type = 0;
  return to_return;
}

template <>
const void* MultiValDenseBin<uint32_t>::GetRowWiseData(uint8_t* bit_type,
  size_t* total_size,
  bool* is_sparse,
  const void** out_data_ptr,
  uint8_t* data_ptr_bit_type) const {
  const uint32_t* data_ptr = data_.data();
  const uint8_t* to_return = reinterpret_cast<const uint8_t*>(data_ptr);
  *bit_type = 32;
  *total_size = static_cast<size_t>(num_data_) * static_cast<size_t>(num_feature_);
  CHECK_EQ(*total_size, data_.size());
  *is_sparse = false;
  *out_data_ptr = nullptr;
  *data_ptr_bit_type = 0;
  return to_return;
}

template <>
const void* MultiValSparseBin<uint16_t, uint8_t>::GetRowWiseData(
  uint8_t* bit_type,
  size_t* total_size,
  bool* is_sparse,
  const void** out_data_ptr,
  uint8_t* data_ptr_bit_type) const {
  const uint8_t* to_return = data_.data();
  *bit_type = 8;
  *total_size = data_.size();
  *is_sparse = true;
  *out_data_ptr = reinterpret_cast<const uint8_t*>(row_ptr_.data());
  *data_ptr_bit_type = 16;
  return to_return;
}

template <>
const void* MultiValSparseBin<uint16_t, uint16_t>::GetRowWiseData(
  uint8_t* bit_type,
  size_t* total_size,
  bool* is_sparse,
  const void** out_data_ptr,
  uint8_t* data_ptr_bit_type) const {
  const uint8_t* to_return = reinterpret_cast<const uint8_t*>(data_.data());
  *bit_type = 16;
  *total_size = data_.size();
  *is_sparse = true;
  *out_data_ptr = reinterpret_cast<const uint8_t*>(row_ptr_.data());
  *data_ptr_bit_type = 16;
  return to_return;
}

template <>
const void* MultiValSparseBin<uint16_t, uint32_t>::GetRowWiseData(
  uint8_t* bit_type,
  size_t* total_size,
  bool* is_sparse,
  const void** out_data_ptr,
  uint8_t* data_ptr_bit_type) const {
  const uint8_t* to_return = reinterpret_cast<const uint8_t*>(data_.data());
  *bit_type = 32;
  *total_size = data_.size();
  *is_sparse = true;
  *out_data_ptr = reinterpret_cast<const uint8_t*>(row_ptr_.data());
  *data_ptr_bit_type = 16;
  return to_return;
}

template <>
const void* MultiValSparseBin<uint32_t, uint8_t>::GetRowWiseData(
  uint8_t* bit_type,
  size_t* total_size,
  bool* is_sparse,
  const void** out_data_ptr,
  uint8_t* data_ptr_bit_type) const {
  const uint8_t* to_return = data_.data();
  *bit_type = 8;
  *total_size = data_.size();
  *is_sparse = true;
  *out_data_ptr = reinterpret_cast<const uint8_t*>(row_ptr_.data());
  *data_ptr_bit_type = 32;
  return to_return;
}

template <>
const void* MultiValSparseBin<uint32_t, uint16_t>::GetRowWiseData(
  uint8_t* bit_type,
  size_t* total_size,
  bool* is_sparse,
  const void** out_data_ptr,
  uint8_t* data_ptr_bit_type) const {
  const uint8_t* to_return = reinterpret_cast<const uint8_t*>(data_.data());
  *bit_type = 16;
  *total_size = data_.size();
  *is_sparse = true;
  *out_data_ptr = reinterpret_cast<const uint8_t*>(row_ptr_.data());
  *data_ptr_bit_type = 32;
  return to_return;
}

template <>
const void* MultiValSparseBin<uint32_t, uint32_t>::GetRowWiseData(
  uint8_t* bit_type,
  size_t* total_size,
  bool* is_sparse,
  const void** out_data_ptr,
  uint8_t* data_ptr_bit_type) const {
  const uint8_t* to_return = reinterpret_cast<const uint8_t*>(data_.data());
  *bit_type = 32;
  *total_size = data_.size();
  *is_sparse = true;
  *out_data_ptr = reinterpret_cast<const uint8_t*>(row_ptr_.data());
  *data_ptr_bit_type = 32;
  return to_return;
}

template <>
const void* MultiValSparseBin<uint64_t, uint8_t>::GetRowWiseData(
  uint8_t* bit_type,
  size_t* total_size,
  bool* is_sparse,
  const void** out_data_ptr,
  uint8_t* data_ptr_bit_type) const {
  const uint8_t* to_return = data_.data();
  *bit_type = 8;
  *total_size = data_.size();
  *is_sparse = true;
  *out_data_ptr = reinterpret_cast<const uint8_t*>(row_ptr_.data());
  *data_ptr_bit_type = 64;
  return to_return;
}

template <>
const void* MultiValSparseBin<uint64_t, uint16_t>::GetRowWiseData(
  uint8_t* bit_type,
  size_t* total_size,
  bool* is_sparse,
  const void** out_data_ptr,
  uint8_t* data_ptr_bit_type) const {
  const uint8_t* to_return = reinterpret_cast<const uint8_t*>(data_.data());
  *bit_type = 16;
  *total_size = data_.size();
  *is_sparse = true;
  *out_data_ptr = reinterpret_cast<const uint8_t*>(row_ptr_.data());
  *data_ptr_bit_type = 64;
  return to_return;
}

template <>
const void* MultiValSparseBin<uint64_t, uint32_t>::GetRowWiseData(
  uint8_t* bit_type,
  size_t* total_size,
  bool* is_sparse,
  const void** out_data_ptr,
  uint8_t* data_ptr_bit_type) const {
  const uint8_t* to_return = reinterpret_cast<const uint8_t*>(data_.data());
  *bit_type = 32;
  *total_size = data_.size();
  *is_sparse = true;
  *out_data_ptr = reinterpret_cast<const uint8_t*>(row_ptr_.data());
  *data_ptr_bit_type = 64;
  return to_return;
}

#endif  // USE_CUDA

}  // namespace Falcata
