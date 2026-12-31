/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_INCLUDE_FALCATA_BIN_H_
#define FALCATA_INCLUDE_FALCATA_BIN_H_

#include <Falcata/meta.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/file_io.h>

#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <memory>
#include <string>
#include <functional>
#include <sstream>
#include <unordered_map>
#include <vector>

namespace Falcata {

enum BinType {
  NumericalBin,
  CategoricalBin
};

enum MissingType {
  None,
  Zero,
  NaN
};

typedef double hist_t;
typedef int32_t int_hist_t;
typedef uint64_t hist_cnt_t;
// check at compile time
static_assert(sizeof(hist_t) == sizeof(hist_cnt_t), "Histogram entry size is not correct");

const size_t kHistEntrySize = 2 * sizeof(hist_t);
const size_t kInt32HistEntrySize = 2 * sizeof(int_hist_t);
const size_t kInt16HistEntrySize = 2 * sizeof(int16_t);
const int kHistOffset = 2;
const double kSparseThreshold = 0.7;

#define GET_GRAD(hist, i) hist[(i) << 1]
#define GET_HESS(hist, i) hist[((i) << 1) + 1]

inline static void HistogramSumReducer(const char* src, char* dst, int type_size, comm_size_t len) {
  comm_size_t used_size = 0;
  const hist_t* p1;
  hist_t* p2;
  while (used_size < len) {
    // convert
    p1 = reinterpret_cast<const hist_t*>(src);
    p2 = reinterpret_cast<hist_t*>(dst);
    *p2 += *p1;
    src += type_size;
    dst += type_size;
    used_size += type_size;
  }
}

inline static void Int32HistogramSumReducer(const char* src, char* dst, int type_size, comm_size_t len) {
  const int64_t* src_ptr = reinterpret_cast<const int64_t*>(src);
  int64_t* dst_ptr = reinterpret_cast<int64_t*>(dst);
  const comm_size_t steps = (len + (type_size * 2) - 1) / (type_size * 2);
  #pragma omp parallel for schedule(static) num_threads(OMP_NUM_THREADS())
  for (comm_size_t i = 0; i < steps; ++i) {
    dst_ptr[i] += src_ptr[i];
  }
}

inline static void Int16HistogramSumReducer(const char* src, char* dst, int type_size, comm_size_t len) {
  const int32_t* src_ptr = reinterpret_cast<const int32_t*>(src);
  int32_t* dst_ptr = reinterpret_cast<int32_t*>(dst);
  const comm_size_t steps = (len + (type_size * 2) - 1) / (type_size * 2);
  #pragma omp parallel for schedule(static) num_threads(OMP_NUM_THREADS())
  for (comm_size_t i = 0; i < steps; ++i) {
    dst_ptr[i] += src_ptr[i];
  }
}

/*! \brief This class used to convert feature values into bin,
*          and store some meta information for bin*/
class BinMapper {
 public:
  BinMapper();
  BinMapper(const BinMapper& other);
  explicit BinMapper(const void* memory);
  ~BinMapper();

  bool CheckAlign(const BinMapper& other) const {
    if (num_bin_ != other.num_bin_) {
      return false;
    }
    if (missing_type_ != other.missing_type_) {
      return false;
    }
    // each kind fills only its own table below
    if (bin_type_ != other.bin_type_) {
      return false;
    }
    if (bin_type_ == BinType::NumericalBin) {
      for (int i = 0; i < num_bin_; ++i) {
        if (bin_upper_bound_[i] != other.bin_upper_bound_[i]) {
          return false;
        }
      }
    } else {
      for (int i = 0; i < num_bin_; i++) {
        if (bin_2_categorical_[i] != other.bin_2_categorical_[i]) {
          return false;
        }
      }
    }
    return true;
  }

  /*! \brief Get number of bins */
  inline int num_bin() const { return num_bin_; }

  /*! \brief Missing Type */
  inline MissingType missing_type() const { return missing_type_; }

  /*! \brief True if bin is trivial (contains only one bin) */
  inline bool is_trivial() const { return is_trivial_; }

  /*! \brief Sparsity of this bin ( num_zero_bins / num_data ) */
  inline double sparse_rate() const { return sparse_rate_; }

  /*!
  * \brief Save binary data to file
  * \param file File want to write
  */
  void SaveBinaryToFile(BinaryWriter* writer) const;

  /*!
  * \brief Mapping bin into feature value
  * \param bin
  * \return Feature value of this bin
  */
  inline double BinToValue(uint32_t bin) const {
    if (bin_type_ == BinType::NumericalBin) {
      return bin_upper_bound_[bin];
    } else {
      return bin_2_categorical_[bin];
    }
  }

  inline double min_val() const { return min_val_; }
  inline double max_val() const { return max_val_; }

  /*! \brief Finite midpoint representative value for numerical bin \p bin (NaN for the missing bin). */
  inline double BinRepresentativeValue(uint32_t bin) const {
    if (bin_type_ != BinType::NumericalBin || num_bin_ <= 0) {
      return BinToValue(bin);
    }
    const int valid_nb = (missing_type_ == MissingType::NaN) ? (num_bin_ - 1) : num_bin_;
    if (static_cast<int>(bin) >= valid_nb) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    if (valid_nb <= 1) {
      return min_val_;
    }
    const double lo = (bin == 0) ? min_val_ : bin_upper_bound_[bin - 1];
    const double raw_hi = bin_upper_bound_[bin];
    const double hi = std::isfinite(raw_hi) ? raw_hi : max_val_;
    const double flo = std::isfinite(lo) ? lo : min_val_;
    return 0.5 * (flo + hi);
  }

  /*! \brief Numerical bin upper bounds (empty for categorical bins) */
  inline const std::vector<double>& bin_upper_bound() const {
    return bin_upper_bound_;
  }

  /*!
  * \brief Maximum categorical value
  * \return Maximum categorical value for categorical features, 0 for numerical features
  */
  inline int MaxCatValue() const {
    if (bin_2_categorical_.size() == 0) {
      return 0;
    }
    int max_cat_value = bin_2_categorical_[0];
    for (size_t i = 1; i < bin_2_categorical_.size(); ++i) {
      if (bin_2_categorical_[i] > max_cat_value) {
        max_cat_value = bin_2_categorical_[i];
      }
    }
    return max_cat_value;
  }

  /*!
  * \brief Get sizes in byte of this object
  */
  size_t SizesInByte() const;

  /*!
  * \brief Mapping feature value into bin
  * \param value
  * \return bin for this feature value
  */
  inline uint32_t ValueToBin(double value) const;

  /*!
  * \brief Get the default bin when value is 0
  * \return default bin
  */
  inline uint32_t GetDefaultBin() const {
    return default_bin_;
  }

  inline uint32_t GetMostFreqBin() const {
    return most_freq_bin_;
  }

  /*!
  * \brief Construct feature value to bin mapper according feature values
  * \param values (Sampled) values of this feature, Note: not include zero. Left unchanged.
  * \param num_values number of values.
  * \param total_sample_cnt number of total sample count, equal with values.size() + num_zeros
  * \param max_bin The maximal number of bin
  * \param min_data_in_bin min number of data in one bin
  * \param min_split_data
  * \param pre_filter
  * \param bin_type Type of this bin
  * \param use_missing True to enable missing value handle
  * \param zero_as_missing True to use zero as missing value
  * \param forced_upper_bounds Vector of split points that must be used (if this has size less than max_bin, remaining splits are found by the algorithm)
  * \param tail_bin_fraction Fraction of ``max_bin`` reserved for the bottom/top 2% tails (0.0 disables)
  */
  void FindBin(const double* values, int num_values, size_t total_sample_cnt, int max_bin, int min_data_in_bin, int min_split_data, bool pre_filter, BinType bin_type,
               bool use_missing, bool zero_as_missing, const std::vector<double>& forced_upper_bounds,
               double tail_bin_fraction = 0.0, int max_cat_bins = 0);

  /*!
  * \brief Serializing this object to buffer
  * \param buffer The destination
  */
  void CopyTo(char* buffer) const;

  /*!
  * \brief Deserializing this object from buffer
  * \param buffer The source
  */
  void CopyFrom(const char* buffer);

  /*!
  * \brief Deserializing this object from an untrusted buffer of known size
  * \param buffer The source
  * \param size Bytes available at buffer
  * \return Bytes consumed; a truncated or inconsistent mapper is a Log::Fatal
  */
  size_t CopyFrom(const char* buffer, size_t size);

  /*! \brief Serialized size of a mapper with this many bins of this type */
  static size_t SizesInByteFor(int num_bin, BinType bin_type);

  /*!
  * \brief Get bin types
  */
  inline BinType bin_type() const { return bin_type_; }

  /*!
  * \brief Initialize a numerical BinMapper directly from known sub-byte (1-bit or 2-bit)
  *        value bounds and counts without materializing float arrays on the host.
  */
  void InitSubByteNumerical(const std::vector<double>& upper_bounds,
                            double min_val, double max_val,
                            uint32_t default_bin, uint32_t most_freq_bin,
                            MissingType missing_type, double sparse_rate,
                            bool is_trivial) {
    bin_type_ = BinType::NumericalBin;
    bin_upper_bound_ = upper_bounds;
    num_bin_ = static_cast<int>(upper_bounds.size());
    min_val_ = min_val;
    max_val_ = max_val;
    default_bin_ = default_bin;
    most_freq_bin_ = most_freq_bin;
    missing_type_ = missing_type;
    sparse_rate_ = sparse_rate;
    is_trivial_ = is_trivial;
    categorical_2_bin_.clear();
    bin_2_categorical_.clear();
  }

  /*!
  * \brief Get bin info
  */
  inline std::string bin_info_string() const {
    if (bin_type_ == BinType::CategoricalBin) {
      return Common::Join(bin_2_categorical_, ":");
    } else {
      std::stringstream str_buf;
      str_buf << std::setprecision(std::numeric_limits<double>::digits10 + 2);
      str_buf << '[' << min_val_ << ':' << max_val_ << ']';
      return str_buf.str();
    }
  }

 private:
  /*! \brief Number of bins */
  int num_bin_ = 1;
  MissingType missing_type_ = MissingType::None;
  /*! \brief Store upper bound for each bin */
  std::vector<double> bin_upper_bound_;
  /*! \brief True if this feature is trivial */
  bool is_trivial_ = true;
  /*! \brief Sparse rate of this bins( num_bin0/num_data ) */
  double sparse_rate_ = 1.0;
  /*! \brief Type of this bin */
  BinType bin_type_ = BinType::NumericalBin;
  /*! \brief Mapper from categorical to bin */
  std::unordered_map<int, unsigned int> categorical_2_bin_;
  /*! \brief Mapper from bin to categorical */
  std::vector<int> bin_2_categorical_;
  /*! \brief minimal feature value */
  double min_val_ = 0.0;
  /*! \brief maximum feature value */
  double max_val_ = 0.0;
  /*! \brief bin value of feature value 0 */
  uint32_t default_bin_ = 0;
  /*! \brief Most frequent bin. Serialized for every feature, a trivial one included (the
   *         distributed bin finding gathers them all), so it must always hold a valid bin */
  uint32_t most_freq_bin_ = 0;
};

/*! \brief Iterator for one bin column */
class BinIterator {
 public:
  /*!
  * \brief Get bin data on specific row index
  * \param idx Index of this data
  * \return Bin data
  */
  virtual uint32_t Get(data_size_t idx) = 0;
  virtual uint32_t RawGet(data_size_t idx) = 0;
  virtual void Reset(data_size_t idx) = 0;
  /*!
   * \brief Extract all non-zero (non-default) entries as strictly ascending row indices and raw bin values
   *        in O(nnz) without materializing a dense num_data-length buffer.
   */
  virtual bool ExtractSparseEntries(std::vector<uint32_t>* /*out_rows*/,
                                    std::vector<uint32_t>* /*out_vals*/) const {
    return false;
  }
  virtual ~BinIterator() = default;
};

/*!
* \brief Interface for bin data. This class will store bin data for one feature.
*        unlike OrderedBin, this class will store data by original order.
*        Note that it may cause cache misses when construct histogram,
*        but it doesn't need to re-order operation, So it will be faster than OrderedBin for dense feature
*/
class Bin {
 public:
  /*! \brief virtual destructor */
  virtual ~Bin() {}
  /*!
  * \brief Initialize for pushing.  By default, no action needed.
  * \param num_thread The number of external threads that will be calling the push APIs
  * \param omp_max_threads The maximum number of OpenMP threads to allocate for
  */
  virtual void InitStreaming(uint32_t /*num_thread*/, int32_t /*omp_max_threads*/) { }
  /*!
  * \brief Make room for pushes from thread ids [0, num_thread) (single-threaded, before a parallel push)
  * \param num_thread Number of pushing threads
  */
  virtual void ReservePushThreads(int /*num_thread*/) { }
  /*!
  * \brief Push one record
  * \param tid Thread id
  * \param idx Index of record
  * \param value bin value of record
  */
  virtual void Push(int tid, data_size_t idx, uint32_t value) = 0;

  /*! \brief Sentinel for pre-encoded bins that must not be pushed (most frequent bin) */
  static constexpr uint32_t kSkipBin = std::numeric_limits<uint32_t>::max();

  /*!
  * \brief Push a block of pre-encoded bins for consecutive records, skipping ``kSkipBin`` entries.
  *        Values must already be encoded exactly as FeatureGroup::PushData would push them.
  * \param tid Thread id
  * \param start_idx Index of the first record
  * \param count Number of records
  * \param bins Encoded bin values of the records
  */
  virtual void PushBlock(int tid, data_size_t start_idx, data_size_t count, const uint32_t* bins) {
    for (data_size_t i = 0; i < count; ++i) {
      if (bins[i] != kSkipBin) {
        Push(tid, start_idx + i, bins[i]);
      }
    }
  }

  /*!
  * \brief Push a block of pre-encoded bins at explicit record indices, skipping ``kSkipBin`` entries.
  *        Values must already be encoded exactly as FeatureGroup::PushData would push them.
  * \param tid Thread id
  * \param count Number of records
  * \param indices Record indices
  * \param bins Encoded bin values of the records
  */
  virtual void PushIndexedBlock(int tid, data_size_t count,
                                const data_size_t* indices, const uint32_t* bins) {
    for (data_size_t i = 0; i < count; ++i) {
      if (bins[i] != kSkipBin) {
        Push(tid, indices[i], bins[i]);
      }
    }
  }

  virtual void CopySubrow(const Bin* full_bin, const data_size_t* used_indices, data_size_t num_used_indices) = 0;
  /*!
  * \brief Get bin iterator of this bin for specific feature
  * \param min_bin min_bin of current used feature
  * \param max_bin max_bin of current used feature
  * \param most_freq_bin
  * \return Iterator of this bin
  */
  virtual BinIterator* GetIterator(uint32_t min_bin, uint32_t max_bin, uint32_t most_freq_bin) const = 0;

  /*!
  * \brief Save binary data to file
  * \param file File want to write
  */
  virtual void SaveBinaryToFile(BinaryWriter* writer) const = 0;

  /*!
  * \brief Load from memory
  * \param memory
  * \param local_used_indices
  */
  virtual void LoadFromMemory(const void* memory,
    const std::vector<data_size_t>& local_used_indices) = 0;

  /*!
  * \brief Bytes the serialized form at `memory` occupies, for a bin saved with
  *        `num_all_data` rows; Log::Fatal if that is more than `available`.
  *        Checked before LoadFromMemory reads an untrusted buffer.
  */
  virtual size_t SerializedSize(const void* memory, size_t available, data_size_t num_all_data) const = 0;

  /*! \brief Largest bin value stored (0 when empty); checks a loaded bin fits its histogram */
  virtual uint32_t MaxStoredBin() const = 0;

  /*!
  * \brief Get sizes in byte of this object
  */
  virtual size_t SizesInByte() const = 0;

  /*! \brief Number of all data */
  virtual data_size_t num_data() const = 0;

  /*! \brief Get data pointer */
  virtual void* get_data() = 0;

  virtual void ReSize(data_size_t num_data) = 0;

  /*!
  * \brief Construct histogram of this feature,
  *        Note: We use ordered_gradients and ordered_hessians to improve cache hit chance
  *        The naive solution is using gradients[data_indices[i]] for data_indices[i] to get gradients,
           which is not cache friendly, since the access of memory is not continuous.
  *        ordered_gradients and ordered_hessians are preprocessed, and they are re-ordered by data_indices.
  *        Ordered_gradients[i] is aligned with data_indices[i]'s gradients (same for ordered_hessians).
  * \param data_indices Used data indices in current leaf
  * \param start start index in data_indices
  * \param end end index in data_indices
  * \param ordered_gradients Pointer to gradients, the data_indices[i]-th data's gradient is ordered_gradients[i]
  * \param ordered_hessians Pointer to hessians, the data_indices[i]-th data's hessian is ordered_hessians[i]
  * \param out Output Result
  */
  virtual void ConstructHistogram(
    const data_size_t* data_indices, data_size_t start, data_size_t end,
    const score_t* ordered_gradients, const score_t* ordered_hessians,
    hist_t* out) const = 0;

  virtual void ConstructHistogram(data_size_t start, data_size_t end,
    const score_t* ordered_gradients, const score_t* ordered_hessians,
    hist_t* out) const = 0;

  virtual void ConstructHistogramInt8(
    const data_size_t* data_indices, data_size_t start, data_size_t end,
    const score_t* ordered_gradients, const score_t* ordered_hessians,
    hist_t* out) const = 0;

  virtual void ConstructHistogramInt8(data_size_t start, data_size_t end,
    const score_t* ordered_gradients, const score_t* ordered_hessians,
    hist_t* out) const = 0;

  virtual void ConstructHistogramInt16(
    const data_size_t* data_indices, data_size_t start, data_size_t end,
    const score_t* ordered_gradients, const score_t* ordered_hessians,
    hist_t* out) const = 0;

  virtual void ConstructHistogramInt16(data_size_t start, data_size_t end,
    const score_t* ordered_gradients, const score_t* ordered_hessians,
    hist_t* out) const = 0;

  virtual void ConstructHistogramInt32(
    const data_size_t* data_indices, data_size_t start, data_size_t end,
    const score_t* ordered_gradients, const score_t* ordered_hessians,
    hist_t* out) const = 0;

  virtual void ConstructHistogramInt32(data_size_t start, data_size_t end,
    const score_t* ordered_gradients, const score_t* ordered_hessians,
    hist_t* out) const = 0;

  /*!
  * \brief Construct histogram of this feature,
  *        Note: We use ordered_gradients and ordered_hessians to improve cache hit chance
  *        The naive solution is using gradients[data_indices[i]] for data_indices[i] to get gradients,
  which is not cache friendly, since the access of memory is not continuous.
  *        ordered_gradients and ordered_hessians are preprocessed, and they are re-ordered by data_indices.
  *        Ordered_gradients[i] is aligned with data_indices[i]'s gradients (same for ordered_hessians).
  * \param data_indices Used data indices in current leaf
  * \param start start index in data_indices
  * \param end end index in data_indices
  * \param ordered_gradients Pointer to gradients, the data_indices[i]-th data's gradient is ordered_gradients[i]
  * \param out Output Result
  */
  virtual void ConstructHistogram(const data_size_t* data_indices, data_size_t start, data_size_t end,
                                  const score_t* ordered_gradients, hist_t* out) const = 0;

  virtual void ConstructHistogram(data_size_t start, data_size_t end,
                                  const score_t* ordered_gradients, hist_t* out) const = 0;

  /*!
   * \brief Optional fast path for constant-hessian histograms that accumulates
   *        counts as exact IEEE-754 doubles (exact for all int32 counts <= 2^53)
   *        alongside gradient sums using packed SIMD. Requires \p out to be
   *        zero-initialized. Returns true if handled.
   */
  virtual bool ConstructHistogramDoubleCount(
      const data_size_t* /*data_indices*/, data_size_t /*start*/,
      data_size_t /*end*/, const score_t* /*ordered_gradients*/,
      hist_t* /*out*/) const {
    return false;
  }

  virtual bool ConstructHistogramDoubleCount(
      data_size_t /*start*/, data_size_t /*end*/,
      const score_t* /*ordered_gradients*/, hist_t* /*out*/) const {
    return false;
  }

  virtual void ConstructHistogramInt8(const data_size_t* data_indices, data_size_t start, data_size_t end,
                                       const score_t* ordered_gradients, hist_t* out) const = 0;

  virtual void ConstructHistogramInt8(data_size_t start, data_size_t end,
                                       const score_t* ordered_gradients, hist_t* out) const = 0;

  virtual void ConstructHistogramInt16(const data_size_t* data_indices, data_size_t start, data_size_t end,
                                       const score_t* ordered_gradients, hist_t* out) const = 0;

  virtual void ConstructHistogramInt16(data_size_t start, data_size_t end,
                                       const score_t* ordered_gradients, hist_t* out) const = 0;

  virtual void ConstructHistogramInt32(const data_size_t* data_indices, data_size_t start, data_size_t end,
                                       const score_t* ordered_gradients, hist_t* out) const = 0;

  virtual void ConstructHistogramInt32(data_size_t start, data_size_t end,
                                       const score_t* ordered_gradients, hist_t* out) const = 0;

  // Precondition: lte_indices and gt_indices must be disjoint buffers each holding at least cnt elements
  // (branchless dense split may speculatively store at the current tail of both buffers, always < cnt).
  virtual data_size_t Split(uint32_t min_bin, uint32_t max_bin,
                            uint32_t default_bin, uint32_t most_freq_bin,
                            MissingType missing_type, bool default_left,
                            uint32_t threshold, const data_size_t* data_indices,
                            data_size_t cnt,
                            data_size_t* lte_indices,
                            data_size_t* gt_indices) const = 0;

  virtual data_size_t SplitCategorical(
      uint32_t min_bin, uint32_t max_bin, uint32_t most_freq_bin,
      const uint32_t* threshold, int num_threshold,
      const data_size_t* data_indices, data_size_t cnt,
      data_size_t* lte_indices, data_size_t* gt_indices) const = 0;

  virtual data_size_t Split(uint32_t max_bin, uint32_t default_bin,
                            uint32_t most_freq_bin, MissingType missing_type,
                            bool default_left, uint32_t threshold,
                            const data_size_t* data_indices, data_size_t cnt,
                            data_size_t* lte_indices,
                            data_size_t* gt_indices) const = 0;

  virtual data_size_t SplitCategorical(
      uint32_t max_bin, uint32_t most_freq_bin, const uint32_t* threshold,
      int num_threshold, const data_size_t* data_indices, data_size_t cnt,
      data_size_t* lte_indices, data_size_t* gt_indices) const = 0;

  /*!
  * \brief After pushed all feature data, call this could have better refactor for bin data
  */
  virtual void FinishLoad() = 0;

  /*!
  * \brief Notify the bin that its raw storage (``get_data()``) was filled
  *        directly with final values (e.g. by device-side binning), so any
  *        pending merge state of the incremental Push protocol can be dropped.
  */
  virtual void SetLoadedFromRawData() {}

  /*!
  * \brief Zero the bin's raw storage (and any 4-bit odd-nibble staging buffer)
  *        so incremental Push can replay cleanly into an already-allocated bin.
  */
  virtual void ZeroData() {}

  /*!
  * \brief Create object for bin data of one feature, used for dense feature
  * \param num_data Total number of data
  * \param num_bin Number of bin
  * \param zero_init If false, skips zero-initializing the bin buffer and the 4-bit
  *        odd-nibble staging buffer; caller must overwrite all entries before reading
  *        (e.g. LoadFromMemory or CopySubrow).
  * \return The bin data object
  */
  static Bin* CreateDenseBin(data_size_t num_data, int num_bin, bool zero_init = true);

  /*!
  * \brief Create a dense bin that packs each value into 1 or 2 bits
  * \param num_data Total number of data
  * \param bits Bits per value, 1 or 2
  * \param zero_init Whether to fill it with zeros
  */
  static Bin* CreateSubByteDenseBin(data_size_t num_data, int bits, bool zero_init = true);

  /*!
  * \brief Create object for bin data of one feature, used for sparse feature
  * \param num_data Total number of data
  * \param num_bin Number of bin
  * \return The bin data object
  */
  static Bin* CreateSparseBin(data_size_t num_data, int num_bin);

  /*!
  * \brief Deep copy the bin
  */
  virtual Bin* Clone() = 0;

  virtual const void* GetColWiseData(uint8_t* bit_type, bool* is_sparse, std::vector<BinIterator*>* bin_iterator, const int num_threads) const = 0;

  virtual const void* GetColWiseData(uint8_t* bit_type, bool* is_sparse, BinIterator** bin_iterator) const = 0;

  /*!
  * \brief Read-only access to raw contiguous storage for DenseBin (bit_type = 1, 2, 4, 8, 16, or 32).
  *        Returns nullptr for non-dense (e.g. SparseBin) implementations.
  */
  virtual const void* DenseData(uint8_t* /*bit_type*/) const { return nullptr; }

  /*!
  * \brief Visit every (row, raw_bin) entry where raw_bin != 0 in ascending row order.
  *        Stops early and returns false if \p fn returns false; returns true otherwise.
  */
  virtual bool ForEachNonZero(
      data_size_t num_data,
      const std::function<bool(data_size_t, uint32_t)>& fn) const {
    uint8_t bit_type = 0;
    if (const void* raw = DenseData(&bit_type); raw != nullptr) {
      if (bit_type == 1) {
        const uint8_t* ptr = reinterpret_cast<const uint8_t*>(raw);
        for (data_size_t r = 0; r < num_data; ++r) {
          const uint32_t v = (ptr[r >> 3] >> (r & 7)) & 0x1u;
          if (v != 0u && !fn(r, v)) {
            return false;
          }
        }
        return true;
      } else if (bit_type == 2) {
        const uint8_t* ptr = reinterpret_cast<const uint8_t*>(raw);
        for (data_size_t r = 0; r < num_data; ++r) {
          const uint32_t v = (ptr[r >> 2] >> ((r & 3) << 1)) & 0x3u;
          if (v != 0u && !fn(r, v)) {
            return false;
          }
        }
        return true;
      } else if (bit_type == 4) {
        const uint8_t* ptr = reinterpret_cast<const uint8_t*>(raw);
        for (data_size_t r = 0; r < num_data; ++r) {
          const uint32_t v = (ptr[r >> 1] >> ((r & 1) << 2)) & 0xfu;
          if (v != 0u && !fn(r, v)) {
            return false;
          }
        }
        return true;
      } else if (bit_type == 8) {
        const uint8_t* ptr = reinterpret_cast<const uint8_t*>(raw);
        for (data_size_t r = 0; r < num_data; ++r) {
          if (ptr[r] != 0u && !fn(r, ptr[r])) {
            return false;
          }
        }
        return true;
      } else if (bit_type == 16) {
        const uint16_t* ptr = reinterpret_cast<const uint16_t*>(raw);
        for (data_size_t r = 0; r < num_data; ++r) {
          if (ptr[r] != 0u && !fn(r, ptr[r])) {
            return false;
          }
        }
        return true;
      } else if (bit_type == 32) {
        const uint32_t* ptr = reinterpret_cast<const uint32_t*>(raw);
        for (data_size_t r = 0; r < num_data; ++r) {
          if (ptr[r] != 0u && !fn(r, ptr[r])) {
            return false;
          }
        }
        return true;
      }
    }
    std::unique_ptr<BinIterator> it(GetIterator(0u, 0u, 0u));
    it->Reset(0);
    for (data_size_t r = 0; r < num_data; ++r) {
      const uint32_t v = it->RawGet(r);
      if (v != 0u && !fn(r, v)) {
        return false;
      }
    }
    return true;
  }
};


class MultiValBin {
 public:
  virtual ~MultiValBin() {}

  virtual data_size_t num_data() const = 0;

  virtual int32_t num_bin() const = 0;

  virtual double num_element_per_row() const = 0;

  virtual const std::vector<uint32_t>& offsets() const = 0;

  virtual void PushOneRow(int tid, data_size_t idx, const std::vector<uint32_t>& values) = 0;

  /*!
  * \brief Before FinishLoad: the number of entries pushed so far, and whether the bin can store
  *        them. A sparse bin picks its row index type from an estimated entry count; when the
  *        estimate was too low it returns false, and the caller rebuilds with the exact count.
  */
  virtual bool PushedEntriesFit(uint64_t* num_entries) const {
    *num_entries = 0;
    return true;
  }

  virtual void CopySubrow(const MultiValBin* full_bin,
                          const data_size_t* used_indices,
                          data_size_t num_used_indices) = 0;

  virtual MultiValBin* CreateLike(data_size_t num_data, int num_bin,
                                  int num_feature,
                                  double estimate_element_per_row,
                                  const std::vector<uint32_t>& offsets) const = 0;

  virtual void CopySubcol(const MultiValBin* full_bin,
                          const std::vector<int>& used_feature_index,
                          const std::vector<uint32_t>& lower,
                          const std::vector<uint32_t>& upper,
                          const std::vector<uint32_t>& delta) = 0;

  virtual void ReSize(data_size_t num_data, int num_bin, int num_feature,
                      double estimate_element_per_row, const std::vector<uint32_t>& offsets) = 0;

  virtual void CopySubrowAndSubcol(
      const MultiValBin* full_bin, const data_size_t* used_indices,
      data_size_t num_used_indices, const std::vector<int>& used_feature_index,
      const std::vector<uint32_t>& lower, const std::vector<uint32_t>& upper,
      const std::vector<uint32_t>& delta) = 0;

  virtual void ConstructHistogram(const data_size_t* data_indices,
                                  data_size_t start, data_size_t end,
                                  const score_t* gradients,
                                  const score_t* hessians,
                                  hist_t* out) const = 0;

  virtual void ConstructHistogram(data_size_t start, data_size_t end,
                                  const score_t* gradients,
                                  const score_t* hessians,
                                  hist_t* out) const = 0;

  virtual void ConstructHistogramOrdered(const data_size_t* data_indices,
                                         data_size_t start, data_size_t end,
                                         const score_t* ordered_gradients,
                                         const score_t* ordered_hessians,
                                         hist_t* out) const = 0;

  virtual void ConstructHistogramInt32(const data_size_t* data_indices,
                                       data_size_t start, data_size_t end,
                                       const score_t* gradients,
                                       const score_t* hessians,
                                       hist_t* out) const = 0;

  virtual void ConstructHistogramInt32(data_size_t start, data_size_t end,
                                       const score_t* gradients,
                                       const score_t* hessians,
                                       hist_t* out) const = 0;

  virtual void ConstructHistogramOrderedInt32(const data_size_t* data_indices,
                                              data_size_t start, data_size_t end,
                                              const score_t* ordered_gradients,
                                              const score_t* ordered_hessians,
                                              hist_t* out) const = 0;

  virtual void ConstructHistogramInt16(const data_size_t* data_indices,
                                       data_size_t start, data_size_t end,
                                       const score_t* gradients,
                                       const score_t* hessians,
                                       hist_t* out) const = 0;

  virtual void ConstructHistogramInt16(data_size_t start, data_size_t end,
                                       const score_t* gradients,
                                       const score_t* hessians,
                                       hist_t* out) const = 0;

  virtual void ConstructHistogramOrderedInt16(const data_size_t* data_indices,
                                              data_size_t start, data_size_t end,
                                              const score_t* ordered_gradients,
                                              const score_t* ordered_hessians,
                                              hist_t* out) const = 0;

  virtual void ConstructHistogramInt8(const data_size_t* data_indices,
                                      data_size_t start, data_size_t end,
                                      const score_t* gradients,
                                      const score_t* hessians,
                                      hist_t* out) const = 0;

  virtual void ConstructHistogramInt8(data_size_t start, data_size_t end,
                                      const score_t* gradients,
                                      const score_t* hessians,
                                      hist_t* out) const = 0;

  virtual void ConstructHistogramOrderedInt8(const data_size_t* data_indices,
                                             data_size_t start, data_size_t end,
                                             const score_t* ordered_gradients,
                                             const score_t* ordered_hessians,
                                             hist_t* out) const = 0;

  virtual void FinishLoad() = 0;

  virtual bool IsSparse() = 0;

  static MultiValBin* CreateMultiValBin(data_size_t num_data, int num_bin,
                                        int num_feature, double sparse_rate, const std::vector<uint32_t>& offsets,
                                        double sparse_threshold = multi_val_bin_sparse_threshold);

  static MultiValBin* CreateMultiValDenseBin(data_size_t num_data, int num_bin,
                                             int num_feature, const std::vector<uint32_t>& offsets);

  static MultiValBin* CreateMultiValSparseBin(data_size_t num_data, int num_bin, double estimate_element_per_row);

  static constexpr double multi_val_bin_sparse_threshold = 0.25f;

  virtual MultiValBin* Clone() = 0;

  #ifdef USE_CUDA
  virtual const void* GetRowWiseData(uint8_t* bit_type,
    size_t* total_size,
    bool* is_sparse,
    const void** out_data_ptr,
    uint8_t* data_ptr_bit_type) const = 0;
  #endif  // USE_CUDA
};

inline uint32_t BinMapper::ValueToBin(double value) const {
  if (std::isnan(value)) {
    if (bin_type_ == BinType::CategoricalBin) {
      return 0;
    } else if (missing_type_ == MissingType::NaN) {
      return num_bin_ - 1;
    } else {
      value = 0.0f;
    }
  }
  if (bin_type_ == BinType::NumericalBin) {
    // binary search to find bin
    int l = 0;
    int r = num_bin_ - 1;
    if (missing_type_ == MissingType::NaN) {
      r -= 1;
    }
    while (l < r) {
      int m = (r + l - 1) / 2;
      if (value <= bin_upper_bound_[m]) {
        r = m;
      } else {
        l = m + 1;
      }
    }
    return l;
  } else {
    // convert negative value to NaN bin. Test the double before the cast:
    // casting +-inf or a value outside int's range to int is undefined.
    // value > -1.0 keeps the old truncation semantics ((-1, 0) -> category 0),
    // and a value >= 2^31 cannot be a category key, so it is unseen (bin 0)
    if (!(value > -1.0) || value >= 2147483648.0) {
      return 0;
    }
    int int_value = static_cast<int>(value);
    const auto it = categorical_2_bin_.find(int_value);
    if (it != categorical_2_bin_.end()) {
      return it->second;
    } else {
      return 0;
    }
  }
}

}  // namespace Falcata

#endif   // FALCATA_INCLUDE_FALCATA_BIN_H_
