/*!
 * Copyright (c) 2017-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2017-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_INCLUDE_FALCATA_FEATURE_GROUP_H_
#define FALCATA_INCLUDE_FALCATA_FEATURE_GROUP_H_

#include <Falcata/bin.h>
#include <Falcata/meta.h>
#include <Falcata/utils/bounded_reader.h>
#include <Falcata/utils/openmp_wrapper.h>
#include <Falcata/utils/random.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace Falcata {

class Dataset;
class DatasetLoader;
struct TrainingShareStates;
class MultiValBinWrapper;
/*! \brief Using to store data and providing some operations on one feature
 * group*/
class FeatureGroup {
 public:
  friend Dataset;
  friend DatasetLoader;
  friend TrainingShareStates;
  friend MultiValBinWrapper;
  /*!
  * \brief Constructor
  * \param num_feature number of features of this group
  * \param bin_mappers Bin mapper for features
  * \param num_data Total number of data
  * \param is_enable_sparse True if enable sparse feature
  */
  FeatureGroup(int num_feature, int8_t is_multi_val,
    std::vector<std::unique_ptr<BinMapper>>* bin_mappers,
    data_size_t num_data, int group_id,
    bool stage_efb_verify = false,
    bool is_enable_sparse = true,
    bool defer_efb_stage_for_gpu = false) :
    num_feature_(num_feature), is_multi_val_(is_multi_val > 0), is_sparse_(false),
    efb_stage_separate_(stage_efb_verify && !defer_efb_stage_for_gpu && is_multi_val <= 0 && num_feature > 1),
    efb_verify_pending_(stage_efb_verify && defer_efb_stage_for_gpu && is_multi_val <= 0 && num_feature > 1) {
    CHECK_EQ(static_cast<int>(bin_mappers->size()), num_feature);
    auto& ref_bin_mappers = *bin_mappers;
    double sum_sparse_rate = 0.0f;
    for (int i = 0; i < num_feature_; ++i) {
      bin_mappers_.emplace_back(ref_bin_mappers[i].release());
      sum_sparse_rate += bin_mappers_.back()->sparse_rate();
    }
    sum_sparse_rate /= num_feature_;
    int offset = 1;
    is_dense_multi_val_ = false;
    if (sum_sparse_rate < MultiValBin::multi_val_bin_sparse_threshold && is_multi_val_) {
      // use dense multi val bin
      offset = 0;
      is_dense_multi_val_ = true;
    }
    // use bin at zero to store most_freq_bin only when not using dense multi val bin
    num_total_bin_ = offset;
    // however, we should force to leave one bin, if dense multi val bin is the first bin
    // and its first feature has most freq bin > 0
    if (group_id == 0 && num_feature_ > 0 && is_dense_multi_val_ &&
      bin_mappers_[0]->GetMostFreqBin() > 0) {
      num_total_bin_ = 1;
    }
    bin_offsets_.emplace_back(num_total_bin_);
    for (int i = 0; i < num_feature_; ++i) {
      auto num_bin = bin_mappers_[i]->num_bin();
      if (bin_mappers_[i]->GetMostFreqBin() == 0) {
        num_bin -= offset;
      }
      num_total_bin_ += num_bin;
      bin_offsets_.emplace_back(num_total_bin_);
    }
    if (efb_stage_separate_) {
      // Stage each sub-feature in its own Bin during push so out-of-sample rows
      // where two bundled features are both off their most frequent bin never
      // overwrite one another. FinalizeStagedEFBBundle verifies all rows and
      // either packs into bin_data_ or splits colliding features out (#634).
      AllocateSubFeatureBins(num_data, true, is_enable_sparse);
    } else {
      CreateBinData(num_data, is_multi_val_, true, false);
    }
  }

  // Construct a finalized 1-feature single-value group adopting an already-loaded
  // sub-feature Bin (e.g. a feature ejected during out-of-sample EFB verification).
  FeatureGroup(std::unique_ptr<BinMapper> bin_mapper, std::unique_ptr<Bin> bin_data)
      : num_feature_(1),
        is_multi_val_(false),
        is_dense_multi_val_(false),
        is_sparse_(false),
        efb_stage_separate_(false) {
    uint8_t bit_type = 0;
    is_sparse_ = (bin_data->DenseData(&bit_type) == nullptr);
    num_total_bin_ = 1;
    bin_offsets_.emplace_back(num_total_bin_);
    int num_bin = bin_mapper->num_bin();
    if (bin_mapper->GetMostFreqBin() == 0) {
      num_bin -= 1;
    }
    num_total_bin_ += num_bin;
    bin_offsets_.emplace_back(num_total_bin_);
    bin_mappers_.emplace_back(std::move(bin_mapper));
    bin_data_ = std::move(bin_data);
  }

  FeatureGroup(const FeatureGroup& other, int num_data, bool zero_init = true) {
    CHECK(!other.efb_stage_separate_);
    CHECK(!other.efb_verify_pending_);
    num_feature_ = other.num_feature_;
    is_multi_val_ = other.is_multi_val_;
    is_dense_multi_val_ = other.is_dense_multi_val_;
    is_sparse_ = other.is_sparse_;
    efb_stage_separate_ = false;
    efb_verify_pending_ = false;
    num_total_bin_ = other.num_total_bin_;
    bin_offsets_ = other.bin_offsets_;

    bin_mappers_.reserve(other.bin_mappers_.size());
    for (auto& bin_mapper : other.bin_mappers_) {
      bin_mappers_.emplace_back(new BinMapper(*bin_mapper));
    }
    CreateBinData(num_data, is_multi_val_, !is_sparse_, is_sparse_, zero_init);
    // CopySubrow copies between bins of one width, and packed input is stored in 1 or 2 bits
    auto match_sub_byte = [num_data, zero_init](const Bin* source, std::unique_ptr<Bin>* bin) {
      uint8_t bits = 0;
      if (source != nullptr && source->DenseData(&bits) != nullptr && (bits == 1 || bits == 2)) {
        uint8_t own_bits = 0;
        if ((*bin)->DenseData(&own_bits) == nullptr || own_bits != bits) {
          bin->reset(Bin::CreateSubByteDenseBin(num_data, bits, zero_init));
        }
      }
    };
    if (is_multi_val_) {
      for (int i = 0; i < num_feature_; ++i) {
        match_sub_byte(other.multi_bin_data_[i].get(), &multi_bin_data_[i]);
      }
    } else {
      match_sub_byte(other.bin_data_.get(), &bin_data_);
    }
  }

  FeatureGroup(std::vector<std::unique_ptr<BinMapper>>* bin_mappers,
    data_size_t num_data, bool force_dense = false) : num_feature_(1), is_multi_val_(false), efb_stage_separate_(false) {
    CHECK_EQ(static_cast<int>(bin_mappers->size()), 1);
    // use bin at zero to store default_bin
    num_total_bin_ = 1;
    is_dense_multi_val_ = false;
    bin_offsets_.emplace_back(num_total_bin_);
    auto& ref_bin_mappers = *bin_mappers;
    for (int i = 0; i < num_feature_; ++i) {
      bin_mappers_.emplace_back(ref_bin_mappers[i].release());
      auto num_bin = bin_mappers_[i]->num_bin();
      if (bin_mappers_[i]->GetMostFreqBin() == 0) {
        num_bin -= 1;
      }
      num_total_bin_ += num_bin;
      bin_offsets_.emplace_back(num_total_bin_);
    }
    CreateBinData(num_data, false, force_dense, false);
  }

  /*!
   * \brief Constructor from memory when data is present
   * \param memory Pointer of memory
   * \param num_all_data Number of global data
   * \param local_used_indices Local used indices, empty means using all data
   * \param group_id Id of group
   */
  FeatureGroup(const void* memory,
               size_t memory_size,
               data_size_t num_all_data,
               const std::vector<data_size_t>& local_used_indices,
               int group_id) {
    // Load the definition schema first
    const char* memory_ptr = LoadDefinitionFromMemory(memory, memory_size, group_id);
    const size_t data_size = memory_size - static_cast<size_t>(memory_ptr - reinterpret_cast<const char*>(memory));

    // Allocate memory for the data (LoadFromMemory immediately overwrites every entry)
    data_size_t num_data = num_all_data;
    if (!local_used_indices.empty()) {
      num_data = static_cast<data_size_t>(local_used_indices.size());
    }
    AllocateBins(num_data, /*zero_init=*/false);

    // Now load the actual data. The bins were sized from num_all_data, so
    // the group must hold at least that much bin data for the copy below.
    if (is_multi_val_) {
      // Pre-scan per-subfeature byte spans sequentially so every bounds check
      // runs identically before loading (potentially in parallel).
      std::vector<const char*> bin_ptrs(static_cast<size_t>(num_feature_));
      size_t remaining = data_size;
      for (int i = 0; i < num_feature_; ++i) {
        const size_t used = (i == 0)
            ? RequireBinBytes(multi_bin_data_[i].get(), memory_ptr, num_all_data,
                              local_used_indices, remaining)
            : multi_bin_data_[i]->SerializedSize(memory_ptr, remaining, num_all_data);
        bin_ptrs[static_cast<size_t>(i)] = memory_ptr;
        memory_ptr += used;
        remaining -= used;
      }

#ifdef _OPENMP
      const int num_threads = OMP_NUM_THREADS();
      constexpr size_t kMinInnerParallelBytes = 256 * 1024;
      if (!omp_in_parallel() && num_threads > 1 && num_feature_ > 1 &&
          data_size >= kMinInnerParallelBytes) {
        std::atomic<int> first_err_idx(std::numeric_limits<int>::max());
        std::mutex err_mutex;
        std::exception_ptr first_err;
        #pragma omp parallel for num_threads(num_threads) schedule(dynamic, 1)
        for (int i = 0; i < num_feature_; ++i) {
          if (i >= first_err_idx.load(std::memory_order_relaxed)) {
            continue;
          }
          try {
            multi_bin_data_[i]->LoadFromMemory(bin_ptrs[static_cast<size_t>(i)], local_used_indices);
            const uint32_t limit = static_cast<uint32_t>(bin_mappers_[i]->num_bin()) +
                                   (bin_mappers_[i]->GetMostFreqBin() == 0 ? 0 : 1);
            if (multi_bin_data_[i]->MaxStoredBin() >= limit) {
              Log::Fatal("Binary dataset is corrupt: feature group %d stores a bin beyond its %u bins",
                         group_id, limit);
            }
          } catch (...) {
            std::lock_guard<std::mutex> lock(err_mutex);
            if (i < first_err_idx.load(std::memory_order_relaxed)) {
              first_err_idx.store(i, std::memory_order_relaxed);
              first_err = std::current_exception();
            }
          }
        }
        if (first_err != nullptr) {
          std::rethrow_exception(first_err);
        }
        return;  // CheckLoadedBins already validated every sub-feature above
      }
#endif  // _OPENMP

      for (int i = 0; i < num_feature_; ++i) {
        multi_bin_data_[i]->LoadFromMemory(bin_ptrs[static_cast<size_t>(i)], local_used_indices);
      }
    } else {
      RequireBinBytes(bin_data_.get(), memory_ptr, num_all_data, local_used_indices, data_size);
      bin_data_->LoadFromMemory(memory_ptr, local_used_indices);
    }
    CheckLoadedBins(group_id);
  }

  /*!
   * \brief After loading untrusted bin data: every stored bin must index the
   *        histogram it feeds, or training reads past it.
   */
  void CheckLoadedBins(int group_id) const {
    if (is_multi_val_) {
      for (int i = 0; i < num_feature_; ++i) {
        const uint32_t limit = static_cast<uint32_t>(bin_mappers_[i]->num_bin()) +
                               (bin_mappers_[i]->GetMostFreqBin() == 0 ? 0 : 1);
        if (multi_bin_data_[i]->MaxStoredBin() >= limit) {
          Log::Fatal("Binary dataset is corrupt: feature group %d stores a bin beyond its %u bins", group_id, limit);
        }
      }
    } else if (bin_data_->MaxStoredBin() >= static_cast<uint32_t>(num_total_bin_)) {
      Log::Fatal("Binary dataset is corrupt: feature group %d stores a bin beyond its %d bins", group_id,
                 num_total_bin_);
    }
  }

  /*! \brief Check the dataset header's view of this group matches what was loaded. */
  void CheckAgainstHeader(int group_id, int feature_cnt, uint64_t bin_cnt) const {
    if (num_feature_ != feature_cnt || static_cast<uint64_t>(num_total_bin_) != bin_cnt) {
      Log::Fatal("Binary dataset is corrupt: group %d holds %d features and %d bins, the header says %d and %llu",
                 group_id, num_feature_, num_total_bin_, feature_cnt,
                 static_cast<unsigned long long>(bin_cnt));  // NOLINT(runtime/int): %llu format
    }
  }

  /*!
   * \brief Constructor from definition in memory (without data)
   * \param memory Pointer of memory
   * \param num_data Number of data
   * \param group_id Id of group
   */
  FeatureGroup(const void* memory, size_t memory_size, data_size_t num_data, int group_id) {
    LoadDefinitionFromMemory(memory, memory_size, group_id);
    AllocateBins(num_data);
  }

  /*! \brief Destructor */
  ~FeatureGroup() {}

  /*!
   * \brief Load the overall definition of the feature group from binary serialized data
   * \param memory Pointer of memory
   * \param group_id Id of group
   */
  const char* LoadDefinitionFromMemory(const void* memory, size_t memory_size, int group_id) {
    BoundedReader reader(reinterpret_cast<const char*>(memory), memory_size, "Serialized feature group");
    // get is_sparse
    is_multi_val_ = reader.ReadAlignedBool();
    is_dense_multi_val_ = reader.ReadAlignedBool();
    is_sparse_ = reader.ReadAlignedBool();
    num_feature_ = reader.ReadAligned<int>();
    if (num_feature_ < 1) {
      Log::Fatal("Binary dataset is corrupt: feature group %d has %d features", group_id, num_feature_);
    }

    // get bin mapper(s)
    bin_mappers_.clear();
    for (int i = 0; i < num_feature_; ++i) {
      bin_mappers_.emplace_back(new BinMapper());
      reader.Take(bin_mappers_[i]->CopyFrom(reader.pos(), reader.Remaining()));
    }
    const char* memory_ptr = reader.pos();

    bin_offsets_.clear();
    int offset = 1;
    if (is_dense_multi_val_) {
      offset = 0;
    }
    // use bin at zero to store most_freq_bin only when not using dense multi val bin
    num_total_bin_ = offset;
    // however, we should force to leave one bin, if dense multi val bin is the first bin
    // and its first feature has most freq bin > 0
    if (group_id == 0 && num_feature_ > 0 && is_dense_multi_val_ &&
      bin_mappers_[0]->GetMostFreqBin() > 0) {
      num_total_bin_ = 1;
    }
    bin_offsets_.emplace_back(num_total_bin_);
    for (int i = 0; i < num_feature_; ++i) {
      auto num_bin = bin_mappers_[i]->num_bin();
      if (bin_mappers_[i]->GetMostFreqBin() == 0) {
        num_bin -= offset;
      }
      num_total_bin_ += num_bin;
      bin_offsets_.emplace_back(num_total_bin_);
    }

    return memory_ptr;
  }

  /*!
   * \brief Fail cleanly unless `available` bytes hold the serialized data of
   *        `bin`. A dense bin is a fixed-size copy of num_all_data rows; a
   *        sparse one starts with its value count, which must fit as well.
   */
  static size_t RequireBinBytes(const Bin* bin, const char* memory, data_size_t num_all_data,
                                const std::vector<data_size_t>& local_used_indices,
                                size_t available) {
    for (const data_size_t idx : local_used_indices) {
      if (idx < 0 || idx >= num_all_data) {
        Log::Fatal("Used row index %d is outside the %d rows of the binary dataset", idx, num_all_data);
      }
    }
    return bin->SerializedSize(memory, available, num_all_data);
  }

  /*!
   * \brief Allocate the bins
   * \param num_data Number of data
   */
  inline void AllocateBins(data_size_t num_data, bool zero_init = true) {
    if (is_multi_val_) {
      for (int i = 0; i < num_feature_; ++i) {
        int addi = bin_mappers_[i]->GetMostFreqBin() == 0 ? 0 : 1;
        if (bin_mappers_[i]->sparse_rate() >= kSparseThreshold) {
          multi_bin_data_.emplace_back(Bin::CreateSparseBin(num_data, bin_mappers_[i]->num_bin() + addi));
        } else {
          multi_bin_data_.emplace_back(Bin::CreateDenseBin(num_data, bin_mappers_[i]->num_bin() + addi, zero_init));
        }
      }
    } else {
      if (is_sparse_) {
        bin_data_.reset(Bin::CreateSparseBin(num_data, num_total_bin_));
      } else {
        bin_data_.reset(Bin::CreateDenseBin(num_data, num_total_bin_, zero_init));
      }
    }
  }

  inline bool UseMultiBinForPush() const { return is_multi_val_ || efb_stage_separate_; }

  inline bool efb_stage_separate() const { return efb_stage_separate_; }

  inline bool efb_verify_pending() const { return efb_verify_pending_; }

  inline void ClearPendingEFBVerify() { efb_verify_pending_ = false; }

  /*!
   * \brief Switch an optimistically GPU-verified bundle into host-staged EFB
   *        mode (drops bin_data_ and allocates temporary per-subfeature bins).
   */
  inline void ConvertPendingEFBToStaged(data_size_t num_data,
                                        bool is_enable_sparse,
                                        int num_push_threads) {
    CHECK(efb_verify_pending_);
    CHECK(!is_multi_val_);
    bin_data_.reset();
    efb_verify_pending_ = false;
    efb_stage_separate_ = true;
    AllocateSubFeatureBins(num_data, true, is_enable_sparse);
    ReservePushThreads(num_push_threads);
  }

  inline void ZeroBinDataForReplay() {
    if (bin_data_ != nullptr) {
      bin_data_->ZeroData();
    }
  }

  /*!
  * \brief Initialize for pushing in a streaming fashion.  By default, no action needed.
  * \param num_thread The number of external threads that will be calling the push APIs
  * \param omp_max_threads The maximum number of OpenMP threads to allocate for
  */
  void ReservePushThreads(int num_thread) {
    if (UseMultiBinForPush()) {
      for (int i = 0; i < num_feature_; ++i) {
        multi_bin_data_[i]->ReservePushThreads(num_thread);
      }
    } else {
      bin_data_->ReservePushThreads(num_thread);
    }
  }

  void InitStreaming(int32_t num_thread, int32_t omp_max_threads) {
    if (UseMultiBinForPush()) {
      for (int i = 0; i < num_feature_; ++i) {
        multi_bin_data_[i]->InitStreaming(num_thread, omp_max_threads);
      }
    } else {
      bin_data_->InitStreaming(num_thread, omp_max_threads);
    }
  }

  /*!
   * \brief Push one record, will auto convert to bin and push to bin data
   * \param tid Thread id
   * \param sub_feature_idx Index of the subfeature
   * \param line_idx Index of record
   * \param value feature value of record
   */
  inline void PushData(int tid, int sub_feature_idx, data_size_t line_idx, double value) {
    uint32_t bin = bin_mappers_[sub_feature_idx]->ValueToBin(value);
    if (bin == bin_mappers_[sub_feature_idx]->GetMostFreqBin()) {
      return;
    }
    if (bin_mappers_[sub_feature_idx]->GetMostFreqBin() == 0) {
      bin -= 1;
    }
    if (UseMultiBinForPush()) {
      multi_bin_data_[sub_feature_idx]->Push(tid, line_idx, bin + 1);
    } else {
      bin += bin_offsets_[sub_feature_idx];
      bin_data_->Push(tid, line_idx, bin);
    }
  }

  /*!
   * \brief Encode a BinMapper::ValueToBin result of the subfeature the way PushData
   *        would push it, or ``Bin::kSkipBin`` if it would not be pushed. Together
   *        with PushTargetBin this lets callers push precomputed bins in blocks;
   *        must stay in sync with PushData.
   * \param sub_feature_idx Index of the subfeature
   * \param bin bin value of record
   */
  inline uint32_t EncodeBinForPush(int sub_feature_idx, uint32_t bin) const {
    if (bin == bin_mappers_[sub_feature_idx]->GetMostFreqBin()) {
      return Bin::kSkipBin;
    }
    if (bin_mappers_[sub_feature_idx]->GetMostFreqBin() == 0) {
      bin -= 1;
    }
    if (UseMultiBinForPush()) {
      return bin + 1;
    }
    return bin + bin_offsets_[sub_feature_idx];
  }

  /*! \brief The Bin that PushData writes the subfeature's records into */
  inline Bin* PushTargetBin(int sub_feature_idx) {
    return UseMultiBinForPush() ? multi_bin_data_[sub_feature_idx].get() : bin_data_.get();
  }

  void ReSize(int num_data) {
    if (!UseMultiBinForPush()) {
      bin_data_->ReSize(num_data);
    } else {
      for (int i = 0; i < num_feature_; ++i) {
        multi_bin_data_[i]->ReSize(num_data);
      }
    }
  }

  inline void CopySubrow(const FeatureGroup* full_feature, const data_size_t* used_indices, data_size_t num_used_indices) {
    if (!is_multi_val_) {
      bin_data_->CopySubrow(full_feature->bin_data_.get(), used_indices, num_used_indices);
    } else {
      for (int i = 0; i < num_feature_; ++i) {
        multi_bin_data_[i]->CopySubrow(full_feature->multi_bin_data_[i].get(), used_indices, num_used_indices);
      }
    }
  }

  inline void CopySubrowByCol(const FeatureGroup* full_feature, const data_size_t* used_indices, data_size_t num_used_indices, int fidx) {
    if (!is_multi_val_) {
      bin_data_->CopySubrow(full_feature->bin_data_.get(), used_indices, num_used_indices);
    } else {
      multi_bin_data_[fidx]->CopySubrow(full_feature->multi_bin_data_[fidx].get(), used_indices, num_used_indices);
    }
  }

  void AddFeaturesFrom(const FeatureGroup* other, int group_id) {
    CHECK(is_multi_val_);
    CHECK(other->is_multi_val_);
    // every time when new features are added, we need to reconsider sparse or dense
    double sum_sparse_rate = 0.0f;
    for (int i = 0; i < num_feature_; ++i) {
      sum_sparse_rate += bin_mappers_[i]->sparse_rate();
    }
    for (int i = 0; i < other->num_feature_; ++i) {
      sum_sparse_rate += other->bin_mappers_[i]->sparse_rate();
    }
    sum_sparse_rate /= (num_feature_ + other->num_feature_);
    int offset = 1;
    is_dense_multi_val_ = false;
    if (sum_sparse_rate < MultiValBin::multi_val_bin_sparse_threshold && is_multi_val_) {
      // use dense multi val bin
      offset = 0;
      is_dense_multi_val_ = true;
    }
    bin_offsets_.clear();
    num_total_bin_ = offset;
    // however, we should force to leave one bin, if dense multi val bin is the first bin
    // and its first feature has most freq bin > 0
    if (group_id == 0 && num_feature_ > 0 && is_dense_multi_val_ &&
      bin_mappers_[0]->GetMostFreqBin() > 0) {
      num_total_bin_ = 1;
    }
    bin_offsets_.emplace_back(num_total_bin_);
    for (int i = 0; i < num_feature_; ++i) {
      auto num_bin = bin_mappers_[i]->num_bin();
      if (bin_mappers_[i]->GetMostFreqBin() == 0) {
        num_bin -= offset;
      }
      num_total_bin_ += num_bin;
      bin_offsets_.emplace_back(num_total_bin_);
    }
    for (int i = 0; i < other->num_feature_; ++i) {
      const auto& other_bin_mapper = other->bin_mappers_[i];
      bin_mappers_.emplace_back(new BinMapper(*other_bin_mapper));
      auto num_bin = other_bin_mapper->num_bin();
      if (other_bin_mapper->GetMostFreqBin() == 0) {
        num_bin -= offset;
      }
      num_total_bin_ += num_bin;
      bin_offsets_.emplace_back(num_total_bin_);
      multi_bin_data_.emplace_back(other->multi_bin_data_[i]->Clone());
    }
    num_feature_ += other->num_feature_;
  }

  inline BinIterator* SubFeatureIterator(int sub_feature) {
    uint32_t most_freq_bin = bin_mappers_[sub_feature]->GetMostFreqBin();
    if (!is_multi_val_) {
      uint32_t min_bin = bin_offsets_[sub_feature];
      uint32_t max_bin = bin_offsets_[sub_feature + 1] - 1;
      return bin_data_->GetIterator(min_bin, max_bin, most_freq_bin);
    } else {
      int addi = bin_mappers_[sub_feature]->GetMostFreqBin() == 0 ? 0 : 1;
      uint32_t min_bin = 1;
      uint32_t max_bin = bin_mappers_[sub_feature]->num_bin() - 1 + addi;
      return multi_bin_data_[sub_feature]->GetIterator(min_bin, max_bin,
                                                       most_freq_bin);
    }
  }

  /*!
   * \brief Visit every (row, bin) entry of sub_feature where bin != most_freq_bin
   *        in ascending row order without scanning omitted entries on sparse bins.
   */
  inline bool ForEachSubFeatureNonDefault(
      int sub_feature,
      data_size_t num_data,
      uint32_t* out_most_freq_bin,
      const std::function<bool(data_size_t, uint32_t)>& fn) const {
    const uint32_t most_freq_bin = bin_mappers_[sub_feature]->GetMostFreqBin();
    if (out_most_freq_bin != nullptr) {
      *out_most_freq_bin = most_freq_bin;
    }
    const uint32_t offset = (most_freq_bin == 0) ? 1u : 0u;
    const uint32_t min_bin = feature_min_bin(sub_feature);
    const uint32_t max_bin = feature_max_bin(sub_feature);
    const Bin* bin = is_multi_val_ ? multi_bin_data_[sub_feature].get() : bin_data_.get();
    if (bin == nullptr) {
      return false;
    }
    auto emit = [&](data_size_t row, uint32_t raw) -> bool {
      if (raw >= min_bin && raw <= max_bin) {
        const uint32_t decoded = raw - min_bin + offset;
        if (decoded != most_freq_bin) {
          return fn(row, decoded);
        }
      }
      return true;
    };
    uint8_t bit_type = 0;
    if (const void* raw_ptr = bin->DenseData(&bit_type); raw_ptr != nullptr) {
      if (bit_type == 1) {
        const uint8_t* ptr = reinterpret_cast<const uint8_t*>(raw_ptr);
        for (data_size_t r = 0; r < num_data; ++r) {
          if (!emit(r, (ptr[r >> 3] >> (r & 7)) & 0x1u)) return false;
        }
        return true;
      } else if (bit_type == 2) {
        const uint8_t* ptr = reinterpret_cast<const uint8_t*>(raw_ptr);
        for (data_size_t r = 0; r < num_data; ++r) {
          if (!emit(r, (ptr[r >> 2] >> ((r & 3) << 1)) & 0x3u)) return false;
        }
        return true;
      } else if (bit_type == 4) {
        const uint8_t* ptr = reinterpret_cast<const uint8_t*>(raw_ptr);
        for (data_size_t r = 0; r < num_data; ++r) {
          if (!emit(r, (ptr[r >> 1] >> ((r & 1) << 2)) & 0xfu)) return false;
        }
        return true;
      } else if (bit_type == 8) {
        const uint8_t* ptr = reinterpret_cast<const uint8_t*>(raw_ptr);
        for (data_size_t r = 0; r < num_data; ++r) {
          if (!emit(r, ptr[r])) return false;
        }
        return true;
      } else if (bit_type == 16) {
        const uint16_t* ptr = reinterpret_cast<const uint16_t*>(raw_ptr);
        for (data_size_t r = 0; r < num_data; ++r) {
          if (!emit(r, ptr[r])) return false;
        }
        return true;
      } else if (bit_type == 32) {
        const uint32_t* ptr = reinterpret_cast<const uint32_t*>(raw_ptr);
        for (data_size_t r = 0; r < num_data; ++r) {
          if (!emit(r, ptr[r])) return false;
        }
        return true;
      }
    }
    return bin->ForEachNonZero(num_data, emit);
  }

  inline void FinishLoad() {
    if (UseMultiBinForPush()) {
      OMP_INIT_EX();
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(guided)
      for (int i = 0; i < num_feature_; ++i) {
        OMP_LOOP_EX_BEGIN();
        multi_bin_data_[i]->FinishLoad();
        OMP_LOOP_EX_END();
      }
      OMP_THROW_EX();
    } else {
      bin_data_->FinishLoad();
    }
  }

  /*!
   * \brief Verify a staged single-value EFB bundle across all \p num_data rows.
   *
   * Sub-features with zero collisions are packed into a single-value bin_data_
   * (bit-identical to un-staged bundling); any sub-feature that collides with an
   * earlier kept sub-feature on some out-of-sample row is ejected into its own
   * 1-feature FeatureGroup reusing its already-built Bin.
   */
  void FinalizeStagedEFBBundle(
      data_size_t num_data,
      bool force_dense_output,
      std::vector<std::unique_ptr<FeatureGroup>>* ejected_groups,
      std::vector<int>* kept_sub_indices,
      std::vector<int>* ejected_sub_indices) {
    CHECK(efb_stage_separate_);
    CHECK(!is_multi_val_);
    CHECK_EQ(static_cast<int>(multi_bin_data_.size()), num_feature_);
    kept_sub_indices->clear();
    ejected_sub_indices->clear();
    ejected_groups->clear();

    const size_t num_words = (static_cast<size_t>(std::max<data_size_t>(0, num_data)) + 63) / 64;
    std::vector<uint64_t> occupied(num_words, 0);

    // Sub-feature 0 always anchors the bundle.
    kept_sub_indices->push_back(0);
    VisitNonZeroFast(
        multi_bin_data_[0].get(), num_data, [&occupied](data_size_t r, uint32_t) {
          occupied[static_cast<size_t>(r) >> 6] |= (uint64_t{1} << (r & 63));
          return true;
        });

    for (int sub = 1; sub < num_feature_; ++sub) {
      const bool no_collision = VisitNonZeroFast(
          multi_bin_data_[sub].get(), num_data, [&occupied](data_size_t r, uint32_t) {
            return (occupied[static_cast<size_t>(r) >> 6] & (uint64_t{1} << (r & 63))) == 0u;
          });
      if (!no_collision) {
        ejected_sub_indices->push_back(sub);
      } else {
        kept_sub_indices->push_back(sub);
        VisitNonZeroFast(
            multi_bin_data_[sub].get(), num_data, [&occupied](data_size_t r, uint32_t) {
              occupied[static_cast<size_t>(r) >> 6] |= (uint64_t{1} << (r & 63));
              return true;
            });
      }
    }

    auto maybe_materialize_dense = [num_data, force_dense_output](
        const BinMapper* mapper, std::unique_ptr<Bin> bin) -> std::unique_ptr<Bin> {
      uint8_t bt = 0;
      if (!force_dense_output || bin->DenseData(&bt) != nullptr) {
        return bin;
      }
      const int total_bin = 1 + mapper->num_bin() - (mapper->GetMostFreqBin() == 0 ? 1 : 0);
      std::unique_ptr<Bin> dense(Bin::CreateDenseBin(num_data, total_bin, true));
      ScatterBinToDense(bin.get(), num_data, 1u, dense.get());
      dense->SetLoadedFromRawData();
      return dense;
    };

    // Eject colliding sub-features into 1-feature groups reusing their Bins directly
    // (or materializing dense storage on CUDA when temporary staging used SparseBin).
    for (int ej : *ejected_sub_indices) {
      std::unique_ptr<BinMapper> ej_mapper = std::move(bin_mappers_[ej]);
      std::unique_ptr<Bin> ej_bin =
          maybe_materialize_dense(ej_mapper.get(), std::move(multi_bin_data_[ej]));
      ejected_groups->emplace_back(
          new FeatureGroup(std::move(ej_mapper), std::move(ej_bin)));
    }

    if (kept_sub_indices->size() == 1) {
      const int k0 = (*kept_sub_indices)[0];
      std::unique_ptr<BinMapper> m0 = std::move(bin_mappers_[k0]);
      std::unique_ptr<Bin> b0 =
          maybe_materialize_dense(m0.get(), std::move(multi_bin_data_[k0]));
      bin_mappers_.clear();
      bin_mappers_.emplace_back(std::move(m0));
      num_feature_ = 1;
      uint8_t bit_type = 0;
      is_sparse_ = (b0->DenseData(&bit_type) == nullptr);
      num_total_bin_ = 1 + bin_mappers_[0]->num_bin() - (bin_mappers_[0]->GetMostFreqBin() == 0 ? 1 : 0);
      bin_offsets_.assign({1u, static_cast<uint32_t>(num_total_bin_)});
      bin_data_ = std::move(b0);
      multi_bin_data_.clear();
      efb_stage_separate_ = false;
      return;
    }

    // Compact kept sub-features and pack into a single-value DenseBin.
    std::vector<std::unique_ptr<BinMapper>> kept_mappers;
    std::vector<std::unique_ptr<Bin>> kept_bins;
    kept_mappers.reserve(kept_sub_indices->size());
    kept_bins.reserve(kept_sub_indices->size());
    bin_offsets_.clear();
    num_total_bin_ = 1;
    bin_offsets_.emplace_back(static_cast<uint32_t>(num_total_bin_));
    for (int sub : *kept_sub_indices) {
      int nb = bin_mappers_[sub]->num_bin();
      if (bin_mappers_[sub]->GetMostFreqBin() == 0) {
        nb -= 1;
      }
      num_total_bin_ += nb;
      bin_offsets_.emplace_back(static_cast<uint32_t>(num_total_bin_));
      kept_mappers.emplace_back(std::move(bin_mappers_[sub]));
      kept_bins.emplace_back(std::move(multi_bin_data_[sub]));
    }
    bin_mappers_ = std::move(kept_mappers);
    multi_bin_data_ = std::move(kept_bins);
    num_feature_ = static_cast<int>(bin_mappers_.size());
    is_sparse_ = false;
    bin_data_.reset(Bin::CreateDenseBin(num_data, num_total_bin_, true));
    uint8_t dst_bit_type = 0;
    const bool direct_dense = (bin_data_->DenseData(&dst_bit_type) != nullptr);
    if (direct_dense) {
      bool scattered = false;
#ifdef _OPENMP
      const int nthreads = OMP_NUM_THREADS();
      if (!omp_in_parallel() && nthreads > 1 && dst_bit_type >= 8 && num_feature_ >= 4) {
        // Kept sub-features are proven disjoint across all rows; for >= 8-bit
        // storage each row owns an independent byte/word so scattering in
        // parallel across sub-features is race-free.
        #pragma omp parallel for num_threads(nthreads) schedule(dynamic)
        for (int sub = 0; sub < num_feature_; ++sub) {
          ScatterBinToDense(multi_bin_data_[sub].get(), num_data, bin_offsets_[sub], bin_data_.get());
        }
        scattered = true;
      }
#endif  // _OPENMP
      if (!scattered) {
        for (int sub = 0; sub < num_feature_; ++sub) {
          ScatterBinToDense(multi_bin_data_[sub].get(), num_data, bin_offsets_[sub], bin_data_.get());
        }
      }
      bin_data_->SetLoadedFromRawData();
    } else {
      bin_data_->ReservePushThreads(1);
      for (int sub = 0; sub < num_feature_; ++sub) {
        const uint32_t offset = bin_offsets_[sub];
        multi_bin_data_[sub]->ForEachNonZero(
            num_data, [this, offset](data_size_t r, uint32_t v) {
              bin_data_->Push(0, r, (v - 1u) + offset);
              return true;
            });
      }
      bin_data_->FinishLoad();
    }
    multi_bin_data_.clear();
    efb_stage_separate_ = false;
  }

  inline BinIterator* FeatureGroupIterator() {
    if (is_multi_val_) {
      return nullptr;
    }
    uint32_t min_bin = bin_offsets_[0];
    uint32_t max_bin = bin_offsets_.back() - 1;
    uint32_t most_freq_bin = 0;
    return bin_data_->GetIterator(min_bin, max_bin, most_freq_bin);
  }

  inline size_t FeatureGroupSizesInByte() {
    return bin_data_->SizesInByte();
  }

  inline void* FeatureGroupData() {
    if (is_multi_val_) {
      return nullptr;
    }
    return bin_data_->get_data();
  }

  inline data_size_t Split(int sub_feature, const uint32_t* threshold,
                           int num_threshold, bool default_left,
                           const data_size_t* data_indices, data_size_t cnt,
                           data_size_t* lte_indices,
                           data_size_t* gt_indices) const {
    uint32_t default_bin = bin_mappers_[sub_feature]->GetDefaultBin();
    uint32_t most_freq_bin = bin_mappers_[sub_feature]->GetMostFreqBin();
    if (!is_multi_val_) {
      uint32_t min_bin = bin_offsets_[sub_feature];
      uint32_t max_bin = bin_offsets_[sub_feature + 1] - 1;
      if (bin_mappers_[sub_feature]->bin_type() == BinType::NumericalBin) {
        auto missing_type = bin_mappers_[sub_feature]->missing_type();
        if (num_feature_ == 1) {
          return bin_data_->Split(max_bin, default_bin, most_freq_bin,
                                  missing_type, default_left, *threshold,
                                  data_indices, cnt, lte_indices, gt_indices);
        } else {
          return bin_data_->Split(min_bin, max_bin, default_bin, most_freq_bin,
                                  missing_type, default_left, *threshold,
                                  data_indices, cnt, lte_indices, gt_indices);
        }
      } else {
        if (num_feature_ == 1) {
          return bin_data_->SplitCategorical(max_bin, most_freq_bin, threshold,
                                             num_threshold, data_indices, cnt,
                                             lte_indices, gt_indices);
        } else {
          return bin_data_->SplitCategorical(
              min_bin, max_bin, most_freq_bin, threshold, num_threshold,
              data_indices, cnt, lte_indices, gt_indices);
        }
      }
    } else {
      int addi = bin_mappers_[sub_feature]->GetMostFreqBin() == 0 ? 0 : 1;
      uint32_t max_bin = bin_mappers_[sub_feature]->num_bin() - 1 + addi;
      if (bin_mappers_[sub_feature]->bin_type() == BinType::NumericalBin) {
        auto missing_type = bin_mappers_[sub_feature]->missing_type();
        return multi_bin_data_[sub_feature]->Split(
            max_bin, default_bin, most_freq_bin, missing_type, default_left,
            *threshold, data_indices, cnt, lte_indices, gt_indices);
      } else {
        return multi_bin_data_[sub_feature]->SplitCategorical(
            max_bin, most_freq_bin, threshold, num_threshold, data_indices, cnt,
            lte_indices, gt_indices);
      }
    }
  }

  /*!
   * \brief From bin to feature value
   * \param bin
   * \return FeatureGroup value of this bin
   */
  inline double BinToValue(int sub_feature_idx, uint32_t bin) const {
    return bin_mappers_[sub_feature_idx]->BinToValue(bin);
  }

  /*!
   * \brief Write to binary stream
   * \param writer Writer
   * \param include_data Whether to write data (true) or just header information (false)
   */
  void SerializeToBinary(BinaryWriter* writer, bool include_data = true) const {
    writer->AlignedWrite(&is_multi_val_, sizeof(is_multi_val_));
    writer->AlignedWrite(&is_dense_multi_val_, sizeof(is_dense_multi_val_));
    writer->AlignedWrite(&is_sparse_, sizeof(is_sparse_));
    writer->AlignedWrite(&num_feature_, sizeof(num_feature_));
    for (int i = 0; i < num_feature_; ++i) {
      bin_mappers_[i]->SaveBinaryToFile(writer);
    }

    if (include_data) {
      if (is_multi_val_) {
        for (int i = 0; i < num_feature_; ++i) {
          multi_bin_data_[i]->SaveBinaryToFile(writer);
        }
      } else {
        bin_data_->SaveBinaryToFile(writer);
      }
    }
  }

  /*!
   * \brief Get sizes in byte of this object
   */
  size_t SizesInByte(bool include_data = true) const {
    size_t ret = VirtualFileWriter::AlignedSize(sizeof(is_multi_val_)) +
                 VirtualFileWriter::AlignedSize(sizeof(is_dense_multi_val_)) +
                 VirtualFileWriter::AlignedSize(sizeof(is_sparse_)) +
                 VirtualFileWriter::AlignedSize(sizeof(num_feature_));
    for (int i = 0; i < num_feature_; ++i) {
      ret += bin_mappers_[i]->SizesInByte();
    }
    if (include_data) {
      if (!is_multi_val_) {
        ret += bin_data_->SizesInByte();
      } else {
        for (int i = 0; i < num_feature_; ++i) {
          ret += multi_bin_data_[i]->SizesInByte();
        }
      }
    }
    return ret;
  }

  /*! \brief Disable copy */
  FeatureGroup& operator=(const FeatureGroup&) = delete;

  /*! \brief Deep copy */
  FeatureGroup(const FeatureGroup& other, bool should_handle_dense_mv,
    int group_id) {
    num_feature_ = other.num_feature_;
    is_multi_val_ = other.is_multi_val_;
    is_dense_multi_val_ = other.is_dense_multi_val_;
    is_sparse_ = other.is_sparse_;
    num_total_bin_ = other.num_total_bin_;
    bin_offsets_ = other.bin_offsets_;

    bin_mappers_.reserve(other.bin_mappers_.size());
    for (auto& bin_mapper : other.bin_mappers_) {
      bin_mappers_.emplace_back(new BinMapper(*bin_mapper));
    }
    if (!is_multi_val_) {
      bin_data_.reset(other.bin_data_->Clone());
    } else {
      multi_bin_data_.clear();
      for (int i = 0; i < num_feature_; ++i) {
        multi_bin_data_.emplace_back(other.multi_bin_data_[i]->Clone());
      }
    }

    if (should_handle_dense_mv && is_dense_multi_val_ && group_id > 0) {
      // this feature group was the first feature group, but now no longer is,
      // so we need to eliminate its special empty bin for multi val dense bin
      if (bin_mappers_[0]->GetMostFreqBin() > 0 && bin_offsets_[0] == 1) {
        for (size_t i = 0; i < bin_offsets_.size(); ++i) {
          bin_offsets_[i] -= 1;
        }
        num_total_bin_ -= 1;
      }
    }
  }

  const void* GetColWiseData(const int sub_feature_index,
    uint8_t* bit_type,
    bool* is_sparse,
    std::vector<BinIterator*>* bin_iterator,
    const int num_threads) const {
    if (sub_feature_index >= 0) {
      CHECK(is_multi_val_);
      return multi_bin_data_[sub_feature_index]->GetColWiseData(bit_type, is_sparse, bin_iterator, num_threads);
    } else {
      CHECK(!is_multi_val_);
      return bin_data_->GetColWiseData(bit_type, is_sparse, bin_iterator, num_threads);
    }
  }

  const void* GetColWiseData(const int sub_feature_index,
    uint8_t* bit_type,
    bool* is_sparse,
    BinIterator** bin_iterator) const {
    if (sub_feature_index >= 0) {
      CHECK(is_multi_val_);
      return multi_bin_data_[sub_feature_index]->GetColWiseData(bit_type, is_sparse, bin_iterator);
    } else {
      CHECK(!is_multi_val_);
      return bin_data_->GetColWiseData(bit_type, is_sparse, bin_iterator);
    }
  }

  uint32_t feature_max_bin(const int sub_feature_index) const {
    if (!is_multi_val_) {
      return bin_offsets_[sub_feature_index + 1] - 1;
    } else {
      int addi = bin_mappers_[sub_feature_index]->GetMostFreqBin() == 0 ? 0 : 1;
      return bin_mappers_[sub_feature_index]->num_bin() - 1 + addi;
    }
  }

  uint32_t feature_min_bin(const int sub_feature_index) const {
    if (!is_multi_val_) {
      return bin_offsets_[sub_feature_index];
    } else {
      return 1;
    }
  }

  /*!
   * \brief Read-only dense-bin storage and decoding parameters for a sub-feature,
   *        matching SubFeatureIterator(). Returns nullptr if the backing Bin is not dense.
   */
  inline const void* GetDenseSubFeatureData(int sub_feature,
                                            uint8_t* bit_type,
                                            uint32_t* min_bin,
                                            uint32_t* max_bin,
                                            uint32_t* most_freq_bin) const {
    const Bin* bin = is_multi_val_ ? multi_bin_data_[sub_feature].get() : bin_data_.get();
    if (bin == nullptr) {
      return nullptr;
    }
    const void* ptr = bin->DenseData(bit_type);
    if (ptr == nullptr) {
      return nullptr;
    }
    *most_freq_bin = bin_mappers_[sub_feature]->GetMostFreqBin();
    *min_bin = feature_min_bin(sub_feature);
    *max_bin = feature_max_bin(sub_feature);
    return ptr;
  }

 private:
  template <typename Fn>
  static bool VisitNonZeroFast(const Bin* bin, data_size_t num_data, Fn&& fn) {
    uint8_t bit_type = 0;
    if (const void* raw = bin->DenseData(&bit_type); raw != nullptr) {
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
    return bin->ForEachNonZero(num_data, fn);
  }

  static void ScatterBinToDense(const Bin* src, data_size_t num_data,
                                uint32_t offset, Bin* dst) {
    uint8_t dst_bit_type = 0;
    CHECK_NOTNULL(dst->DenseData(&dst_bit_type));
    void* raw_dst = dst->get_data();
    if (dst_bit_type == 1) {
      uint8_t* out = reinterpret_cast<uint8_t*>(raw_dst);
      VisitNonZeroFast(src, num_data, [out, offset](data_size_t r, uint32_t v) {
        out[r >> 3] |= static_cast<uint8_t>((((v - 1u) + offset) & 0x1u) << (r & 7));
        return true;
      });
    } else if (dst_bit_type == 2) {
      uint8_t* out = reinterpret_cast<uint8_t*>(raw_dst);
      VisitNonZeroFast(src, num_data, [out, offset](data_size_t r, uint32_t v) {
        out[r >> 2] |= static_cast<uint8_t>((((v - 1u) + offset) & 0x3u) << ((r & 3) << 1));
        return true;
      });
    } else if (dst_bit_type == 4) {
      uint8_t* out = reinterpret_cast<uint8_t*>(raw_dst);
      VisitNonZeroFast(src, num_data, [out, offset](data_size_t r, uint32_t v) {
        out[r >> 1] |= static_cast<uint8_t>(((v - 1u) + offset) << ((r & 1) << 2));
        return true;
      });
    } else if (dst_bit_type == 8) {
      uint8_t* out = reinterpret_cast<uint8_t*>(raw_dst);
      VisitNonZeroFast(src, num_data, [out, offset](data_size_t r, uint32_t v) {
        out[r] = static_cast<uint8_t>((v - 1u) + offset);
        return true;
      });
    } else if (dst_bit_type == 16) {
      uint16_t* out = reinterpret_cast<uint16_t*>(raw_dst);
      VisitNonZeroFast(src, num_data, [out, offset](data_size_t r, uint32_t v) {
        out[r] = static_cast<uint16_t>((v - 1u) + offset);
        return true;
      });
    } else {
      uint32_t* out = reinterpret_cast<uint32_t*>(raw_dst);
      VisitNonZeroFast(src, num_data, [out, offset](data_size_t r, uint32_t v) {
        out[r] = (v - 1u) + offset;
        return true;
      });
    }
  }

  void AllocateSubFeatureBins(int num_data, bool zero_init, bool is_enable_sparse = true) {
    multi_bin_data_.clear();
    for (int i = 0; i < num_feature_; ++i) {
      int addi = bin_mappers_[i]->GetMostFreqBin() == 0 ? 0 : 1;
      if (is_enable_sparse && bin_mappers_[i]->sparse_rate() >= kSparseThreshold) {
        multi_bin_data_.emplace_back(Bin::CreateSparseBin(
            num_data, bin_mappers_[i]->num_bin() + addi));
      } else {
        multi_bin_data_.emplace_back(
            Bin::CreateDenseBin(num_data, bin_mappers_[i]->num_bin() + addi, zero_init));
      }
    }
  }

  void CreateBinData(int num_data, bool is_multi_val, bool force_dense, bool force_sparse,
                     bool zero_init = true) {
    if (is_multi_val) {
      AllocateSubFeatureBins(num_data, zero_init);
      is_multi_val_ = true;
    } else {
      if (force_sparse ||
          (!force_dense && num_feature_ == 1 &&
           bin_mappers_[0]->sparse_rate() >= kSparseThreshold)) {
        is_sparse_ = true;
        bin_data_.reset(Bin::CreateSparseBin(num_data, num_total_bin_));
      } else {
        is_sparse_ = false;
        bin_data_.reset(Bin::CreateDenseBin(num_data, num_total_bin_, zero_init));
      }
      is_multi_val_ = false;
    }
  }

  /*! \brief Number of features */
  int num_feature_;
  /*! \brief Bin mapper for sub features */
  std::vector<std::unique_ptr<BinMapper>> bin_mappers_;
  /*! \brief Bin offsets for sub features */
  std::vector<uint32_t> bin_offsets_;
  /*! \brief Bin data of this feature */
  std::unique_ptr<Bin> bin_data_;
  std::vector<std::unique_ptr<Bin>> multi_bin_data_;
  /*! \brief True if this feature is sparse */
  bool is_multi_val_;
  bool is_dense_multi_val_;
  bool is_sparse_;
  /*! \brief Temporary per-subfeature staging before FinishLoad verifies EFB bundles */
  bool efb_stage_separate_ = false;
  /*! \brief Optimistic GPU-binner EFB collision verification pending */
  bool efb_verify_pending_ = false;
  int num_total_bin_;
};

}  // namespace Falcata

#endif  // FALCATA_INCLUDE_FALCATA_FEATURE_GROUP_H_
