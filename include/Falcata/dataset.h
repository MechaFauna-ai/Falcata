/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_INCLUDE_FALCATA_DATASET_H_
#define FALCATA_INCLUDE_FALCATA_DATASET_H_

#include <Falcata/arrow.h>
#include <Falcata/config.h>
#include <Falcata/feature_group.h>
#include <Falcata/meta.h>
#include <Falcata/train_share_states.h>
#include <Falcata/utils/byte_buffer.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/label_mask.h>
#include <Falcata/utils/openmp_wrapper.h>
#include <Falcata/utils/random.h>
#include <Falcata/utils/text_reader.h>

#include <atomic>
#include <cstdint>
#include <string>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_set>
#include <utility>
#include <vector>

#include <Falcata/cuda/cuda_column_data.hpp>
#include <Falcata/cuda/cuda_metadata.hpp>

namespace Falcata {

/*! \brief forward declaration */
class DatasetLoader;
#ifdef USE_CUDA
class CUDADenseBinnerCtx;
struct FalcataPlan;
#endif  // USE_CUDA

/*!
* \brief Column-wise access to the bin-construction sample, for builders that
*        keep the sample in a compact form (e.g. the raw sampled cells) and
*        expand one column at a time instead of all columns at once.
*
*        GetColumn yields exactly what the dense samplers append for that
*        column: the sampled values that are not (near) zero, NaN included, as
*        double, in sample order, together with their sample row ids.
*/
class SampleColumnSource {
 public:
  virtual ~SampleColumnSource() = default;
  /*! \brief number of columns */
  virtual int num_col() const = 0;
  /*! \brief Fills the sample of column `col`; must be thread-safe. */
  virtual void GetColumn(int col, std::vector<double>* values,
                         std::vector<int>* indices) const = 0;
  /*! \brief Fills only the sample row ids of column `col`; thread-safe. */
  virtual void GetColumnIndices(int col, std::vector<int>* indices) const {
    std::vector<double> values;
    GetColumn(col, &values, indices);
  }
};

/*!
* \brief What exclusive feature bundling reads from the bin-construction sample:
*        per column the sample row ids of its non-zero sampled values and, for
*        each of them, whether the value falls into the column's most frequent
*        bin. Implementations: raw per-column arrays (the classic path) and a
*        compact view that materialises one column at a time.
*/
class EFBSampleView {
 public:
  virtual ~EFBSampleView() = default;
  /*! \brief number of sampled columns */
  virtual int num_sample_col() const = 0;
  /*! \brief number of sampled non-zero values per column */
  virtual const int* num_per_col() const = 0;
  /*!
  * \brief Sample row ids of column `fidx` (num_per_col()[fidx] of them). The
  *        result may point into *buf; it stays valid while *buf is unchanged.
  *        Thread-safe for distinct buffers.
  */
  virtual const int* Indices(int fidx, std::vector<int>* buf) const = 0;
  /*!
  * \brief Bit j set iff entry j of column `fidx` bins to the most frequent bin
  *        of `mapper`. Called only when the default bin is not the most
  *        frequent one. The result may point into *buf. Thread-safe for
  *        distinct buffers.
  */
  virtual const uint64_t* MostFreqMask(int fidx, const BinMapper& mapper,
                                       std::vector<uint64_t>* buf) const = 0;
};

/*!
* \brief This class is used to store some meta(non-feature) data for training data,
*        e.g. labels, weights, initial scores, query level information.
*
*        Some details:
*        1. Label, used for training.
*        2. Weights, weighs of records, optional
*        3. Query Boundaries, necessary for LambdaRank.
*           The documents of i-th query is in [ query_boundaries[i], query_boundaries[i+1] )
*        4. Query Weights, auto calculate by weights and query_boundaries(if both of them are existed)
*           the weight for i-th query is sum(query_boundaries[i] , .., query_boundaries[i+1]) / (query_boundaries[i + 1] -  query_boundaries[i+1])
*        5. Initial score. optional. if existing, the model will boost from this score, otherwise will start from 0.
*/
class Metadata {
 public:
  /*!
  * \brief Null constructor
  */
  Metadata();
  /*!
  * \brief Initialization will load query level information, since it is need for sampling data
  * \param data_filename Filename of data
  */
  void Init(const char* data_filename);
  /*!
  * \brief init as subset
  * \param metadata Filename of data
  * \param used_indices
  * \param num_used_indices
  */
  void Init(const Metadata& metadata, const data_size_t* used_indices, data_size_t num_used_indices);
  /*!
  * \brief Initial with binary memory
  * \param memory Pointer to memory
  * \param memory_size Bytes available at memory
  */
  void LoadFromMemory(const void* memory, size_t memory_size);
  /*! \brief Destructor */
  ~Metadata();

  /*!
  * \brief Initial work, will allocate space for label, weight (if exists) and query (if exists)
  * \param num_data Number of training data
  * \param weight_idx Index of weight column, < 0 means doesn't exists
  * \param query_idx Index of query id column, < 0 means doesn't exists
  */
  void Init(data_size_t num_data, int weight_idx, int query_idx);

  /*!
  * \brief Allocate space for label, weight (if exists), initial score (if exists) and query (if exists)
  * \param num_data Number of data
  * \param reference Reference metadata
  */
  void InitByReference(data_size_t num_data, const Metadata* reference);

  /*!
  * \brief Allocate space for label, weight (if exists), initial score (if exists) and query (if exists)
  * \param num_data Number of data rows
  * \param has_weights Whether the metadata has weights
  * \param has_init_scores Whether the metadata has initial scores
  * \param has_queries Whether the metadata has queries
  * \param nclasses Number of classes for initial scores
  */
  void Init(data_size_t num_data, int32_t has_weights, int32_t has_init_scores, int32_t has_queries, int32_t nclasses);

  /*!
  * \brief Partition label by used indices
  * \param used_indices Indices of local used
  */
  void PartitionLabel(const std::vector<data_size_t>& used_indices);

  /*!
  * \brief Partition meta data according to local used indices if need
  * \param num_all_data Number of total training data, including other machines' data on distributed learning
  * \param used_data_indices Indices of local used training data
  */
  void CheckOrPartition(data_size_t num_all_data,
                        const std::vector<data_size_t>& used_data_indices);

  void SetLabel(const label_t* label, data_size_t len);
  void SetLabel(struct ArrowArrayStream* stream);
  void SetLabel(int64_t n_chunks, struct ArrowArray* chunks, struct ArrowSchema* schema);

  void SetLabelUpperBound(const label_t* label_upper_bound, data_size_t len);

  void SetWeights(const label_t* weights, data_size_t len);
  void SetWeights(struct ArrowArrayStream* stream);
  void SetWeights(int64_t n_chunks, struct ArrowArray* chunks, struct ArrowSchema* schema);

  void SetQuery(const data_size_t* query, data_size_t len);
  void SetQuery(struct ArrowArrayStream* stream);
  void SetQuery(int64_t n_chunks, struct ArrowArray* chunks, struct ArrowSchema* schema);

  void SetPosition(const data_size_t* position, data_size_t len);

  void SetEra(const data_size_t* era, data_size_t len);

  void SetEraPreservingGlobalIds(const data_size_t* era, data_size_t len, int32_t global_num_eras);

  void SetConstraintGroup(const data_size_t* constraint_group, data_size_t len);

  void SetConstraintGroupPreservingGlobalIds(const data_size_t* constraint_group, data_size_t len,
                                             int32_t global_num_groups);

  /*!
  * \brief Set initial scores
  * \param init_score Initial scores, this class will manage memory for init_score.
  */
  void SetInitScore(const double* init_score, data_size_t len);
  void SetInitScore(struct ArrowArrayStream* stream);
  void SetInitScore(int64_t n_chunks, struct ArrowArray* chunks, struct ArrowSchema* schema);


  /*!
  * \brief Save binary data to file
  * \param file File want to write
  */
  void SaveBinaryToFile(BinaryWriter* writer) const;

  /*!
  * \brief Get sizes in byte of this object
  */
  size_t SizesInByte() const;

  /*!
  * \brief Get pointer of label
  * \return Pointer of label
  */
  inline const label_t* label() const { return label_.data(); }

  /*!
  * \brief Number of rows in this dataset
  */
  inline data_size_t num_data() const { return num_data_; }

  /*!
  * \brief Number of stored label values (num_data times the number of
  * targets for multi-target objectives; equal to num_data otherwise)
  */
  inline size_t label_size() const { return label_.size(); }

  /*!
  * \brief Set label for one record
  * \param idx Index of this record
  * \param value Label value of this record
  */
  inline void SetLabelAt(data_size_t idx, label_t value) {
    // as SetLabel: a NaN label is 0, +-inf is clamped (the text loaders set labels one by one)
    if (!std::isfinite(static_cast<double>(value))) {
      has_non_finite_label_.store(1, std::memory_order_relaxed);
    }
    label_[idx] = Common::AvoidInf(value);
    if (has_non_finite_label()) {  // atomic: rows are set in parallel
      MarkLabelMissing(static_cast<size_t>(idx), std::isnan(value));
    }
  }

  /*!
   * \brief Bitmask of the labels given as NaN, bit [target * num_data + row] (IsLabelMissing), or nullptr if no
   *        label was NaN. label() holds 0 there; the multi-target objectives and metrics leave these labels out.
   *        A subset keeps the mask even if none of its labels is missing, so all shards and bags of a Dataset train in
   *        the same mode; see DropEmptyLabelMask.
   */
  inline const uint32_t* label_missing() const {
    return label_missing_.empty() ? nullptr : label_missing_.data();
  }

  /*!
   * \brief For each of num_targets targets, the first target that misses its labels in the same rows. Empty if no label
   *        is missing or the labels are not num_targets per row. Computed once and kept until the labels change.
   */
  std::vector<int> TargetsWithSameMissingRows(int num_targets) const;

  /*! \brief Drop the mask if no label is missing: for a subset that is a training or validation set of its own */
  void DropEmptyLabelMask();

  /*!
   * \brief Take over the labels (and missing labels) of rows [start, start + num_data) of fullset, if they differ
   * \return True if they did
   */
  bool SyncLabels(const Metadata& fullset, data_size_t start);

  /*! \brief label(), but with NaN at the missing labels of a multi-target label matrix (what the user gave) */
  const label_t* LabelWithMissing() const;

  /*!
  * \brief Set Weight for one record
  * \param idx Index of this record
  * \param value Weight value of this record
  */
  inline void SetWeightAt(data_size_t idx, label_t value) {
    // as SetWeights and the .weight file loader
    if (!std::isfinite(static_cast<double>(value))) {
      has_non_finite_weight_.store(1, std::memory_order_relaxed);
    }
    weights_[idx] = Common::AvoidInf(value);
  }

  /*! \brief True if any ingested label was NaN or +/-inf before AvoidInf sanitization. */
  inline bool has_non_finite_label() const { return has_non_finite_label_.load(std::memory_order_relaxed) != 0; }

  /*! \brief True if any ingested label was NaN before AvoidInf sanitization. */
  inline bool has_nan_label() const { return first_nan_label_row() >= 0; }

  /*! \brief Zero-based index of the first row with a NaN label in any target, or -1 if none. Scans label_missing(). */
  data_size_t first_nan_label_row() const;

  /*! \brief Fatal if any label is NaN, naming the first row containing a NaN label. */
  inline void CheckNoNaNLabels(const char* kind, const char* name) const {
    const data_size_t row = first_nan_label_row();
    if (row >= 0) {
      Log::Fatal("Label contains NaN at row %d, which is not supported by %s '%s'.", row, kind, name);
    }
  }

  /*! \brief A label taken out of a Metadata: the storage itself, so that pointers into it stay valid */
  struct StashedLabel {
    std::vector<label_t> label;
    int has_non_finite = 0;
    std::vector<uint32_t> label_missing;
    #ifdef USE_CUDA
    const CUDAMetadata* cuda_owner = nullptr;
    CUDAVector<label_t> cuda_label;
    CUDAVector<uint32_t> cuda_label_missing;
    #endif  // USE_CUDA
  };

  /*! \brief Take the label out, leaving none; it must be set or restored before the next use */
  void StashLabel(StashedLabel* stash);

  /*! \brief Put a stashed label back in place of the current one */
  void RestoreLabel(StashedLabel* stash);

  /*! \brief True if any ingested sample weight was NaN or +/-inf before AvoidInf sanitization. */
  inline bool has_non_finite_weight() const { return has_non_finite_weight_.load(std::memory_order_relaxed) != 0; }

  /*!
  * \brief Set Query Id for one record
  * \param idx Index of this record
  * \param value Query Id value of this record
  */
  inline void SetQueryAt(data_size_t idx, data_size_t value) {
    queries_[idx] = static_cast<data_size_t>(value);
  }

  /*! \brief Load initial scores from file */
  void LoadInitialScore(const std::string& data_filename);

  /*!
  * \brief Insert data from a given data to the current data at a specified index
  * \param start_index The target index to begin the insertion
  * \param count Number of records to insert
  * \param labels Pointer to label data
  * \param weights Pointer to weight data, or null
  * \param init_scores Pointer to init-score data, or null
  * \param queries Pointer to query data, or null
  */
  void InsertAt(data_size_t start_index,
    data_size_t count,
    const float* labels,
    const float* weights,
    const double* init_scores,
    const int32_t* queries);

  /*!
  * \brief Perform any extra operations after all data has been loaded
  */
  void FinishLoad();
  /*!
  * \brief Get weights, if not exists, will return nullptr
  * \return Pointer of weights
  */
  inline const label_t* weights() const {
    if (!weights_.empty()) {
      return weights_.data();
    } else {
      return nullptr;
    }
  }

  /*!
  * \brief Get upper label bounds for censored survival data, or nullptr if unset.
  */
  inline const label_t* label_upper_bound() const {
    if (!label_upper_bound_.empty()) {
      return label_upper_bound_.data();
    } else {
      return nullptr;
    }
  }

  /*!
  * \brief Get positions, if does not exist then return nullptr
  * \return Pointer of positions
  */
  inline const data_size_t* positions() const {
    if (!positions_.empty()) {
      return positions_.data();
    } else {
      return nullptr;
    }
  }

  /*!
  * \brief Get position IDs, if does not exist then return nullptr
  * \return Pointer of position IDs
  */
  inline const std::string* position_ids() const {
    if (!position_ids_.empty()) {
      return position_ids_.data();
    } else {
      return nullptr;
    }
  }

  /*!
  * \brief Get Number of different position IDs
  * \return number of different position IDs
  */
  inline size_t num_position_ids() const {
      return position_ids_.size();
  }

  /*!
  * \brief Get dense chronological era indices in [0, num_eras), or nullptr if unset
  * \return Pointer of era indices
  */
  inline const data_size_t* eras() const {
    if (!eras_.empty()) {
      return eras_.data();
    } else {
      return nullptr;
    }
  }

  /*!
  * \brief Get number of distinct eras in metadata (0 if eras are unset)
  * \return Number of distinct eras
  */
  inline int32_t num_eras() const {
    return num_eras_;
  }

  /*!
  * \brief Monotonic version counter incremented on every SetEra() call (for GPU bucket cache invalidation)
  */
  inline uint64_t era_version() const {
    return era_version_;
  }

  /*!
  * \brief Get dense sorted fairness constraint group indices in [0, num_constraint_groups), or nullptr if unset
  * \return Pointer of constraint group indices
  */
  inline const data_size_t* constraint_groups() const {
    if (!constraint_groups_.empty()) {
      return constraint_groups_.data();
    } else {
      return nullptr;
    }
  }

  /*!
  * \brief Get number of distinct fairness constraint groups (0 if unset)
  * \return Number of distinct constraint groups
  */
  inline int32_t num_constraint_groups() const {
    return num_constraint_groups_;
  }

  /*!
  * \brief Get data boundaries on queries, if not exists, will return nullptr
  *        we assume data will order by query,
  *        the interval of [query_boundaris[i], query_boundaris[i+1])
  *        is the data indices for query i.
  * \return Pointer of data boundaries on queries
  */
  inline const data_size_t* query_boundaries() const {
    if (!query_boundaries_.empty()) {
      return query_boundaries_.data();
    } else {
      return nullptr;
    }
  }

  /*!
  * \brief Get Number of queries
  * \return Number of queries
  */
  inline data_size_t num_queries() const { return num_queries_; }

  /*!
  * \brief Get weights for queries, if not exists, will return nullptr
  * \return Pointer of weights for queries
  */
  inline const label_t* query_weights() const {
    if (!query_weights_.empty()) {
      return query_weights_.data();
    } else {
      return nullptr;
    }
  }

  /*!
  * \brief Get initial scores, if not exists, will return nullptr
  * \return Pointer of initial scores
  */
  inline const double* init_score() const {
    if (!init_score_.empty()) {
      return init_score_.data();
    } else {
      return nullptr;
    }
  }

  /*!
  * \brief Get size of initial scores
  */
  inline int64_t num_init_score() const { return num_init_score_; }

  /*! \brief True if init_score represents a GLM offset / log(exposure) rather than a warm-start prediction. */
  inline bool init_score_is_offset() const { return init_score_is_offset_; }

  /*! \brief Mark whether init_score represents a GLM offset / log(exposure). */
  inline void SetInitScoreIsOffset(bool is_offset) { init_score_is_offset_ = is_offset; }

  /*!
  * \brief Get number of classes
  */
  inline int32_t num_init_score_classes() const {
    if (num_data_ && num_init_score_) {
      return static_cast<int>(num_init_score_ / num_data_);
    }
    return 1;
  }

  /*! \brief Disable copy */
  Metadata& operator=(const Metadata&) = delete;
  /*! \brief Disable copy */
  Metadata(const Metadata&) = delete;

  #ifdef USE_CUDA

  CUDAMetadata* cuda_metadata() const { return cuda_metadata_.get(); }

  void CreateCUDAMetadata(const int gpu_device_id);

  #endif  // USE_CUDA

 private:
  /*! \brief Load weights from file */
  void LoadWeights();
  /*! \brief Load positions from file */
  void LoadPositions();
  /*! \brief Load query boundaries from file */
  void LoadQueryBoundaries();
  /*! \brief Calculate query weights from queries */
  void CalculateQueryWeights();
  /*! \brief Calculate query boundaries from queries */
  void CalculateQueryBoundaries();
  /*! \brief True if a label in the first num_data (target 0) is missing */
  bool SavesLabelMask() const;
  /*! \brief True if a label in targets 1..num_targets-1 is missing */
  bool SavesExtraLabelMask() const;
  /*! \brief Set or clear one bit of the missing-label mask, creating it on the first missing label */
  void MarkLabelMissing(size_t index, bool missing);
  /*! \brief Insert labels at the given index */
  void InsertLabels(const label_t* labels, data_size_t start_index, data_size_t len);
  /*! \brief Set labels from pointers to the first element and the end of an iterator. */
  template <typename It>
  void SetLabelsFromIterator(It first, It last);
  /*! \brief Insert weights at the given index */
  void InsertWeights(const label_t* weights, data_size_t start_index, data_size_t len);
  /*! \brief Set weights from pointers to the first element and the end of an iterator. */
  template <typename It>
  void SetWeightsFromIterator(It first, It last);
  /*! \brief Insert initial scores at the given index */
  void InsertInitScores(const double* init_scores, data_size_t start_index, data_size_t len, data_size_t source_size);
  /*! \brief Set init scores from pointers to the first element and the end of an iterator. */
  template <typename It>
  void SetInitScoresFromIterator(It first, It last);
  /*! \brief Insert queries at the given index */
  void InsertQueries(const data_size_t* queries, data_size_t start_index, data_size_t len);
  /*! \brief Set queries from pointers to the first element and the end of an iterator. */
  template <typename It>
  void SetQueriesFromIterator(It first, It last);
  /*! \brief Filename of current data */
  std::string data_filename_;
  /*! \brief Number of data */
  data_size_t num_data_;
  /*! \brief Number of weights, used to check correct weight file */
  data_size_t num_weights_;
  /*! \brief Number of positions, used to check correct position file */
  data_size_t num_positions_;
  /*! \brief Number of distinct eras (0 when eras_ is empty) */
  int32_t num_eras_ = 0;
  /*! \brief Monotonic generation counter incremented whenever eras_ changes */
  uint64_t era_version_ = 0;
  /*! \brief Number of distinct fairness constraint groups (0 when constraint_groups_ is empty) */
  int32_t num_constraint_groups_ = 0;
  /*! \brief Label data */
  std::vector<label_t> label_;
  /*! \brief Optional upper label bounds for interval/right-censored survival targets */
  std::vector<label_t> label_upper_bound_;
  /*! \brief Bitmask of the labels given as NaN (see label_missing()); empty when there are none */
  std::vector<uint32_t> label_missing_;
  /*! \brief Lazily built result of LabelWithMissing() */
  mutable std::vector<label_t> label_with_missing_;
  /*! \brief Lazily built result of TargetsWithSameMissingRows() */
  mutable std::vector<int> same_missing_rows_;
  /*! \brief Guards the allocation of label_missing_ in the row-wise setters, and what is lazily built from it */
  mutable std::mutex label_missing_mutex_;
  /*! \brief The row-wise setters have found label_missing_ allocated, so they need no lock */
  std::atomic<bool> label_mask_allocated_{false};
  /*! \brief To call whenever label_ or label_missing_ is replaced */
  void ForgetDerivedLabels() {
    label_with_missing_.clear();
    same_missing_rows_.clear();
    label_mask_allocated_.store(false, std::memory_order_relaxed);
  }
  /*! \brief Weights data */
  std::vector<label_t> weights_;
  /*! \brief Positions data */
  std::vector<data_size_t> positions_;
  /*! \brief Dense sorted era indices in [0, num_eras_) for era-aware splitting */
  std::vector<data_size_t> eras_;
  /*! \brief Dense sorted fairness constraint group indices in [0, num_constraint_groups_) */
  std::vector<data_size_t> constraint_groups_;
  /*! \brief Position identifiers */
  std::vector<std::string> position_ids_;
  /*! \brief Query boundaries */
  std::vector<data_size_t> query_boundaries_;
  /*! \brief Query weights */
  std::vector<label_t> query_weights_;
  /*! \brief Number of queries */
  data_size_t num_queries_;
  /*! \brief Number of Initial score, used to check correct weight file */
  int64_t num_init_score_;
  /*! \brief Initial score */
  std::vector<double> init_score_;
  /*! \brief True when init_score_ was populated as a GLM offset / log(exposure) */
  bool init_score_is_offset_ = false;
  /*! \brief Queries data */
  std::vector<data_size_t> queries_;
  /*! \brief mutex for threading safe call */
  std::mutex mutex_;
  bool weight_load_from_file_;
  bool position_load_from_file_;
  bool query_load_from_file_;
  bool init_score_load_from_file_;
  std::atomic<int> has_non_finite_label_{0};
  std::atomic<int> has_non_finite_weight_{0};
  #ifdef USE_CUDA
  std::unique_ptr<CUDAMetadata> cuda_metadata_;
  #endif  // USE_CUDA
};


/*! \brief Interface for Parser */
class Parser {
 public:
  typedef const char* (*AtofFunc)(const char* p, double* out);

  /*! \brief Default constructor */
  Parser() {}

  /*!
  * \brief Constructor for customized parser. The constructor accepts content not path because need to save/load the config along with model string
  */
  explicit Parser(std::string) {}

  /*! \brief virtual destructor */
  virtual ~Parser() {}

  /*!
  * \brief Parse one line with label
  * \param str One line record, string format, should end with '\0'
  * \param out_features Output columns, store in (column_idx, values)
  * \param out_label Label will store to this if exists
  */
  virtual void ParseOneLine(const char* str,
                            std::vector<std::pair<int, double>>* out_features, double* out_label) const = 0;

  virtual int NumFeatures() const = 0;

  /*!
  * \brief Preserve nonzero values within kZeroThreshold (e.g. for embedded FeaturePool / Composite prediction)
  */
  virtual void SetPreserveTinyNonzero(bool /*preserve*/) {}

  /*!
  * \brief Create an object of parser, will auto choose the format depend on file
  * \param filename One Filename of data
  * \param header whether input file contains header
  * \param num_features Pass num_features of this data file if you know, <=0 means don't know
  * \param label_idx index of label column
  * \param precise_float_parser using precise floating point number parsing if true
  * \return Object of parser
  */
  static Parser* CreateParser(const char* filename, bool header, int num_features, int label_idx, bool precise_float_parser);

  /*!
  * \brief Create an object of parser, could use customized parser, or auto choose the format depend on file
  * \param filename One Filename of data
  * \param header whether input file contains header
  * \param num_features Pass num_features of this data file if you know, <=0 means don't know
  * \param label_idx index of label column
  * \param precise_float_parser using precise floating point number parsing if true
  * \param parser_config_str Customized parser config content
  * \return Object of parser
  */
  static Parser* CreateParser(const char* filename, bool header, int num_features, int label_idx, bool precise_float_parser,
                              std::string parser_config_str);

  /*!
  * \brief Generate parser config str used for custom parser initialization, may save values of label id and header
  * \param filename One Filename of data
  * \param parser_config_filename One Filename of parser config
  * \param header whether input file contains header
  * \param label_idx index of label column
  * \return Parser config str
  */
  static std::string GenerateParserConfigStr(const char* filename, const char* parser_config_filename, bool header, int label_idx);
};

/*! \brief Interface for parser factory, used by customized parser */
class ParserFactory {
 private:
  ParserFactory() {}
  std::map<std::string, std::function<Parser*(std::string)>> object_map_;

 public:
  ~ParserFactory() {}
  static ParserFactory& getInstance();
  void Register(std::string class_name, std::function<Parser*(std::string)> objc);
  Parser* getObject(std::string class_name, std::string config_str);
};

/*! \brief Interface for parser reflector, used by customized parser */
class ParserReflector {
 public:
  ParserReflector(std::string class_name, std::function<Parser*(std::string)> objc) {
    ParserFactory::getInstance().Register(class_name, objc);
  }
  virtual ~ParserReflector() {}
};

/*! \brief The main class of data set,
*          which are used to training or validation
*/
class Dataset {
 public:
  friend DatasetLoader;
  friend Parser;  // reads binary_file_token to refuse a binary Dataset file as text

  FALCATA_EXPORT Dataset();

  FALCATA_EXPORT Dataset(data_size_t num_data);

  void Construct(
    std::vector<std::unique_ptr<BinMapper>>* bin_mappers,
    int num_total_features,
    const std::vector<std::vector<double>>& forced_bins,
    int** sample_non_zero_indices,
    double** sample_values,
    const int* num_per_col,
    int num_sample_col,
    size_t total_sample_cnt,
    const Config& io_config,
    bool optimistic_gpu_efb = false);

  /*!
  * \brief Construct from bin mappers and a view of the bin-construction sample
  *        (the classic overload above wraps its arrays in such a view).
  */
  void Construct(
    std::vector<std::unique_ptr<BinMapper>>* bin_mappers,
    int num_total_features,
    const std::vector<std::vector<double>>& forced_bins,
    const EFBSampleView& sample,
    size_t total_sample_cnt,
    const Config& io_config,
    bool optimistic_gpu_efb = false);

  /*! \brief Destructor */
  FALCATA_EXPORT ~Dataset();

  /*!
  * \brief Initialize from the given reference
  * \param num_data Number of data
  * \param reference Reference dataset
  */
  FALCATA_EXPORT void InitByReference(data_size_t num_data, const Dataset* reference) {
    metadata_.InitByReference(num_data, &reference->metadata());
  }

  FALCATA_EXPORT void InitStreaming(data_size_t num_data,
                                     int32_t has_weights,
                                     int32_t has_init_scores,
                                     int32_t has_queries,
                                     int32_t nclasses,
                                     int32_t nthreads,
                                     int32_t omp_max_threads) {
    // the push buffers are indexed by OpenMP thread + omp_max_threads * external thread id
    if (nthreads <= 0) {
      Log::Fatal("InitStreaming needs at least one external thread, got nthreads=%d", nthreads);
    }
    // Initialize optional max thread count with either parameter or OMP setting
    if (omp_max_threads > 0) {
      omp_max_threads_ = omp_max_threads;
    } else if (omp_max_threads_ <= 0) {
      omp_max_threads_ = OMP_NUM_THREADS();
    }

    if (static_cast<int64_t>(omp_max_threads_) * nthreads > std::numeric_limits<int32_t>::max()) {
      Log::Fatal("InitStreaming: %d external threads x %d OpenMP threads is too many push buffers", nthreads,
                 omp_max_threads_);
    }
    metadata_.Init(num_data, has_weights, has_init_scores, has_queries, nclasses);
    for (int i = 0; i < num_groups_; ++i) {
      feature_groups_[i]->InitStreaming(nthreads, omp_max_threads_);
    }
    streaming_num_threads_ = nthreads;
  }

  /*! \brief Number of external threads registered by InitStreaming (0: not initialized for streaming) */
  inline int streaming_num_threads() const { return streaming_num_threads_; }

  /*! \brief Make room in the bins for pushes from OpenMP threads [0, num_thread) */
  FALCATA_EXPORT void ReservePushThreads(int num_thread) {
    for (int i = 0; i < num_groups_; ++i) {
      feature_groups_[i]->ReservePushThreads(num_thread);
    }
  }

  FALCATA_EXPORT bool CheckAlign(const Dataset& other) const {
    if (num_features_ != other.num_features_) {
      return false;
    }
    if (num_total_features_ != other.num_total_features_) {
      return false;
    }
    if (label_idx_ != other.label_idx_) {
      return false;
    }
    // trees name features by their index here, so each index must stand for the same column
    if (real_feature_idx_ != other.real_feature_idx_) {
      return false;
    }
    for (int i = 0; i < num_features_; ++i) {
      if (!FeatureBinMapper(i)->CheckAlign(*(other.FeatureBinMapper(i)))) {
        return false;
      }
    }
    return true;
  }

  /*!
   * \brief Reusable per-thread generation-counter scratch for sparse row pushes.
   *        Eliminates per-row heap allocations and O(num_features) zero-fills by
   *        advancing a 32-bit generation tag per row (O(1) reset, O(nnz) mark).
   */
  struct RowPushScratch {
    std::vector<uint32_t> seen_gen;
    uint32_t gen = 0u;

    inline void Prepare(int num_features) {
      if (static_cast<int>(seen_gen.size()) < num_features) {
        seen_gen.assign(static_cast<size_t>(num_features), 0u);
        gen = 1u;
      } else {
        ++gen;
        if (gen == 0u) {
          std::fill(seen_gen.begin(), seen_gen.end(), 0u);
          gen = 1u;
        }
      }
    }

    inline void Mark(int feature_idx) {
      seen_gen[static_cast<size_t>(feature_idx)] = gen;
    }

    inline bool IsMarked(int feature_idx) const {
      return seen_gen[static_cast<size_t>(feature_idx)] == gen;
    }
  };

  inline bool NeedPushZeros() const {
    return !feature_need_push_zeros_.empty();
  }

  inline const std::vector<int>& feature_need_push_zeros() const {
    return feature_need_push_zeros_;
  }

  inline void FinishOneRow(int tid, data_size_t row_idx, const std::vector<bool>& is_feature_added) {
    if (is_finish_load_ || feature_need_push_zeros_.empty()) {
      return;
    }
    for (auto fidx : feature_need_push_zeros_) {
      if (is_feature_added[fidx]) {
        continue;
      }
      const int group = feature2group_[fidx];
      const int sub_feature = feature2subfeature_[fidx];
      feature_groups_[group]->PushData(tid, sub_feature, row_idx, 0.0f);
    }
  }

  inline void FinishOneRow(int tid, data_size_t row_idx, const RowPushScratch& scratch) {
    if (is_finish_load_ || feature_need_push_zeros_.empty()) {
      return;
    }
    for (auto fidx : feature_need_push_zeros_) {
      if (scratch.IsMarked(fidx)) {
        continue;
      }
      const int group = feature2group_[fidx];
      const int sub_feature = feature2subfeature_[fidx];
      feature_groups_[group]->PushData(tid, sub_feature, row_idx, 0.0f);
    }
  }

  inline void PushOneValue(int tid, data_size_t row_idx, size_t col_idx, double value) {
    if (this->is_finish_load_)
      return;
    auto feature_idx = this->used_feature_map_[col_idx];
    if (feature_idx >= 0) {
      auto group = this->feature2group_[feature_idx];
      auto sub_feature = this->feature2subfeature_[feature_idx];
      this->feature_groups_[group]->PushData(tid, sub_feature, row_idx, value);
      if (this->has_raw_) {
        auto feat_ind = numeric_feature_map_[feature_idx];
        if (feat_ind >= 0) {
          raw_data_[feat_ind][row_idx] = static_cast<float>(value);
          if (this->has_raw_double_) {
            raw_data_double_[feat_ind][row_idx] = value;
          }
        }
      }
    }
  }

  /*!
   * \brief Push a dense block of rows of a small integer type via per-column
   *        value->bin lookup tables, bypassing the per-value double conversion
   *        and bin binary search. Bit-identical to pushing every value through
   *        PushOneRow. With ``IS_FLOAT16`` the values are the raw IEEE 754 half
   *        bit patterns (``T`` must be ``uint16_t``) and the tables are built
   *        over the halves they represent.
   * \param data Pointer to the block's values
   * \param nrow Number of rows in the block
   * \param ncol Number of columns
   * \param is_row_major 1 for row-major data, 0 for column-major
   * \param start_row Dataset row index of the block's first row
   * \param missing_sentinel Raw value binned as if it were NaN (the
   *        ``missing_sentinel`` dataset parameter); the default NaN never
   *        matches, i.e. the sentinel rewrite is off
   */
  template <typename T, bool IS_FLOAT16 = false>
  void PushDenseSmallIntRows(const T* data, int32_t nrow, int32_t ncol,
                             int is_row_major, data_size_t start_row,
                             double missing_sentinel =
                                 std::numeric_limits<double>::quiet_NaN());

  /*!
   * \brief Push a dense block of float32 or float64 rows directly without
   *        per-row heap allocations, using L1-cache-resident 2D tiling for
   *        row-major inputs and contiguous PushBlock writes. Bit-identical
   *        to pushing every row through PushOneRow.
   * \param data Pointer to the block's values
   * \param nrow Number of rows in the block
   * \param ncol Number of columns
   * \param is_row_major 1 for row-major data, 0 for column-major
   * \param start_row Dataset row index of the block's first row
   */
  template <typename T>
  void PushDenseFloatRows(const T* data, int32_t nrow, int32_t ncol,
                          int is_row_major, data_size_t start_row);

  #ifdef USE_CUDA
  /*! \brief Element type of a dense matrix handed to GPUBinDenseRows */
  enum class DenseBinnerDType : int {
    kFloat32 = 0,
    kFloat64 = 1,
    kInt8 = 2,
    kInt16 = 3,
    kUInt8 = 4,
    kUInt16 = 5,
    kFloat16Bits = 6,
  };

  /*!
   * \brief Bin a whole dense matrix on the CUDA device instead of the host
   *        push loops, writing byte-identical final values into the feature
   *        groups' dense bin storage. Streams row chunks through a pinned
   *        staging ring (host input) or reads the device matrix directly.
   *        Falls back (returns false) whenever the host path is required:
   *        non-CUDA dataset, FALCATA_GPU_CONSTRUCT=0, multi-val or sparse
   *        bins, linear-tree raw data, categorical ids too large for the
   *        float/double path's category tables, or insufficient device
   *        memory.
   * \param data Pointer to the matrix values (host or device)
   * \param dtype Element type of the matrix
   * \param nrow Number of rows; must equal num_data()
   * \param ncol Number of columns
   * \param is_row_major true for row-major (C order) data
   * \param data_is_device true if ``data`` is a device pointer
   * \param missing_sentinel Raw value binned as if it were NaN (LUT dtypes
   *        only; the default NaN disables the rewrite)
   * \return true if the matrix was fully binned on the device
   */
  bool GPUBinDenseRows(const void* data, DenseBinnerDType dtype,
                       data_size_t nrow, int ncol, bool is_row_major,
                       bool data_is_device,
                       double missing_sentinel =
                           std::numeric_limits<double>::quiet_NaN(),
                       const FalcataPlan* plan_override = nullptr);

  /*!
   * \brief Begin a chunked device binning session for this dataset (bin
   *        mappers must already be constructed). Returns nullptr when the
   *        dataset is ineligible for device binning and the host push loops
   *        must be used instead. The caller owns the returned session:
   *        call CUDADenseBinnerCtx::BinChunk once per input chunk (ascending
   *        dataset row order, any chunk sizes), then
   *        CUDADenseBinnerCtx::Finalize before FinishLoad, then delete it.
   * \param dtype Element type of the matrix chunks
   * \param ncol Number of columns
   * \param host_input_possible true when host-resident chunks may be pushed
   *        (reserves device budget for the input staging ring)
   * \param input_is_device true when the session's first chunk is
   *        device-resident (selects the float32 / 16-bit tile binning of
   *        cuda_plan key construct_tile_bin_f32 for the whole session)
   * \param missing_sentinel Raw value binned as if it were NaN (LUT dtypes
   *        only; NaN disables the rewrite)
   */
  CUDADenseBinnerCtx* GPUDenseBinnerBegin(DenseBinnerDType dtype, int ncol,
                                          bool host_input_possible,
                                          bool input_is_device,
                                          double missing_sentinel,
                                          const FalcataPlan* plan_override = nullptr);

  /*!
   * \brief Materialize any optimistically GPU-verified EFB bundles into
   *        host-staged per-subfeature bins before running a host push path.
   *        When \p gpu_collided_groups is non-null, only groups marked collided
   *        are staged (non-collided groups already passed device verification);
   *        if \p clear_non_collided_bins is true, non-collided dense bins are
   *        zeroed so the host replay starts from a clean state.
   */
  void MaterializeStagedEFBForHostPush(
      const std::vector<uint32_t>* gpu_collided_groups = nullptr,
      bool clear_non_collided_bins = false);
  #endif  // USE_CUDA

  /*!
   * \brief Precomputed per-column target and bin-encoding metadata for block-wise
   *        pushes (e.g. direct Arrow ingestion). Must stay in sync with
   *        FeatureGroup::EncodeBinForPush / PushData. Obtain before FinishLoad()
   *        and after ResizeRaw(); raw_data is invalidated by any subsequent resize.
   */
  struct ColumnPushHandle {
    Bin* target = nullptr;
    const BinMapper* mapper = nullptr;
    uint32_t most_freq_bin = 0;
    uint32_t bin_add_offset = 0;
    float* raw_data = nullptr;
    double* raw_data_double = nullptr;
    int group_id = -1;

    inline uint32_t EncodeValue(double value) const {
      const uint32_t b = mapper->ValueToBin(value);
      return (b == most_freq_bin) ? Bin::kSkipBin : (b + bin_add_offset);
    }
  };

  /*!
   * \brief Return the ColumnPushHandle for raw input column \p col, or an empty
   *        handle (target == nullptr) if loading is finished or the column is
   *        out of range / ignored.
   */
  inline ColumnPushHandle GetColumnPushHandle(int col) {
    ColumnPushHandle h;
    if (is_finish_load_ || col < 0 || col >= num_total_features_) {
      return h;
    }
    const int feature_idx = used_feature_map_[col];
    if (feature_idx < 0) {
      return h;
    }
    const int group = feature2group_[feature_idx];
    const int sub = feature2subfeature_[feature_idx];
    FeatureGroup* grp = feature_groups_[group].get();
    const BinMapper* mapper = grp->bin_mappers_[sub].get();
    const uint32_t mfb = mapper->GetMostFreqBin();
    const uint32_t base_off = grp->UseMultiBinForPush() ? 1u : grp->bin_offsets_[sub];
    h.target = grp->PushTargetBin(sub);
    h.mapper = mapper;
    h.most_freq_bin = mfb;
    h.bin_add_offset = (mfb == 0u) ? (base_off - 1u) : base_off;
    h.group_id = group;
    if (has_raw_) {
      const int feat_ind = numeric_feature_map_[feature_idx];
      if (feat_ind >= 0) {
        h.raw_data = raw_data_[feat_ind].data();
        if (has_raw_double_) {
          h.raw_data_double = raw_data_double_[feat_ind].data();
        }
      }
    }
    return h;
  }

  inline void PushOneRow(int tid, data_size_t row_idx, const std::vector<double>& feature_values) {
    for (size_t i = 0; i < feature_values.size() && i < static_cast<size_t>(num_total_features_); ++i) {
      this->PushOneValue(tid, row_idx, i, feature_values[i]);
    }
  }

  inline void PushOneRow(int tid, data_size_t row_idx, const std::vector<std::pair<int, double>>& feature_values) {
    if (is_finish_load_) {
      return;
    }
    if (feature_need_push_zeros_.empty()) {
      for (const auto& inner_data : feature_values) {
        if (inner_data.first < 0 || inner_data.first >= num_total_features_) {
          continue;
        }
        const int feature_idx = used_feature_map_[inner_data.first];
        if (feature_idx >= 0) {
          const int group = feature2group_[feature_idx];
          const int sub_feature = feature2subfeature_[feature_idx];
          feature_groups_[group]->PushData(tid, sub_feature, row_idx, inner_data.second);
          if (has_raw_) {
            const int feat_ind = numeric_feature_map_[feature_idx];
            if (feat_ind >= 0) {
              raw_data_[feat_ind][row_idx] = static_cast<float>(inner_data.second);
              if (has_raw_double_) {
                raw_data_double_[feat_ind][row_idx] = inner_data.second;
              }
            }
          }
        }
      }
      return;
    }
    RowPushScratch scratch;
    PushOneRow(tid, row_idx, feature_values, &scratch);
  }

  inline void PushOneRow(int tid, data_size_t row_idx,
                         const std::vector<std::pair<int, double>>& feature_values,
                         RowPushScratch* scratch) {
    if (is_finish_load_) {
      return;
    }
    const bool need_zeros = !feature_need_push_zeros_.empty();
    RowPushScratch local_scratch;
    if (need_zeros) {
      if (scratch == nullptr) {
        scratch = &local_scratch;
      }
      scratch->Prepare(num_features_);
    }
    for (const auto& inner_data : feature_values) {
      // out-of-range columns are ignored (negative ones would index
      // used_feature_map_[-1])
      if (inner_data.first < 0 || inner_data.first >= num_total_features_) {
        continue;
      }
      const int feature_idx = used_feature_map_[inner_data.first];
      if (feature_idx >= 0) {
        if (need_zeros) {
          scratch->Mark(feature_idx);
        }
        const int group = feature2group_[feature_idx];
        const int sub_feature = feature2subfeature_[feature_idx];
        feature_groups_[group]->PushData(tid, sub_feature, row_idx, inner_data.second);
        if (has_raw_) {
          const int feat_ind = numeric_feature_map_[feature_idx];
          if (feat_ind >= 0) {
            raw_data_[feat_ind][row_idx] = static_cast<float>(inner_data.second);
            if (has_raw_double_) {
              raw_data_double_[feat_ind][row_idx] = inner_data.second;
            }
          }
        }
      }
    }
    if (need_zeros) {
      FinishOneRow(tid, row_idx, *scratch);
    }
  }

  template <typename DataT>
  inline void PushOneRow(int tid, data_size_t row_idx,
                         const int32_t* indices, const DataT* values, int64_t len,
                         RowPushScratch* scratch) {
    if (is_finish_load_) {
      return;
    }
    const bool need_zeros = !feature_need_push_zeros_.empty();
    RowPushScratch local_scratch;
    if (need_zeros) {
      if (scratch == nullptr) {
        scratch = &local_scratch;
      }
      scratch->Prepare(num_features_);
    }
    for (int64_t k = 0; k < len; ++k) {
      const int32_t col = indices[k];
      if (col < 0 || col >= num_total_features_) {
        continue;
      }
      const int feature_idx = used_feature_map_[col];
      if (feature_idx >= 0) {
        if (need_zeros) {
          scratch->Mark(feature_idx);
        }
        const int group = feature2group_[feature_idx];
        const int sub_feature = feature2subfeature_[feature_idx];
        const double val = static_cast<double>(values[k]);
        feature_groups_[group]->PushData(tid, sub_feature, row_idx, val);
        if (has_raw_) {
          const int feat_ind = numeric_feature_map_[feature_idx];
          if (feat_ind >= 0) {
            raw_data_[feat_ind][row_idx] = static_cast<float>(val);
            if (has_raw_double_) {
              raw_data_double_[feat_ind][row_idx] = val;
            }
          }
        }
      }
    }
    if (need_zeros) {
      FinishOneRow(tid, row_idx, *scratch);
    }
  }

  /*!
   * \brief Push a block of CSR rows directly from raw typed (indptr, indices, data)
   *        pointers without per-row heap allocations, using precomputed ColumnPushHandle
   *        tables and generation-counter zero-push tracking. Bit-identical to pushing
   *        every row through PushOneRow.
   */
  template <typename IndPtrT, typename DataT>
  void PushCSRRows(const IndPtrT* indptr, const int32_t* indices, const DataT* data,
                   int32_t nrow, data_size_t start_row, int push_threads, int tid_offset = 0);

  inline void PushOneData(int tid, data_size_t row_idx, int group, int feature_idx, int sub_feature, double value) {
    feature_groups_[group]->PushData(tid, sub_feature, row_idx, value);
    if (has_raw_) {
      int feat_ind = numeric_feature_map_[feature_idx];
      if (feat_ind >= 0) {
        raw_data_[feat_ind][row_idx] = static_cast<float>(value);
        if (has_raw_double_) {
          raw_data_double_[feat_ind][row_idx] = value;
        }
      }
    }
  }

  inline void InsertMetadataAt(data_size_t start_index,
    data_size_t count,
    const label_t* labels,
    const label_t* weights,
    const double* init_scores,
    const data_size_t* queries) {
    metadata_.InsertAt(start_index, count, labels, weights, init_scores, queries);
  }

  inline int RealFeatureIndex(int fidx) const {
    return real_feature_idx_[fidx];
  }

  inline int InnerFeatureIndex(int col_idx) const {
    return used_feature_map_[col_idx];
  }
  inline int Feature2Group(int feature_idx) const {
    return feature2group_[feature_idx];
  }
  inline int Feature2SubFeature(int feature_idx) const {
    return feature2subfeature_[feature_idx];
  }
  inline uint64_t GroupBinBoundary(int group_idx) const {
    return group_bin_boundaries_[group_idx];
  }

  inline std::vector<int> ValidFeatureIndices() const {
    std::vector<int> ret;
    for (int i = 0; i < num_total_features_; ++i) {
      if (used_feature_map_[i] >= 0) {
        ret.push_back(i);
      }
    }
    return ret;
  }
  void ReSize(data_size_t num_data);

  void CopySubrow(const Dataset* fullset, const data_size_t* used_indices, data_size_t num_used_indices,
                  bool need_meta_data, int zerocopy_cols_override = -1);

  void CopySubrowToDevice(const Dataset* fullset, const data_size_t* used_indices, data_size_t num_used_indices, bool need_meta_data, int gpu_device_id);

  MultiValBin* GetMultiBinFromSparseFeatures(const std::vector<uint32_t>& offsets) const;

  MultiValBin* GetMultiBinFromAllFeatures(const std::vector<uint32_t>& offsets,
                                          double sparse_threshold = MultiValBin::multi_val_bin_sparse_threshold) const;

  /*! \brief the average sparse_rate (share of rows in each feature's most frequent bin) from which the row-wise bin is
   *  sparse: MultiValBin::multi_val_bin_sparse_threshold, or on the CUDA learner when the dense bin is small enough
   *  (cuda_plan key dense_rowdata): +infinity (always dense) for quantized training, or 0.65 (max with host_threshold)
   *  for non-quantized training. A pure function of the features' bin layout, the arguments and the size rule's outcome,
   *  so the sites that lay out the row-wise offsets and fill the bin always agree. The size rule is
   *  DenseRowDataFits(DenseRowWiseBytes(num_data_), DeviceTotalMemory(this Dataset's gpu_device_id_)) unless a caller
   *  set it for the whole training with SetDenseRowDataFits (the multi-GPU ranks). */
  double RowWiseSparseThreshold(bool use_quantized_grad, bool is_cuda_tree_learner) const;

  /*! \brief bytes of the dense row-wise bin of this Dataset's features over num_rows rows: rows x columns (one per
   *  dense group, one per feature of a multi-val group) x the widest feature's width (1, 2 or 4 bytes) */
  double DenseRowWiseBytes(int64_t num_rows) const;

  /*! \brief dense_rowdata's size rule: the dense row-wise bin is taken iff it needs at most kDenseRowDataMaxDeviceShare
   *  (0.25) of the device's TOTAL memory; an unknown memory (0) never fits. Pure. */
  static bool DenseRowDataFits(double dense_bytes, size_t device_total_memory);

  /*! \brief total memory of CUDA device device_id (cudaDeviceProp::totalGlobalMem; never the free memory), 0 when it
   *  cannot be read or without CUDA */
  static size_t DeviceTotalMemory(int device_id);

  /*! \brief multi-GPU: the size rule's outcome decided ONCE for the whole training (largest per-rank row count, smallest
   *  total memory over the ranks' devices) and handed to every rank's Dataset, so all ranks lay out the same row-wise
   *  bin and all-reduce histograms of one shape. RowWiseSparseThreshold then uses it instead of this Dataset's own
   *  row count and device. */
  void SetDenseRowDataFits(bool fits) { dense_rowdata_fits_ = fits ? 1 : 0; }

  template <bool USE_QUANT_GRAD, int HIST_BITS>
  TrainingShareStates* GetShareStates(
      score_t* gradients, score_t* hessians,
      const std::vector<int8_t>& is_feature_used, bool is_constant_hessian,
      bool force_col_wise, bool force_row_wise, const int num_grad_quant_bins,
      bool is_cuda_tree_learner = false, bool deterministic = false) const;

  /*! \brief Internal test-only seam (not part of the public API) for Dataset::GetShareStates timing branch: 0 = measure, 1 = force col-wise, 2 = force row-wise. */
  static void SetShareStateTimingOverrideForTest(int mode);

  FALCATA_EXPORT void FinishLoad();

  bool SetFieldFromArrow(const char* field_name, struct ArrowArrayStream* stream);

  bool SetFieldFromArrow(const char* field_name, int64_t n_chunks,
                         struct ArrowArray* chunks, struct ArrowSchema* schema);

  /*!
  * \brief Number of times the metadata fields were set. An objective or metric built from this Dataset's metadata
  *        holds pointers into it (labels, weights, query boundaries), so it must be rebuilt once this changes.
  */
  inline uint64_t field_version() const { return field_version_; }

  /*!
  * \brief Put a label stashed from metadata() back
  * \param stash The label
  * \param field_version field_version() when it was stashed: to Boosters on this Dataset nothing has changed
  * \param target_version target_version() when it was stashed
  */
  void RestoreLabel(Metadata::StashedLabel* stash, uint64_t field_version, uint64_t target_version);

  /*! \brief Take the label out of the Dataset, see Metadata::StashLabel */
  void StashLabel(Metadata::StashedLabel* stash) { metadata_.StashLabel(stash); }

  /*! \brief Number of times the labels or weights were set (a subset of the changes field_version() counts) */
  inline uint64_t target_version() const { return target_version_; }

  /*!
  * \brief Undo the target_version() count of temporary labels and weights, once the original values are set again.
  *        field_version() keeps counting: the values may be stored elsewhere now.
  */
  inline void RestoreTargetVersion(uint64_t target_version) { target_version_ = target_version; }

  FALCATA_EXPORT bool SetFloatField(const char* field_name, const float* field_data, data_size_t num_element);

  FALCATA_EXPORT bool SetDoubleField(const char* field_name, const double* field_data, data_size_t num_element);

  FALCATA_EXPORT bool SetIntField(const char* field_name, const int* field_data, data_size_t num_element);

  FALCATA_EXPORT bool GetFloatField(const char* field_name, data_size_t* out_len, const float** out_ptr);

  FALCATA_EXPORT bool GetDoubleField(const char* field_name, data_size_t* out_len, const double** out_ptr);

  FALCATA_EXPORT bool GetIntField(const char* field_name, data_size_t* out_len, const int** out_ptr);

  /*!
  * \brief Save current dataset into binary file, will save to "filename.bin"
  */
  FALCATA_EXPORT void SaveBinaryFile(const char* bin_filename);

  /*!
   * \brief Serialize the overall Dataset definition/schema to a binary buffer (i.e., without data)
   */
  FALCATA_EXPORT void SerializeReference(ByteBuffer* out);

  FALCATA_EXPORT void DumpTextFile(const char* text_filename);

  FALCATA_EXPORT void CopyFeatureMapperFrom(const Dataset* dataset);

  FALCATA_EXPORT void CreateValid(const Dataset* dataset, bool force_dense = false, int zerocopy_cols_override = -1);

  void InitTrain(const std::vector<int8_t>& is_feature_used,
                 TrainingShareStates* share_state) const;

  // O(mtry) col-wise histogram construction restricted strictly to inner_features (zero O(p) scan).
  FALCATA_EXPORT void ConstructHistogramsForFeatureList(
      const std::vector<int>& inner_features,
      const data_size_t* data_indices, data_size_t num_data,
      const score_t* gradients, const score_t* hessians,
      score_t* ordered_gradients, score_t* ordered_hessians,
      TrainingShareStates* share_state, hist_t* hist_data) const;

  template <bool USE_INDICES, bool USE_HESSIAN, bool USE_QUANT_GRAD, int HIST_BITS>
  void ConstructHistogramsInner(const std::vector<int8_t>& is_feature_used,
                                const data_size_t* data_indices,
                                data_size_t num_data, const score_t* gradients,
                                const score_t* hessians,
                                score_t* ordered_gradients,
                                score_t* ordered_hessians,
                                TrainingShareStates* share_state,
                                hist_t* hist_data) const;

  template <bool USE_INDICES, bool ORDERED, bool USE_QUANT_GRAD, int HIST_BITS>
  void ConstructHistogramsMultiVal(const data_size_t* data_indices,
                                   data_size_t num_data,
                                   const score_t* gradients,
                                   const score_t* hessians,
                                   TrainingShareStates* share_state,
                                   hist_t* hist_data) const;

  template <bool USE_QUANT_GRAD, int HIST_BITS>
  inline void ConstructHistograms(
      const std::vector<int8_t>& is_feature_used,
      const data_size_t* data_indices, data_size_t num_data,
      const score_t* gradients, const score_t* hessians,
      score_t* ordered_gradients, score_t* ordered_hessians,
      TrainingShareStates* share_state, hist_t* hist_data) const {
    if (num_data <= 0) {
      return;
    }
    bool use_indices = data_indices != nullptr && (num_data < num_data_);
    if (share_state->is_constant_hessian) {
      if (use_indices) {
        ConstructHistogramsInner<true, false, USE_QUANT_GRAD, HIST_BITS>(
            is_feature_used, data_indices, num_data, gradients, hessians,
            ordered_gradients, ordered_hessians, share_state, hist_data);
      } else {
        ConstructHistogramsInner<false, false, USE_QUANT_GRAD, HIST_BITS>(
            is_feature_used, data_indices, num_data, gradients, hessians,
            ordered_gradients, ordered_hessians, share_state, hist_data);
      }
    } else {
      if (use_indices) {
        ConstructHistogramsInner<true, true, USE_QUANT_GRAD, HIST_BITS>(
            is_feature_used, data_indices, num_data, gradients, hessians,
            ordered_gradients, ordered_hessians, share_state, hist_data);
      } else {
        ConstructHistogramsInner<false, true, USE_QUANT_GRAD, HIST_BITS>(
            is_feature_used, data_indices, num_data, gradients, hessians,
            ordered_gradients, ordered_hessians, share_state, hist_data);
      }
    }
  }

  void FixHistogram(int feature_idx, double sum_gradient, double sum_hessian, hist_t* data) const;

  template <typename PACKED_HIST_BIN_T, typename PACKED_HIST_ACC_T, int HIST_BITS_BIN, int HIST_BITS_ACC>
  void FixHistogramInt(int feature_idx, int64_t sum_gradient_and_hessian, hist_t* data) const;

  inline data_size_t Split(int feature, const uint32_t* threshold,
                           int num_threshold, bool default_left,
                           const data_size_t* data_indices,
                           data_size_t cnt, data_size_t* lte_indices,
                           data_size_t* gt_indices) const {
    const int group = feature2group_[feature];
    const int sub_feature = feature2subfeature_[feature];
    return feature_groups_[group]->Split(
        sub_feature, threshold, num_threshold, default_left, data_indices,
        cnt, lte_indices, gt_indices);
  }

  inline int FeatureNumBin(int i) const {
    const int group = feature2group_[i];
    const int sub_feature = feature2subfeature_[i];
    return feature_groups_[group]->bin_mappers_[sub_feature]->num_bin();
  }

  inline int FeatureGroupNumBin(int group) const {
    return feature_groups_[group]->num_total_bin_;
  }

  inline const BinMapper* FeatureBinMapper(int i) const {
    const int group = feature2group_[i];
    const int sub_feature = feature2subfeature_[i];
    return feature_groups_[group]->bin_mappers_[sub_feature].get();
  }

  inline const Bin* FeatureGroupBin(int group) const {
    return feature_groups_[group]->bin_data_.get();
  }

  inline BinIterator* FeatureIterator(int i) const {
    const int group = feature2group_[i];
    const int sub_feature = feature2subfeature_[i];
    return feature_groups_[group]->SubFeatureIterator(sub_feature);
  }

  inline BinIterator* FeatureGroupIterator(int group) const {
    return feature_groups_[group]->FeatureGroupIterator();
  }

  inline bool IsMultiGroup(int i) const {
    return feature_groups_[i]->is_multi_val_;
  }

  inline size_t FeatureGroupSizesInByte(int group) const {
    return feature_groups_[group]->FeatureGroupSizesInByte();
  }

  inline void* FeatureGroupData(int group) const {
    return feature_groups_[group]->FeatureGroupData();
  }

  const void* GetColWiseData(
    const int feature_group_index,
    const int sub_feature_index,
    uint8_t* bit_type,
    bool* is_sparse,
    std::vector<BinIterator*>* bin_iterator,
    const int num_threads) const;

  const void* GetColWiseData(
    const int feature_group_index,
    const int sub_feature_index,
    uint8_t* bit_type,
    bool* is_sparse,
    BinIterator** bin_iterator) const;

  inline double RealThreshold(int i, uint32_t threshold) const {
    const int group = feature2group_[i];
    const int sub_feature = feature2subfeature_[i];
    return feature_groups_[group]->bin_mappers_[sub_feature]->BinToValue(threshold);
  }

  // given a real threshold, find the closest threshold bin
  inline uint32_t BinThreshold(int i, double threshold_double) const {
    const int group = feature2group_[i];
    const int sub_feature = feature2subfeature_[i];
    return feature_groups_[group]->bin_mappers_[sub_feature]->ValueToBin(threshold_double);
  }

  /*!
  * \brief Get meta data pointer
  * \return Pointer of meta data
  */
  inline const Metadata& metadata() const { return metadata_; }

  inline Metadata* mutable_metadata() { return &metadata_; }

  #ifdef USE_CUDA
  /*! \brief Number of retired host FeatureGroups kept alive for aliased CUDA column views (testing/diagnostics). */
  size_t num_retired_feature_groups() const {
    std::lock_guard<std::mutex> lock(cuda_column_data_mutex_);
    return retired_feature_groups_.size();
  }
  /*! \brief Number of retired CUDAColumnData objects kept alive for older consumers (testing/diagnostics). */
  size_t num_retired_cuda_column_data() const {
    std::lock_guard<std::mutex> lock(cuda_column_data_mutex_);
    return retired_cuda_column_data_.size();
  }
  #endif  // USE_CUDA

  /*! \brief Get Number of used features */
  inline int num_features() const { return num_features_; }

  /*! \brief Get number of numeric features */
  inline int num_numeric_features() const { return num_numeric_features_; }

  /*! \brief Get Number of feature groups */
  inline int num_feature_groups() const { return num_groups_;}

  /*! \brief Get Number of total features */
  inline int num_total_features() const { return num_total_features_; }

  /*! \brief Get the index of label column */
  inline int label_idx() const { return label_idx_; }

  /*! \brief Get names of current data set */
  inline const std::vector<std::string>& feature_names() const { return feature_names_; }

  /*! \brief Get content of parser config file */
  inline const std::string parser_config_str() const { return parser_config_str_; }

  /*!
   * \brief The name a feature is stored under: ' ', '\n' and '\r' become '_', because the text model keeps the names on
   *        one space-separated line. Comparisons against user-given names (validate_features) must apply it too.
   */
  static std::string StoredFeatureName(std::string name) {
    std::replace_if(name.begin(), name.end(), [](char c) { return c == ' ' || c == '\n' || c == '\r'; }, '_');
    return name;
  }

  inline void set_feature_names(const std::vector<std::string>& feature_names) {
    if (feature_names.size() != static_cast<size_t>(num_total_features_)) {
      Log::Fatal("Size of feature_names error, should equal with total number of features");
    }
    std::vector<std::string> candidate(feature_names);
    std::unordered_set<std::string> feature_name_set;
    // replace ' ', '\n' and '\r' in feature_names with '_': the text model stores the names on one space-separated
    // line, so a newline in a name (or an empty name) trained fine and then failed to load ("Wrong size of
    // feature_names"), which flc.train hit in its own final round trip
    bool spaceInFeatureName = false;
    for (size_t i = 0; i < candidate.size(); ++i) {
      auto& feature_name = candidate[i];
      if (feature_name.empty()) {
        Log::Fatal("Feature name %zu is empty; every feature needs a name the model file can store", i);
      }
      // check JSON
      if (!Common::CheckAllowedJSON(feature_name)) {
        Log::Fatal("Do not support special JSON characters in feature name.");
      }
      if (feature_name.find_first_of(" \n\r") != std::string::npos) {
        spaceInFeatureName = true;
        feature_name = StoredFeatureName(feature_name);
      }
      if (feature_name_set.count(feature_name) > 0) {
        Log::Fatal("Feature (%s) appears more than one time.", feature_name.c_str());
      }
      feature_name_set.insert(feature_name);
    }
    feature_names_ = std::move(candidate);
    if (spaceInFeatureName) {
      Log::Warning("Found whitespace in feature_names, replace with underlines");
    }
  }

  inline std::vector<std::string> feature_infos() const {
    std::vector<std::string> bufs;
    for (int i = 0; i < num_total_features_; ++i) {
      int fidx = used_feature_map_[i];
      if (fidx < 0) {
        bufs.push_back("none");
      } else {
        const auto bin_mapper = FeatureBinMapper(fidx);
        bufs.push_back(bin_mapper->bin_info_string());
      }
    }
    return bufs;
  }

  /*! \brief Get Number of data */
  inline data_size_t num_data() const { return num_data_; }

  inline const std::string& device_type() const { return device_type_; }

  inline int gpu_device_id() const { return gpu_device_id_; }

  /*! \brief Whether FinishLoad has run: the bins are only complete (and readable) after it. */
  inline bool is_finish_load() const { return is_finish_load_; }

  /*! \brief Get whether FinishLoad is automatically called when pushing last row. */
  inline bool wait_for_manual_finish() const { return wait_for_manual_finish_; }

  /*! \brief Get the maximum number of OpenMP threads to allocate for. */
  inline int omp_max_threads() const { return omp_max_threads_; }

  /*! \brief Configured OpenMP thread budget for follow-up operations on this Dataset (0 = default). */
  inline int num_threads() const { return num_threads_; }
  inline void set_num_threads(int num_threads) { num_threads_ = num_threads; }

  /*! \brief Set whether the Dataset is finished automatically when last row is pushed or with a manual
   *         MarkFinished API call.  Set to true for thread-safe streaming and/or if will be coalesced later.
   *         FinishLoad should not be called on any Dataset that will be coalesced.
   */
  inline void set_wait_for_manual_finish(bool value) {
    std::lock_guard<std::mutex> lock(mutex_);
    wait_for_manual_finish_ = value;
  }

  /*! \brief Disable copy */
  Dataset& operator=(const Dataset&) = delete;
  /*! \brief Disable copy */
  Dataset(const Dataset&) = delete;

  void AddFeaturesFrom(Dataset* other);

  /*! \brief Get has_raw_ */
  inline bool has_raw() const { return has_raw_; }

  /*! \brief Set has_raw_ */
  inline void SetHasRaw(bool has_raw) { has_raw_ = has_raw; }

  /*! \brief Get has_raw_double_ */
  inline bool has_raw_double() const { return has_raw_double_; }

  /*! \brief Set has_raw_double_ */
  inline void SetHasRawDouble(bool has_raw_double) { has_raw_double_ = has_raw_double; }

  /*! \brief Resize raw_data_ (and raw_data_double_ when enabled) */
  inline void ResizeRaw(int num_rows) {
    if (static_cast<int>(raw_data_.size()) > num_numeric_features_) {
      raw_data_.resize(num_numeric_features_);
    }
    for (size_t i = 0; i < raw_data_.size(); ++i) {
      raw_data_[i].resize(num_rows);
    }
    int curr_size = static_cast<int>(raw_data_.size());
    for (int i = curr_size; i < num_numeric_features_; ++i) {
      raw_data_.push_back(std::vector<float>(num_rows, 0));
    }
    if (has_raw_double_) {
      if (static_cast<int>(raw_data_double_.size()) > num_numeric_features_) {
        raw_data_double_.resize(num_numeric_features_);
      }
      for (size_t i = 0; i < raw_data_double_.size(); ++i) {
        raw_data_double_[i].resize(num_rows);
      }
      int curr_d = static_cast<int>(raw_data_double_.size());
      for (int i = curr_d; i < num_numeric_features_; ++i) {
        raw_data_double_.push_back(std::vector<double>(num_rows, 0.0));
      }
    }
  }

  /*! \brief Get pointer to raw_data_ feature */
  inline const float* raw_index(int feat_ind) const {
    return raw_data_[numeric_feature_map_[feat_ind]].data();
  }

  /*! \brief Get pointer to double-precision raw feature data (nullptr if unavailable) */
  inline const double* raw_index_double(int feat_ind) const {
    if (!has_raw_double_) {
      return nullptr;
    }
    const int num_idx = numeric_feature_map_[feat_ind];
    if (num_idx < 0 || static_cast<size_t>(num_idx) >= raw_data_double_.size()) {
      return nullptr;
    }
    return raw_data_double_[num_idx].data();
  }

  inline uint32_t feature_max_bin(const int inner_feature_index) const {
    const int feature_group_index = Feature2Group(inner_feature_index);
    const int sub_feature_index = feature2subfeature_[inner_feature_index];
    return feature_groups_[feature_group_index]->feature_max_bin(sub_feature_index);
  }

  inline uint32_t feature_min_bin(const int inner_feature_index) const {
    const int feature_group_index = Feature2Group(inner_feature_index);
    const int sub_feature_index = feature2subfeature_[inner_feature_index];
    return feature_groups_[feature_group_index]->feature_min_bin(sub_feature_index);
  }

  inline const void* GetDenseFeatureData(const int inner_feature_index,
                                         uint8_t* bit_type,
                                         uint32_t* min_bin,
                                         uint32_t* max_bin,
                                         uint32_t* most_freq_bin) const {
    const int feature_group_index = Feature2Group(inner_feature_index);
    const int sub_feature_index = feature2subfeature_[inner_feature_index];
    return feature_groups_[feature_group_index]->GetDenseSubFeatureData(
        sub_feature_index, bit_type, min_bin, max_bin, most_freq_bin);
  }

  inline bool ForEachFeatureNonDefault(
      const int inner_feature_index,
      uint32_t* out_most_freq_bin,
      const std::function<bool(data_size_t, uint32_t)>& fn) const {
    const int feature_group_index = Feature2Group(inner_feature_index);
    const int sub_feature_index = feature2subfeature_[inner_feature_index];
    return feature_groups_[feature_group_index]->ForEachSubFeatureNonDefault(
        sub_feature_index, num_data_, out_most_freq_bin, fn);
  }

  /*!
  * \brief Construct a finalized Dataset directly from pre-populated dense sub-byte (1-bit/2-bit)
  *        BinMappers and Bins without ever expanding values to bytes or floats on the host.
  */
  void ConstructFromPreloadedSubByte(
      data_size_t num_data,
      int num_total_features,
      std::vector<std::unique_ptr<BinMapper>>&& mappers,
      std::vector<std::unique_ptr<Bin>>&& bins,
      const std::vector<std::string>& feature_names,
      const Config& io_config);

  /*!
  * \brief Query per-feature stored bit width (1, 2, 4, 8, 16, 32; 0 if sparse or unused)
  *        and total host bin bytes across all feature groups.
  */
  void GetFeatureBitWidths(std::vector<uint8_t>* out_bit_widths,
                           uint64_t* out_host_bin_bytes) const;

  static std::unique_ptr<Dataset> CreateFromPackedBits(
      const uint8_t* data, int32_t nrow, int32_t ncol, int32_t bits_per_value,
      int32_t row_major, int32_t bitorder_msb, int32_t missing_code, const char* parameters);

  static std::unique_ptr<Dataset> CreateFromPlinkBed(
      const char* bed_path, const char* bim_path, const char* fam_path,
      int32_t n_samples, int32_t n_variants, int32_t a1_dosage,
      int32_t load_fam_label, const char* parameters);

  static std::unique_ptr<Dataset> CreateFromPlinkPgen(
      const char* pgen_path, const char* pvar_path, const char* psam_path,
      int32_t n_samples, int32_t n_variants, const char* parameters);

  #ifdef USE_CUDA

  /*! \brief Device columns for this dataset, uploaded on first use.
   *
   * Lazy so that a dataset which is never trained on -- one that is only
   * subset, or only predicted from on the host -- costs no device
   * memory. This accessor is the single point through which every
   * consumer reaches the columns, so the upload cannot be missed.
   */
  FALCATA_EXPORT const CUDAColumnData* cuda_column_data() const;

  #endif  // USE_CUDA

  /*! \brief Whether the device columns are resident right now.
   *  Does NOT upload them -- callers use this to choose between a
   *  device-to-device copy and a host build.
   *
   *  Reads the pointer without the lock on purpose: this only picks
   *  between two paths that are both correct, so a stale answer costs
   *  at most a suboptimal choice. Answering "resident" about columns
   *  another thread has just released is still safe, because the
   *  device path reaches them through cuda_column_data(), which
   *  re-uploads if they are gone.
   */
  bool has_cuda_column_data() const {
    #ifdef USE_CUDA
    return cuda_column_data_ != nullptr;
    #else
    return false;
    #endif  // USE_CUDA
  }

  /*! \brief Upload the device columns if they are not resident yet.
   *  No-op unless device_type_ is cuda, and on CPU-only builds.
   *  Declared outside USE_CUDA so callers -- including the C API -- do
   *  not have to branch on how the library was compiled. */
  void EnsureCUDAColumnData() const;

  /*! \brief Drop the device columns, keeping the host side intact.
   *
   * The next cuda_column_data() re-uploads them, so this is a memory
   * hint rather than a teardown: a caller done with a dataset on the
   * device returns the memory without destroying the object. No-op on
   * CPU-only builds.
   */
  void ReleaseCUDAColumnData();

 private:
  void SerializeHeader(BinaryWriter* serializer);

  size_t GetSerializedHeaderSize();

  void CreateCUDAColumnData() const;

  #ifdef USE_CUDA
  /*! \brief Whether the CUDA row data can be built directly from column bins,
   *  making the host multi-val bin build in GetShareStates unnecessary
   *  (FALCATA_FAST_ROWDATA). */
  bool CanSkipHostMultiValBinForCUDA(double row_wise_sparse_threshold) const;
  #endif  // USE_CUDA

  void CopySubrowHostPart(const Dataset* fullset, const data_size_t* used_indices, data_size_t num_used_indices, bool need_meta_data);

  std::string data_filename_;
  /*! \brief Store used features */
  std::vector<std::unique_ptr<FeatureGroup>> feature_groups_;
  /*! \brief Mapper from real feature index to used index*/
  std::vector<int> used_feature_map_;
  /*! \brief Number of used features*/
  int num_features_ = 0;
  /*! \brief Number of total features*/
  int num_total_features_ = 0;
  /*! \brief Number of total data*/
  data_size_t num_data_ = 0;
  /*! \brief Store some label level data*/
  Metadata metadata_;
  /*! \brief index of label column */
  int label_idx_ = 0;
  /*! \brief Column read from this file. CreateValid aligns label_idx_ to the reference. */
  int file_label_idx_ = 0;
  /*! \brief store feature names */
  std::vector<std::string> feature_names_;
  /*! \brief serialized versions */
  static const int kSerializedReferenceVersionLength;
  static const char* serialized_reference_version;
  static const char* binary_file_token;
  static const char* binary_serialized_reference_token;
  int num_groups_ = 0;
  std::vector<int> real_feature_idx_;
  std::vector<int> feature2group_;
  std::vector<int> feature2subfeature_;
  std::vector<uint64_t> group_bin_boundaries_;
  std::vector<int> group_feature_start_;
  std::vector<int> group_feature_cnt_;
  bool is_finish_load_ = false;
  int max_bin_ = 0;
  std::vector<int32_t> max_bin_by_feature_;
  std::vector<std::vector<double>> forced_bin_bounds_;
  int bin_construct_sample_cnt_ = 0;
  int min_data_in_bin_ = 0;
  bool use_missing_ = false;
  bool zero_as_missing_ = false;
  std::vector<int> feature_need_push_zeros_;
  std::vector<std::vector<float>> raw_data_;
  std::vector<std::vector<double>> raw_data_double_;
  bool wait_for_manual_finish_ = false;
  int omp_max_threads_ = -1;
  int num_threads_ = 0;
  /*! \brief External threads registered by InitStreaming; 0 when the Dataset was not initialized for streaming */
  int streaming_num_threads_ = 0;
  /*! \brief Incremented by every Set*Field call (label, weight, group, ...), see field_version() */
  uint64_t field_version_ = 0;
  /*! \brief Incremented when the label or weight field is set, see target_version() */
  uint64_t target_version_ = 0;
  bool has_raw_ = false;
  bool has_raw_double_ = false;
  bool stage_efb_enable_sparse_ = true;
  bool force_dense_efb_output_ = false;
  /*! map feature (inner index) to its index in the list of numeric (non-categorical) features */
  std::vector<int> numeric_feature_map_;
  int num_numeric_features_ = 0;
  std::string device_type_;
  int gpu_device_id_ = -1;
  /*! \brief upload sparse columns as (row, value) pairs (cuda_compressed_sparse_columns) */
  bool cuda_compressed_sparse_columns_ = false;
  /*! \brief dataset-level zerocopy_cols policy (-1: unset/follow global plan, or FalcataPlan::kZeroCopyColsAuto/Always/Never) */
  int cuda_zerocopy_cols_ = -1;
  /*! \brief dense_rowdata's size rule set by SetDenseRowDataFits (0 no / 1 yes), or -1: decide from this Dataset */
  int dense_rowdata_fits_ = -1;
  /*! \brief mutex for threading safe call */
  std::mutex mutex_;

  #ifdef USE_CUDA
  bool CurrentFeatureGroupsBorrowedLocked() const;
  void ReclaimUnobservedAliasLocked() const;
  void RetireOrReclaimLocked(std::unique_ptr<CUDAColumnData>* slot) const;
  void RetireAliasedCUDAColumnDataLocked(bool replace_feature_groups,
                                         data_size_t new_num_data,
                                         bool preserve_prefix_rows);

  /*! \brief Host FeatureGroups retired before mutation/replacement while an
   *  active or retired CUDAColumnData aliases their THP buffers zero-copy.
   *  Declared BEFORE cuda_column_data_ and retired_cuda_column_data_ so all
   *  device views are destroyed before any borrowed host buffers are freed. */
  std::vector<std::unique_ptr<FeatureGroup>> retired_feature_groups_;
  /*! \brief True when at least one retired CUDAColumnData still borrows a host
   *  bin buffer from the current feature_groups_ generation (e.g. after AddFeaturesFrom). */
  mutable bool feature_groups_borrowed_by_retired_ = false;
  /*! \brief Device columns. Mutable and mutex-guarded: they are built on
   *  demand from the const accessor, concurrently on the NCCL path. */
  mutable std::unique_ptr<CUDAColumnData> cuda_column_data_;
  /*! \brief Reusable CopySubrow target stashed across Dataset::ReSize() so an
   *  immediate CopySubrow() keeps zero-reallocation reuse while a direct
   *  cuda_column_data() read rebuilds fresh columns with the new row count. */
  mutable std::unique_ptr<CUDAColumnData> reusable_subrow_column_data_;
  /*! \brief Columns replaced by AddFeaturesFrom or ReSize while a Booster or view may still
   *  hold them; freed with the Dataset. */
  mutable std::vector<std::unique_ptr<CUDAColumnData>> retired_cuda_column_data_;
  /*! \brief Guards the lazy upload against two threads racing to build it. */
  mutable std::mutex cuda_column_data_mutex_;
  /*! \brief per-group expected bin bytes captured by GPUBinDenseRows under
   *  FALCATA_GPU_CONSTRUCT_VERIFY=1; compared against the host-binned
   *  storage in FinishLoad */
  std::vector<std::vector<uint8_t>> gpu_bin_verify_data_;
  #endif  // USE_CUDA

  std::string parser_config_str_;
};

}  // namespace Falcata

#endif   // FALCATA_INCLUDE_FALCATA_DATASET_H_
