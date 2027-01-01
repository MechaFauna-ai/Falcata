/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_TREELEARNER_PARALLEL_TREE_LEARNER_H_
#define FALCATA_SRC_TREELEARNER_PARALLEL_TREE_LEARNER_H_

#include <Falcata/network.h>
#include <Falcata/utils/array_args.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "serial_tree_learner.h"

namespace Falcata {

/*!
 * \brief Check that the parameters the machines must share have the same value on every machine. The parallel
 *        learners exchange buffers sized from num_leaves, max_cat_threshold and top_k, split the leaves the
 *        machines agree on, and lay out the histogram exchange from the features each machine sampled
 *        (feature_fraction*, feature_fraction_seed), and min_data_in_leaf decides from the global leaf counts
 *        whether a machine searches a leaf (and joins that search's collectives): a machine with a different
 *        value, or a different parallel learner, read or split past its own arrays (SEGV in SplitInner with
 *        num_leaves 4 against 63, in GlobalVoting with data against voting, heap-buffer-overflow with
 *        feature_fraction 0.5 against 1, and in CopyLocalHistogram with min_data_in_leaf 100 against 1 once
 *        one machine skipped the root search and the collectives fell out of step).
 *        Called at the start of every tree, which every machine trains (a reset_parameter may run on one machine
 *        only), as one allreduce by max of the values and their bitwise complements.
 */
inline void CheckParallelConfigAgrees(const Config& config, bool voting) {
  auto bits = [](double value) {
    int64_t out;
    std::memcpy(&out, &value, sizeof(out));
    return out;
  };
  static const char* const kNames[] = {"tree_learner", "num_leaves", "max_depth", "max_cat_threshold", "top_k",
                                       "feature_fraction", "feature_fraction_bylevel", "feature_fraction_bynode",
                                       "feature_fraction_seed",
                                       "min_data_in_leaf"};
  const int64_t values[] = {voting ? 2 : 1, config.num_leaves, config.max_depth, config.max_cat_threshold,
                            voting ? config.top_k : 0, bits(config.feature_fraction),
                            bits(config.feature_fraction_bylevel), bits(config.feature_fraction_bynode),
                            config.feature_fraction_seed,
                            config.min_data_in_leaf};
  constexpr int kNum = sizeof(values) / sizeof(values[0]);
  std::vector<int64_t> local(2 * kNum), global(2 * kNum);
  for (int i = 0; i < kNum; ++i) {
    local[i] = values[i];
    local[kNum + i] = ~values[i];  // max of the complements is the complement of the min
  }
  Network::Allreduce(reinterpret_cast<char*>(local.data()), static_cast<comm_size_t>(sizeof(int64_t) * 2 * kNum),
                     sizeof(int64_t), reinterpret_cast<char*>(global.data()),
                     [](const char* src, char* dst, int type_size, comm_size_t len) {
                       for (comm_size_t pos = 0; pos < len; pos += type_size) {
                         int64_t a, b;
                         std::memcpy(&a, src + pos, sizeof(a));
                         std::memcpy(&b, dst + pos, sizeof(b));
                         b = std::max(a, b);
                         std::memcpy(dst + pos, &b, sizeof(b));
                       }
                     });
  for (int i = 0; i < kNum; ++i) {
    if (global[i] != ~global[kNum + i]) {
      Log::Fatal("Parameter %s differs across machines: parallel training needs the same value on every machine",
                 kNames[i]);
    }
  }
}

/*!
* \brief Feature parallel learning algorithm.
*        Different machine will find best split on different features, then sync global best split
*        It is recommended used when #data is small or #feature is large
*/
template <typename TREELEARNER_T>
class FeatureParallelTreeLearner: public TREELEARNER_T {
 public:
  explicit FeatureParallelTreeLearner(const Config* config);
  ~FeatureParallelTreeLearner();
  void Init(const Dataset* train_data, bool is_constant_hessian) override;

 protected:
  void BeforeTrain() override;
  void FindBestSplitsFromHistograms(const std::vector<int8_t>& is_feature_used, bool use_subtract, const Tree* tree) override;

 private:
  /*! \brief rank of local machine */
  int rank_;
  /*! \brief Number of machines of this parallel task */
  int num_machines_;
  /*! \brief Buffer for network send */
  std::vector<char> input_buffer_;
  /*! \brief Buffer for network receive */
  std::vector<char> output_buffer_;
};

/*!
* \brief Data parallel learning algorithm.
*        Workers use local data to construct histograms locally, then sync up global histograms.
*        It is recommended used when #data is large or #feature is small
*/
template <typename TREELEARNER_T>
class DataParallelTreeLearner: public TREELEARNER_T {
 public:
  explicit DataParallelTreeLearner(const Config* config);
  ~DataParallelTreeLearner();
  void Init(const Dataset* train_data, bool is_constant_hessian) override;
  void ResetConfig(const Config* config) override;

 protected:
  void ResetTrainingDataInner(const Dataset* train_data, bool is_constant_hessian, bool reset_multi_val_bin) override {
    TREELEARNER_T::ResetTrainingDataInner(train_data, is_constant_hessian, reset_multi_val_bin);
    if (reset_multi_val_bin) {
      ResetBuffers();
    }
  }

  // the global counts of the children: every machine partitions its rows by the same split
  void PartitionedChildCounts(int left_leaf, int right_leaf, data_size_t* left_count,
                              data_size_t* right_count) const override {
    std::vector<data_size_t> counts = {this->data_partition_->leaf_count(left_leaf),
                                       this->data_partition_->leaf_count(right_leaf)};
    counts = Network::GlobalSum(&counts);
    *left_count = counts[0];
    *right_count = counts[1];
  }

  // the root's rows on all machines (num_data_ is this machine's)
  data_size_t RootLeafCount() const override { return global_data_count_in_leaf_[0]; }
  bool IsDataParallel() const override { return true; }

 protected:
  void BeforeTrain() override;
  void FindBestSplits(const Tree* tree) override;
  void FindBestSplitsFromHistograms(const std::vector<int8_t>& is_feature_used, bool use_subtract, const Tree* tree) override;
  bool Split(Tree* tree, int best_Leaf, int* left_leaf, int* right_leaf) override;

  inline data_size_t GetGlobalDataCountInLeaf(int leaf_idx) const override {
    if (leaf_idx >= 0) {
      return global_data_count_in_leaf_[leaf_idx];
    } else {
      return 0;
    }
  }

  void PrepareBufferPos(
    const std::vector<std::vector<int>>& feature_distribution,
    std::vector<comm_size_t>* block_start,
    std::vector<comm_size_t>* block_len,
    std::vector<comm_size_t>* buffer_write_start_pos,
    std::vector<comm_size_t>* buffer_read_start_pos,
    comm_size_t* reduce_scatter_size,
    size_t hist_entry_size);

 private:
  /*! \brief Size the collective buffers from the histogram layout of the training data */
  void ResetBuffers();
  /*! \brief Rank of local machine */
  int rank_;
  /*! \brief Number of machines of this parallel task */
  int num_machines_;
  /*! \brief Buffer for network send */
  std::vector<char, Common::AlignmentAllocator<char, 32>> input_buffer_;
  /*! \brief Buffer for network receive */
  std::vector<char, Common::AlignmentAllocator<char, 32>> output_buffer_;
  /*! \brief different machines will aggregate histograms for different features,
       use this to mark local aggregate features*/
  std::vector<bool> is_feature_aggregated_;
  /*! \brief Block start index for reduce scatter */
  std::vector<comm_size_t> block_start_;
  /*! \brief Block size for reduce scatter */
  std::vector<comm_size_t> block_len_;
  /*! \brief Write positions for feature histograms */
  std::vector<comm_size_t> buffer_write_start_pos_;
  /*! \brief Read positions for local feature histograms */
  std::vector<comm_size_t> buffer_read_start_pos_;
  /*! \brief Size for reduce scatter */
  comm_size_t reduce_scatter_size_;
  /*! \brief Store global number of data in leaves  */
  std::vector<data_size_t> global_data_count_in_leaf_;
};

/*!
* \brief Voting based data parallel learning algorithm.
* Like data parallel, but not aggregate histograms for all features.
* Here using voting to reduce features, and only aggregate histograms for selected features.
* When #data is large and #feature is large, you can use this to have better speed-up
*/
template <typename TREELEARNER_T>
class VotingParallelTreeLearner: public TREELEARNER_T {
 public:
  explicit VotingParallelTreeLearner(const Config* config);
  ~VotingParallelTreeLearner() { }
  void Init(const Dataset* train_data, bool is_constant_hessian) override;
  void ResetConfig(const Config* config) override;
  std::unique_ptr<TreeLearner::DrawState> SaveDrawState() override;
  void RestoreDrawState(const TreeLearner::DrawState* state) override;

 protected:
  void ResetTrainingDataInner(const Dataset* train_data, bool is_constant_hessian, bool reset_multi_val_bin) override;

  // the global counts of the children: every machine partitions its rows by the same split
  void PartitionedChildCounts(int left_leaf, int right_leaf, data_size_t* left_count,
                              data_size_t* right_count) const override {
    std::vector<data_size_t> counts = {this->data_partition_->leaf_count(left_leaf),
                                       this->data_partition_->leaf_count(right_leaf)};
    counts = Network::GlobalSum(&counts);
    *left_count = counts[0];
    *right_count = counts[1];
  }

  // the root output from the global sums (smaller_leaf_splits_ holds this machine's)
  const LeafSplits* RootLeafSplits() const override { return smaller_leaf_splits_global_.get(); }
  data_size_t RootLeafCount() const override { return global_data_count_in_leaf_[0]; }
  bool IsDataParallel() const override { return true; }

 protected:
  void BeforeTrain() override;
  bool BeforeFindBestSplit(const Tree* tree, int left_leaf, int right_leaf) override;
  void FindBestSplits(const Tree* tree) override;
  void FindBestSplitsFromHistograms(const std::vector<int8_t>& is_feature_used, bool use_subtract, const Tree* tree) override;
  bool Split(Tree* tree, int best_Leaf, int* left_leaf, int* right_leaf) override;

  inline data_size_t GetGlobalDataCountInLeaf(int leaf_idx) const override {
    if (leaf_idx >= 0) {
      return global_data_count_in_leaf_[leaf_idx];
    } else {
      return 0;
    }
  }
  /*!
  * \brief Perform global voting
  * \param leaf_idx index of leaf
  * \param splits All splits from local voting
  * \param out Result of global voting, only store feature indices
  */
  void GlobalVoting(int leaf_idx, const std::vector<LightSplitInfo>& splits,
    std::vector<int>* out);
  /*!
  * \brief Copy local histogram to buffer
  * \param smaller_top_features Selected features for smaller leaf
  * \param larger_top_features Selected features for larger leaf
  */
  void CopyLocalHistogram(const std::vector<int>& smaller_top_features,
    const std::vector<int>& larger_top_features);

 private:
  /*! \brief Clamp top_k_ from config_ and size the collective buffers from it and max_cat_threshold */
  void ResetTopKAndBuffers();
  /*! \brief Lay the global histograms out like the training data's and point them at feature_metas_ */
  void ResetGlobalHistograms();
  /*! \brief Tree config used in local mode */
  Config local_config_;
  /*! \brief Voting size */
  int top_k_;
  /*! \brief Rank of local machine*/
  int rank_;
  /*! \brief Number of machines */
  int num_machines_;
  /*! \brief Buffer for network send */
  std::vector<char> input_buffer_;
  /*! \brief Buffer for network receive */
  std::vector<char> output_buffer_;
  /*! \brief different machines will aggregate histograms for different features,
  use this to mark local aggregate features*/
  std::vector<bool> smaller_is_feature_aggregated_;
  /*! \brief different machines will aggregate histograms for different features,
  use this to mark local aggregate features*/
  std::vector<bool> larger_is_feature_aggregated_;
  /*! \brief Block start index for reduce scatter */
  std::vector<comm_size_t> block_start_;
  /*! \brief Block size for reduce scatter */
  std::vector<comm_size_t> block_len_;
  /*! \brief Read positions for feature histograms at smaller leaf */
  std::vector<comm_size_t> smaller_buffer_read_start_pos_;
  /*! \brief Read positions for feature histograms at larger leaf */
  std::vector<comm_size_t> larger_buffer_read_start_pos_;
  /*! \brief Size for reduce scatter */
  comm_size_t reduce_scatter_size_;
  /*! \brief Store global number of data in leaves  */
  std::vector<data_size_t> global_data_count_in_leaf_;
  /*! \brief Store global split information for smaller leaf  */
  std::unique_ptr<LeafSplits> smaller_leaf_splits_global_;
  /*! \brief Store global split information for larger leaf  */
  std::unique_ptr<LeafSplits> larger_leaf_splits_global_;
  /*! \brief Store global histogram for smaller leaf  */
  std::unique_ptr<FeatureHistogram[]> smaller_leaf_histogram_array_global_;
  /*! \brief Store global histogram for larger leaf  */
  std::unique_ptr<FeatureHistogram[]> larger_leaf_histogram_array_global_;

  std::vector<hist_t> smaller_leaf_histogram_data_;
  std::vector<hist_t> larger_leaf_histogram_data_;
  std::vector<FeatureMetainfo> feature_metas_;
};

/*!
 * \brief The most category thresholds one split on train_data can carry
 *
 * The categorical searches cap a split at min(max_cat_threshold, (bins + 1) / 2) categories. Sizing the
 * SyncUpGlobalBestSplit slots from max_cat_threshold alone (only checked > 0) wrapped SplitInfo::Size's int for a
 * huge value, so the second slot overran the collective buffer; the bins bound the slot instead, whatever the config.
 */
inline int MaxCatThresholdInSplit(const Dataset* train_data) {
  int most = 1;
  for (int i = 0; i < train_data->num_features(); ++i) {
    const BinMapper* bin_mapper = train_data->FeatureBinMapper(i);
    if (bin_mapper->bin_type() == BinType::CategoricalBin) {
      most = std::max(most, (bin_mapper->num_bin() + 1) / 2);
    }
  }
  return most;
}

/*! \brief Slot size for one SplitInfo in SyncUpGlobalBestSplit under the current max_cat_threshold */
inline int SyncSplitInfoSize(const Dataset* train_data, int max_cat_threshold) {
  return SplitInfo::Size(std::min(max_cat_threshold, MaxCatThresholdInSplit(train_data)));
}

// To-do: reduce the communication cost by using bitset to communicate.
inline void SyncUpGlobalBestSplit(char* input_buffer_, char* output_buffer_, SplitInfo* smaller_best_split, SplitInfo* larger_best_split, int size) {
  // sync global best info; size is SyncSplitInfoSize(), and the buffers hold two slots of it
  smaller_best_split->CopyTo(input_buffer_);
  larger_best_split->CopyTo(input_buffer_ + size);
  Network::Allreduce(input_buffer_, size * 2, size, output_buffer_,
                     [] (const char* src, char* dst, int size, comm_size_t len) {
    comm_size_t used_size = 0;
    LightSplitInfo p1, p2;
    while (used_size < len) {
      p1.CopyFrom(src);
      p2.CopyFrom(dst);
      if (p1 > p2) {
        std::memcpy(dst, src, size);
      }
      src += size;
      dst += size;
      used_size += size;
    }
  });
  // copy back
  smaller_best_split->CopyFrom(output_buffer_);
  larger_best_split->CopyFrom(output_buffer_ + size);
}

}  // namespace Falcata
#endif   // FALCATA_SRC_TREELEARNER_PARALLEL_TREE_LEARNER_H_
