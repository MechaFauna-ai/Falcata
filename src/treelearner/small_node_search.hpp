/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_TREELEARNER_SMALL_NODE_SEARCH_HPP_
#define FALCATA_SRC_TREELEARNER_SMALL_NODE_SEARCH_HPP_

#include <Falcata/bin.h>
#include <Falcata/dataset.h>
#include <Falcata/meta.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include "feature_histogram.hpp"

namespace Falcata {

/*!
 * \brief Split search for nodes with few rows, in time proportional to the rows instead of the bins.
 *
 * The histogram path does work for every bin of every feature in every node: it completes, subtracts and scans
 * whole histograms, also for features feature_fraction_bynode left out, because a child only searches a feature its
 * parent could split on. In a node with fewer rows than bins nearly all of that work is on empty bins.
 *
 * This class sums the node's rows into a scratch histogram, visits only the occupied bins, and evaluates "could the
 * parent split on this feature" only when a descendant asks. The result is bit-identical to the histogram path:
 *  - Sums: SumsAreExact() admits a tree only if every sum of a subset of its gradients (hessians) is exact in double,
 *    so summing rows gives the same bits as subtracting a sibling from its parent, in any order.
 *  - The one inexact value is the hessian of the most frequent bin: FixHistogram subtracts the other bins from the
 *    leaf's hessian sum, which carries a rounding residue of kEpsilon. Those subtractions are exact too (the result is
 *    a multiple of the smaller unit of the two and no larger than the sum), so the bin holds its true sum plus the
 *    leaf's residue; a larger child holds its parent's value minus its sibling's, rounded once. MostFreqHess() replays
 *    that. HessiansAreLargeEnough() keeps the residue far below any nonzero hessian, as the argument needs.
 *  - An empty bin repeats the previous threshold's sums, which can never beat it, so skipping it changes nothing.
 */
class SmallNodeSearch {
 public:
  /*! \brief Rows above which a dataset is left to the histogram path altogether */
  static constexpr data_size_t kMaxData = 1 << 17;
  /*! \brief Largest binned-column cache (rows x features x 2 bytes) this search may allocate */
  static constexpr size_t kMaxColumnBytes = static_cast<size_t>(256) << 20;

  /*!
   * \brief Whether every sum over a subset of the rows' values is exact in double: all values are multiples of 2^q
   *        and their absolute sum is below 2^(q + 52). False if any value is not finite.
   */
  static bool SumsAreExact(const score_t* values, const data_size_t* rows, data_size_t cnt) {
    double sum_abs = 0.0;
    int min_exponent = 4096;
    constexpr data_size_t kBlock = 1024;
    for (data_size_t start = 0; start < cnt; start += kBlock) {
      const data_size_t end = std::min<data_size_t>(cnt, start + kBlock);
      for (data_size_t i = start; i < end; ++i) {
        const double v = static_cast<double>(values[rows == nullptr ? i : rows[i]]);
        if (v == 0.0) {
          continue;
        }
        sum_abs += std::fabs(v);
        uint64_t bits;
        std::memcpy(&bits, &v, sizeof(bits));
        // a finite score_t is a normal double, or a tiny score_t=double value the exponent bound rejects
        const int exponent = static_cast<int>((bits >> 52) & 0x7ff) - 1075;
        const uint64_t mantissa = (bits & ((uint64_t{1} << 52) - 1)) | (uint64_t{1} << 52);
        min_exponent = std::min(min_exponent, exponent + FeatureHistogram::LowestBit(mantissa));
      }
      if (!std::isfinite(sum_abs)) {
        return false;
      }
      if (sum_abs != 0.0 && (min_exponent < -1000 || !(sum_abs < std::ldexp(1.0, min_exponent + 52)))) {
        return false;
      }
    }
    return true;
  }

  /*! \brief Whether every nonzero hessian dwarfs the residues kEpsilon leaves in the leaves' sums */
  static bool HessiansAreLargeEnough(const score_t* hessians, const data_size_t* rows, data_size_t cnt) {
    for (data_size_t i = 0; i < cnt; ++i) {
      const double hessian = static_cast<double>(hessians[rows == nullptr ? i : rows[i]]);
      if (hessian != 0.0 && !(hessian > 1e-6)) {
        return false;
      }
    }
    return true;
  }

  /*! \brief Drop the cached columns: the training data changed */
  void InvalidateColumns() {
    column_ready_.assign(column_ready_.size(), 0);
    column_reads_.assign(column_reads_.size(), 0);
  }

  /*!
   * \brief Start a tree
   * \param chained Whether a node searches only features its parent could split on, and the larger child's histogram
   *        is its parent's minus its sibling's. False for the path that builds both children directly.
   * \param max_bin Largest number of bins of a feature
   */
  void BeginTree(const Dataset* data, const FeatureMetainfo* metas, const score_t* gradients, const score_t* hessians,
                 bool is_constant_hessian, bool chained, int num_leaves, int num_threads, int max_bin,
                 bool relax_splittable = false) {
    data_ = data;
    metas_ = metas;
    gradients_ = gradients;
    hessians_ = hessians;
    is_constant_hessian_ = is_constant_hessian;
    chained_ = chained;
    relax_splittable_ = relax_splittable;
    num_features_ = data->num_features();
    const size_t column_rows = static_cast<size_t>(data->num_data());
    if (columns_.size() != static_cast<size_t>(num_features_) || column_rows > column_capacity_) {
      columns_.clear();
      columns_.resize(num_features_);
      column_ready_.assign(num_features_, 0);
      column_reads_.assign(num_features_, 0);
      column_capacity_ = column_rows;
    }
    if (static_cast<int>(scratch_.size()) < num_threads) {
      scratch_.resize(num_threads);
    }
    max_bin_ = max_bin;
    leaf_node_.assign(num_leaves, -1);
    nodes_.clear();
  }

  /*! \brief The node searched here that the leaf holds, or -1 */
  int LeafNode(int leaf) const { return leaf_node_[leaf]; }

  /*! \brief A node whose histograms the histogram path left in hist */
  int AddHistogramNode(const FeatureHistogram* hist) {
    Node node;
    node.hist = hist;
    nodes_.push_back(node);
    return static_cast<int>(nodes_.size()) - 1;
  }

  /*!
   * \brief A node to search from its rows
   * \param rows Row indices, which later splits may reorder but not change as a set; nullptr is not allowed
   * \param parent Parent node or -1 for the root
   * \param smaller_sibling For the larger child: its sibling's node, otherwise -1
   */
  int AddNode(int leaf, int parent, int smaller_sibling, const data_size_t* rows, data_size_t cnt, double sum_gradients,
              double sum_hessians, double parent_output) {
    Node node;
    node.parent = parent;
    node.smaller_sibling = chained_ ? smaller_sibling : -1;
    node.rows = rows;
    node.cnt = cnt;
    node.sum_gradients = sum_gradients;
    node.sum_hessians = sum_hessians;
    node.parent_output = parent_output;
    double true_sum_hessians = 0.0;
    double min_h = std::numeric_limits<double>::infinity();
    bool nonneg_h = cnt > 0;
    if (is_constant_hessian_) {
      const double h0 = static_cast<double>(hessians_[0]);
      true_sum_hessians = static_cast<double>(cnt) * h0;
      min_h = h0;
      nonneg_h = nonneg_h && (h0 >= 0.0) && std::isfinite(h0);
    } else {
      for (data_size_t i = 0; i < cnt; ++i) {
        const double h = static_cast<double>(hessians_[rows[i]]);
        true_sum_hessians += h;
        if (!(h >= 0.0) || !std::isfinite(h)) {
          nonneg_h = false;
        } else if (h < min_h) {
          min_h = h;
        }
      }
    }
    node.min_hessian = nonneg_h ? min_h : -1.0;
    node.hess_residue = sum_hessians - true_sum_hessians;
    node.most_freq_hess_is_true =
        node.smaller_sibling < 0 ? node.hess_residue == 0.0
                                 : nodes_[parent].most_freq_hess_is_true &&
                                       nodes_[node.smaller_sibling].most_freq_hess_is_true;
    const int id = static_cast<int>(nodes_.size());
    nodes_.push_back(node);
    if (chained_) {
      const size_t need = nodes_.size() * static_cast<size_t>(num_features_);
      if (state_.size() < need) {
        state_.resize(std::max(need, state_.size() * 2));
        most_freq_hess_.resize(state_.size());
      }
      std::memset(state_.data() + need - num_features_, 0, static_cast<size_t>(num_features_));
    }
    leaf_node_[leaf] = id;
    return id;
  }

  /*!
   * \brief Best split of a feature in a node. Different features may be searched concurrently.
   * \return False if the parent could not split on the feature, so it is not searched (out is untouched)
   */
  bool FindBestThreshold(int node, int feature, int tid, SplitInfo* out) {
    if (!SearchesFeature(node, feature, tid)) {
      return false;
    }
    const bool splittable = Search(node, feature, tid, false, out);
    if (chained_) {
      *State(node, feature) |= static_cast<uint8_t>(kSplittableKnown | (splittable ? kSplittable : 0));
    }
    return true;
  }

 private:
  struct Node {
    const FeatureHistogram* hist = nullptr;
    int parent = -1;
    int smaller_sibling = -1;
    const data_size_t* rows = nullptr;
    data_size_t cnt = 0;
    double sum_gradients = 0.0;
    double sum_hessians = 0.0;
    double parent_output = 0.0;
    /*! \brief sum_hessians minus the sum of the rows' hessians */
    double hess_residue = 0.0;
    /*! \brief Minimum non-negative row Hessian in this node (or -1 if unsafe) */
    double min_hessian = -1.0;
    /*! \brief Whether every feature's most frequent bin holds the sum of its rows' hessians */
    bool most_freq_hess_is_true = false;
  };

  /*! \brief A zeroed histogram, indexed by bin, and one bit per bin for those in use. Clean between searches. */
  struct alignas(64) Scratch {
    std::vector<hist_t> hist;
    std::vector<uint64_t> occupied;
    /*! \brief The node's bins, while the feature has no cached column */
    std::vector<uint16_t> bins;
    std::vector<int> splittable_path;
    std::vector<int> hess_path;
    SplitInfo split;
  };

  static constexpr uint8_t kSplittableKnown = 1;
  static constexpr uint8_t kSplittable = 2;
  static constexpr uint8_t kMostFreqHessKnown = 4;

  /*! \brief The thread's scratch, allocated on first use: often only one thread searches */
  Scratch* GetScratch(int tid) {
    Scratch* scratch = &scratch_[tid];
    if (scratch->hist.size() < static_cast<size_t>(max_bin_) * 2) {
      scratch->hist.assign(static_cast<size_t>(max_bin_) * 2, 0.0);
      scratch->occupied.assign(static_cast<size_t>(max_bin_ + 63) / 64, 0);
    }
    return scratch;
  }

  size_t Slot(int node, int feature) const {
    return static_cast<size_t>(node) * static_cast<size_t>(num_features_) + static_cast<size_t>(feature);
  }
  uint8_t* State(int node, int feature) { return state_.data() + Slot(node, feature); }

  bool SearchesFeature(int node, int feature, int tid) {
    const int parent = nodes_[node].parent;
    // With varying Hessians, IsSplittable checks the sound child-splittable bound so
    // only features proved unsplittable for every descendant leaf are skipped.
    return !chained_ || parent < 0 || IsSplittable(parent, feature, tid);
  }

  /*!
   * \brief Whether the node has any admissible split on the feature. Goes up to the last ancestor that knows and
   *        back down in a loop, as a branch can be too deep for recursion.
   */
  bool IsSplittable(int node, int feature, int tid) {
    std::vector<int>* path = &scratch_[tid].splittable_path;
    path->clear();
    bool splittable = true;
    for (; node >= 0; node = nodes_[node].parent) {
      if (nodes_[node].hist != nullptr) {
        splittable = relax_splittable_ ? nodes_[node].hist[feature].is_child_splittable()
                                       : nodes_[node].hist[feature].is_splittable();
        break;
      }
      const uint8_t state = *State(node, feature);
      if ((state & kSplittableKnown) != 0) {
        splittable = (state & kSplittable) != 0;
        break;
      }
      path->push_back(node);
    }
    for (; !path->empty(); path->pop_back()) {
      splittable = splittable && Search(path->back(), feature, tid, true, &scratch_[tid].split);
      *State(path->back(), feature) |= static_cast<uint8_t>(kSplittableKnown | (splittable ? kSplittable : 0));
    }
    return splittable;
  }

  /*!
   * \brief The feature's cached column, or nullptr while few of its rows were read: decoding all rows for a few small
   *        nodes (and again for every bagging subset) would cost more than it saves
   */
  const uint16_t* Column(int feature, data_size_t cnt) {
    if (!column_ready_[feature]) {
      const data_size_t num_data = data_->num_data();
      uint8_t bit_type = 0;
      uint32_t min_bin = 0, max_bin = 0, most_freq_bin = 0;
      const bool is_dense = data_->GetDenseFeatureData(feature, &bit_type, &min_bin, &max_bin, &most_freq_bin) != nullptr;
      // reading a few rows of a sparse column walks all its entries
      column_reads_[feature] += is_dense ? cnt : std::max(cnt, num_data / 8);
      if (column_reads_[feature] < num_data / 2) {
        return nullptr;
      }
      if (columns_[feature] == nullptr) {
        columns_[feature].reset(new uint16_t[column_capacity_]);
      }
      uint16_t* column = columns_[feature].get();
      if (!is_dense) {
        std::fill_n(column, num_data, static_cast<uint16_t>(data_->FeatureBinMapper(feature)->GetMostFreqBin()));
      }
      if (is_dense || !data_->ForEachFeatureNonDefault(feature, nullptr, [column](data_size_t row, uint32_t bin) {
            column[row] = static_cast<uint16_t>(bin);
            return true;
          })) {
        std::unique_ptr<BinIterator> iter(data_->FeatureIterator(feature));
        iter->Reset(0);
        for (data_size_t i = 0; i < num_data; ++i) {
          column[i] = static_cast<uint16_t>(iter->Get(i));
        }
      }
      column_ready_[feature] = 1;
    }
    return columns_[feature].get();
  }

  /*! \brief Call fn with a functor that gives the feature's bin in the node's i-th row */
  template <typename FN>
  void WithBins(const Node& node, int feature, Scratch* scratch, const FN& fn) {
    const data_size_t* rows = node.rows;
    const uint16_t* column = Column(feature, node.cnt);
    if (column != nullptr) {
      fn([column, rows](data_size_t i) { return column[rows[i]]; });
      return;
    }
    if (scratch->bins.size() < static_cast<size_t>(node.cnt)) {
      scratch->bins.resize(node.cnt);
    }
    uint16_t* bins = scratch->bins.data();
    std::unique_ptr<BinIterator> iter(data_->FeatureIterator(feature));
    for (data_size_t i = 0; i < node.cnt; ++i) {
      // an iterator over sparse bins only moves forward
      if (i == 0 || rows[i] < rows[i - 1]) {
        iter->Reset(rows[i]);
      }
      bins[i] = static_cast<uint16_t>(iter->Get(rows[i]));
    }
    fn([bins](data_size_t i) { return bins[i]; });
  }

  /*! \brief Sum the node's rows into the scratch histogram */
  void Accumulate(const Node& node, int feature, Scratch* scratch) {
    WithBins(node, feature, scratch, [&](const auto& bin_of) {
      hist_t* hist = scratch->hist.data();
      uint64_t* occupied = scratch->occupied.data();
      const data_size_t* rows = node.rows;
      for (data_size_t i = 0; i < node.cnt; ++i) {
        const uint32_t bin = bin_of(i);
        hist[bin * 2] += gradients_[rows[i]];
        hist[bin * 2 + 1] += is_constant_hessian_ ? 1.0 : static_cast<double>(hessians_[rows[i]]);
        occupied[bin >> 6] |= uint64_t{1} << (bin & 63);
      }
    });
    const double hessian = static_cast<double>(hessians_[0]);
    if (is_constant_hessian_ && hessian != 1.0) {
      hist_t* hist = scratch->hist.data();
      ForEachOccupied(*scratch, feature, [hist, hessian](int bin) { hist[bin * 2 + 1] *= hessian; });
    }
  }

  /*! \brief Call fn(bin) for the occupied bins in increasing order */
  template <typename FN>
  void ForEachOccupied(const Scratch& scratch, int feature, const FN& fn) const {
    const int words = (metas_[feature].num_bin + 63) / 64;
    for (int w = 0; w < words; ++w) {
      for (uint64_t bits = scratch.occupied[w]; bits != 0; bits &= bits - 1) {
        fn(w * 64 + FeatureHistogram::LowestBit(bits));
      }
    }
  }

  void Clear(int feature, Scratch* scratch) {
    hist_t* hist = scratch->hist.data();
    ForEachOccupied(*scratch, feature, [hist](int bin) { hist[bin * 2] = hist[bin * 2 + 1] = 0.0; });
    std::fill_n(scratch->occupied.data(), (metas_[feature].num_bin + 63) / 64, 0);
  }

  /*! \brief Sum of the hessians of the node's rows in one bin */
  double TrueBinHess(const Node& node, int feature, uint32_t bin, int tid) {
    double sum = 0.0;
    WithBins(node, feature, &scratch_[tid], [&](const auto& bin_of) {
      if (is_constant_hessian_) {
        data_size_t bin_cnt = 0;
        for (data_size_t i = 0; i < node.cnt; ++i) {
          bin_cnt += bin_of(i) == bin;
        }
        sum = static_cast<double>(bin_cnt) * static_cast<double>(hessians_[0]);
      } else {
        for (data_size_t i = 0; i < node.cnt; ++i) {
          if (bin_of(i) == bin) {
            sum += hessians_[node.rows[i]];
          }
        }
      }
    });
    return sum;
  }

  /*!
   * \brief The hessian the histogram path holds for the most frequent bin (> 0) of a node: fixed from the leaf's sum
   *        in a smaller child, the parent's minus the sibling's in a larger one
   */
  double MostFreqHess(int id, int feature, int most_freq_bin, int tid) {
    std::vector<int>* path = &scratch_[tid].hess_path;
    path->clear();
    while (!DirectMostFreqHess(id, feature)) {
      path->push_back(id);
      id = nodes_[id].parent;
    }
    double value = ReadMostFreqHess(id, feature, most_freq_bin, tid);
    for (; !path->empty(); path->pop_back()) {
      value -= ReadMostFreqHess(nodes_[path->back()].smaller_sibling, feature, most_freq_bin, tid);
      StoreMostFreqHess(path->back(), feature, value);
    }
    return value;
  }

  /*! \brief Whether the node's MostFreqHess does not depend on its parent's */
  bool DirectMostFreqHess(int id, int feature) const {
    const Node& node = nodes_[id];
    return node.hist != nullptr || node.smaller_sibling < 0 || node.most_freq_hess_is_true ||
           (state_[Slot(id, feature)] & kMostFreqHessKnown) != 0;
  }

  /*! \brief MostFreqHess of a node that DirectMostFreqHess accepts, as every smaller child */
  double ReadMostFreqHess(int id, int feature, int most_freq_bin, int tid) {
    const Node& node = nodes_[id];
    if (node.hist != nullptr) {
      return GET_HESS(node.hist[feature].RawData(), most_freq_bin);
    }
    if ((*State(id, feature) & kMostFreqHessKnown) == 0) {
      const double residue = node.smaller_sibling < 0 ? node.hess_residue : 0.0;
      StoreMostFreqHess(id, feature,
                        TrueBinHess(node, feature, static_cast<uint32_t>(most_freq_bin), tid) + residue);
    }
    return most_freq_hess_[Slot(id, feature)];
  }

  void StoreMostFreqHess(int id, int feature, double value) {
    most_freq_hess_[Slot(id, feature)] = value;
    *State(id, feature) |= kMostFreqHessKnown;
  }

  /*! \brief Search one feature; with only_splittable, stop at the first admissible split. Returns is_splittable. */
  bool Search(int id, int feature, int tid, bool only_splittable, SplitInfo* out) {
    const Node& node = nodes_[id];
    const FeatureMetainfo& meta = metas_[feature];
    Scratch* scratch = GetScratch(tid);
    const int most_freq_bin = static_cast<int>(data_->FeatureBinMapper(feature)->GetMostFreqBin());
    out->ResetAll();
    // with a constant hessian the counts in a histogram are exact, and both children need min_data_in_leaf rows
    if (is_constant_hessian_ && meta.bin_type == BinType::NumericalBin &&
        node.cnt < 2 * static_cast<int64_t>(meta.config->min_data_in_leaf)) {
      return false;
    }
    Accumulate(node, feature, scratch);
    if (most_freq_bin > 0) {
      double* most_freq_hess = &scratch->hist[most_freq_bin * 2 + 1];
      if (node.smaller_sibling < 0) {
        *most_freq_hess += node.hess_residue;
      } else if (!node.most_freq_hess_is_true) {
        *most_freq_hess = MostFreqHess(id, feature, most_freq_bin, tid);
      }
      if (chained_) {
        StoreMostFreqHess(id, feature, *most_freq_hess);
      }
      scratch->occupied[most_freq_bin >> 6] |= uint64_t{1} << (most_freq_bin & 63);
    }
    FeatureHistogram histogram;
    // bin 0 is not stored when it is the most frequent one (offset 1)
    if (meta.bin_type == BinType::NumericalBin) {
      histogram.InitOccupied(scratch->hist.data() + 2 * meta.offset, &meta);
      histogram.FindBestThresholdOccupied(node.sum_gradients, node.sum_hessians, node.cnt, node.parent_output,
                                          scratch->occupied.data(), only_splittable, out);
    } else {
      histogram.Init(scratch->hist.data() + 2 * meta.offset, &meta);
      histogram.FindBestThreshold(node.sum_gradients, node.sum_hessians, node.cnt, nullptr, node.parent_output, out);
    }
    if (relax_splittable_) {
      histogram.UpdateChildSplittable(node.sum_hessians, node.min_hessian);
    }
    const bool result = relax_splittable_ ? histogram.is_child_splittable() : histogram.is_splittable();
    Clear(feature, scratch);
    return result;
  }

  const Dataset* data_ = nullptr;
  const FeatureMetainfo* metas_ = nullptr;
  const score_t* gradients_ = nullptr;
  const score_t* hessians_ = nullptr;
  bool is_constant_hessian_ = false;
  bool chained_ = true;
  bool relax_splittable_ = false;
  int num_features_ = 0;
  int max_bin_ = 1;
  /*! \brief Bins by feature and row, filled once enough rows of a feature were read */
  std::vector<std::unique_ptr<uint16_t[]>> columns_;
  std::vector<uint8_t> column_ready_;
  /*! \brief Rows read of a feature without a cached column */
  std::vector<int64_t> column_reads_;
  size_t column_capacity_ = 0;
  std::vector<Scratch> scratch_;
  std::vector<int> leaf_node_;
  std::vector<Node> nodes_;
  /*! \brief Per node and feature: what is known, and the most frequent bin's hessian */
  std::vector<uint8_t> state_;
  std::vector<double> most_freq_hess_;
};

}  // namespace Falcata
#endif  // FALCATA_SRC_TREELEARNER_SMALL_NODE_SEARCH_HPP_
