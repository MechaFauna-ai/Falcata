/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 *
 * Feature-parallel multi-GPU (tree_learner=feature, num_gpu>1): every rank
 * holds the FULL dataset and runs the ordinary single-GPU hybrid or leaf-wise
 * flow, but constructs histograms and searches splits only over its feature
 * stripe (inner feature index % num_ranks == rank). Per level (hybrid) or per
 * leaf pair (leaf-wise / tail), the ranks merge their per-leaf best candidates
 * (including categorical threshold payloads) on the HOST through a shared
 * buffer and reusable barrier -- no NCCL involved -- and every rank applies
 * the identical winning splits.
 */
#ifndef FALCATA_SRC_TREELEARNER_CUDA_CUDA_FEATURE_PARALLEL_HPP_
#define FALCATA_SRC_TREELEARNER_CUDA_CUDA_FEATURE_PARALLEL_HPP_

#ifdef USE_CUDA

#include <Falcata/era_split_math.h>
#include <Falcata/piecewise_linear_math.h>

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <vector>

#include <Falcata/cuda/cuda_split_info.hpp>

namespace Falcata {

/*! \brief shared merge state of one feature-parallel training run: reusable
 *  N-thread barrier plus per-rank pointers to host leaf-cache and categorical
 *  threshold buffers. */
class FeatureParallelMergeState {
 public:
  explicit FeatureParallelMergeState(int num_ranks)
      : num_ranks_(num_ranks),
        rank_bufs_(num_ranks, nullptr),
        rank_cat_inner_(num_ranks, nullptr),
        rank_cat_real_(num_ranks, nullptr),
        rank_vec_payload_(num_ranks, nullptr),
        oblivious_cands_(static_cast<size_t>(num_ranks)),
        era_cands_(static_cast<size_t>(num_ranks)),
        pl_cands_(static_cast<size_t>(num_ranks)),
        oblique_batch_cands_(static_cast<size_t>(num_ranks)) {}

  int num_ranks() const { return num_ranks_; }

  void Publish(int rank,
               const std::vector<CUDASplitInfo>* buf,
               const std::vector<std::vector<uint32_t>>* cat_inner = nullptr,
               const std::vector<std::vector<int>>* cat_real = nullptr,
               const std::vector<double>* vec_payload = nullptr) {
    rank_bufs_[rank] = buf;
    rank_cat_inner_[rank] = cat_inner;
    rank_cat_real_[rank] = cat_real;
    rank_vec_payload_[rank] = vec_payload;
  }

  const std::vector<CUDASplitInfo>* rank_buf(int rank) const {
    return rank_bufs_[rank];
  }

  const std::vector<std::vector<uint32_t>>* rank_cat_inner(int rank) const {
    return rank_cat_inner_[rank];
  }

  const std::vector<std::vector<int>>* rank_cat_real(int rank) const {
    return rank_cat_real_[rank];
  }

  const std::vector<double>* rank_vec_payload(int rank) const {
    return rank_vec_payload_[rank];
  }

  /*! \brief Wake all waiting ranks if any worker fails so DispatchPerDevice cannot deadlock. */
  void Abort() {
    std::lock_guard<std::mutex> lock(mutex_);
    aborted_ = true;
    cv_.notify_all();
  }

  int arrived_count_for_test() {
    std::lock_guard<std::mutex> lock(mutex_);
    return arrived_;
  }

  /*! \brief classic sense-reversing barrier (std::barrier is C++20; the rest
   *  of the codebase targets C++14) with defensive protocol/leaf-identity validation
   *  so mismatched ranks fail fast instead of silently hanging or corrupting splits. */
  void Arrive(const int phase = 0, const int arg0 = 0, const int arg1 = 0) {
    std::unique_lock<std::mutex> lock(mutex_);
    if (aborted_) {
      throw std::runtime_error("FeatureParallelMergeState aborted due to sibling rank error");
    }
    if (arrived_ == 0) {
      expected_phase_ = phase;
      expected_arg0_ = arg0;
      expected_arg1_ = arg1;
    } else if (phase != expected_phase_ || arg0 != expected_arg0_ || arg1 != expected_arg1_) {
      aborted_ = true;
      cv_.notify_all();
      throw std::runtime_error("FeatureParallelMergeState protocol mismatch across ranks");
    }
    const bool sense = sense_;
    if (++arrived_ == num_ranks_) {
      arrived_ = 0;
      sense_ = !sense_;
      cv_.notify_all();
    } else {
      cv_.wait(lock, [this, sense] { return aborted_ || sense_ != sense; });
      if (aborted_) {
        throw std::runtime_error("FeatureParallelMergeState aborted due to sibling rank error");
      }
    }
  }

  /*! \brief deterministic per-leaf argmax across ranks. Every rank computes
   *  the same winner: strictly greater gain wins; exact ties break to the
   *  smaller canonical real feature index (matching CUDABestSplitFinder's
   *  single-GPU task order when inner_to_real is supplied), then smaller inner
   *  feature index, then smaller threshold. */
  static bool FirstBeatsSecond(const CUDASplitInfo& a,
                               const CUDASplitInfo& b,
                               const std::vector<int>* inner_to_real = nullptr) {
    if (!a.is_valid) return false;
    if (!b.is_valid) return true;
    if (a.gain != b.gain) return a.gain > b.gain;
    if (inner_to_real != nullptr) {
      const int ra = (a.inner_feature_index >= 0 &&
                      static_cast<size_t>(a.inner_feature_index) < inner_to_real->size())
                         ? (*inner_to_real)[static_cast<size_t>(a.inner_feature_index)]
                         : a.inner_feature_index;
      const int rb = (b.inner_feature_index >= 0 &&
                      static_cast<size_t>(b.inner_feature_index) < inner_to_real->size())
                         ? (*inner_to_real)[static_cast<size_t>(b.inner_feature_index)]
                         : b.inner_feature_index;
      if (ra != rb) {
        return ra < rb;
      }
    }
    if (a.inner_feature_index != b.inner_feature_index) {
      return a.inner_feature_index < b.inner_feature_index;
    }
    return a.threshold < b.threshold;
  }

  /*! \brief broadcast a forced split computed by the rank owning the feature
   *  to all sibling ranks. Exactly one rank (or none, if the feature was not
   *  available on any rank) sets is_owner=true. */
  void BroadcastForcedSplit(const int rank, const int leaf_index, const bool is_owner, CUDASplitInfo* info) {
    if (rank == 0) {
      forced_split_valid_ = false;
    }
    Arrive(/*phase=*/3, leaf_index, 0);
    if (is_owner) {
      forced_split_info_ = *info;
      forced_split_valid_ = true;
    }
    Arrive(/*phase=*/4, leaf_index, 0);
    if (!is_owner) {
      if (forced_split_valid_) {
        *info = forced_split_info_;
      } else {
        info->is_valid = false;
        info->gain = kMinScore;
      }
    }
    Arrive(/*phase=*/5, leaf_index, 0);
  }

  struct ObliviousCandidate {
    double gain = kMinScore;
    int inner_feature = -1;
    int real_feature = -1;
    uint32_t threshold = 0;
    bool is_cat = false;
    bool use_cat_l2 = false;
    bool default_left = true;
    std::vector<uint32_t> cat_bins;
  };

  void MergeObliviousSplit(const int rank, const int depth, ObliviousCandidate* cand) {
    CHECK_GE(rank, 0);
    CHECK_LT(rank, num_ranks_);
    if (oblivious_cands_.size() != static_cast<size_t>(num_ranks_)) {
      // Safe before barrier: initialized in constructor below.
    }
    oblivious_cands_[static_cast<size_t>(rank)] = *cand;
    Arrive(/*phase=*/6, depth, 0);
    const ObliviousCandidate* best = &oblivious_cands_[0];
    for (int r = 1; r < num_ranks_; ++r) {
      const ObliviousCandidate& c = oblivious_cands_[static_cast<size_t>(r)];
      if (c.inner_feature < 0) continue;
      if (best->inner_feature < 0 ||
          c.gain > best->gain ||
          (c.gain == best->gain && c.real_feature < best->real_feature)) {
        best = &c;
      }
    }
    *cand = *best;
    Arrive(/*phase=*/7, depth, 0);
  }

  void MergeEraSplit(const int rank, const int leaf_idx, EraSplitCandidate* cand) {
    CHECK_GE(rank, 0);
    CHECK_LT(rank, num_ranks_);
    era_cands_[static_cast<size_t>(rank)] = *cand;
    Arrive(/*phase=*/8, leaf_idx, 0);
    EraSplitCandidate best;
    for (int r = 0; r < num_ranks_; ++r) {
      if (EraSplitIsBetter(era_cands_[static_cast<size_t>(r)], best)) {
        best = era_cands_[static_cast<size_t>(r)];
      }
    }
    *cand = best;
    Arrive(/*phase=*/9, leaf_idx, 0);
  }

  struct PLCandidate {
    PLSplitCandidate split;
    std::vector<uint32_t> cat_bins;
  };

  void MergePLSplit(const int rank, const int leaf_idx,
                    PLSplitCandidate* cand, std::vector<uint32_t>* cat_bins) {
    CHECK_GE(rank, 0);
    CHECK_LT(rank, num_ranks_);
    pl_cands_[static_cast<size_t>(rank)].split = *cand;
    pl_cands_[static_cast<size_t>(rank)].cat_bins = *cat_bins;
    Arrive(/*phase=*/10, leaf_idx, 0);
    int best_r = -1;
    for (int r = 0; r < num_ranks_; ++r) {
      const auto& c = pl_cands_[static_cast<size_t>(r)].split;
      if (!c.valid) continue;
      if (best_r < 0) {
        best_r = r;
      } else {
        const auto& b = pl_cands_[static_cast<size_t>(best_r)].split;
        if (c.gain > b.gain || (c.gain == b.gain && c.inner_feature < b.inner_feature)) {
          best_r = r;
        }
      }
    }
    if (best_r >= 0) {
      *cand = pl_cands_[static_cast<size_t>(best_r)].split;
      *cat_bins = pl_cands_[static_cast<size_t>(best_r)].cat_bins;
    } else {
      *cand = PLSplitCandidate{};
      cat_bins->clear();
    }
    Arrive(/*phase=*/11, leaf_idx, 0);
  }

  struct ObliqueLeafWinner {
    int32_t best_proj = -1;
    double gain = kMinScore;
    double threshold = 0.0;
  };

  void MergeObliqueBatch(const int rank, const int batch_tag,
                         std::vector<ObliqueLeafWinner>* winners) {
    CHECK_GE(rank, 0);
    CHECK_LT(rank, num_ranks_);
    oblique_batch_cands_[static_cast<size_t>(rank)] = *winners;
    const int n_items = static_cast<int>(winners->size());
    Arrive(/*phase=*/12, batch_tag, n_items);
    for (int i = 0; i < n_items; ++i) {
      ObliqueLeafWinner best;
      for (int r = 0; r < num_ranks_; ++r) {
        const auto& c = oblique_batch_cands_[static_cast<size_t>(r)][static_cast<size_t>(i)];
        if (c.best_proj < 0) continue;
        if (best.best_proj < 0 || c.gain > best.gain ||
            (c.gain == best.gain && c.best_proj < best.best_proj)) {
          best = c;
        }
      }
      (*winners)[static_cast<size_t>(i)] = best;
    }
    Arrive(/*phase=*/13, batch_tag, n_items);
  }

  // Broadcast rank 0's floating-point stats (e.g. oblique root/child sums) so
  // all feature-parallel ranks make identical threshold checks and leaf outputs
  // regardless of per-GPU atomicAdd ordering.
  void BroadcastRank0Doubles(const int rank, const int tag, double* vals, const int count) {
    CHECK_GE(rank, 0);
    CHECK_LT(rank, num_ranks_);
    if (rank == 0) {
      bcast_doubles_.assign(vals, vals + count);
    }
    Arrive(/*phase=*/14, tag, count);
    if (rank != 0 && count > 0) {
      std::copy(bcast_doubles_.begin(), bcast_doubles_.begin() + count, vals);
    }
    Arrive(/*phase=*/15, tag, count);
  }

 private:
  const int num_ranks_;
  std::vector<const std::vector<CUDASplitInfo>*> rank_bufs_;
  std::vector<const std::vector<std::vector<uint32_t>>*> rank_cat_inner_;
  std::vector<const std::vector<std::vector<int>>*> rank_cat_real_;
  std::vector<const std::vector<double>*> rank_vec_payload_;
  std::vector<ObliviousCandidate> oblivious_cands_;
  std::vector<EraSplitCandidate> era_cands_;
  std::vector<PLCandidate> pl_cands_;
  std::vector<std::vector<ObliqueLeafWinner>> oblique_batch_cands_;
  std::vector<double> bcast_doubles_;
  CUDASplitInfo forced_split_info_;
  bool forced_split_valid_ = false;
  std::mutex mutex_;
  std::condition_variable cv_;
  int arrived_ = 0;
  int expected_phase_ = 0;
  int expected_arg0_ = 0;
  int expected_arg1_ = 0;
  bool sense_ = false;
  bool aborted_ = false;
};

}  // namespace Falcata

#endif  // USE_CUDA
#endif  // FALCATA_SRC_TREELEARNER_CUDA_CUDA_FEATURE_PARALLEL_HPP_
