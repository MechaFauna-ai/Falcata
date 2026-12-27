/*!
 * Copyright (c) 2020-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2020-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_SRC_TREELEARNER_COL_SAMPLER_HPP_
#define FALCATA_SRC_TREELEARNER_COL_SAMPLER_HPP_

#include <Falcata/dataset.h>
#include <Falcata/meta.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/openmp_wrapper.h>
#include <Falcata/utils/random.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <unordered_set>
#include <vector>

namespace Falcata {
class ColSampler {
 public:
  explicit ColSampler(const Config* config)
      : fraction_bytree_(config->feature_fraction),
        fraction_bynode_(config->feature_fraction_bynode),
        seed_(config->feature_fraction_seed),
        random_(config->feature_fraction_seed) {
    SetInteractionConstraints(config);
  }

  static int GetCnt(size_t total_cnt, double fraction) {
    const int min = std::min(1, static_cast<int>(total_cnt));
    int used_feature_cnt = static_cast<int>(Common::RoundInt(total_cnt * fraction));
    return std::max(used_feature_cnt, min);
  }

  void SetTrainingData(const Dataset* train_data) {
    InvalidatePeek();
    train_data_ = train_data;
    is_feature_used_.resize(train_data_->num_features(), 1);
    RebuildValidFeatures();
    ResetByTree();
  }

  /*!
   * \brief Restrict this sampler to a subset of raw features (length num_total_features, non-zero = allowed).
   *        Passing an empty vector clears the restriction and restores all valid dataset features.
   */
  void SetAllowedFeatures(const std::vector<uint8_t>& allowed_raw_mask) {
    InvalidatePeek();
    allowed_raw_mask_ = allowed_raw_mask;
    if (train_data_ != nullptr) {
      is_feature_used_.resize(train_data_->num_features(), 1);
      RebuildValidFeatures();
      // Do not call ResetByTree() here: drawing a per-tree sample would advance random_
      // and perturb sampling even for an all-ones mask. BeforeTrain() draws each tree's sample.
      if (!need_reset_bytree_) {
        is_feature_used_ = all_features_used_;
      } else {
        used_feature_indices_.clear();
      }
    }
  }

  bool has_allowed_features() const { return !allowed_raw_mask_.empty(); }

  const std::vector<uint8_t>& allowed_raw_mask() const { return allowed_raw_mask_; }

  bool IsRawFeatureAllowed(int raw_feat) const {
    if (allowed_raw_mask_.empty()) {
      return true;
    }
    return raw_feat >= 0 && static_cast<size_t>(raw_feat) < allowed_raw_mask_.size() &&
           allowed_raw_mask_[static_cast<size_t>(raw_feat)] != 0;
  }

  const std::vector<int>& valid_feature_indices() const { return valid_feature_indices_; }

  Random GetRandom() const { return random_; }

  void SetRandom(const Random& rng) {
    InvalidatePeek();
    random_ = rng;
  }

  void SetConfig(const Config* config) {
    InvalidatePeek();
    fraction_bytree_ = config->feature_fraction;
    fraction_bynode_ = config->feature_fraction_bynode;
    // reset_parameter can change interaction_constraints too; a copy made only at construction kept the old ones
    SetInteractionConstraints(config);
    is_feature_used_.resize(train_data_->num_features(), 1);
    // seed is changed
    if (seed_ != config->feature_fraction_seed) {
      seed_ = config->feature_fraction_seed;
      random_ = Random(seed_);
    }
    RebuildValidFeatures();
    // no ResetByTree() here: every tree draws its sample in BeforeTrain, and an extra draw at a parameter reset
    // advanced the feature_fraction stream, so even a reset that changes nothing gave later trees other features
  }

  void ResetByTree() {
    if (need_reset_bytree_) {
      if (peeked_valid_ && peeked_rng_before_ == random_.State() &&
          peeked_mask_.size() == is_feature_used_.size()) {
        is_feature_used_.swap(peeked_mask_);
        used_feature_indices_.swap(peeked_used_feature_indices_);
        random_ = peeked_rng_after_;
        peeked_valid_ = false;
        return;
      }
      peeked_valid_ = false;
      // std::fill, not memset: with no used features the vector is empty and data() may be
      // null, which memset must not receive even for 0 bytes (UBSan: nonnull-attribute)
      std::fill(is_feature_used_.begin(), is_feature_used_.end(), 0);
      used_feature_indices_ = random_.Sample(
          static_cast<int>(valid_feature_indices_.size()), used_cnt_bytree_);
      int omp_loop_size = static_cast<int>(used_feature_indices_.size());

#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 512) if (omp_loop_size >= 1024)
      for (int i = 0; i < omp_loop_size; ++i) {
        int used_feature = valid_feature_indices_[used_feature_indices_[i]];
        int inner_feature_index = train_data_->InnerFeatureIndex(used_feature);
        is_feature_used_[inner_feature_index] = 1;
      }
    } else {
      peeked_valid_ = false;
      is_feature_used_ = all_features_used_;
    }
  }

  /*! \brief Whether ResetByTree draws a per-tree sample (feature_fraction < 1) */
  bool need_reset_bytree() const { return need_reset_bytree_; }

  /*! \brief The current per-tree sample (indices into the valid features; meaningful when need_reset_bytree()) */
  const std::vector<int>& used_feature_indices() const { return used_feature_indices_; }

  /*! \brief Drop any cached next-tree peek without touching RNG state. */
  void InvalidatePeek() { peeked_valid_ = false; }

  /*!
   * \brief Compute the next tree's per-tree feature mask without mutating this sampler's RNG state or active mask.
   *        Caches the sample + post-draw RNG state so an immediate ResetByTree() consumes it in O(1) while any
   *        early stopping, config reset, or intervening RNG draw leaves random_ untouched and falls back cleanly.
   */
  bool PeekNextByTree(std::vector<int8_t>* mask_out) {
    if (!need_reset_bytree_) {
      return false;
    }
    const unsigned int cur_state = random_.State();
    if (!peeked_valid_ || peeked_rng_before_ != cur_state ||
        peeked_mask_.size() != is_feature_used_.size()) {
      peeked_rng_before_ = cur_state;
      Random peek_rng = random_;
      peeked_used_feature_indices_ = peek_rng.Sample(
          static_cast<int>(valid_feature_indices_.size()), used_cnt_bytree_);
      peeked_rng_after_ = peek_rng;
      peeked_mask_.assign(is_feature_used_.size(), 0);
      for (const int idx : peeked_used_feature_indices_) {
        const int used_feature = valid_feature_indices_[idx];
        const int inner_feature_index = train_data_->InnerFeatureIndex(used_feature);
        peeked_mask_[inner_feature_index] = 1;
      }
      peeked_valid_ = true;
    }
    *mask_out = peeked_mask_;
    return true;
  }

  /*!
   * \brief Install a per-tree sample drawn by another sampler of the same config and data (the CUDA forest trainer,
   *        cuda_plan key forest_batched, draws every tree's sample in tree order with one sampler and hands each to
   *        the learner that grows the tree): the state ResetByTree leaves after drawing used_feature_indices. A no-op
   *        without a per-tree sample. Does not touch the shared stream.
   */
  void SetByTreeSample(const std::vector<int>& used_feature_indices) {
    InvalidatePeek();
    if (!need_reset_bytree_) {
      return;
    }
    std::fill(is_feature_used_.begin(), is_feature_used_.end(), 0);
    used_feature_indices_ = used_feature_indices;
    for (const int i : used_feature_indices_) {
      is_feature_used_[train_data_->InnerFeatureIndex(valid_feature_indices_[i])] = 1;
    }
  }

  const std::vector<int8_t>& GetByNode(const Tree* tree, int leaf,
                                       std::vector<int8_t>* out) {
    InvalidatePeek();
    if (fraction_bynode_ >= 1.0f && interaction_constraints_.empty()) {
      return all_features_used_;
    }
    GetByNodeSlow(tree, leaf, out);
    return *out;
  }

  std::vector<int8_t> GetByNode(const Tree* tree, int leaf) {
    InvalidatePeek();
    if (fraction_bynode_ >= 1.0f && interaction_constraints_.empty()) {
      return all_features_used_;
    }
    std::vector<int8_t> ret;
    GetByNodeSlow(tree, leaf, &ret);
    return ret;
  }

  /*! \brief splitmix64's finalizer: a bijective 64-bit mix (the node keys of GetByNodeKeyed are built with it) */
  static uint64_t MixKey(uint64_t z) {
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }

  /*!
   * \brief The per-node sample of GetByNode without interaction constraints, drawn from a generator of its own seeded
   *        by (feature_fraction_seed, key) instead of the shared stream: the same number of features out of the same
   *        candidates (the tree's sample when feature_fraction < 1, else every valid feature), and a mask that depends
   *        only on the key, never on the masks drawn before it. Writes num_features() bytes (1 = searched) to out.
   *        The CUDA learner's level_bynode_masks keys a node by the tree count and the node's path from the root.
   *        Does not touch the shared stream. inner_features (optional) receives the sampled inner feature indices.
   */
  void GetByNodeKeyed(uint64_t key, int8_t* out, std::vector<int>* inner_features = nullptr) const {
    std::memset(out, 0, sizeof(int8_t) * static_cast<size_t>(train_data_->num_features()));
    const std::vector<int>& candidates = need_reset_bytree_ ? used_feature_indices_ : valid_feature_indices_;
    const int used_feature_cnt = GetCnt(candidates.size(), fraction_bynode_);
    const uint64_t mixed = MixKey(MixKey(static_cast<uint64_t>(static_cast<uint32_t>(seed_))) ^ key);
    Random random(static_cast<int>(static_cast<uint32_t>(mixed >> 32)));
    const std::vector<int> sampled = random.Sample(static_cast<int>(candidates.size()), used_feature_cnt);
    if (inner_features != nullptr) {
      inner_features->clear();
    }
    for (const int i : sampled) {
      const int used_feature = need_reset_bytree_ ? valid_feature_indices_[candidates[i]] : candidates[i];
      const int inner_feature = train_data_->InnerFeatureIndex(used_feature);
      out[inner_feature] = 1;
      if (inner_features != nullptr) {
        inner_features->push_back(inner_feature);
      }
    }
  }

  /*! \brief GetByNodeKeyed's inputs that do not depend on the key, for a device port of it (cuda_plan key
   *         device_bynode_masks): the candidates' inner features in candidate order (Random::Sample's index i is
   *         candidate i), the sample size, Random::Sample's branch for (candidates, sample size) as it takes it
   *         (computed here with the same expression, so the device needs no log2), and MixKey(seed) (a node's
   *         generator is seeded by the high half of MixKey(seed_mix ^ key)).
   */
  struct KeyedNodeSample {
    int num_candidates = 0;
    int num_sampled = 0;
    /*! \brief 0: no feature (K > N or K <= 0); 1: every candidate (K == N); 2: the sequential selection scan
     *  (K > 1 && K > N / log2(K)); 3: Floyd's draw into a set */
    int mode = 0;
    uint64_t seed_mix = 0;
  };
  KeyedNodeSample GetByNodeKeyedShape(std::vector<int>* candidate_inner_features) const {
    const std::vector<int>& candidates = need_reset_bytree_ ? used_feature_indices_ : valid_feature_indices_;
    KeyedNodeSample shape;
    shape.num_candidates = static_cast<int>(candidates.size());
    shape.num_sampled = GetCnt(candidates.size(), fraction_bynode_);
    const int N = shape.num_candidates;
    const int K = shape.num_sampled;
    if (K > N || K <= 0) {
      shape.mode = 0;
    } else if (K == N) {
      shape.mode = 1;
    } else if (K > 1 && K > (N / std::log2(K))) {
      shape.mode = 2;
    } else {
      shape.mode = 3;
    }
    shape.seed_mix = MixKey(static_cast<uint64_t>(static_cast<uint32_t>(seed_)));
    candidate_inner_features->resize(candidates.size());
    for (size_t i = 0; i < candidates.size(); ++i) {
      const int used_feature = need_reset_bytree_ ? valid_feature_indices_[candidates[i]] : candidates[i];
      (*candidate_inner_features)[i] = train_data_->InnerFeatureIndex(used_feature);
    }
    return shape;
  }

  const std::vector<int8_t>& is_feature_used_bytree() const {
    return is_feature_used_;
  }

  void SetIsFeatureUsedByTree(int fid, bool val) {
    is_feature_used_[fid] = val;
  }

 private:
  const Dataset* train_data_;
  double fraction_bytree_;
  double fraction_bynode_;
  bool need_reset_bytree_;
  int used_cnt_bytree_;
  int seed_;
  Random random_;
  bool peeked_valid_ = false;
  unsigned int peeked_rng_before_ = 0;
  Random peeked_rng_after_{0};
  std::vector<int8_t> peeked_mask_;
  std::vector<int> peeked_used_feature_indices_;
  std::vector<int8_t> is_feature_used_;
  std::vector<int8_t> all_features_used_;
  std::vector<int> used_feature_indices_;
  std::vector<int> valid_feature_indices_;
  std::vector<uint8_t> allowed_raw_mask_;
  /*! \brief interaction constraints index in original (raw data) features */
  std::vector<std::unordered_set<int>> interaction_constraints_;

  void RebuildValidFeatures() {
    const std::vector<int> all_valid = train_data_->ValidFeatureIndices();
    if (allowed_raw_mask_.empty()) {
      valid_feature_indices_ = all_valid;
      all_features_used_.assign(train_data_->num_features(), 1);
    } else {
      valid_feature_indices_.clear();
      valid_feature_indices_.reserve(all_valid.size());
      all_features_used_.assign(train_data_->num_features(), 0);
      for (const int feat : all_valid) {
        if (IsRawFeatureAllowed(feat)) {
          valid_feature_indices_.push_back(feat);
          const int inner = train_data_->InnerFeatureIndex(feat);
          if (inner >= 0) {
            all_features_used_[inner] = 1;
          }
        }
      }
    }
    if (fraction_bytree_ >= 1.0f) {
      need_reset_bytree_ = false;
      used_cnt_bytree_ = static_cast<int>(valid_feature_indices_.size());
    } else {
      need_reset_bytree_ = true;
      used_cnt_bytree_ = GetCnt(valid_feature_indices_.size(), fraction_bytree_);
    }
  }

  void GetByNodeSlow(const Tree* tree, int leaf, std::vector<int8_t>* out) {
    std::unordered_set<int> allowed_features;
    if (!interaction_constraints_.empty()) {
      std::vector<int> branch_features = tree->branch_features(leaf);
      allowed_features.insert(branch_features.begin(), branch_features.end());
      for (const auto& constraint : interaction_constraints_) {
        int num_feat_found = 0;
        if (branch_features.size() == 0) {
          allowed_features.insert(constraint.begin(), constraint.end());
        }
        for (int feat : branch_features) {
          if (constraint.count(feat) == 0) {
            break;
          }
          ++num_feat_found;
          if (num_feat_found == static_cast<int>(branch_features.size())) {
            allowed_features.insert(constraint.begin(), constraint.end());
            break;
          }
        }
      }
    }

    auto& ret = *out;
    ret.assign(train_data_->num_features(), 0);
    if (fraction_bynode_ >= 1.0f) {
      for (int feat : allowed_features) {
        if (!IsRawFeatureAllowed(feat)) {
          continue;
        }
        int inner_feat = train_data_->InnerFeatureIndex(feat);
        if (inner_feat >= 0) {
          ret[inner_feat] = 1;
        }
      }
      return;
    }
    if (need_reset_bytree_) {
      auto used_feature_cnt = GetCnt(used_feature_indices_.size(), fraction_bynode_);
      std::vector<int>* allowed_used_feature_indices;
      std::vector<int> filtered_feature_indices;
      if (interaction_constraints_.empty()) {
        allowed_used_feature_indices = &used_feature_indices_;
      } else {
        for (int feat_ind : used_feature_indices_) {
          if (allowed_features.count(valid_feature_indices_[feat_ind]) == 1) {
            filtered_feature_indices.push_back(feat_ind);
          }
        }
        used_feature_cnt = std::min(used_feature_cnt, static_cast<int>(filtered_feature_indices.size()));
        allowed_used_feature_indices = &filtered_feature_indices;
      }
      auto sampled_indices = random_.Sample(
          static_cast<int>((*allowed_used_feature_indices).size()), used_feature_cnt);
      int omp_loop_size = static_cast<int>(sampled_indices.size());
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 512) if (omp_loop_size >= 1024)
      for (int i = 0; i < omp_loop_size; ++i) {
        int used_feature =
            valid_feature_indices_[(*allowed_used_feature_indices)[sampled_indices[i]]];
        int inner_feature_index = train_data_->InnerFeatureIndex(used_feature);
        ret[inner_feature_index] = 1;
      }
    } else {
      auto used_feature_cnt =
          GetCnt(valid_feature_indices_.size(), fraction_bynode_);
      std::vector<int>* allowed_valid_feature_indices;
      std::vector<int> filtered_feature_indices;
      if (interaction_constraints_.empty()) {
        allowed_valid_feature_indices = &valid_feature_indices_;
      } else {
        for (int feat : valid_feature_indices_) {
          if (allowed_features.count(feat) == 1) {
            filtered_feature_indices.push_back(feat);
          }
        }
        allowed_valid_feature_indices = &filtered_feature_indices;
        used_feature_cnt = std::min(used_feature_cnt, static_cast<int>(filtered_feature_indices.size()));
      }
      auto sampled_indices = random_.Sample(
          static_cast<int>((*allowed_valid_feature_indices).size()), used_feature_cnt);
      int omp_loop_size = static_cast<int>(sampled_indices.size());
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 512) if (omp_loop_size >= 1024)
      for (int i = 0; i < omp_loop_size; ++i) {
        int used_feature = (*allowed_valid_feature_indices)[sampled_indices[i]];
        int inner_feature_index = train_data_->InnerFeatureIndex(used_feature);
        ret[inner_feature_index] = 1;
      }
    }
  }

  void SetInteractionConstraints(const Config* config) {
    interaction_constraints_.clear();
    for (const auto& constraint : config->interaction_constraints_vector) {
      interaction_constraints_.emplace_back(constraint.begin(), constraint.end());
    }
  }
};

}  // namespace Falcata
#endif  // FALCATA_SRC_TREELEARNER_COL_SAMPLER_HPP_
