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
#include <iterator>
#include <unordered_set>
#include <vector>

namespace Falcata {
class ColSampler {
 public:
  explicit ColSampler(const Config* config)
      : fraction_bytree_(config->feature_fraction),
        fraction_bylevel_(config->feature_fraction_bylevel),
        fraction_bynode_(config->feature_fraction_bynode),
        seed_(config->feature_fraction_seed),
        random_(config->feature_fraction_seed) {
    SetInteractionConstraints(config);
    SetBioSamplingConfig(config);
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
    DrawByTree();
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
      ClearLevelSamples();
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

  uint64_t tree_index() const { return tree_index_; }

  void ResetTreeIndex() {
    tree_index_ = ~uint64_t{0};
    ClearLevelSamples();
  }

  void SetConfig(const Config* config) {
    InvalidatePeek();
    fraction_bytree_ = config->feature_fraction;
    fraction_bylevel_ = config->feature_fraction_bylevel;
    fraction_bynode_ = config->feature_fraction_bynode;
    // reset_parameter can change interaction_constraints too; a copy made only at construction kept the old ones
    SetInteractionConstraints(config);
    SetBioSamplingConfig(config);
    is_feature_used_.resize(train_data_->num_features(), 1);
    // seed is changed
    if (seed_ != config->feature_fraction_seed) {
      seed_ = config->feature_fraction_seed;
      random_ = Random(seed_);
    }
    RebuildValidFeatures();
    ClearLevelSamples();
    // no ResetByTree() here: every tree draws its sample in BeforeTrain, and an extra draw at a parameter reset
    // advanced the feature_fraction stream, so even a reset that changes nothing gave later trees other features
  }

  double fraction_bynode() const { return fraction_bynode_; }

  /*! \brief Share of the tree's features that a node searches */
  double node_fraction() const { return fraction_bylevel_ * fraction_bynode_; }

  // ---- feature_fraction_bylevel ----
  // The samples nest: the tree's sample holds every level's sample, which holds the samples of that level's nodes.
  // A level's sample is a function of (feature_fraction_seed, tree index, depth) alone and a node's of its path from
  // the root besides, so neither the order in which a learner grows the leaves nor the backend changes them. Without
  // feature_fraction_bylevel nothing here is used, and by-node sampling keeps the shared stream.

  /*! \brief Whether a tree's levels draw samples of their own (feature_fraction_bylevel < 1) */
  bool level_sampling() const { return fraction_bylevel_ < 1.0; }

  /*! \brief Whether a node may search fewer features than its tree has */
  bool node_sampling() const { return level_sampling() || fraction_bynode_ < 1.0; }

  /*!
   * \brief Name the tree to be grown (its position in training, from 0) and forget the last one's nodes and levels.
   *        ResetByTree and SetByTreeSample advance the index by one; a trainer that grows trees out of order or on
   *        several learners calls this after them with the index sequential training would have.
   */
  void BeginTree(uint64_t tree_index) {
    tree_index_ = tree_index;
    if (!level_sampling()) {
      return;
    }
    ClearLevelSamples();
    node_keys_.assign(1, MixKey(tree_index ^ 0x3C6EF372FE94F82BULL));
    node_depths_.assign(1, 0);
  }

  /*! \brief Key of a leaf of the tree being grown (level_sampling() only); see SplitNode */
  uint64_t node_key(int leaf) const {
    CheckNode(leaf);
    return node_keys_[static_cast<size_t>(leaf)];
  }

  /*! \brief Depth of a leaf of the tree being grown (level_sampling() only); see SplitNode */
  int node_depth(int leaf) const {
    CheckNode(leaf);
    return node_depths_[static_cast<size_t>(leaf)];
  }

  /*!
   * \brief Every learner reports each split here: the left child keeps the leaf index, the right child takes
   *        right_leaf. Tracks the nodes' keys and depths (a CUDA tree holds no child links on the host while it grows,
   *        and some learners build the tree at the end). A no-op without level_sampling().
   */
  void SplitNode(int leaf, int right_leaf) {
    if (!level_sampling()) {
      return;
    }
    CheckNode(leaf);
    CHECK_GT(right_leaf, 0);
    if (static_cast<size_t>(right_leaf) >= node_keys_.size()) {
      node_keys_.resize(static_cast<size_t>(right_leaf) + 1, 0);
      node_depths_.resize(static_cast<size_t>(right_leaf) + 1, -1);
    }
    const uint64_t parent = node_keys_[static_cast<size_t>(leaf)];
    node_keys_[static_cast<size_t>(leaf)] = LeftChildKey(parent);
    node_keys_[static_cast<size_t>(right_leaf)] = RightChildKey(parent);
    node_depths_[static_cast<size_t>(right_leaf)] = ++node_depths_[static_cast<size_t>(leaf)];
  }

  static uint64_t LeftChildKey(uint64_t parent) { return MixKey(parent ^ 0x6A09E667F3BCC908ULL); }
  static uint64_t RightChildKey(uint64_t parent) { return MixKey(parent ^ 0xBB67AE8584CAA73BULL); }

  /*!
   * \brief The mask of a whole level of an oblivious tree, whose nodes share one split: the sample of the level's
   *        leftmost node. level_sampling() only; needs no SplitNode.
   */
  void GetByObliviousLevel(int depth, std::vector<int8_t>* out) const {
    uint64_t key = MixKey(tree_index_ ^ 0x3C6EF372FE94F82BULL);
    for (int d = 0; d < depth; ++d) {
      key = LeftChildKey(key);
    }
    out->resize(static_cast<size_t>(train_data_->num_features()));
    GetByNodeKeyed(key, out->data(), nullptr, depth);
  }

  /*! \brief Real indices of the features drawn for a level of the current tree, ascending (level_sampling() only) */
  const std::vector<int>& LevelSample(int depth) const {
    CHECK_GE(depth, 0);
    if (static_cast<size_t>(depth) >= level_samples_.size()) {
      level_samples_.resize(static_cast<size_t>(depth) + 1);
    }
    std::vector<int>& level = level_samples_[static_cast<size_t>(depth)];
    if (level.empty()) {
      const std::vector<int>& candidates = need_reset_bytree_ ? used_feature_indices_ : valid_feature_indices_;
      const uint64_t level_key = MixKey(MixKey(tree_index_ ^ 0xA54FF53A5F1D36F1ULL) ^ static_cast<uint64_t>(depth));
      Random random = KeyedRandom(level_key);
      const int num_candidates = static_cast<int>(candidates.size());
      for (const int i : random.Sample(num_candidates, GetCnt(candidates.size(), fraction_bylevel_))) {
        level.push_back(need_reset_bytree_ ? valid_feature_indices_[candidates[i]] : candidates[i]);
      }
    }
    return level;
  }

  /*! \brief Whether to build histograms for a node's sampled features only: opt-in, or implied by the custom sampling */
  bool use_node_feature_histograms(int num_features) const {
    return has_custom_bynode_sampling() ||
           (wide_bynode_histograms_ && fraction_bynode_ < 0.5 && num_features >= 1024 &&
            // Keep level_sampling() + coupled CEGB on the full histogram path so parent unsplittable
            // feature pruning and extra_trees RNG progression stay identical to the default path.
            !(level_sampling() && coupled_cegb_));
  }

  bool has_interaction_constraints() const { return !interaction_constraints_.empty(); }

  bool has_custom_bynode_sampling() const {
    return !split_select_weights_.empty() || !always_split_raw_.empty() ||
           !feature_groups_.empty() || !feature_group_weights_.empty();
  }

  double feature_group_gain_weight(int inner_feat) const {
    if (inner_group_gain_weight_.empty()) return 1.0;
    return inner_group_gain_weight_[static_cast<size_t>(inner_feat)];
  }

  /*! \brief Whether the features of a node can differ from the tree's, and so from other nodes' */
  bool samples_by_node() const {
    return node_sampling() || !interaction_constraints_.empty() || has_custom_bynode_sampling();
  }

  // O(mtry) per-node feature list sampling without O(num_features) mask allocation or zero-fill.
  // Writes sorted unique inner feature indices to list_out (and optionally populates mask_out if non-null).
  void GetByNodeFeatureList(const Tree* tree, int leaf,
                            std::vector<int>* list_out,
                            std::vector<int8_t>* mask_out = nullptr) {
    if (level_sampling()) {
      SampleNodeOfLevel(tree, leaf, list_out);
      std::sort(list_out->begin(), list_out->end());
      if (mask_out != nullptr) {
        FillMask(*list_out, mask_out);
      }
      return;
    }
    InvalidatePeek();
    list_out->clear();
    if (fraction_bynode_ >= 1.0f && interaction_constraints_.empty() &&
        !has_custom_bynode_sampling()) {
      const std::vector<int>& pool = need_reset_bytree_ ? used_feature_indices_ : valid_feature_indices_;
      list_out->reserve(pool.size());
      for (size_t i = 0; i < pool.size(); ++i) {
        const int raw = need_reset_bytree_ ? valid_feature_indices_[pool[i]] : pool[i];
        list_out->push_back(train_data_->InnerFeatureIndex(raw));
      }
      std::sort(list_out->begin(), list_out->end());
      if (mask_out != nullptr) {
        *mask_out = need_reset_bytree_ ? is_feature_used_ : all_features_used_;
      }
      return;
    }
    GetByNodeFeatureListSlow(tree, leaf, list_out, mask_out);
  }

  /*! \brief Start the next tree: draw its feature_fraction sample */
  void ResetByTree() {
    DrawByTree();
    BeginTree(tree_index_ + 1);
  }

  /*! \brief The per-tree draw of ResetByTree alone */
  void DrawByTree() {
    if (need_reset_bytree_) {
      if (peeked_valid_ && peeked_rng_before_ == random_.State() &&
          peeked_mask_.size() == is_feature_used_.size()) {
        is_feature_used_.swap(peeked_mask_);
        used_feature_indices_.swap(peeked_used_feature_indices_);
        random_ = peeked_rng_after_;
        peeked_valid_ = false;
        if (has_custom_bynode_sampling()) {
          RebuildTreeBioSamplingPools();
        }
        return;
      }
      peeked_valid_ = false;
      // std::fill, not memset: with no used features the vector is empty and data() may be
      // null, which memset must not receive even for 0 bytes (UBSan: nonnull-attribute)
      std::fill(is_feature_used_.begin(), is_feature_used_.end(), 0);
      DrawByTreeSample(&random_, &used_feature_indices_);
      int omp_loop_size = static_cast<int>(used_feature_indices_.size());

#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 512) if (omp_loop_size >= 1024)
      for (int i = 0; i < omp_loop_size; ++i) {
        int used_feature = valid_feature_indices_[used_feature_indices_[i]];
        int inner_feature_index = train_data_->InnerFeatureIndex(used_feature);
        is_feature_used_[inner_feature_index] = 1;
      }
      if (has_custom_bynode_sampling()) {
        RebuildTreeBioSamplingPools();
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
      DrawByTreeSample(&peek_rng, &peeked_used_feature_indices_);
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
   *        without a per-tree sample, but for the tree index. Does not touch the shared stream.
   */
  void SetByTreeSample(const std::vector<int>& used_feature_indices) {
    InvalidatePeek();
    if (!need_reset_bytree_) {
      BeginTree(tree_index_ + 1);
      return;
    }
    std::fill(is_feature_used_.begin(), is_feature_used_.end(), 0);
    used_feature_indices_ = used_feature_indices;
    for (const int i : used_feature_indices_) {
      is_feature_used_[train_data_->InnerFeatureIndex(valid_feature_indices_[i])] = 1;
    }
    if (has_custom_bynode_sampling()) {
      if (!always_split_valid_idx_.empty()) {
        bool added_always = false;
        for (const int vi : always_split_valid_idx_) {
          const int inner = train_data_->InnerFeatureIndex(valid_feature_indices_[static_cast<size_t>(vi)]);
          if (inner >= 0 && !is_feature_used_[static_cast<size_t>(inner)]) {
            is_feature_used_[static_cast<size_t>(inner)] = 1;
            used_feature_indices_.push_back(vi);
            added_always = true;
          }
        }
        if (added_always) {
          std::sort(used_feature_indices_.begin(), used_feature_indices_.end());
        }
      }
      RebuildTreeBioSamplingPools();
    }
    BeginTree(tree_index_ + 1);
  }

  const std::vector<int8_t>& GetByNode(const Tree* tree, int leaf,
                                       std::vector<int8_t>* out) {
    if (level_sampling()) {
      std::vector<int> sampled;
      SampleNodeOfLevel(tree, leaf, &sampled);
      FillMask(sampled, out);
      return *out;
    }
    InvalidatePeek();
    if (fraction_bynode_ >= 1.0f && interaction_constraints_.empty() &&
        !has_custom_bynode_sampling()) {
      return all_features_used_;
    }
    GetByNodeSlow(tree, leaf, out);
    return *out;
  }

  std::vector<int8_t> GetByNode(const Tree* tree, int leaf) {
    if (level_sampling()) {
      std::vector<int8_t> mask;
      GetByNode(tree, leaf, &mask);
      return mask;
    }
    InvalidatePeek();
    if (fraction_bynode_ >= 1.0f && interaction_constraints_.empty() &&
        !has_custom_bynode_sampling()) {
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
   *        With level_sampling() the candidates are the sample of the node's level, depth.
   */
  void GetByNodeKeyed(uint64_t key, int8_t* out, std::vector<int>* inner_features = nullptr, int depth = 0) const {
    if (out != nullptr) {
      std::memset(out, 0, sizeof(int8_t) * static_cast<size_t>(train_data_->num_features()));
    }
    if (level_sampling()) {
      std::vector<int> sampled;
      SampleKeyed(key, LevelSample(depth), LevelNodeCnt(depth), &sampled);
      if (out != nullptr) {
        for (const int inner_feature : sampled) {
          out[inner_feature] = 1;
        }
      }
      if (inner_features != nullptr) {
        inner_features->swap(sampled);
      }
      return;
    }
    const std::vector<int>& candidates = need_reset_bytree_ ? used_feature_indices_ : valid_feature_indices_;
    const int used_feature_cnt = GetCnt(candidates.size(), fraction_bynode_);
    Random random = KeyedRandom(key);
    const std::vector<int> sampled = random.Sample(static_cast<int>(candidates.size()), used_feature_cnt);
    if (inner_features != nullptr) {
      inner_features->clear();
      inner_features->reserve(sampled.size());
    }
    for (const int i : sampled) {
      const int used_feature = need_reset_bytree_ ? valid_feature_indices_[candidates[i]] : candidates[i];
      const int inner_feature = train_data_->InnerFeatureIndex(used_feature);
      if (out != nullptr) {
        out[inner_feature] = 1;
      }
      if (inner_features != nullptr) {
        inner_features->push_back(inner_feature);
      }
    }
  }

  /*!
   * \brief GetByNodeKeyed under interaction constraints: GetByNode's rule (the features that may join the node's branch;
   *        as many of them as a node samples without constraints, or all if there are fewer), drawn from the node's key
   *        instead of the shared stream, so the order in which nodes are searched does not matter.
   * \param branch_features raw indices of the features on the node's branch (Tree::branch_features)
   */
  void GetByNodeKeyed(uint64_t key, const std::vector<int>& branch_features, int8_t* out) const {
    std::memset(out, 0, sizeof(int8_t) * static_cast<size_t>(train_data_->num_features()));
    const std::unordered_set<int> allowed = AllowedByInteractions(branch_features);
    const std::vector<int>& pool = need_reset_bytree_ ? used_feature_indices_ : valid_feature_indices_;
    std::vector<int> candidates;
    for (const int i : pool) {
      const int feature = need_reset_bytree_ ? valid_feature_indices_[i] : i;
      if (allowed.count(feature) > 0) {
        candidates.push_back(train_data_->InnerFeatureIndex(feature));
      }
    }
    const int num_candidates = static_cast<int>(candidates.size());
    if (fraction_bynode_ >= 1.0) {
      for (const int inner : candidates) {
        out[inner] = 1;
      }
      return;
    }
    const uint64_t mixed = MixKey(MixKey(static_cast<uint64_t>(static_cast<uint32_t>(seed_))) ^ key);
    Random random(static_cast<int>(static_cast<uint32_t>(mixed >> 32)));
    for (const int i : random.Sample(num_candidates, std::min(GetCnt(pool.size(), fraction_bynode_), num_candidates))) {
      out[candidates[static_cast<size_t>(i)]] = 1;
    }
  }

  /*!
   * \brief A node's sample with split_select_weights, always_split_variables or feature_groups under interaction
   *        constraints: drawn from the features that may join the node's branch, as many of them as without
   *        constraints, or all if there are fewer.
   * \param branch_features raw indices of the features on the node's branch (Tree::branch_features)
   */
  void GetCustomByNodeAllowed(const std::vector<int>& branch_features, std::vector<int8_t>* out) {
    InvalidatePeek();
    const std::unordered_set<int> allowed = AllowedByInteractions(branch_features);
    std::vector<int> sampled;
    DrawCustomByNode(&allowed, &sampled);
    out->assign(static_cast<size_t>(train_data_->num_features()), 0);
    for (const int inner : sampled) {
      (*out)[static_cast<size_t>(inner)] = 1;
    }
  }

  /*! \brief GetByNodeKeyed's inputs that do not depend on the key, for a device port of it (cuda_plan key
   *         device_bynode_masks): the candidates' inner features in candidate order (Random::Sample's index i is
   *         candidate i), the sample size, Random::Sample's branch for (candidates, sample size) as it takes it
   *         (computed here with the same expression, so the device needs no log2), and MixKey(seed) (a node's
   *         generator is seeded by the high half of MixKey(seed_mix ^ key)). With level_sampling() the candidates
   *         are those of level depth; every level has the same number of them.
   */
  struct KeyedNodeSample {
    int num_candidates = 0;
    int num_sampled = 0;
    /*! \brief 0: no feature (K > N or K <= 0); 1: every candidate (K == N); 2: the sequential selection scan
     *  (K > 1 && K > N / log2(K)); 3: Floyd's draw into a set */
    int mode = 0;
    uint64_t seed_mix = 0;
  };
  KeyedNodeSample GetByNodeKeyedShape(std::vector<int>* candidate_inner_features, int depth = 0) const {
    const bool by_level = level_sampling();
    const std::vector<int>& candidates =
        by_level ? LevelSample(depth) : need_reset_bytree_ ? used_feature_indices_ : valid_feature_indices_;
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
      const int used_feature =
          need_reset_bytree_ && !by_level ? valid_feature_indices_[candidates[i]] : candidates[i];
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
  /*! \brief The features (raw indices) that may split a node whose branch holds branch_features: the branch's own, and
   *  those of every constraint that contains the whole branch */
  std::unordered_set<int> AllowedByInteractions(const std::vector<int>& branch_features) const {
    std::unordered_set<int> allowed(branch_features.begin(), branch_features.end());
    for (const auto& constraint : interaction_constraints_) {
      if (std::all_of(branch_features.begin(), branch_features.end(),
                      [&constraint](int feature) { return constraint.count(feature) > 0; })) {
        allowed.insert(constraint.begin(), constraint.end());
      }
    }
    return allowed;
  }

  const Dataset* train_data_;
  double fraction_bytree_;
  double fraction_bylevel_;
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
  // Bioinformatics p >> n sampling extensions: split_select_weights, always_split_variables, feature_groups.
  bool wide_bynode_histograms_ = false;
  bool coupled_cegb_ = false;
  std::vector<double> split_select_weights_;
  std::vector<int> always_split_raw_;
  std::unordered_set<int> always_split_raw_set_;
  std::vector<int> always_split_valid_idx_;
  std::vector<int> always_split_inner_;
  std::vector<int> feature_groups_;
  std::vector<double> feature_group_weights_;
  std::vector<double> inner_group_gain_weight_;
  // Precomputed dataset-level pools (positive-weight features only when split_select_weights_ is set).
  std::vector<int> sample_pool_valid_idx_;
  std::vector<int> sample_pool_raw_;
  std::vector<double> sample_pool_cdf_;
  double sample_pool_total_w_ = 0.0;
  double sample_pool_max_w_ = 1.0;
  // Precomputed per-group dataset-level pools for blockForest feature_groups sampling.
  std::vector<std::vector<int>> group_pool_valid_idx_;
  std::vector<std::vector<int>> group_pool_raw_;
  std::vector<std::vector<double>> group_pool_cdf_;
  std::vector<double> group_pool_total_w_;
  std::vector<double> group_pool_max_w_;
  // Per-tree filtered pools (populated in ResetByTree/SetByTreeSample when need_reset_bytree_).
  std::vector<int> tree_sample_pool_raw_;
  std::vector<double> tree_sample_pool_cdf_;
  double tree_sample_pool_total_w_ = 0.0;
  double tree_sample_pool_max_w_ = 1.0;
  std::vector<std::vector<int>> tree_group_pool_raw_;
  std::vector<std::vector<double>> tree_group_pool_cdf_;
  std::vector<double> tree_group_pool_total_w_;
  std::vector<double> tree_group_pool_max_w_;
  // feature_fraction_bylevel: the tree being grown (~0 before the first), its nodes' keys and depths by leaf index, and
  // the levels drawn so far (real feature indices, ascending; empty = not drawn)
  uint64_t tree_index_ = ~uint64_t{0};
  std::vector<uint64_t> node_keys_;
  std::vector<int> node_depths_;
  mutable std::vector<std::vector<int>> level_samples_;

  void ClearLevelSamples() {
    for (auto& level : level_samples_) {
      level.clear();
    }
  }

  void CheckNode(int leaf) const {
    if (leaf < 0 || static_cast<size_t>(leaf) >= node_keys_.size() || node_depths_[static_cast<size_t>(leaf)] < 0) {
      Log::Fatal("feature_fraction_bylevel: leaf %d is not a node of the tree being grown (a missing SplitNode)", leaf);
    }
  }

  /*! \brief The generator of a key: seeded by (feature_fraction_seed, key) */
  Random KeyedRandom(uint64_t key) const {
    const uint64_t mixed = MixKey(MixKey(static_cast<uint64_t>(static_cast<uint32_t>(seed_))) ^ key);
    return Random(static_cast<int>(static_cast<uint32_t>(mixed >> 32)));
  }

  int LevelNodeCnt(int depth) const { return GetCnt(LevelSample(depth).size(), fraction_bynode_); }

  /*! \brief cnt of the candidates (real indices) drawn under key, as inner features */
  void SampleKeyed(uint64_t key, const std::vector<int>& candidates, int cnt, std::vector<int>* inner_out) const {
    Random random = KeyedRandom(key);
    inner_out->clear();
    for (const int i : random.Sample(static_cast<int>(candidates.size()), cnt)) {
      inner_out->push_back(train_data_->InnerFeatureIndex(candidates[static_cast<size_t>(i)]));
    }
  }

  /*! \brief A leaf's sample out of its level's; interaction constraints filter the level's sample first, as they
   *         filter the tree's sample without level_sampling() */
  void SampleNodeOfLevel(const Tree* tree, int leaf, std::vector<int>* inner_out) const {
    const int depth = node_depth(leaf);
    const std::vector<int>& level = LevelSample(depth);
    if (interaction_constraints_.empty()) {
      SampleKeyed(node_key(leaf), level, LevelNodeCnt(depth), inner_out);
      return;
    }
    const std::unordered_set<int> allowed = AllowedByConstraints(tree, leaf);
    std::vector<int> filtered;
    for (const int feat : level) {
      if (allowed.count(feat) > 0) {
        filtered.push_back(feat);
      }
    }
    SampleKeyed(node_key(leaf), filtered, std::min(LevelNodeCnt(depth), static_cast<int>(filtered.size())), inner_out);
  }

  /*! \brief The real features a leaf may split on under the interaction constraints, given its branch */
  std::unordered_set<int> AllowedByConstraints(const Tree* tree, int leaf) const {
    const std::vector<int> branch_features = tree->branch_features(leaf);
    std::unordered_set<int> allowed(branch_features.begin(), branch_features.end());
    for (const auto& constraint : interaction_constraints_) {
      const bool holds_branch = std::all_of(branch_features.begin(), branch_features.end(),
                                            [&constraint](int feat) { return constraint.count(feat) > 0; });
      if (holds_branch) {
        allowed.insert(constraint.begin(), constraint.end());
      }
    }
    return allowed;
  }

  void FillMask(const std::vector<int>& inner_features, std::vector<int8_t>* mask) const {
    mask->assign(static_cast<size_t>(train_data_->num_features()), 0);
    for (const int inner : inner_features) {
      (*mask)[static_cast<size_t>(inner)] = 1;
    }
  }

  void SetBioSamplingConfig(const Config* config) {
    wide_bynode_histograms_ = config->wide_bynode_histograms;
    coupled_cegb_ = !config->cegb_penalty_feature_coupled.empty();
    split_select_weights_ = config->split_select_weights;
    always_split_raw_ = config->always_split_variables;
    always_split_raw_set_.clear();
    for (int f : always_split_raw_) {
      always_split_raw_set_.insert(f);
    }
    feature_groups_ = config->feature_groups;
    feature_group_weights_ = config->feature_group_weights;
  }

  void BuildWeightCdf(const std::vector<int>& raw_pool,
                      std::vector<double>* out_cdf,
                      double* out_tot,
                      double* out_max_w) const {
    out_cdf->clear();
    *out_tot = 0.0;
    *out_max_w = 1.0;
    if (split_select_weights_.empty() || raw_pool.empty()) return;
    double max_w = 0.0;
    for (int raw : raw_pool) {
      const double w = split_select_weights_[static_cast<size_t>(raw)];
      if (w > max_w) max_w = w;
    }
    if (!(max_w > 0.0)) return;
    *out_max_w = max_w;
    out_cdf->reserve(raw_pool.size());
    double acc = 0.0;
    for (int raw : raw_pool) {
      const double w = split_select_weights_[static_cast<size_t>(raw)];
      if (w > 0.0) {
        acc += w / max_w;
      }
      out_cdf->push_back(acc);
    }
    *out_tot = acc;
  }

  void ClearTreeBioSamplingPools() {
    tree_sample_pool_raw_.clear();
    tree_sample_pool_cdf_.clear();
    tree_sample_pool_total_w_ = 0.0;
    tree_sample_pool_max_w_ = 1.0;
    for (auto& gp : tree_group_pool_raw_) gp.clear();
    for (auto& gc : tree_group_pool_cdf_) gc.clear();
    std::fill(tree_group_pool_total_w_.begin(), tree_group_pool_total_w_.end(), 0.0);
    std::fill(tree_group_pool_max_w_.begin(), tree_group_pool_max_w_.end(), 1.0);
  }

  void RebuildTreeBioSamplingPools() {
    ClearTreeBioSamplingPools();
    if (!has_custom_bynode_sampling() || !need_reset_bytree_) return;
    const bool has_always = !always_split_raw_set_.empty();
    const bool has_weights = !split_select_weights_.empty();
    if (!feature_groups_.empty()) {
      const size_t num_groups = group_pool_raw_.size();
      if (tree_group_pool_raw_.size() != num_groups) {
        tree_group_pool_raw_.resize(num_groups);
        tree_group_pool_cdf_.resize(num_groups);
        tree_group_pool_total_w_.assign(num_groups, 0.0);
        tree_group_pool_max_w_.assign(num_groups, 1.0);
      }
      for (const int vi : used_feature_indices_) {
        const int raw = valid_feature_indices_[static_cast<size_t>(vi)];
        if (has_always && always_split_raw_set_.count(raw) > 0) continue;
        if (has_weights && !(split_select_weights_[static_cast<size_t>(raw)] > 0.0)) continue;
        const int g = feature_groups_[static_cast<size_t>(raw)];
        tree_group_pool_raw_[static_cast<size_t>(g)].push_back(raw);
      }
      for (size_t g = 0; g < num_groups; ++g) {
        BuildWeightCdf(tree_group_pool_raw_[g],
                       &tree_group_pool_cdf_[g],
                       &tree_group_pool_total_w_[g],
                       &tree_group_pool_max_w_[g]);
      }
    } else {
      tree_sample_pool_raw_.reserve(used_feature_indices_.size());
      for (const int vi : used_feature_indices_) {
        const int raw = valid_feature_indices_[static_cast<size_t>(vi)];
        if (has_always && always_split_raw_set_.count(raw) > 0) continue;
        if (has_weights && !(split_select_weights_[static_cast<size_t>(raw)] > 0.0)) continue;
        tree_sample_pool_raw_.push_back(raw);
      }
      BuildWeightCdf(tree_sample_pool_raw_,
                     &tree_sample_pool_cdf_,
                     &tree_sample_pool_total_w_,
                     &tree_sample_pool_max_w_);
    }
  }

  void RebuildBioSamplingPools() {
    always_split_valid_idx_.clear();
    always_split_inner_.clear();
    inner_group_gain_weight_.clear();
    sample_pool_valid_idx_.clear();
    sample_pool_raw_.clear();
    sample_pool_cdf_.clear();
    sample_pool_total_w_ = 0.0;
    sample_pool_max_w_ = 1.0;
    group_pool_valid_idx_.clear();
    group_pool_raw_.clear();
    group_pool_cdf_.clear();
    group_pool_total_w_.clear();
    group_pool_max_w_.clear();
    tree_group_pool_raw_.clear();
    tree_group_pool_cdf_.clear();
    tree_group_pool_total_w_.clear();
    tree_group_pool_max_w_.clear();
    ClearTreeBioSamplingPools();

    if (train_data_ == nullptr || !has_custom_bynode_sampling()) return;
    const int n_total = train_data_->num_total_features();
    const int n_inner = train_data_->num_features();

    if (!split_select_weights_.empty()) {
      if (static_cast<int>(split_select_weights_.size()) != n_total) {
        Log::Fatal("split_select_weights length (%zu) must match num_total_features (%d).",
                   split_select_weights_.size(), n_total);
      }
      for (int f = 0; f < n_total; ++f) {
        if (!std::isfinite(split_select_weights_[static_cast<size_t>(f)]) ||
            split_select_weights_[static_cast<size_t>(f)] < 0.0) {
          Log::Fatal("split_select_weights[%d] must be finite and >= 0.", f);
        }
      }
    }

    int num_groups = 0;
    if (!feature_groups_.empty()) {
      if (static_cast<int>(feature_groups_.size()) != n_total) {
        Log::Fatal("feature_groups length (%zu) must match num_total_features (%d).",
                   feature_groups_.size(), n_total);
      }
      for (int f = 0; f < n_total; ++f) {
        const int g = feature_groups_[static_cast<size_t>(f)];
        if (g < 0) Log::Fatal("feature_groups[%d] must be >= 0 (got %d).", f, g);
        if (g + 1 > num_groups) num_groups = g + 1;
      }
    }
    if (!feature_group_weights_.empty()) {
      if (feature_groups_.empty()) {
        Log::Fatal("feature_group_weights requires feature_groups to be set.");
      }
      if (static_cast<int>(feature_group_weights_.size()) != num_groups) {
        Log::Fatal("feature_group_weights length (%zu) must match num feature groups (%d).",
                   feature_group_weights_.size(), num_groups);
      }
      inner_group_gain_weight_.assign(static_cast<size_t>(n_inner), 1.0);
      for (int inner = 0; inner < n_inner; ++inner) {
        const int raw = train_data_->RealFeatureIndex(inner);
        const int g = feature_groups_[static_cast<size_t>(raw)];
        const double gw = feature_group_weights_[static_cast<size_t>(g)];
        if (!std::isfinite(gw) || gw < 0.0) {
          Log::Fatal("feature_group_weights[%d] must be finite and >= 0.", g);
        }
        inner_group_gain_weight_[static_cast<size_t>(inner)] = gw;
      }
    }

    // Build valid always-split list and remaining eligible sampling pool(s).
    // Zero-weight features are filtered out up front so sampling denominators are identical
    // at feature_fraction=1 and feature_fraction<1 and sparse-weight draws stay O(eligible).
    const bool has_weights = !split_select_weights_.empty();
    for (size_t vi = 0; vi < valid_feature_indices_.size(); ++vi) {
      const int raw = valid_feature_indices_[vi];
      const int inner = train_data_->InnerFeatureIndex(raw);
      if (inner < 0) continue;
      if (always_split_raw_set_.count(raw) > 0) {
        always_split_valid_idx_.push_back(static_cast<int>(vi));
        always_split_inner_.push_back(inner);
      } else if (!has_weights || split_select_weights_[static_cast<size_t>(raw)] > 0.0) {
        sample_pool_valid_idx_.push_back(static_cast<int>(vi));
        sample_pool_raw_.push_back(raw);
      }
    }
    std::sort(always_split_inner_.begin(), always_split_inner_.end());

    if (!feature_groups_.empty()) {
      group_pool_valid_idx_.resize(static_cast<size_t>(num_groups));
      group_pool_raw_.resize(static_cast<size_t>(num_groups));
      group_pool_cdf_.resize(static_cast<size_t>(num_groups));
      group_pool_total_w_.assign(static_cast<size_t>(num_groups), 0.0);
      group_pool_max_w_.assign(static_cast<size_t>(num_groups), 1.0);
      for (size_t i = 0; i < sample_pool_raw_.size(); ++i) {
        const int raw = sample_pool_raw_[i];
        const int g = feature_groups_[static_cast<size_t>(raw)];
        group_pool_valid_idx_[static_cast<size_t>(g)].push_back(sample_pool_valid_idx_[i]);
        group_pool_raw_[static_cast<size_t>(g)].push_back(raw);
      }
      for (int g = 0; g < num_groups; ++g) {
        BuildWeightCdf(group_pool_raw_[static_cast<size_t>(g)],
                       &group_pool_cdf_[static_cast<size_t>(g)],
                       &group_pool_total_w_[static_cast<size_t>(g)],
                       &group_pool_max_w_[static_cast<size_t>(g)]);
      }
    } else {
      BuildWeightCdf(sample_pool_raw_, &sample_pool_cdf_, &sample_pool_total_w_, &sample_pool_max_w_);
    }
  }

  // Combine two independent 15-bit high-word draws from Random::NextFloat() for 30 bits of
  // uniform resolution in [0, 1) (~1.07e9 distinct values), avoiding both the 32,768-position
  // ceiling on wide p >> n datasets and LCG low-bit correlation.
  static inline double NextUniform30(Random* rng) {
    return static_cast<double>(rng->NextFloat()) +
           static_cast<double>(rng->NextFloat()) * (1.0 / 32768.0);
  }

  // Uniform sampling without replacement using 30-bit high-word draws (decorrelated even for
  // small power-of-2 pool sizes like n=2 where Random::NextInt's LCG low bits alternate).
  static void SampleUniformDecorrelated(int n, int k, Random* rng, std::vector<int>* out) {
    out->clear();
    if (k <= 0 || n <= 0) return;
    if (k >= n) {
      out->resize(static_cast<size_t>(n));
      for (int i = 0; i < n; ++i) (*out)[static_cast<size_t>(i)] = i;
      return;
    }
    out->reserve(static_cast<size_t>(k));
    if (k == 1) {
      const int pos = std::min(n - 1, static_cast<int>(NextUniform30(rng) * static_cast<double>(n)));
      out->push_back(pos);
      return;
    }
    if (k * 2 <= n) {
      if (k <= 16) {
        for (int r = n - k; r < n; ++r) {
          const int v = std::min(r, static_cast<int>(NextUniform30(rng) * static_cast<double>(r + 1)));
          bool found = false;
          for (int existing : *out) {
            if (existing == v) {
              found = true;
              break;
            }
          }
          out->push_back(found ? r : v);
        }
      } else {
        std::unordered_set<int> chosen;
        chosen.reserve(static_cast<size_t>(k) * 2);
        for (int r = n - k; r < n; ++r) {
          const int v = std::min(r, static_cast<int>(NextUniform30(rng) * static_cast<double>(r + 1)));
          chosen.insert(chosen.count(v) > 0 ? r : v);
        }
        out->assign(chosen.begin(), chosen.end());
      }
      std::sort(out->begin(), out->end());
    } else {
      for (int i = 0; i < n && static_cast<int>(out->size()) < k; ++i) {
        const double prob = static_cast<double>(k - static_cast<int>(out->size())) / static_cast<double>(n - i);
        if (NextUniform30(rng) < prob) {
          out->push_back(i);
        }
      }
    }
  }

  // Sample k unique positions in [0, raw_pool.size()) using uniform or weighted CDF without O(p) scans.
  // Precondition: when split_select_weights_ is non-empty, raw_pool contains only positive-weight features.
  void SamplePositionsFromPool(const std::vector<int>& raw_pool,
                               const std::vector<double>& cdf,
                               double total_w,
                               double max_w,
                               int k,
                               Random* rng,
                               std::vector<int>* out_positions) const {
    out_positions->clear();
    const int n = static_cast<int>(raw_pool.size());
    if (k <= 0 || n <= 0) return;
    if (k >= n) {
      out_positions->resize(static_cast<size_t>(n));
      for (int i = 0; i < n; ++i) (*out_positions)[static_cast<size_t>(i)] = i;
      return;
    }
    if (split_select_weights_.empty()) {
      SampleUniformDecorrelated(n, k, rng, out_positions);
      return;
    }
    if (!(total_w > 0.0) || !(max_w > 0.0)) return;
    // Fast O(k log n) CDF rejection sampling when k <= n / 4; for larger k (where rejection
    // collisions and hash inserts dominate) or heavily skewed weights, use exact O(n) Efraimidis-Spirakis.
    std::unordered_set<int> chosen;
    if (k * 4 <= n) {
      chosen.reserve(static_cast<size_t>(k) * 2);
      const int max_draws = k * 8 + 32;
      int draws = 0;
      while (static_cast<int>(chosen.size()) < k && draws < max_draws) {
        ++draws;
        const double u = NextUniform30(rng) * total_w;
        auto it = std::upper_bound(cdf.begin(), cdf.end(), u);
        const int pos = (it == cdf.end()) ? (n - 1) : static_cast<int>(it - cdf.begin());
        chosen.insert(pos);
      }
    }
    if (static_cast<int>(chosen.size()) < k) {
      // Complete remaining slots deterministically via normalized Efraimidis-Spirakis keys.
      std::vector<std::pair<double, int>> keys;
      keys.reserve(static_cast<size_t>(n - static_cast<int>(chosen.size())));
      for (int i = 0; i < n; ++i) {
        if (!chosen.empty() && chosen.count(i) > 0) continue;
        const double w_norm = split_select_weights_[static_cast<size_t>(raw_pool[static_cast<size_t>(i)])] / max_w;
        if (!(w_norm > 0.0)) continue;
        const double u = std::max(1e-12, NextUniform30(rng));
        keys.emplace_back(std::log(u) / w_norm, i);
      }
      const int rem = std::min<int>(k - static_cast<int>(chosen.size()),
                                    static_cast<int>(keys.size()));
      if (rem > 0) {
        std::nth_element(keys.begin(), keys.begin() + rem, keys.end(),
                         [](const auto& a, const auto& b) {
                           return a.first > b.first || (a.first == b.first && a.second < b.second);
                         });
        if (chosen.empty()) {
          out_positions->reserve(static_cast<size_t>(rem));
          for (int i = 0; i < rem; ++i) out_positions->push_back(keys[static_cast<size_t>(i)].second);
          std::sort(out_positions->begin(), out_positions->end());
          return;
        }
        for (int i = 0; i < rem; ++i) chosen.insert(keys[static_cast<size_t>(i)].second);
      }
    }
    out_positions->assign(chosen.begin(), chosen.end());
    std::sort(out_positions->begin(), out_positions->end());
  }

  void DrawByTreeSample(Random* rng, std::vector<int>* out_valid_indices) const {
    if (!has_custom_bynode_sampling()) {
      *out_valid_indices = rng->Sample(
          static_cast<int>(valid_feature_indices_.size()), used_cnt_bytree_);
      return;
    }
    out_valid_indices->clear();
    std::vector<int> sampled_pos;
    if (!feature_groups_.empty()) {
      for (size_t g = 0; g < group_pool_raw_.size(); ++g) {
        const auto& gp = group_pool_raw_[g];
        if (gp.empty()) continue;
        const int kg = GetCnt(gp.size(), fraction_bytree_);
        SamplePositionsFromPool(gp, group_pool_cdf_[g], group_pool_total_w_[g],
                                group_pool_max_w_[g], kg, rng, &sampled_pos);
        const auto& gv = group_pool_valid_idx_[g];
        for (const int pos : sampled_pos) {
          out_valid_indices->push_back(gv[static_cast<size_t>(pos)]);
        }
      }
    } else {
      const int k_tree = GetCnt(sample_pool_raw_.size(), fraction_bytree_);
      SamplePositionsFromPool(sample_pool_raw_, sample_pool_cdf_, sample_pool_total_w_,
                              sample_pool_max_w_, k_tree, rng, &sampled_pos);
      out_valid_indices->reserve(sampled_pos.size() + always_split_valid_idx_.size());
      for (const int pos : sampled_pos) {
        out_valid_indices->push_back(sample_pool_valid_idx_[static_cast<size_t>(pos)]);
      }
    }
    out_valid_indices->insert(out_valid_indices->end(),
                              always_split_valid_idx_.begin(),
                              always_split_valid_idx_.end());
    std::sort(out_valid_indices->begin(), out_valid_indices->end());
  }

  // One pool's part of a node's sample (inner indices). With `allowed`, only those of its features are drawn, as many as
  // the whole pool would give, or all if there are fewer.
  void SampleNodeFromPool(const std::vector<int>& pool, const std::vector<double>& cdf, const double total_w,
                          const double max_w, const std::unordered_set<int>* allowed, std::vector<int>* list_out) {
    if (pool.empty()) return;
    const int k = (fraction_bynode_ >= 1.0f) ? static_cast<int>(pool.size()) : GetCnt(pool.size(), fraction_bynode_);
    std::vector<int> sampled_pos;
    const std::vector<int>* source = &pool;
    std::vector<int> allowed_pool;
    if (allowed == nullptr) {
      SamplePositionsFromPool(pool, cdf, total_w, max_w, k, &random_, &sampled_pos);
    } else {
      std::copy_if(pool.begin(), pool.end(), std::back_inserter(allowed_pool),
                   [allowed](const int raw) { return allowed->count(raw) > 0; });
      std::vector<double> allowed_cdf;
      double allowed_total_w = 0.0;
      double allowed_max_w = 1.0;
      BuildWeightCdf(allowed_pool, &allowed_cdf, &allowed_total_w, &allowed_max_w);
      SamplePositionsFromPool(allowed_pool, allowed_cdf, allowed_total_w, allowed_max_w, k, &random_, &sampled_pos);
      source = &allowed_pool;
    }
    for (const int pos : sampled_pos) {
      list_out->push_back(train_data_->InnerFeatureIndex((*source)[static_cast<size_t>(pos)]));
    }
  }

  // Custom bioinformatics sampling: always_split_variables + split_select_weights + feature_groups.
  // When feature_fraction < 1 (need_reset_bytree_), draw from the tree's sampled pools (with
  // always_split_variables already included in the tree's feature mask) so col-wise, row-wise,
  // small-node search, and CUDA agree and every candidate feature has a fresh histogram.
  void DrawCustomByNode(const std::unordered_set<int>* allowed, std::vector<int>* list_out) {
    for (const int inner : always_split_inner_) {
      if (allowed == nullptr || allowed->count(train_data_->RealFeatureIndex(inner)) > 0) {
        list_out->push_back(inner);
      }
    }
    if (!feature_groups_.empty()) {
      const auto& g_pools = need_reset_bytree_ ? tree_group_pool_raw_ : group_pool_raw_;
      const auto& g_cdfs = need_reset_bytree_ ? tree_group_pool_cdf_ : group_pool_cdf_;
      const auto& g_tot = need_reset_bytree_ ? tree_group_pool_total_w_ : group_pool_total_w_;
      const auto& g_max = need_reset_bytree_ ? tree_group_pool_max_w_ : group_pool_max_w_;
      for (size_t g = 0; g < g_pools.size(); ++g) {
        SampleNodeFromPool(g_pools[g], g_cdfs[g], g_tot[g], g_max[g], allowed, list_out);
      }
    } else if (need_reset_bytree_) {
      SampleNodeFromPool(tree_sample_pool_raw_, tree_sample_pool_cdf_, tree_sample_pool_total_w_,
                         tree_sample_pool_max_w_, allowed, list_out);
    } else {
      SampleNodeFromPool(sample_pool_raw_, sample_pool_cdf_, sample_pool_total_w_, sample_pool_max_w_, allowed,
                         list_out);
    }
  }

  void GetByNodeFeatureListSlow(const Tree* tree, int leaf,
                                std::vector<int>* list_out,
                                std::vector<int8_t>* mask_out) {
    list_out->clear();
    if (!has_custom_bynode_sampling()) {
      // Exact existing LightGBM/Falcata RNG draw order, returning compact O(mtry) list.
      std::unordered_set<int> allowed_features;
      if (!interaction_constraints_.empty()) {
        std::vector<int> branch_features = tree->branch_features(leaf);
        allowed_features.insert(branch_features.begin(), branch_features.end());
        for (const auto& constraint : interaction_constraints_) {
          int num_feat_found = 0;
          if (branch_features.empty()) {
            allowed_features.insert(constraint.begin(), constraint.end());
          }
          for (int feat : branch_features) {
            if (constraint.count(feat) == 0) break;
            ++num_feat_found;
            if (num_feat_found == static_cast<int>(branch_features.size())) {
              allowed_features.insert(constraint.begin(), constraint.end());
              break;
            }
          }
        }
      }
      if (fraction_bynode_ >= 1.0f) {
        for (int feat : allowed_features) {
          if (!IsRawFeatureAllowed(feat)) continue;
          const int inner = train_data_->InnerFeatureIndex(feat);
          if (inner >= 0) list_out->push_back(inner);
        }
      } else if (need_reset_bytree_) {
        auto used_feature_cnt = GetCnt(used_feature_indices_.size(), fraction_bynode_);
        const std::vector<int>* pool = &used_feature_indices_;
        std::vector<int> filtered;
        if (!interaction_constraints_.empty()) {
          for (int feat_ind : used_feature_indices_) {
            if (allowed_features.count(valid_feature_indices_[feat_ind]) == 1) {
              filtered.push_back(feat_ind);
            }
          }
          used_feature_cnt = std::min(used_feature_cnt, static_cast<int>(filtered.size()));
          pool = &filtered;
        }
        const auto sampled = random_.Sample(static_cast<int>(pool->size()), used_feature_cnt);
        list_out->reserve(sampled.size());
        for (int i : sampled) {
          const int raw = valid_feature_indices_[(*pool)[static_cast<size_t>(i)]];
          list_out->push_back(train_data_->InnerFeatureIndex(raw));
        }
      } else {
        auto used_feature_cnt = GetCnt(valid_feature_indices_.size(), fraction_bynode_);
        const std::vector<int>* pool = &valid_feature_indices_;
        std::vector<int> filtered;
        if (!interaction_constraints_.empty()) {
          for (int feat : valid_feature_indices_) {
            if (allowed_features.count(feat) == 1) filtered.push_back(feat);
          }
          used_feature_cnt = std::min(used_feature_cnt, static_cast<int>(filtered.size()));
          pool = &filtered;
        }
        const auto sampled = random_.Sample(static_cast<int>(pool->size()), used_feature_cnt);
        list_out->reserve(sampled.size());
        for (int i : sampled) {
          list_out->push_back(train_data_->InnerFeatureIndex((*pool)[static_cast<size_t>(i)]));
        }
      }
    } else if (interaction_constraints_.empty()) {
      DrawCustomByNode(nullptr, list_out);
    } else {
      const std::unordered_set<int> allowed = AllowedByInteractions(tree->branch_features(leaf));
      DrawCustomByNode(&allowed, list_out);
    }
    std::sort(list_out->begin(), list_out->end());
    list_out->erase(std::unique(list_out->begin(), list_out->end()), list_out->end());
    if (mask_out != nullptr) {
      mask_out->assign(static_cast<size_t>(train_data_->num_features()), 0);
      for (int inner : *list_out) {
        (*mask_out)[static_cast<size_t>(inner)] = 1;
      }
    }
  }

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
    RebuildBioSamplingPools();
  }

  void GetByNodeSlow(const Tree* tree, int leaf, std::vector<int8_t>* out) {
    if (has_custom_bynode_sampling()) {
      std::vector<int> tmp_list;
      GetByNodeFeatureListSlow(tree, leaf, &tmp_list, out);
      return;
    }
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
