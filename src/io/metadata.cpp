/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/dataset.h>
#include <Falcata/utils/bounded_reader.h>
#include <Falcata/utils/common.h>

#include <algorithm>
#include <cinttypes>
#include <cstdint>
#include <limits>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#ifndef LGB_R_BUILD
#include "../arrow/array.hpp"
#endif  // LGB_R_BUILD

#include "init_score_layout.hpp"

namespace Falcata {

namespace {

// Little-endian magic tag identifying the optional trailing binary metadata extension
// (bit 0 = label_upper_bound, bit 1 = positions + position_ids, bit 2 = eras + num_eras,
//  bit 3 = constraint_groups + num_constraint_groups).
constexpr uint64_t kMetadataExtMagic = 0x464C434D45544131ULL;
constexpr uint32_t kMetadataExtFlagUpperBound = 1u;
constexpr uint32_t kMetadataExtFlagPositions = 2u;
constexpr uint32_t kMetadataExtFlagEras = 4u;
constexpr uint32_t kMetadataExtFlagConstraintGroups = 8u;
constexpr uint32_t kMetadataExtFlagNonFiniteLabel = 16u;
constexpr uint32_t kMetadataExtFlagNonFiniteWeight = 32u;
// Bit 6 (64u) is reserved for multi-target missing-label masks (#1302); bit 7 stores the per-row NaN label bitmap.
constexpr uint32_t kMetadataExtFlagNaNLabelMask = 128u;
constexpr uint32_t kMetadataExtKnownFlags = kMetadataExtFlagUpperBound | kMetadataExtFlagPositions | kMetadataExtFlagEras | kMetadataExtFlagConstraintGroups | kMetadataExtFlagNonFiniteLabel | kMetadataExtFlagNonFiniteWeight | kMetadataExtFlagNaNLabelMask;

size_t CheckedAddSize(size_t a, size_t b, const char* what) {
  if (b > std::numeric_limits<size_t>::max() - a) {
    Log::Fatal("Binary dataset metadata size overflow while computing %s", what);
  }
  return a + b;
}

size_t CheckedMulSize(size_t a, size_t b, const char* what) {
  if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
    Log::Fatal("Binary dataset metadata size overflow while computing %s", what);
  }
  return a * b;
}

size_t ComputeMetadataExtensionBytes(data_size_t num_data,
                                     const std::vector<label_t>& label_upper_bound,
                                     const std::vector<data_size_t>& positions,
                                     const std::vector<std::string>& position_ids,
                                     const std::vector<data_size_t>& eras,
                                     const std::vector<data_size_t>& constraint_groups,
                                     bool has_non_finite_label,
                                     bool has_non_finite_weight,
                                     bool has_nan_label,
                                     size_t* out_total_str_bytes) {
  const bool has_upper = !label_upper_bound.empty();
  const bool has_pos = !positions.empty();
  const bool has_eras = !eras.empty();
  const bool has_cgroups = !constraint_groups.empty();
  if (out_total_str_bytes != nullptr) {
    *out_total_str_bytes = 0;
  }
  if (!has_upper && !has_pos && !has_eras && !has_cgroups && !has_non_finite_label && !has_non_finite_weight &&
      !has_nan_label) {
    return 0;
  }
  size_t ext = VirtualFileWriter::AlignedSize(sizeof(uint64_t));
  ext = CheckedAddSize(ext, VirtualFileWriter::AlignedSize(sizeof(uint32_t)), "extension flags");
  if (has_upper) {
    if (static_cast<data_size_t>(label_upper_bound.size()) != num_data) {
      Log::Fatal("Cannot save binary dataset: label_upper_bound length (%zu) != num_data (%d)",
                 label_upper_bound.size(), num_data);
    }
    ext = CheckedAddSize(
        ext, VirtualFileWriter::AlignedSize(CheckedMulSize(sizeof(label_t), static_cast<size_t>(num_data), "upper")),
        "label_upper_bound");
  }
  if (has_pos) {
    if (static_cast<data_size_t>(positions.size()) != num_data) {
      Log::Fatal("Cannot save binary dataset: positions length (%zu) != num_data (%d)",
                 positions.size(), num_data);
    }
    if (num_data > 0 && position_ids.empty()) {
      Log::Fatal("Cannot save binary dataset: positions are present but position_ids dictionary is empty");
    }
    if (position_ids.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
      Log::Fatal("Cannot save binary dataset: position_ids count (%zu) exceeds INT32_MAX", position_ids.size());
    }
    size_t total_str_bytes = 0;
    for (size_t i = 0; i < position_ids.size(); ++i) {
      if (position_ids[i].size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        Log::Fatal("Cannot save binary dataset: position_ids[%zu] length (%zu) exceeds INT32_MAX",
                   i, position_ids[i].size());
      }
      total_str_bytes = CheckedAddSize(total_str_bytes, position_ids[i].size(), "position_ids string bytes");
    }
    if (out_total_str_bytes != nullptr) {
      *out_total_str_bytes = total_str_bytes;
    }
    ext = CheckedAddSize(ext, VirtualFileWriter::AlignedSize(sizeof(int32_t)), "num_position_ids");
    ext = CheckedAddSize(
        ext,
        VirtualFileWriter::AlignedSize(CheckedMulSize(sizeof(int32_t), position_ids.size(), "position_id lengths")),
        "position_id lengths");
    ext = CheckedAddSize(ext, VirtualFileWriter::AlignedSize(total_str_bytes), "position_id strings");
    ext = CheckedAddSize(
        ext,
        VirtualFileWriter::AlignedSize(CheckedMulSize(sizeof(data_size_t), static_cast<size_t>(num_data), "positions")),
        "positions");
  }
  if (has_eras) {
    if (static_cast<data_size_t>(eras.size()) != num_data) {
      Log::Fatal("Cannot save binary dataset: eras length (%zu) != num_data (%d)",
                 eras.size(), num_data);
    }
    ext = CheckedAddSize(ext, VirtualFileWriter::AlignedSize(sizeof(int32_t)), "num_eras");
    ext = CheckedAddSize(
        ext,
        VirtualFileWriter::AlignedSize(CheckedMulSize(sizeof(data_size_t), static_cast<size_t>(num_data), "eras")),
        "eras");
  }
  if (has_cgroups) {
    if (static_cast<data_size_t>(constraint_groups.size()) != num_data) {
      Log::Fatal("Cannot save binary dataset: constraint_groups length (%zu) != num_data (%d)",
                 constraint_groups.size(), num_data);
    }
    ext = CheckedAddSize(ext, VirtualFileWriter::AlignedSize(sizeof(int32_t)), "num_constraint_groups");
    ext = CheckedAddSize(
        ext,
        VirtualFileWriter::AlignedSize(
            CheckedMulSize(sizeof(data_size_t), static_cast<size_t>(num_data), "constraint_groups")),
        "constraint_groups");
  }
  if (has_nan_label) {
    const size_t mask_bytes = (static_cast<size_t>(num_data) + 7u) / 8u;
    ext = CheckedAddSize(ext, VirtualFileWriter::AlignedSize(mask_bytes), "nan_label_mask");
  }
  return ext;
}

}  // namespace

Metadata::Metadata() {
  num_weights_ = 0;
  num_init_score_ = 0;
  num_data_ = 0;
  num_queries_ = 0;
  num_positions_ = 0;
  weight_load_from_file_ = false;
  position_load_from_file_ = false;
  query_load_from_file_ = false;
  init_score_load_from_file_ = false;
  init_score_is_offset_ = false;
  #ifdef USE_CUDA
  cuda_metadata_ = nullptr;
  #endif  // USE_CUDA
}

void Metadata::Init(const char* data_filename) {
  data_filename_ = data_filename;
  // for lambdarank, it needs query data for partition data in distributed learning
  LoadQueryBoundaries();
  LoadWeights();
  LoadPositions();
  CalculateQueryWeights();
  LoadInitialScore(data_filename_);
}

Metadata::~Metadata() {
}

void Metadata::Init(data_size_t num_data, int weight_idx, int query_idx) {
  num_data_ = num_data;
  label_ = std::vector<label_t>(num_data_);
  label_upper_bound_.clear();
  has_non_finite_label_ = 0;
  has_nan_label_ = 0;
  first_nan_label_row_ = -1;
  nan_label_indices_.clear();
  has_non_finite_weight_ = 0;
  if (weight_idx >= 0) {
    if (!weights_.empty()) {
      Log::Info("Using weights in data file, ignoring the additional weights file");
      weights_.clear();
    }
    weights_ = std::vector<label_t>(num_data_, 0.0f);
    num_weights_ = num_data_;
    weight_load_from_file_ = false;
  }
  if (query_idx >= 0) {
    if (!query_boundaries_.empty()) {
      Log::Info("Using query id in data file, ignoring the additional query file");
      query_boundaries_.clear();
    }
    if (!query_weights_.empty()) {
      query_weights_.clear();
    }
    queries_ = std::vector<data_size_t>(num_data_, 0);
    query_load_from_file_ = false;
  }
}

void Metadata::InitByReference(data_size_t num_data, const Metadata* reference) {
  int has_weights = reference->num_weights_ > 0;
  int has_init_scores = reference->num_init_score_ > 0;
  int has_queries = reference->num_queries_ > 0;
  int nclasses = reference->num_init_score_classes();
  Init(num_data, has_weights, has_init_scores, has_queries, nclasses);
  init_score_is_offset_ = reference->init_score_is_offset_;
}

void Metadata::Init(data_size_t num_data, int32_t has_weights, int32_t has_init_scores, int32_t has_queries, int32_t nclasses) {
  num_data_ = num_data;
  label_ = std::vector<label_t>(num_data_);
  label_upper_bound_.clear();
  has_non_finite_label_ = 0;
  has_nan_label_ = 0;
  first_nan_label_row_ = -1;
  nan_label_indices_.clear();
  has_non_finite_weight_ = 0;
  if (has_weights) {
    if (!weights_.empty()) {
      Log::Fatal("Calling Init() on Metadata weights that have already been initialized");
    }
    weights_.resize(num_data_, 0.0f);
    num_weights_ = num_data_;
    weight_load_from_file_ = false;
  }
  if (has_init_scores) {
    if (!init_score_.empty()) {
      Log::Fatal("Calling Init() on Metadata initial scores that have already been initialized");
    }
    num_init_score_ = static_cast<int64_t>(num_data) * nclasses;
    init_score_.resize(num_init_score_, 0);
  }
  if (has_queries) {
    if (!query_weights_.empty()) {
      Log::Fatal("Calling Init() on Metadata queries that have already been initialized");
    }
    queries_.resize(num_data_, 0);
    query_load_from_file_ = false;
  }
}

void Metadata::Init(const Metadata& fullset, const data_size_t* used_indices, data_size_t num_used_indices) {
  num_data_ = num_used_indices;
  has_non_finite_label_.store(fullset.has_non_finite_label_.load(std::memory_order_relaxed),
                              std::memory_order_relaxed);
  has_non_finite_weight_.store(fullset.has_non_finite_weight_.load(std::memory_order_relaxed),
                               std::memory_order_relaxed);
  has_nan_label_.store(0, std::memory_order_relaxed);
  first_nan_label_row_.store(-1, std::memory_order_relaxed);
  nan_label_indices_.clear();

  size_t num_label_targets = 1;
  if (fullset.num_data_ > 0 && fullset.label_.size() > static_cast<size_t>(fullset.num_data_) &&
      fullset.label_.size() % static_cast<size_t>(fullset.num_data_) == 0) {
    num_label_targets = fullset.label_.size() / static_cast<size_t>(fullset.num_data_);
  }
  label_.resize(static_cast<size_t>(num_used_indices) * num_label_targets);
  if (num_label_targets == 1) {
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 512) if (num_used_indices >= 1024)
    for (data_size_t i = 0; i < num_used_indices; ++i) {
      label_[i] = fullset.label_[used_indices[i]];
    }
  } else {
    for (size_t t = 0; t < num_label_targets; ++t) {
      const size_t dst_off = t * static_cast<size_t>(num_used_indices);
      const size_t src_off = t * static_cast<size_t>(fullset.num_data_);
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 512) if (num_used_indices >= 1024)
      for (data_size_t i = 0; i < num_used_indices; ++i) {
        label_[dst_off + static_cast<size_t>(i)] = fullset.label_[src_off + static_cast<size_t>(used_indices[i])];
      }
    }
  }
  if (fullset.has_nan_label() && num_used_indices > 0) {
    if (!fullset.nan_label_indices_.empty()) {
      const size_t full_total = fullset.label_.size();
      std::vector<uint8_t> nan_bitmap((full_total + 7u) / 8u, 0u);
      for (int64_t idx : fullset.nan_label_indices_) {
        if (idx >= 0 && static_cast<size_t>(idx) < full_total) {
          nan_bitmap[static_cast<size_t>(idx) >> 3] |= static_cast<uint8_t>(1u << (idx & 7));
        }
      }
      data_size_t first_row = -1;
      for (size_t t = 0; t < num_label_targets; ++t) {
        const size_t dst_off = t * static_cast<size_t>(num_used_indices);
        const size_t src_off = t * static_cast<size_t>(fullset.num_data_);
        for (data_size_t i = 0; i < num_used_indices; ++i) {
          const size_t src_idx = src_off + static_cast<size_t>(used_indices[i]);
          if ((nan_bitmap[src_idx >> 3] & static_cast<uint8_t>(1u << (src_idx & 7))) != 0u) {
            nan_label_indices_.push_back(static_cast<int64_t>(dst_off + static_cast<size_t>(i)));
            if (first_row < 0 || i < first_row) {
              first_row = i;
            }
          }
        }
      }
      if (!nan_label_indices_.empty()) {
        has_nan_label_.store(1, std::memory_order_relaxed);
        first_nan_label_row_.store(first_row, std::memory_order_relaxed);
      }
    } else {
      has_nan_label_.store(1, std::memory_order_relaxed);
      const data_size_t full_first = fullset.first_nan_label_row();
      if (full_first >= 0) {
        for (data_size_t i = 0; i < num_used_indices; ++i) {
          if (used_indices[i] == full_first) {
            first_nan_label_row_.store(i, std::memory_order_relaxed);
            break;
          }
        }
      }
    }
  }

  if (!fullset.label_upper_bound_.empty()) {
    label_upper_bound_.resize(num_used_indices);
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 512) if (num_used_indices >= 1024)
    for (data_size_t i = 0; i < num_used_indices; ++i) {
      label_upper_bound_[i] = fullset.label_upper_bound_[used_indices[i]];
    }
  } else {
    label_upper_bound_.clear();
  }

  if (!fullset.weights_.empty()) {
    weights_ = std::vector<label_t>(num_used_indices);
    num_weights_ = num_used_indices;
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 512) if (num_used_indices >= 1024)
    for (data_size_t i = 0; i < num_used_indices; ++i) {
      weights_[i] = fullset.weights_[used_indices[i]];
    }
  } else {
    num_weights_ = 0;
  }

  if (!fullset.init_score_.empty()) {
    int num_class = static_cast<int>(fullset.num_init_score_ / fullset.num_data_);
    init_score_ = std::vector<double>(static_cast<size_t>(num_used_indices) * num_class);
    num_init_score_ = static_cast<int64_t>(num_used_indices) * num_class;
    init_score_is_offset_ = fullset.init_score_is_offset_;
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
    for (int k = 0; k < num_class; ++k) {
      const size_t offset_dest = static_cast<size_t>(k) * num_data_;
      const size_t offset_src = static_cast<size_t>(k) * fullset.num_data_;
      for (data_size_t i = 0; i < num_used_indices; ++i) {
        init_score_[offset_dest + i] = fullset.init_score_[offset_src + used_indices[i]];
      }
    }
  } else {
    num_init_score_ = 0;
    init_score_is_offset_ = false;
  }

  if (!fullset.query_boundaries_.empty()) {
    std::vector<data_size_t> used_query;
    data_size_t data_idx = 0;
    const bool is_full_identity = (num_used_indices == fullset.num_data_);
    for (data_size_t qid = 0; qid < fullset.num_queries_; ++qid) {
      data_size_t start = fullset.query_boundaries_[qid];
      data_size_t end = fullset.query_boundaries_[qid + 1];
      data_size_t len = end - start;
      if (len == 0) {
        if (is_full_identity && data_idx == start) {
          used_query.push_back(qid);
        }
        continue;
      }
      if (data_idx >= num_used_indices) {
        break;
      }
      if (used_indices[data_idx] > start) {
        continue;
      } else if (used_indices[data_idx] == start &&
                 num_used_indices >= data_idx + len && used_indices[data_idx + len - 1] == end - 1) {
        used_query.push_back(qid);
        data_idx += len;
      } else {
        // the rows cut through a query; callers (e.g. the Python package) set the group afterwards
        used_query.clear();
        break;
      }
    }
    query_boundaries_ = std::vector<data_size_t>(used_query.size() + 1);
    num_queries_ = static_cast<data_size_t>(used_query.size());
    query_boundaries_[0] = 0;
    for (data_size_t i = 0; i < num_queries_; ++i) {
      data_size_t qid = used_query[i];
      data_size_t len = fullset.query_boundaries_[qid + 1] - fullset.query_boundaries_[qid];
      query_boundaries_[i + 1] = query_boundaries_[i] + len;
    }
    CalculateQueryWeights();
  } else {
    num_queries_ = 0;
  }
  if (!fullset.positions_.empty()) {
    positions_ = std::vector<data_size_t>(num_used_indices);
    num_positions_ = num_used_indices;
    position_ids_ = fullset.position_ids_;
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 512) if (num_used_indices >= 1024)
    for (data_size_t i = 0; i < num_used_indices; ++i) {
      positions_[i] = fullset.positions_[used_indices[i]];
    }
  } else {
    positions_.clear();
    position_ids_.clear();
    num_positions_ = 0;
  }
  if (!fullset.eras_.empty()) {
    // Remap subset eras into dense sorted order [0, num_eras_) so buckets reflect only eras present in the subset.
    std::vector<data_size_t> subset_raw(static_cast<size_t>(num_used_indices));
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 512) if (num_used_indices >= 1024)
    for (data_size_t i = 0; i < num_used_indices; ++i) {
      subset_raw[static_cast<size_t>(i)] = fullset.eras_[used_indices[i]];
    }
    SetEra(subset_raw.data(), num_used_indices);
  } else {
    eras_.clear();
    num_eras_ = 0;
  }
  if (!fullset.constraint_groups_.empty()) {
    std::vector<data_size_t> subset_raw(static_cast<size_t>(num_used_indices));
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 512) if (num_used_indices >= 1024)
    for (data_size_t i = 0; i < num_used_indices; ++i) {
      subset_raw[static_cast<size_t>(i)] = fullset.constraint_groups_[used_indices[i]];
    }
    SetConstraintGroup(subset_raw.data(), num_used_indices);
  } else {
    constraint_groups_.clear();
    num_constraint_groups_ = 0;
  }
}

void Metadata::PartitionLabel(const std::vector<data_size_t>& used_indices) {
  if (used_indices.empty()) {
    return;
  }
  auto old_label = label_;
  num_data_ = static_cast<data_size_t>(used_indices.size());
  label_ = std::vector<label_t>(num_data_);
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 512) if (num_data_ >= 1024)
  for (data_size_t i = 0; i < num_data_; ++i) {
    label_[i] = old_label[used_indices[i]];
  }
  old_label.clear();
  if (has_nan_label()) {
    if (!nan_label_indices_.empty()) {
      std::sort(nan_label_indices_.begin(), nan_label_indices_.end());
      nan_label_indices_.erase(std::unique(nan_label_indices_.begin(), nan_label_indices_.end()),
                               nan_label_indices_.end());
      std::vector<int64_t> new_nans;
      data_size_t first_row = -1;
      for (data_size_t i = 0; i < num_data_; ++i) {
        if (std::binary_search(nan_label_indices_.begin(), nan_label_indices_.end(),
                               static_cast<int64_t>(used_indices[i]))) {
          new_nans.push_back(static_cast<int64_t>(i));
          if (first_row < 0) {
            first_row = i;
          }
        }
      }
      nan_label_indices_.swap(new_nans);
      has_nan_label_.store(nan_label_indices_.empty() ? 0 : 1, std::memory_order_relaxed);
      first_nan_label_row_.store(first_row, std::memory_order_relaxed);
    } else {
      const data_size_t old_first = first_nan_label_row();
      data_size_t new_first = -1;
      if (old_first >= 0) {
        for (data_size_t i = 0; i < num_data_; ++i) {
          if (used_indices[i] == old_first) {
            new_first = i;
            break;
          }
        }
      }
      first_nan_label_row_.store(new_first, std::memory_order_relaxed);
    }
  }
  if (!label_upper_bound_.empty()) {
    auto old_upper = label_upper_bound_;
    label_upper_bound_ = std::vector<label_t>(num_data_);
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 512) if (num_data_ >= 1024)
    for (data_size_t i = 0; i < num_data_; ++i) {
      label_upper_bound_[i] = old_upper[used_indices[i]];
    }
    old_upper.clear();
  }
  if (!positions_.empty()) {
    auto old_positions = positions_;
    positions_ = std::vector<data_size_t>(num_data_);
    num_positions_ = num_data_;
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 512) if (num_data_ >= 1024)
    for (data_size_t i = 0; i < num_data_; ++i) {
      positions_[i] = old_positions[used_indices[i]];
    }
    old_positions.clear();
  }
  if (!eras_.empty()) {
    std::vector<data_size_t> subset_raw(static_cast<size_t>(num_data_));
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 512) if (num_data_ >= 1024)
    for (data_size_t i = 0; i < num_data_; ++i) {
      subset_raw[static_cast<size_t>(i)] = eras_[used_indices[i]];
    }
    SetEra(subset_raw.data(), num_data_);
  }
  if (!constraint_groups_.empty()) {
    std::vector<data_size_t> subset_raw(static_cast<size_t>(num_data_));
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 512) if (num_data_ >= 1024)
    for (data_size_t i = 0; i < num_data_; ++i) {
      subset_raw[static_cast<size_t>(i)] = constraint_groups_[used_indices[i]];
    }
    SetConstraintGroup(subset_raw.data(), num_data_);
  }
}

void Metadata::CalculateQueryBoundaries() {
  if (!queries_.empty()) {
    // need convert query_id to boundaries
    std::vector<data_size_t> tmp_buffer;
    data_size_t last_qid = -1;
    data_size_t cur_cnt = 0;
    for (data_size_t i = 0; i < num_data_; ++i) {
      if (last_qid != queries_[i]) {
        if (cur_cnt > 0) {
          tmp_buffer.push_back(cur_cnt);
        }
        cur_cnt = 0;
        last_qid = queries_[i];
      }
      ++cur_cnt;
    }
    tmp_buffer.push_back(cur_cnt);
    query_boundaries_ = std::vector<data_size_t>(tmp_buffer.size() + 1);
    num_queries_ = static_cast<data_size_t>(tmp_buffer.size());
    query_boundaries_[0] = 0;
    for (size_t i = 0; i < tmp_buffer.size(); ++i) {
      query_boundaries_[i + 1] = query_boundaries_[i] + tmp_buffer[i];
    }
    CalculateQueryWeights();
    queries_.clear();
  }
}

void Metadata::CheckOrPartition(data_size_t num_all_data, const std::vector<data_size_t>& used_data_indices) {
  if (used_data_indices.empty()) {
     CalculateQueryBoundaries();
    // check weights
    if (!weights_.empty() && num_weights_ != num_data_) {
      weights_.clear();
      num_weights_ = 0;
      Log::Fatal("Weights size doesn't match data size");
    }

    // check positions
    if (!positions_.empty() && num_positions_ != num_data_) {
      Log::Fatal("Positions size (%i) doesn't match data size (%i)", num_positions_, num_data_);
      positions_.clear();
      num_positions_ = 0;
    }

    // check query boundaries
    if (!query_boundaries_.empty() && query_boundaries_[num_queries_] != num_data_) {
      query_boundaries_.clear();
      num_queries_ = 0;
      Log::Fatal("Query size doesn't match data size");
    }

    // contain initial score file
    if (!init_score_.empty() && (num_init_score_ % num_data_) != 0) {
      init_score_.clear();
      num_init_score_ = 0;
      Log::Fatal("Initial score size doesn't match data size");
    }
  } else {
    if (!queries_.empty()) {
      Log::Fatal("Cannot used query_id for distributed training");
    }
    data_size_t num_used_data = static_cast<data_size_t>(used_data_indices.size());
    // check weights
    if (weight_load_from_file_) {
      if (weights_.size() > 0 && num_weights_ != num_all_data) {
        weights_.clear();
        num_weights_ = 0;
        Log::Fatal("Weights size doesn't match data size");
      }
      // get local weights
      if (!weights_.empty()) {
        auto old_weights = weights_;
        num_weights_ = num_data_;
        weights_ = std::vector<label_t>(num_data_);
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 512)
        for (int i = 0; i < static_cast<int>(used_data_indices.size()); ++i) {
          weights_[i] = old_weights[used_data_indices[i]];
        }
        old_weights.clear();
      }
    }
    // check positions
    if (position_load_from_file_) {
      if (positions_.size() > 0 && num_positions_ != num_all_data) {
        positions_.clear();
        num_positions_ = 0;
        Log::Fatal("Positions size (%i) doesn't match data size (%i)", num_positions_, num_data_);
      }
      // get local positions
      if (!positions_.empty()) {
        auto old_positions = positions_;
        num_positions_ = num_data_;
        positions_ = std::vector<data_size_t>(num_data_);
        #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 512)
        for (int i = 0; i < static_cast<int>(used_data_indices.size()); ++i) {
          positions_[i] = old_positions[used_data_indices[i]];
        }
        old_positions.clear();
      }
    }
    if (query_load_from_file_) {
      // check query boundaries
      if (!query_boundaries_.empty() && query_boundaries_[num_queries_] != num_all_data) {
        query_boundaries_.clear();
        num_queries_ = 0;
        Log::Fatal("Query size doesn't match data size");
      }
      // get local query boundaries
      if (!query_boundaries_.empty()) {
        std::vector<data_size_t> used_query;
        data_size_t data_idx = 0;
        for (data_size_t qid = 0; qid < num_queries_ && data_idx < num_used_data; ++qid) {
          data_size_t start = query_boundaries_[qid];
          data_size_t end = query_boundaries_[qid + 1];
          data_size_t len = end - start;
          if (used_data_indices[data_idx] > start) {
            continue;
          } else if (used_data_indices[data_idx] == start) {
            if (num_used_data >= data_idx + len && used_data_indices[data_idx + len - 1] == end - 1) {
              used_query.push_back(qid);
              data_idx += len;
            } else {
              Log::Fatal("Data partition error, data didn't match queries");
            }
          } else {
            Log::Fatal("Data partition error, data didn't match queries");
          }
        }
        auto old_query_boundaries = query_boundaries_;
        query_boundaries_ = std::vector<data_size_t>(used_query.size() + 1);
        num_queries_ = static_cast<data_size_t>(used_query.size());
        query_boundaries_[0] = 0;
        for (data_size_t i = 0; i < num_queries_; ++i) {
          data_size_t qid = used_query[i];
          data_size_t len = old_query_boundaries[qid + 1] - old_query_boundaries[qid];
          query_boundaries_[i + 1] = query_boundaries_[i] + len;
        }
        old_query_boundaries.clear();
      }
    }
    if (init_score_load_from_file_) {
      // contain initial score file
      if (!init_score_.empty() && (num_init_score_ % num_all_data) != 0) {
        init_score_.clear();
        num_init_score_ = 0;
        Log::Fatal("Initial score size doesn't match data size");
      }

      // get local initial scores
      if (!init_score_.empty()) {
        auto old_scores = init_score_;
        int num_class = static_cast<int>(num_init_score_ / num_all_data);
        num_init_score_ = static_cast<int64_t>(num_data_) * num_class;
        init_score_ = std::vector<double>(num_init_score_);
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
        for (int k = 0; k < num_class; ++k) {
          const size_t offset_dest = static_cast<size_t>(k) * num_data_;
          const size_t offset_src = static_cast<size_t>(k) * num_all_data;
          for (size_t i = 0; i < used_data_indices.size(); ++i) {
            init_score_[offset_dest + i] = old_scores[offset_src + used_data_indices[i]];
          }
        }
        old_scores.clear();
      }
    }
    // re-calculate query weight
    CalculateQueryWeights();
  }
  if (num_queries_ > 0) {
    Log::Debug("Number of queries in %s: %i. Average number of rows per query: %f.",
      data_filename_.c_str(), static_cast<int>(num_queries_), static_cast<double>(num_data_) / num_queries_);
  }
}

template <typename It>
void Metadata::SetInitScoresFromIterator(It first, It last) {
  std::lock_guard<std::mutex> lock(mutex_);
  // Clear init scores on empty input
  if (last - first == 0) {
    init_score_.clear();
    num_init_score_ = 0;
    return;
  }
  if (((last - first) % num_data_) != 0) {
    Log::Fatal("Initial score size doesn't match data size");
  }
  // resize unconditionally: a previous call may have stored a different
  // number of classes, and a smaller buffer would be overrun below
  init_score_.resize(last - first);
  num_init_score_ = last - first;

  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 512) if (num_init_score_ >= 1024)
  for (int64_t i = 0; i < num_init_score_; ++i) {
    init_score_[i] = Common::AvoidInf(first[i]);
  }
  init_score_load_from_file_ = false;
  init_score_is_offset_ = false;
}

void Metadata::SetInitScore(const double* init_score, data_size_t len) {
  SetInitScoresFromIterator(init_score, init_score + len);
}

#ifndef LGB_R_BUILD
ArrowChunkedArray::View InitScoreView(const ArrowChunkedArray& chunked_array) {
  auto view = chunked_array.view();
  // For multiclass classification, the init scores are provided in multiple columns. In this
  // case, we must concatenate all fields of the chunked array.
  if (chunked_array.is_struct()) {
    std::vector<ArrowChunkedArray::View> concat_views;
    concat_views.reserve(chunked_array.get_num_fields());
    for (int64_t i = 0; i < chunked_array.get_num_fields(); ++i) {
      concat_views.push_back(view.field(i));
    }
    view = ArrowChunkedArray::View(concat_views);
  }
  return view;
}

void Metadata::SetInitScore(struct ArrowArrayStream* stream) {
  ArrowChunkedArray chunked_array(stream);
  auto view = InitScoreView(chunked_array);
  view.visit<double>([&](auto&& visitor) {
    SetInitScoresFromIterator(visitor.begin(), visitor.end());
  });
}

void Metadata::SetInitScore(int64_t n_chunks, struct ArrowArray* chunks,
                            struct ArrowSchema* schema) {
  ArrowChunkedArray chunked_array(n_chunks, chunks, schema);
  auto view = InitScoreView(chunked_array);
  view.visit<double>([&](auto&& visitor) {
    SetInitScoresFromIterator(visitor.begin(), visitor.end());
  });
}
#endif  // LGB_R_BUILD

void Metadata::InsertInitScores(const double* init_scores, data_size_t start_index, data_size_t len, data_size_t source_size) {
  if (num_init_score_ <= 0) {
    Log::Fatal("Inserting initial score data into dataset with no initial scores");
  }
  if (start_index + len > num_data_) {
    // Note that len here is row count, not num_init_score, so we compare against num_data
    Log::Fatal("Inserted initial score data is too large for dataset");
  }
  if (init_score_.empty()) {
    init_score_.resize(num_init_score_);
  }

  int nclasses = num_init_score_classes();

  for (int32_t col = 0; col < nclasses; ++col) {
    const size_t dest_offset = InitScoreOffset(col, num_data_, start_index);
    // We need to use source_size here, because len might not equal size (due to a partially loaded dataset)
    const size_t source_offset = InitScoreOffset(col, source_size);
    for (data_size_t i = 0; i < len; ++i) {
      init_score_[dest_offset + i] = Common::AvoidInf(init_scores[source_offset + i]);  // as SetInitScore does
    }
  }
  init_score_load_from_file_ = false;
  init_score_is_offset_ = false;
  // CUDA is handled after all insertions are complete
}

template <typename It>
void Metadata::SetLabelsFromIterator(It first, It last) {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto len = last - first;
  // multi-target objectives (multi_regression) store column-major
  // [target * num_data + i] labels: any exact multiple of #data is accepted,
  // and the consuming objective validates the multiple it needs
  if (len <= 0 || num_data_ <= 0 || len % num_data_ != 0) {
    Log::Fatal("Length of labels differs from the length of #data");
  }
  if (label_.size() != static_cast<size_t>(len)) {
    label_.resize(len);
  }

  // len is a multiple of #data and may pass INT32_MAX (multi-target labels from Arrow)
  int non_finite = 0;
  int has_nan = 0;
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 512) reduction(| : non_finite, has_nan) if (len >= 1024)
  for (int64_t i = 0; i < static_cast<int64_t>(len); ++i) {
    const label_t v = first[i];
    if (!std::isfinite(static_cast<double>(v))) {
      non_finite = 1;
      if (std::isnan(static_cast<double>(v))) {
        has_nan = 1;
      }
    }
    label_[i] = Common::AvoidInf(v);
  }
  has_non_finite_label_ = non_finite;
  nan_label_indices_.clear();
  if (has_nan) {
    data_size_t first_row = -1;
    for (int64_t i = 0; i < static_cast<int64_t>(len); ++i) {
      if (std::isnan(static_cast<double>(first[i]))) {
        nan_label_indices_.push_back(i);
        const data_size_t row = static_cast<data_size_t>(i % num_data_);
        if (first_row < 0 || row < first_row) {
          first_row = row;
        }
      }
    }
    has_nan_label_.store(1, std::memory_order_relaxed);
    first_nan_label_row_.store(first_row, std::memory_order_relaxed);
  } else {
    has_nan_label_.store(0, std::memory_order_relaxed);
    first_nan_label_row_.store(-1, std::memory_order_relaxed);
  }

  #ifdef USE_CUDA
  if (cuda_metadata_ != nullptr) {
    cuda_metadata_->SetLabel(label_.data(), label_.size());
  }
  #endif  // USE_CUDA
}

void Metadata::RecordNaNLabelAt(data_size_t idx) {
  std::lock_guard<std::mutex> lock(mutex_);
  has_nan_label_.store(1, std::memory_order_relaxed);
  const data_size_t cur = first_nan_label_row_.load(std::memory_order_relaxed);
  if (cur < 0 || idx < cur) {
    first_nan_label_row_.store(idx, std::memory_order_relaxed);
  }
  nan_label_indices_.push_back(static_cast<int64_t>(idx));
}

void Metadata::ClearNaNLabelAt(data_size_t idx) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (nan_label_indices_.empty()) {
    return;
  }
  const int64_t target = static_cast<int64_t>(idx);
  const auto new_end = std::remove(nan_label_indices_.begin(), nan_label_indices_.end(), target);
  if (new_end == nan_label_indices_.end()) {
    return;
  }
  nan_label_indices_.erase(new_end, nan_label_indices_.end());
  if (nan_label_indices_.empty()) {
    has_nan_label_.store(0, std::memory_order_relaxed);
    first_nan_label_row_.store(-1, std::memory_order_relaxed);
    return;
  }
  if (first_nan_label_row_.load(std::memory_order_relaxed) == idx) {
    data_size_t first_row = -1;
    for (int64_t v : nan_label_indices_) {
      const data_size_t row = (num_data_ > 0) ? static_cast<data_size_t>(v % num_data_) : static_cast<data_size_t>(v);
      if (first_row < 0 || row < first_row) {
        first_row = row;
      }
    }
    first_nan_label_row_.store(first_row, std::memory_order_relaxed);
  }
}

void Metadata::StashLabel(StashedLabel* stash) {
  std::lock_guard<std::mutex> lock(mutex_);
  stash->label.clear();
  stash->label.swap(label_);
  stash->has_non_finite = has_non_finite_label_.exchange(0);
  stash->has_nan = has_nan_label_.exchange(0);
  stash->first_nan_row = first_nan_label_row_.exchange(-1);
  stash->nan_indices.clear();
  stash->nan_indices.swap(nan_label_indices_);
  #ifdef USE_CUDA
  stash->cuda_owner = cuda_metadata_.get();
  if (cuda_metadata_ != nullptr) {
    cuda_metadata_->SwapLabel(&stash->cuda_label);
  }
  #endif  // USE_CUDA
}

void Metadata::RestoreLabel(StashedLabel* stash) {
  std::lock_guard<std::mutex> lock(mutex_);
  label_.swap(stash->label);
  has_non_finite_label_ = stash->has_non_finite;
  has_nan_label_ = stash->has_nan;
  first_nan_label_row_ = stash->first_nan_row;
  nan_label_indices_.swap(stash->nan_indices);
  #ifdef USE_CUDA
  if (cuda_metadata_ != nullptr) {
    if (cuda_metadata_.get() == stash->cuda_owner) {
      cuda_metadata_->SwapLabel(&stash->cuda_label);
    } else if (!label_.empty()) {  // the device metadata was created meanwhile
      cuda_metadata_->SetLabel(label_.data(), label_.size());
    }
  }
  #endif  // USE_CUDA
}

void Metadata::SetLabel(const label_t* label, data_size_t len) {
  if (label == nullptr) {
    Log::Fatal("label cannot be nullptr");
  }
  SetLabelsFromIterator(label, label + len);
}

#ifndef LGB_R_BUILD
void Metadata::SetLabel(struct ArrowArrayStream* stream) {
  ArrowChunkedArray chunked_array(stream);
  chunked_array.view().visit<label_t>([&](auto&& visitor) {
    SetLabelsFromIterator(visitor.begin(), visitor.end());
  });
}

void Metadata::SetLabel(int64_t n_chunks, struct ArrowArray* chunks,
                        struct ArrowSchema* schema) {
  ArrowChunkedArray chunked_array(n_chunks, chunks, schema);
  chunked_array.view().visit<label_t>([&](auto&& visitor) {
    SetLabelsFromIterator(visitor.begin(), visitor.end());
  });
}
#endif  // LGB_R_BUILD

void Metadata::InsertLabels(const label_t* labels, data_size_t start_index, data_size_t len) {
  if (labels == nullptr) {
    Log::Fatal("label cannot be nullptr");
  }
  if (start_index + len > num_data_) {
    Log::Fatal("Inserted label data is too large for dataset");
  }
  if (label_.empty()) {
    label_.resize(num_data_);
  }

  // as SetLabel does (AvoidInf: NaN to 0, +-inf clamped): a NaN label pushed with the rows made every gradient NaN
  bool any_nan = false;
  for (data_size_t i = 0; i < len; ++i) {
    const label_t v = labels[i];
    if (!std::isfinite(static_cast<double>(v))) {
      has_non_finite_label_ = 1;
      if (std::isnan(static_cast<double>(v))) {
        any_nan = true;
      }
    }
    label_[start_index + i] = Common::AvoidInf(v);
  }
  if (any_nan || has_nan_label()) {
    std::lock_guard<std::mutex> lock(mutex_);
    const int64_t range_lo = static_cast<int64_t>(start_index);
    const int64_t range_hi = static_cast<int64_t>(start_index) + static_cast<int64_t>(len);
    nan_label_indices_.erase(
        std::remove_if(nan_label_indices_.begin(), nan_label_indices_.end(),
                       [range_lo, range_hi](int64_t v) { return v >= range_lo && v < range_hi; }),
        nan_label_indices_.end());
    if (any_nan) {
      for (data_size_t i = 0; i < len; ++i) {
        if (std::isnan(static_cast<double>(labels[i]))) {
          nan_label_indices_.push_back(static_cast<int64_t>(start_index + i));
        }
      }
    }
    if (nan_label_indices_.empty()) {
      has_nan_label_.store(0, std::memory_order_relaxed);
      first_nan_label_row_.store(-1, std::memory_order_relaxed);
    } else {
      data_size_t first_row = -1;
      for (int64_t v : nan_label_indices_) {
        const data_size_t row = (num_data_ > 0) ? static_cast<data_size_t>(v % num_data_) : static_cast<data_size_t>(v);
        if (first_row < 0 || row < first_row) {
          first_row = row;
        }
      }
      has_nan_label_.store(1, std::memory_order_relaxed);
      first_nan_label_row_.store(first_row, std::memory_order_relaxed);
    }
  }

  // CUDA is handled after all insertions are complete
}

template <typename It>
void Metadata::SetWeightsFromIterator(It first, It last) {
  std::lock_guard<std::mutex> lock(mutex_);
  // Clear weights on empty input
  if (last - first == 0) {
    weights_.clear();
    num_weights_ = 0;
    has_non_finite_weight_ = 0;
    #ifdef USE_CUDA
    if (cuda_metadata_ != nullptr) {
      // the device copy too: CUDA objectives and metrics kept training with the cleared weights
      cuda_metadata_->SetWeights(nullptr, 0);
    }
    #endif  // USE_CUDA
    return;
  }
  if (num_data_ != last - first) {
    Log::Fatal("Length of weights differs from the length of #data");
  }
  if (weights_.empty()) {
    weights_.resize(num_data_);
  }
  num_weights_ = num_data_;

  int non_finite = 0;
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 512) reduction(| : non_finite) if (num_weights_ >= 1024)
  for (data_size_t i = 0; i < num_weights_; ++i) {
    const label_t v = first[i];
    if (!std::isfinite(static_cast<double>(v))) {
      non_finite = 1;
    }
    weights_[i] = Common::AvoidInf(v);
  }
  has_non_finite_weight_ = non_finite;
  CalculateQueryWeights();
  weight_load_from_file_ = false;

  #ifdef USE_CUDA
  if (cuda_metadata_ != nullptr) {
    cuda_metadata_->SetWeights(weights_.data(), weights_.size());
  }
  #endif  // USE_CUDA
}

void Metadata::SetWeights(const label_t* weights, data_size_t len) {
  SetWeightsFromIterator(weights, weights + len);
}

void Metadata::SetLabelUpperBound(const label_t* label_upper_bound, data_size_t len) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (label_upper_bound == nullptr || len == 0) {
    label_upper_bound_.clear();
    #ifdef USE_CUDA
    if (cuda_metadata_ != nullptr) {
      cuda_metadata_->SetLabelUpperBound(nullptr, 0);
    }
    #endif  // USE_CUDA
    return;
  }
  if (num_data_ != len) {
    Log::Fatal("Length of label_upper_bound (%d) differs from #data (%d)", len, num_data_);
  }
  label_upper_bound_.resize(num_data_);
  // Preserve +inf verbatim for right-censored survival targets (unlike Common::AvoidInf).
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 512) if (num_data_ >= 1024)
  for (data_size_t i = 0; i < num_data_; ++i) {
    label_upper_bound_[i] = label_upper_bound[i];
  }
  #ifdef USE_CUDA
  if (cuda_metadata_ != nullptr) {
    cuda_metadata_->SetLabelUpperBound(label_upper_bound_.data(), num_data_);
  }
  #endif  // USE_CUDA
}

#ifndef LGB_R_BUILD
void Metadata::SetWeights(struct ArrowArrayStream* stream) {
  ArrowChunkedArray chunked_array(stream);
  chunked_array.view().visit<label_t>([&](auto&& visitor) {
    SetWeightsFromIterator(visitor.begin(), visitor.end());
  });
}

void Metadata::SetWeights(int64_t n_chunks, struct ArrowArray* chunks,
                          struct ArrowSchema* schema) {
  ArrowChunkedArray chunked_array(n_chunks, chunks, schema);
  chunked_array.view().visit<label_t>([&](auto&& visitor) {
    SetWeightsFromIterator(visitor.begin(), visitor.end());
  });
}
#endif  // LGB_R_BUILD

void Metadata::InsertWeights(const label_t* weights, data_size_t start_index, data_size_t len) {
  if (!weights) {
    Log::Fatal("Passed null weights");
  }
  if (num_weights_ <= 0) {
    Log::Fatal("Inserting weight data into dataset with no weights");
  }
  if (start_index + len > num_weights_) {
    Log::Fatal("Inserted weight data is too large for dataset");
  }
  if (weights_.empty()) {
    weights_.resize(num_weights_);
  }

  for (data_size_t i = 0; i < len; ++i) {
    if (!std::isfinite(static_cast<double>(weights[i]))) {
      has_non_finite_weight_ = 1;
    }
    weights_[start_index + i] = Common::AvoidInf(weights[i]);  // as SetWeights does
  }

  weight_load_from_file_ = false;
  // CUDA is handled after all insertions are complete
}

template <typename It>
void Metadata::SetQueriesFromIterator(It first, It last) {
  std::lock_guard<std::mutex> lock(mutex_);
  // Clear query boundaries on empty input
  if (last - first == 0) {
    query_boundaries_.clear();
    num_queries_ = 0;
    return;
  }

  // the query count is a data_size_t: an Arrow array of more counts would be truncated
  if (last - first > static_cast<int64_t>(std::numeric_limits<data_size_t>::max())) {
    Log::Fatal("Too many query counts (%" PRId64 "), at most %i are supported",
               static_cast<int64_t>(last - first), std::numeric_limits<data_size_t>::max());
  }
  // a negative count would make the query boundaries go backwards (the ranking objectives
  // and metrics then index outside the data); sum in 64 bits so the check cannot wrap
  int64_t sum = 0;
  data_size_t num_negative = 0;
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static) reduction(+:sum, num_negative)
  for (data_size_t i = 0; i < static_cast<data_size_t>(last - first); ++i) {
    sum += first[i];
    if (first[i] < 0) {
      ++num_negative;
    }
  }
  if (num_negative > 0) {
    Log::Fatal("Query counts must be non-negative (%i negative)", num_negative);
  }
  if (num_data_ != sum) {
    Log::Fatal("Sum of query counts (%" PRId64 ") differs from the length of #data (%i)", sum, num_data_);
  }
  num_queries_ = last - first;

  query_boundaries_.resize(num_queries_ + 1);
  query_boundaries_[0] = 0;
  for (data_size_t i = 0; i < num_queries_; ++i) {
    query_boundaries_[i + 1] = query_boundaries_[i] + first[i];
  }
  CalculateQueryWeights();
  query_load_from_file_ = false;

  #ifdef USE_CUDA
  if (cuda_metadata_ != nullptr) {
    if (query_weights_.size() > 0) {
      CHECK_EQ(query_weights_.size(), static_cast<size_t>(num_queries_));
      cuda_metadata_->SetQuery(query_boundaries_.data(), query_weights_.data(), num_queries_);
    } else {
      cuda_metadata_->SetQuery(query_boundaries_.data(), nullptr, num_queries_);
    }
  }
  #endif  // USE_CUDA
}

void Metadata::SetQuery(const data_size_t* query, data_size_t len) {
  SetQueriesFromIterator(query, query + len);
}

#ifndef LGB_R_BUILD
void Metadata::SetQuery(struct ArrowArrayStream* stream) {
  ArrowChunkedArray chunked_array(stream);
  chunked_array.view().visit<data_size_t>([&](auto&& visitor) {
    SetQueriesFromIterator(visitor.begin(), visitor.end());
  });
}

void Metadata::SetQuery(int64_t n_chunks, struct ArrowArray* chunks,
                        struct ArrowSchema* schema) {
  ArrowChunkedArray chunked_array(n_chunks, chunks, schema);
  chunked_array.view().visit<data_size_t>([&](auto&& visitor) {
    SetQueriesFromIterator(visitor.begin(), visitor.end());
  });
}
#endif  // LGB_R_BUILD

void Metadata::SetPosition(const data_size_t* positions, data_size_t len) {
  std::lock_guard<std::mutex> lock(mutex_);
  // save to nullptr
  if (positions == nullptr || len == 0) {
    positions_.clear();
    position_ids_.clear();
    num_positions_ = 0;
#ifdef USE_CUDA
    if (cuda_metadata_ != nullptr) {
      cuda_metadata_->SetPosition(nullptr, 0);
    }
#endif  // USE_CUDA
    return;
  }
  if (num_data_ != len) {
    Log::Fatal("Positions size (%i) doesn't match data size (%i)", len, num_data_);
  }
  if (positions_.empty()) {
    positions_.resize(num_data_);
  } else {
    Log::Warning("Overwriting positions in dataset.");
  }
  num_positions_ = num_data_;

  position_load_from_file_ = false;

  position_ids_.clear();
  std::unordered_map<data_size_t, int> map_id2pos;
  for (data_size_t i = 0; i < num_positions_; ++i) {
    if (map_id2pos.count(positions[i]) == 0) {
      int pos = static_cast<int>(map_id2pos.size());
      map_id2pos[positions[i]] = pos;
      position_ids_.push_back(std::to_string(positions[i]));
    }
  }

  Log::Debug("number of unique positions found = %ld", position_ids_.size());

  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 512) if (num_positions_ >= 1024)
  for (data_size_t i = 0; i < num_positions_; ++i) {
    positions_[i] = map_id2pos.at(positions[i]);
  }
#ifdef USE_CUDA
  if (cuda_metadata_ != nullptr) {
    cuda_metadata_->SetPosition(positions_.data(), num_positions_);
  }
#endif  // USE_CUDA
}

void Metadata::SetEra(const data_size_t* eras, data_size_t len) {
  std::lock_guard<std::mutex> lock(mutex_);
  ++era_version_;
  if (eras == nullptr || len == 0) {
    eras_.clear();
    num_eras_ = 0;
#ifdef USE_CUDA
    if (cuda_metadata_ != nullptr) {
      cuda_metadata_->SetEra(nullptr, 0);
    }
#endif  // USE_CUDA
    return;
  }
  if (num_data_ != len) {
    Log::Fatal("Era size (%i) doesn't match data size (%i)", len, num_data_);
  }
  std::vector<data_size_t> unique_eras(eras, eras + len);
  std::sort(unique_eras.begin(), unique_eras.end());
  unique_eras.erase(std::unique(unique_eras.begin(), unique_eras.end()), unique_eras.end());
  num_eras_ = static_cast<int32_t>(unique_eras.size());
  eras_.resize(static_cast<size_t>(num_data_));
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 512) if (num_data_ >= 1024)
  for (data_size_t i = 0; i < num_data_; ++i) {
    const auto it = std::lower_bound(unique_eras.begin(), unique_eras.end(), eras[i]);
    eras_[static_cast<size_t>(i)] = static_cast<data_size_t>(it - unique_eras.begin());
  }
#ifdef USE_CUDA
  if (cuda_metadata_ != nullptr) {
    cuda_metadata_->SetEra(eras_.data(), num_data_);
  }
#endif  // USE_CUDA
}

void Metadata::SetEraPreservingGlobalIds(const data_size_t* eras, data_size_t len, int32_t global_num_eras) {
  std::lock_guard<std::mutex> lock(mutex_);
  ++era_version_;
  if (eras == nullptr || len == 0) {
    eras_.clear();
    num_eras_ = global_num_eras;
#ifdef USE_CUDA
    if (cuda_metadata_ != nullptr) {
      cuda_metadata_->SetEra(nullptr, 0);
    }
#endif  // USE_CUDA
    return;
  }
  if (num_data_ != len) {
    Log::Fatal("Era size (%i) doesn't match data size (%i)", len, num_data_);
  }
  num_eras_ = global_num_eras;
  eras_.assign(eras, eras + len);
#ifdef USE_CUDA
  if (cuda_metadata_ != nullptr) {
    cuda_metadata_->SetEra(eras_.data(), num_data_);
  }
#endif  // USE_CUDA
}

void Metadata::SetConstraintGroup(const data_size_t* constraint_groups, data_size_t len) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (constraint_groups == nullptr || len == 0) {
    constraint_groups_.clear();
    num_constraint_groups_ = 0;
#ifdef USE_CUDA
    if (cuda_metadata_ != nullptr) {
      cuda_metadata_->SetConstraintGroup(nullptr, 0);
    }
#endif  // USE_CUDA
    return;
  }
  if (num_data_ != len) {
    Log::Fatal("Constraint group size (%i) doesn't match data size (%i)", len, num_data_);
  }
  std::vector<data_size_t> unique_groups(constraint_groups, constraint_groups + len);
  std::sort(unique_groups.begin(), unique_groups.end());
  unique_groups.erase(std::unique(unique_groups.begin(), unique_groups.end()), unique_groups.end());
  num_constraint_groups_ = static_cast<int32_t>(unique_groups.size());
  constraint_groups_.resize(static_cast<size_t>(num_data_));
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 512) if (num_data_ >= 1024)
  for (data_size_t i = 0; i < num_data_; ++i) {
    const auto it = std::lower_bound(unique_groups.begin(), unique_groups.end(), constraint_groups[i]);
    constraint_groups_[static_cast<size_t>(i)] = static_cast<data_size_t>(it - unique_groups.begin());
  }
#ifdef USE_CUDA
  if (cuda_metadata_ != nullptr) {
    cuda_metadata_->SetConstraintGroup(constraint_groups_.data(), num_data_);
  }
#endif  // USE_CUDA
}

void Metadata::SetConstraintGroupPreservingGlobalIds(const data_size_t* constraint_groups, data_size_t len,
                                                     int32_t global_num_groups) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (constraint_groups == nullptr || len == 0) {
    constraint_groups_.clear();
    num_constraint_groups_ = global_num_groups;
#ifdef USE_CUDA
    if (cuda_metadata_ != nullptr) {
      cuda_metadata_->SetConstraintGroup(nullptr, 0);
    }
#endif  // USE_CUDA
    return;
  }
  if (num_data_ != len) {
    Log::Fatal("Constraint group size (%i) doesn't match data size (%i)", len, num_data_);
  }
  num_constraint_groups_ = global_num_groups;
  constraint_groups_.assign(constraint_groups, constraint_groups + len);
#ifdef USE_CUDA
  if (cuda_metadata_ != nullptr) {
    cuda_metadata_->SetConstraintGroup(constraint_groups_.data(), num_data_);
  }
#endif  // USE_CUDA
}

void Metadata::InsertQueries(const data_size_t* queries, data_size_t start_index, data_size_t len) {
  if (!queries) {
    Log::Fatal("Passed null queries");
  }
  if (queries_.size() <= 0) {
    Log::Fatal("Inserting query data into dataset with no queries");
  }
  if (static_cast<size_t>(start_index + len) > queries_.size()) {
    Log::Fatal("Inserted query data is too large for dataset");
  }

  memcpy(queries_.data() + start_index, queries, sizeof(data_size_t) * len);

  query_load_from_file_ = false;
  // CUDA is handled after all insertions are complete
}

void Metadata::LoadWeights() {
  num_weights_ = 0;
  std::string weight_filename(data_filename_);
  // default weight file name
  weight_filename.append(".weight");
  TextReader<size_t> reader(weight_filename.c_str(), false);
  reader.ReadAllLines();
  if (reader.Lines().empty()) {
    return;
  }
  Log::Info("Loading weights...");
  num_weights_ = static_cast<data_size_t>(reader.Lines().size());
  weights_ = std::vector<label_t>(num_weights_);
  // Atof throws on a bad token; an exception escaping the OpenMP region
  // would call std::terminate
  has_non_finite_weight_.store(0, std::memory_order_relaxed);
  OMP_INIT_EX();
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
  for (data_size_t i = 0; i < num_weights_; ++i) {
    OMP_LOOP_EX_BEGIN();
    double tmp_weight = 0.0f;
    Common::Atof(reader.Lines()[i].c_str(), &tmp_weight);
    const label_t w = static_cast<label_t>(tmp_weight);
    if (!std::isfinite(tmp_weight) || !std::isfinite(static_cast<double>(w))) {
      has_non_finite_weight_.store(1, std::memory_order_relaxed);
    }
    weights_[i] = Common::AvoidInf(w);
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
  weight_load_from_file_ = true;
}

void Metadata::LoadPositions() {
  num_positions_ = 0;
  std::string position_filename(data_filename_);
  // default position file name
  position_filename.append(".position");
  TextReader<size_t> reader(position_filename.c_str(), false);
  reader.ReadAllLines();
  if (reader.Lines().empty()) {
    return;
  }
  Log::Info("Loading positions from %s ...", position_filename.c_str());
  num_positions_ = static_cast<data_size_t>(reader.Lines().size());
  positions_ = std::vector<data_size_t>(num_positions_);
  position_ids_ = std::vector<std::string>();
  std::unordered_map<std::string, data_size_t> map_id2pos;
  for (data_size_t i = 0; i < num_positions_; ++i) {
    std::string& line = reader.Lines()[i];
    if (map_id2pos.count(line) == 0) {
      map_id2pos[line] = static_cast<data_size_t>(position_ids_.size());
      position_ids_.push_back(line);
    }
    positions_[i] = map_id2pos.at(line);
  }
  position_load_from_file_ = true;
}

void Metadata::LoadInitialScore(const std::string& data_filename) {
  num_init_score_ = 0;
  std::string init_score_filename(data_filename);
  init_score_filename = std::string(data_filename);
  // default init_score file name
  init_score_filename.append(".init");
  TextReader<size_t> reader(init_score_filename.c_str(), false);
  reader.ReadAllLines();
  if (reader.Lines().empty()) {
    return;
  }
  Log::Info("Loading initial scores...");

  // use first line to count number class
  int num_class = static_cast<int>(Common::Split(reader.Lines()[0].c_str(), '\t').size());
  data_size_t num_line = static_cast<data_size_t>(reader.Lines().size());
  num_init_score_ = static_cast<int64_t>(num_line) * num_class;

  init_score_ = std::vector<double>(num_init_score_);
  // Atof and the column check throw; an exception escaping the OpenMP
  // region would call std::terminate
  OMP_INIT_EX();
  if (num_class == 1) {
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
    for (data_size_t i = 0; i < num_line; ++i) {
      OMP_LOOP_EX_BEGIN();
      double tmp = 0.0f;
      Common::Atof(reader.Lines()[i].c_str(), &tmp);
      init_score_[i] = Common::AvoidInf(static_cast<double>(tmp));
      OMP_LOOP_EX_END();
    }
  } else {
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
    for (data_size_t i = 0; i < num_line; ++i) {
      OMP_LOOP_EX_BEGIN();
      double tmp = 0.0f;
      const std::vector<std::string> oneline_init_score = Common::Split(reader.Lines()[i].c_str(), '\t');
      if (static_cast<int>(oneline_init_score.size()) != num_class) {
        Log::Fatal("Invalid initial score file. Redundant or insufficient columns");
      }
      for (int k = 0; k < num_class; ++k) {
        Common::Atof(oneline_init_score[k].c_str(), &tmp);
        init_score_[static_cast<size_t>(k) * num_line + i] = Common::AvoidInf(static_cast<double>(tmp));
      }
      OMP_LOOP_EX_END();
    }
  }
  OMP_THROW_EX();
  init_score_load_from_file_ = true;
}

void Metadata::LoadQueryBoundaries() {
  num_queries_ = 0;
  std::string query_filename(data_filename_);
  // default query file name
  query_filename.append(".query");
  TextReader<size_t> reader(query_filename.c_str(), false);
  reader.ReadAllLines();
  if (reader.Lines().empty()) {
    return;
  }
  Log::Info("Calculating query boundaries...");
  query_boundaries_ = std::vector<data_size_t>(reader.Lines().size() + 1);
  num_queries_ = static_cast<data_size_t>(reader.Lines().size());
  query_boundaries_[0] = 0;
  for (size_t i = 0; i < reader.Lines().size(); ++i) {
    int tmp_cnt;
    Common::Atoi(reader.Lines()[i].c_str(), &tmp_cnt);
    if (tmp_cnt < 0) {
      Log::Fatal("Query count %i on line %zu of %s is negative", tmp_cnt, i + 1, query_filename.c_str());
    }
    if (tmp_cnt > std::numeric_limits<data_size_t>::max() - query_boundaries_[i]) {
      Log::Fatal("Query counts in %s sum past the int range", query_filename.c_str());
    }
    query_boundaries_[i + 1] = query_boundaries_[i] + static_cast<data_size_t>(tmp_cnt);
  }
  query_load_from_file_ = true;
}

void Metadata::CalculateQueryWeights() {
  if (weights_.size() == 0 || query_boundaries_.size() == 0) {
    return;
  }
  query_weights_.clear();
  if (static_cast<size_t>(query_boundaries_[num_queries_]) != weights_.size()) {
    // a .query file and a .weight file of different lengths: averaging would read past the
    // weights, and the size checks against the data report the mismatch once it is known
    return;
  }
  Log::Info("Calculating query weights...");
  query_weights_ = std::vector<label_t>(num_queries_);
  for (data_size_t i = 0; i < num_queries_; ++i) {
    query_weights_[i] = 0.0f;
    for (data_size_t j = query_boundaries_[i]; j < query_boundaries_[i + 1]; ++j) {
      query_weights_[i] += weights_[j];
    }
    // an empty query keeps weight 0 (0 / 0 made the weighted ranking metrics NaN)
    if (query_boundaries_[i + 1] > query_boundaries_[i]) {
      query_weights_[i] /= (query_boundaries_[i + 1] - query_boundaries_[i]);
    }
  }
}

void Metadata::InsertAt(data_size_t start_index,
  data_size_t count,
  const float* labels,
  const float* weights,
  const double* init_scores,
  const int32_t* queries) {
  if (num_data_ < count + start_index) {
    Log::Fatal("Length of metadata is too long to append #data");
  }
  InsertLabels(labels, start_index, count);
  if (weights) {
    InsertWeights(weights, start_index, count);
  }
  if (init_scores) {
    InsertInitScores(init_scores, start_index, count, count);
  }
  if (queries) {
    InsertQueries(queries, start_index, count);
  }
}

void Metadata::FinishLoad() {
  CalculateQueryBoundaries();
}

#ifdef USE_CUDA
void Metadata::CreateCUDAMetadata(const int gpu_device_id) {
  cuda_metadata_.reset(new CUDAMetadata(gpu_device_id));
  cuda_metadata_->Init(label_, weights_, query_boundaries_, query_weights_, init_score_,
                       positions_, label_upper_bound_, eras_, constraint_groups_);
}
#endif  // USE_CUDA

void Metadata::LoadFromMemory(const void* memory, size_t memory_size) {
  BoundedReader reader(reinterpret_cast<const char*>(memory), memory_size, "Binary dataset metadata");

  num_data_ = reader.ReadAligned<data_size_t>();
  num_weights_ = reader.ReadAligned<data_size_t>();
  num_queries_ = reader.ReadAligned<data_size_t>();
  if (num_data_ < 0 || num_weights_ < 0 || num_queries_ < 0 ||
      (num_weights_ > 0 && num_weights_ != num_data_) || num_queries_ == std::numeric_limits<data_size_t>::max()) {
    Log::Fatal("Binary dataset metadata is corrupt: num_data=%d, num_weights=%d, num_queries=%d",
               num_data_, num_weights_, num_queries_);
  }

  // each array's bytes are taken before it is allocated: the buffer, not
  // the claimed count, bounds the allocation
  const char* labels = reader.TakeArray(static_cast<size_t>(num_data_), sizeof(label_t), true);
  label_ = std::vector<label_t>(num_data_);
  if (num_data_ > 0) {  // an empty vector's data() may be null
    std::memcpy(label_.data(), labels, sizeof(label_t) * num_data_);
  }

  if (num_weights_ > 0) {
    const char* weights = reader.TakeArray(static_cast<size_t>(num_weights_), sizeof(label_t), true);
    weights_ = std::vector<label_t>(num_weights_);
    std::memcpy(weights_.data(), weights, sizeof(label_t) * num_weights_);
    weight_load_from_file_ = true;
  }
  if (num_queries_ > 0) {
    const char* bounds = reader.TakeArray(static_cast<size_t>(num_queries_) + 1, sizeof(data_size_t), true);
    query_boundaries_ = std::vector<data_size_t>(num_queries_ + 1);
    std::memcpy(query_boundaries_.data(), bounds, sizeof(data_size_t) * (num_queries_ + 1));
    // the queries partition [0, num_data): every consumer indexes rows by them
    if (query_boundaries_.front() != 0 || query_boundaries_.back() != num_data_) {
      Log::Fatal("Binary dataset metadata is corrupt: query boundaries must run from 0 to num_data");
    }
    for (data_size_t i = 0; i < num_queries_; ++i) {
      if (query_boundaries_[i + 1] < query_boundaries_[i]) {
        Log::Fatal("Binary dataset metadata is corrupt: query boundaries must be non-decreasing");
      }
    }
    query_load_from_file_ = true;
  }
  CalculateQueryWeights();
  label_upper_bound_.clear();
  positions_.clear();
  position_ids_.clear();
  num_positions_ = 0;
  position_load_from_file_ = false;
  eras_.clear();
  num_eras_ = 0;
  constraint_groups_.clear();
  num_constraint_groups_ = 0;
  has_non_finite_label_ = 0;
  has_nan_label_ = 0;
  first_nan_label_row_ = -1;
  nan_label_indices_.clear();
  has_non_finite_weight_ = 0;
  if (reader.Remaining() > 0) {
    const uint64_t magic = reader.ReadAligned<uint64_t>();
    if (magic != kMetadataExtMagic) {
      Log::Fatal("Binary dataset metadata is corrupt: unknown extension magic 0x%016" PRIx64, magic);
    }
    const uint32_t flags = reader.ReadAligned<uint32_t>();
    if (flags == 0u) {
      Log::Fatal("Binary dataset metadata is corrupt: extension has empty flags");
    }
    if ((flags & ~kMetadataExtKnownFlags) != 0u) {
      Log::Fatal("Binary dataset metadata is corrupt: unknown extension flags 0x%x", flags);
    }
    if ((flags & kMetadataExtFlagNonFiniteLabel) != 0u) {
      has_non_finite_label_ = 1;
    }
    if ((flags & kMetadataExtFlagNonFiniteWeight) != 0u) {
      has_non_finite_weight_ = 1;
    }
    if ((flags & kMetadataExtFlagUpperBound) != 0u) {
      const char* upper_ptr = reader.TakeArray(static_cast<size_t>(num_data_), sizeof(label_t), true);
      label_upper_bound_.resize(static_cast<size_t>(num_data_));
      if (num_data_ > 0) {
        std::memcpy(label_upper_bound_.data(), upper_ptr, sizeof(label_t) * static_cast<size_t>(num_data_));
      }
    }
    if ((flags & kMetadataExtFlagPositions) != 0u) {
      const int32_t num_pos_ids = reader.ReadAligned<int32_t>();
      if (num_pos_ids < 0 || (num_data_ > 0 && num_pos_ids == 0)) {
        Log::Fatal("Binary dataset metadata is corrupt: invalid num_position_ids=%d", num_pos_ids);
      }
      const char* lens_ptr = reader.TakeArray(static_cast<size_t>(num_pos_ids), sizeof(int32_t), true);
      std::vector<int32_t> pos_lens(static_cast<size_t>(num_pos_ids));
      if (num_pos_ids > 0) {
        std::memcpy(pos_lens.data(), lens_ptr, sizeof(int32_t) * static_cast<size_t>(num_pos_ids));
      }
      size_t total_str_bytes = 0;
      for (int32_t i = 0; i < num_pos_ids; ++i) {
        if (pos_lens[static_cast<size_t>(i)] < 0) {
          Log::Fatal("Binary dataset metadata is corrupt: negative position_id length %d",
                     pos_lens[static_cast<size_t>(i)]);
        }
        const size_t add = static_cast<size_t>(pos_lens[static_cast<size_t>(i)]);
        if (add > reader.Remaining() - total_str_bytes) {
          Log::Fatal("Binary dataset metadata is corrupt: position_id strings exceed remaining bytes");
        }
        total_str_bytes += add;
      }
      const char* str_ptr = reader.TakeArray(total_str_bytes, 1, true);
      position_ids_.clear();
      position_ids_.reserve(static_cast<size_t>(num_pos_ids));
      size_t off = 0;
      for (int32_t i = 0; i < num_pos_ids; ++i) {
        const size_t len = static_cast<size_t>(pos_lens[static_cast<size_t>(i)]);
        position_ids_.emplace_back(str_ptr + off, len);
        off += len;
      }
      const char* pos_ptr = reader.TakeArray(static_cast<size_t>(num_data_), sizeof(data_size_t), true);
      positions_.resize(static_cast<size_t>(num_data_));
      num_positions_ = num_data_;
      if (num_data_ > 0) {
        std::memcpy(positions_.data(), pos_ptr, sizeof(data_size_t) * static_cast<size_t>(num_data_));
      }
      for (data_size_t i = 0; i < num_data_; ++i) {
        if (positions_[static_cast<size_t>(i)] < 0 || positions_[static_cast<size_t>(i)] >= num_pos_ids) {
          Log::Fatal("Binary dataset metadata is corrupt: position index %d out of [0, %d)",
                     positions_[static_cast<size_t>(i)], num_pos_ids);
        }
      }
      position_load_from_file_ = true;
    }
    if ((flags & kMetadataExtFlagEras) != 0u) {
      const int32_t loaded_num_eras = reader.ReadAligned<int32_t>();
      if (loaded_num_eras < 0 || (num_data_ > 0 && loaded_num_eras == 0)) {
        Log::Fatal("Binary dataset metadata is corrupt: invalid num_eras=%d", loaded_num_eras);
      }
      const char* era_ptr = reader.TakeArray(static_cast<size_t>(num_data_), sizeof(data_size_t), true);
      eras_.resize(static_cast<size_t>(num_data_));
      num_eras_ = loaded_num_eras;
      if (num_data_ > 0) {
        std::memcpy(eras_.data(), era_ptr, sizeof(data_size_t) * static_cast<size_t>(num_data_));
      }
      for (data_size_t i = 0; i < num_data_; ++i) {
        if (eras_[static_cast<size_t>(i)] < 0 || eras_[static_cast<size_t>(i)] >= num_eras_) {
          Log::Fatal("Binary dataset metadata is corrupt: era index %d out of [0, %d)",
                     eras_[static_cast<size_t>(i)], num_eras_);
        }
      }
      ++era_version_;
    }
    if ((flags & kMetadataExtFlagConstraintGroups) != 0u) {
      const int32_t loaded_num_cgroups = reader.ReadAligned<int32_t>();
      if (loaded_num_cgroups < 0 || (num_data_ > 0 && loaded_num_cgroups == 0) ||
          loaded_num_cgroups > num_data_) {
        Log::Fatal("Binary dataset metadata is corrupt: invalid num_constraint_groups=%d (num_data=%d)",
                   loaded_num_cgroups, num_data_);
      }
      const char* cg_ptr = reader.TakeArray(static_cast<size_t>(num_data_), sizeof(data_size_t), true);
      constraint_groups_.resize(static_cast<size_t>(num_data_));
      num_constraint_groups_ = loaded_num_cgroups;
      if (num_data_ > 0) {
        std::memcpy(constraint_groups_.data(), cg_ptr, sizeof(data_size_t) * static_cast<size_t>(num_data_));
      }
      std::vector<uint8_t> seen(static_cast<size_t>(loaded_num_cgroups), 0u);
      int32_t num_seen = 0;
      for (data_size_t i = 0; i < num_data_; ++i) {
        const data_size_t cg = constraint_groups_[static_cast<size_t>(i)];
        if (cg < 0 || cg >= num_constraint_groups_) {
          Log::Fatal("Binary dataset metadata is corrupt: constraint_group index %d out of [0, %d)",
                     cg, num_constraint_groups_);
        }
        if (seen[static_cast<size_t>(cg)] == 0u) {
          seen[static_cast<size_t>(cg)] = 1u;
          ++num_seen;
        }
      }
      if (num_seen != loaded_num_cgroups) {
        Log::Fatal("Binary dataset metadata is corrupt: declared num_constraint_groups=%d but only %d distinct groups present",
                   loaded_num_cgroups, num_seen);
      }
    }
    if ((flags & kMetadataExtFlagNaNLabelMask) != 0u) {
      const size_t mask_bytes = (static_cast<size_t>(num_data_) + 7u) / 8u;
      const char* mask_ptr = reader.TakeArray(mask_bytes, 1, true);
      nan_label_indices_.clear();
      data_size_t first_row = -1;
      for (data_size_t i = 0; i < num_data_; ++i) {
        const uint8_t byte = static_cast<uint8_t>(mask_ptr[static_cast<size_t>(i) >> 3]);
        if ((byte & static_cast<uint8_t>(1u << (i & 7))) != 0u) {
          nan_label_indices_.push_back(static_cast<int64_t>(i));
          if (first_row < 0) {
            first_row = i;
          }
        }
      }
      if (num_data_ > 0 && nan_label_indices_.empty()) {
        Log::Fatal("Binary dataset metadata is corrupt: NaN label mask flag set with no NaN rows");
      }
      has_nan_label_ = nan_label_indices_.empty() ? 0 : 1;
      if (has_nan_label_ != 0) {
        has_non_finite_label_ = 1;
      }
      first_nan_label_row_ = first_row;
    }
    if (reader.Remaining() != 0) {
      Log::Fatal("Binary dataset metadata is corrupt: %zu unexpected trailing bytes after extension",
                 reader.Remaining());
    }
  }
}

void Metadata::SaveBinaryToFile(BinaryWriter* writer) const {
  writer->AlignedWrite(&num_data_, sizeof(num_data_));
  writer->AlignedWrite(&num_weights_, sizeof(num_weights_));
  writer->AlignedWrite(&num_queries_, sizeof(num_queries_));
  writer->AlignedWrite(label_.data(), sizeof(label_t) * num_data_);
  if (!weights_.empty()) {
    writer->AlignedWrite(weights_.data(), sizeof(label_t) * num_weights_);
  }
  if (!query_boundaries_.empty()) {
    writer->AlignedWrite(query_boundaries_.data(),
                         sizeof(data_size_t) * (num_queries_ + 1));
  }
  const bool has_upper = !label_upper_bound_.empty();
  const bool has_pos = !positions_.empty();
  const bool has_eras = !eras_.empty();
  const bool has_cgroups = !constraint_groups_.empty();
  const bool has_nf_label = has_non_finite_label_ != 0;
  const bool has_nf_weight = has_non_finite_weight_ != 0;
  const bool has_nan_label = has_nan_label_ != 0;
  if (has_upper || has_pos || has_eras || has_cgroups || has_nf_label || has_nf_weight || has_nan_label) {
    size_t total_str_bytes = 0;
    (void)ComputeMetadataExtensionBytes(
        num_data_, label_upper_bound_, positions_, position_ids_, eras_, constraint_groups_,
        has_nf_label, has_nf_weight, has_nan_label, &total_str_bytes);
    const uint32_t flags = (has_upper ? kMetadataExtFlagUpperBound : 0u) |
                           (has_pos ? kMetadataExtFlagPositions : 0u) |
                           (has_eras ? kMetadataExtFlagEras : 0u) |
                           (has_cgroups ? kMetadataExtFlagConstraintGroups : 0u) |
                           (has_nf_label ? kMetadataExtFlagNonFiniteLabel : 0u) |
                           (has_nf_weight ? kMetadataExtFlagNonFiniteWeight : 0u) |
                           (has_nan_label ? kMetadataExtFlagNaNLabelMask : 0u);
    writer->AlignedWrite(&kMetadataExtMagic, sizeof(kMetadataExtMagic));
    writer->AlignedWrite(&flags, sizeof(flags));
    if (has_upper) {
      writer->AlignedWrite(label_upper_bound_.data(), sizeof(label_t) * num_data_);
    }
    if (has_pos) {
      const int32_t num_pos_ids = static_cast<int32_t>(position_ids_.size());
      writer->AlignedWrite(&num_pos_ids, sizeof(num_pos_ids));
      std::vector<int32_t> pos_lens(static_cast<size_t>(num_pos_ids));
      for (int32_t i = 0; i < num_pos_ids; ++i) {
        pos_lens[static_cast<size_t>(i)] = static_cast<int32_t>(position_ids_[static_cast<size_t>(i)].size());
      }
      writer->AlignedWrite(pos_lens.data(), sizeof(int32_t) * static_cast<size_t>(num_pos_ids));
      std::string concat;
      concat.reserve(total_str_bytes);
      for (int32_t i = 0; i < num_pos_ids; ++i) {
        concat.append(position_ids_[static_cast<size_t>(i)]);
      }
      writer->AlignedWrite(concat.data(), total_str_bytes);
      writer->AlignedWrite(positions_.data(), sizeof(data_size_t) * num_data_);
    }
    if (has_eras) {
      writer->AlignedWrite(&num_eras_, sizeof(num_eras_));
      writer->AlignedWrite(eras_.data(), sizeof(data_size_t) * num_data_);
    }
    if (has_cgroups) {
      writer->AlignedWrite(&num_constraint_groups_, sizeof(num_constraint_groups_));
      writer->AlignedWrite(constraint_groups_.data(), sizeof(data_size_t) * num_data_);
    }
    if (has_nan_label) {
      const size_t mask_bytes = (static_cast<size_t>(num_data_) + 7u) / 8u;
      std::vector<uint8_t> mask(mask_bytes, 0u);
      for (int64_t idx : nan_label_indices_) {
        if (num_data_ > 0 && idx >= 0) {
          const size_t row = static_cast<size_t>(idx % num_data_);
          mask[row >> 3] |= static_cast<uint8_t>(1u << (row & 7));
        }
      }
      if (mask_bytes > 0) {
        writer->AlignedWrite(mask.data(), mask_bytes);
      }
    }
  }
  if (num_init_score_ > 0) {
    Log::Warning("Please note that `init_score` is not saved in binary file.\n"
      "If you need it, please set it again after loading Dataset.");
  }
}

size_t Metadata::SizesInByte() const {
  size_t size = VirtualFileWriter::AlignedSize(sizeof(num_data_)) +
                VirtualFileWriter::AlignedSize(sizeof(num_weights_)) +
                VirtualFileWriter::AlignedSize(sizeof(num_queries_));
  size += VirtualFileWriter::AlignedSize(sizeof(label_t) * num_data_);
  if (!weights_.empty()) {
    size += VirtualFileWriter::AlignedSize(sizeof(label_t) * num_weights_);
  }
  if (!query_boundaries_.empty()) {
    size += VirtualFileWriter::AlignedSize(sizeof(data_size_t) *
                                           (num_queries_ + 1));
  }
  size = CheckedAddSize(
      size,
      ComputeMetadataExtensionBytes(
          num_data_, label_upper_bound_, positions_, position_ids_, eras_, constraint_groups_,
          has_non_finite_label_ != 0, has_non_finite_weight_ != 0, has_nan_label_ != 0, nullptr),
      "metadata extension");
  return size;
}


}  // namespace Falcata
