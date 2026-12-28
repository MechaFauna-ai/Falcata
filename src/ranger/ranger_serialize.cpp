/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#include <Falcata/ranger_forest.h>
#include <Falcata/utils/log.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace Falcata {

namespace {

constexpr char kMagic[4] = {'F', 'L', 'R', 'F'};
constexpr uint32_t kVersion = 1;

// One visitor lists the fields once; the three archives below size, write and read them.
class SizeArchive {
 public:
  static constexpr bool kReads = false;
  template <typename T>
  void Scalar(const T&) { bytes += sizeof(T); }
  template <typename T>
  void Vector(const std::vector<T>& v) { bytes += sizeof(uint64_t) + v.size() * sizeof(T); }
  size_t bytes = 0;
};

class WriteArchive {
 public:
  static constexpr bool kReads = false;
  explicit WriteArchive(std::string* out) : out_(out) {}
  template <typename T>
  void Scalar(const T& v) {
    static_assert(std::is_arithmetic<T>::value, "scalars only");
    out_->append(reinterpret_cast<const char*>(&v), sizeof(T));
  }
  template <typename T>
  void Vector(const std::vector<T>& v) {
    Scalar(static_cast<uint64_t>(v.size()));
    if (!v.empty()) out_->append(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(T));
  }

 private:
  std::string* out_;
};

class ReadArchive {
 public:
  static constexpr bool kReads = true;
  ReadArchive(const char* buffer, size_t len) : pos_(buffer), left_(len) {}
  template <typename T>
  void Scalar(T& v) {  // NOLINT(runtime/references): same call shape as the other archives
    Take(&v, sizeof(T));
  }
  template <typename T>
  void Vector(std::vector<T>& v) {  // NOLINT(runtime/references)
    uint64_t n = 0;
    Scalar(n);
    if (n > left_ / sizeof(T)) Log::Fatal("Ranger forest buffer is truncated.");
    v.resize(static_cast<size_t>(n));
    if (n > 0) Take(v.data(), v.size() * sizeof(T));
  }
  size_t left() const { return left_; }

 private:
  void Take(void* dst, size_t bytes) {
    if (bytes > left_) Log::Fatal("Ranger forest buffer is truncated.");
    std::memcpy(dst, pos_, bytes);
    pos_ += bytes;
    left_ -= bytes;
  }
  const char* pos_;
  size_t left_;
};

template <typename Archive, typename Tree>
void VisitTree(Archive* a, Tree* t) {
  a->Vector(t->left_child);
  a->Vector(t->right_child);
  a->Vector(t->split_feature);
  a->Vector(t->split_threshold);
  a->Vector(t->split_bin);
  a->Vector(t->default_left);
  a->Vector(t->is_cat_split);
  a->Vector(t->cat_mask_offset);
  a->Vector(t->cat_bitsets);
  a->Vector(t->leaf_count);
  a->Vector(t->node_values);
  a->Vector(t->leaf_y_offsets);
  a->Vector(t->leaf_y_vals);
  a->Vector(t->leaf_y_weights);
}

template <typename Archive, typename Model>
void VisitModel(Archive* a, Model* m) {
  auto* p = &m->params;
  a->Scalar(p->task_type);
  a->Scalar(p->split_rule);
  a->Scalar(p->num_trees);
  a->Scalar(p->mtry);
  a->Scalar(p->min_node_size);
  a->Scalar(p->sklearn_rules);
  a->Scalar(p->min_bucket);
  a->Scalar(p->min_weight_fraction);
  a->Scalar(p->num_draws);
  a->Scalar(p->max_depth);
  a->Scalar(p->max_bin);
  a->Scalar(p->replace);
  a->Scalar(p->sample_fraction);
  a->Scalar(p->num_random_splits);
  a->Scalar(p->alpha);
  a->Scalar(p->minprop);
  a->Scalar(p->importance_mode);
  a->Scalar(p->scale_permutation_importance);
  a->Scalar(p->local_importance);
  a->Scalar(p->quantreg);
  a->Scalar(p->keep_inbag);
  a->Scalar(p->holdout);
  a->Scalar(p->respect_unordered_factors);
  a->Scalar(p->seed);
  a->Scalar(p->num_threads);
  a->Scalar(p->device_type);
  a->Scalar(p->gpu_device_id);
  a->Scalar(m->n_rows);
  a->Scalar(m->n_features);
  a->Scalar(m->num_classes);
  if constexpr (Archive::kReads) {
    uint8_t used_cuda = 0;
    a->Scalar(used_cuda);
    m->used_cuda = used_cuda != 0;
  } else {
    a->Scalar(static_cast<uint8_t>(m->used_cuda ? 1 : 0));
  }
  a->Scalar(m->oob_error);
  a->Vector(m->num_bins);
  a->Vector(m->bin_offsets);
  a->Vector(m->bin_bounds);
  a->Vector(m->is_categorical);
  a->Vector(m->importance_raw);
  a->Vector(m->importance_normalized);
  a->Vector(m->local_importance);
  a->Vector(m->oob_predictions);
  a->Vector(m->inbag_counts);
  uint64_t n_trees = m->trees.size();
  a->Scalar(n_trees);
  if constexpr (Archive::kReads) {
    // An empty tree already takes 14 vector lengths.
    if (n_trees > a->left() / (14 * sizeof(uint64_t))) Log::Fatal("Ranger forest buffer is truncated.");
    m->trees.resize(static_cast<size_t>(n_trees));
  }
  for (auto& tree : m->trees) VisitTree(a, &tree);
}

void Check(bool ok, const char* what) {
  if (!ok) Log::Fatal("Ranger forest buffer is corrupted: %s.", what);
}

void Validate(const RangerForestModel& m) {
  const size_t n = static_cast<size_t>(m.n_rows > 0 ? m.n_rows : 0);
  const size_t p = static_cast<size_t>(m.n_features > 0 ? m.n_features : 0);
  const bool is_reg = m.params.task_type == kRangerTaskRegression;
  Check(m.n_rows > 0 && m.n_features > 0, "bad shape");
  Check(m.params.task_type >= kRangerTaskRegression && m.params.task_type <= kRangerTaskProbability, "bad task");
  Check(is_reg ? m.num_classes == 1 : m.num_classes >= 2, "bad number of classes");
  const size_t dim = static_cast<size_t>(m.num_classes);
  Check(!m.trees.empty(), "no trees");
  Check(m.num_bins.size() == p && m.is_categorical.size() == p && m.bin_offsets.size() == p + 1, "bad bin metadata");
  Check(m.bin_offsets.front() == 0 && static_cast<size_t>(m.bin_offsets.back()) == m.bin_bounds.size(),
        "bad bin offsets");
  // Validate the complete offset sequence first so every bin_bounds[off + k] read below is in bounds.
  for (size_t f = 0; f < p; ++f) Check(m.bin_offsets[f] <= m.bin_offsets[f + 1], "bad bin offsets");
  for (size_t f = 0; f < p; ++f) {
    if (m.is_categorical[f] != 0u) {
      const int32_t off = m.bin_offsets[f];
      const int32_t n_cats = m.bin_offsets[f + 1] - off;
      Check(n_cats < static_cast<int32_t>(kRangerMissingBin), "too many categories");
      for (int32_t k = 0; k < n_cats; ++k) {
        const double v = m.bin_bounds[static_cast<size_t>(off + k)];
        Check(std::isfinite(v), "non-finite category bound");
        if (k > 0) Check(m.bin_bounds[static_cast<size_t>(off + k - 1)] < v, "unsorted category bounds");
      }
    }
  }
  Check(m.importance_raw.size() == p && m.importance_normalized.size() == p, "bad importances");
  Check(m.local_importance.empty() || m.local_importance.size() == n * p, "bad local importances");
  Check(m.oob_predictions.size() == n * dim, "bad out-of-bag predictions");
  Check(m.inbag_counts.empty() || m.inbag_counts.size() == n * m.trees.size(), "bad in-bag counts");
  for (const RangerTree& t : m.trees) {
    const size_t nn = t.left_child.size();
    Check(nn > 0 && t.right_child.size() == nn && t.split_feature.size() == nn && t.split_threshold.size() == nn &&
              t.split_bin.size() == nn && t.default_left.size() == nn && t.is_cat_split.size() == nn &&
              t.cat_mask_offset.size() == nn && t.leaf_count.size() == nn && t.node_values.size() == nn * dim,
          "bad tree arrays");
    for (size_t i = 0; i < nn; ++i) {
      if (t.left_child[i] < 0) continue;
      const auto valid_child = [&](int32_t c) { return c > static_cast<int32_t>(i) && static_cast<size_t>(c) < nn; };
      Check(valid_child(t.left_child[i]) && valid_child(t.right_child[i]), "bad child");
      Check(t.split_feature[i] >= 0 && t.split_feature[i] < m.n_features, "bad split feature");
      if (t.is_cat_split[i] != 0u) {
        Check(m.is_categorical[static_cast<size_t>(t.split_feature[i])] != 0u, "categorical split on numeric feature");
        Check(t.cat_mask_offset[i] >= 0 && static_cast<size_t>(t.cat_mask_offset[i]) + 4 <= t.cat_bitsets.size(),
              "bad category set");
      } else if (m.is_categorical[static_cast<size_t>(t.split_feature[i])] != 0u) {
        const size_t f = static_cast<size_t>(t.split_feature[i]);
        const int32_t off = m.bin_offsets[f];
        const int32_t n_cats = m.bin_offsets[f + 1] - off;
        Check(static_cast<int32_t>(t.split_bin[i]) < n_cats, "bad categorical split bin");
        Check(t.split_threshold[i] == m.bin_bounds[static_cast<size_t>(off + t.split_bin[i])],
              "categorical split threshold mismatch");
      }
    }
    if (m.params.quantreg != 0 && is_reg) {
      Check(t.leaf_y_offsets.size() == nn + 1 && t.leaf_y_offsets.front() == 0 &&
                static_cast<size_t>(t.leaf_y_offsets.back()) == t.leaf_y_vals.size() &&
                t.leaf_y_weights.size() == t.leaf_y_vals.size(),
            "bad quantile leaves");
      for (size_t i = 0; i < nn; ++i) Check(t.leaf_y_offsets[i] <= t.leaf_y_offsets[i + 1], "bad quantile leaves");
    }
  }
}

}  // namespace

size_t ComputeRangerForestSerializedBytes(const RangerForestModel& model) {
  SizeArchive a;
  VisitModel(&a, &model);
  return sizeof(kMagic) + sizeof(kVersion) + a.bytes;
}

void SerializeRangerForest(const RangerForestModel& model, std::string* out_bytes) {
  out_bytes->clear();
  out_bytes->reserve(ComputeRangerForestSerializedBytes(model));
  out_bytes->append(kMagic, sizeof(kMagic));
  WriteArchive a(out_bytes);
  a.Scalar(kVersion);
  VisitModel(&a, &model);
}

void DeserializeRangerForest(const char* buffer, size_t buffer_len, std::unique_ptr<RangerForestModel>* out_model) {
  if (buffer == nullptr || buffer_len < sizeof(kMagic) + sizeof(kVersion) ||
      std::memcmp(buffer, kMagic, sizeof(kMagic)) != 0) {
    Log::Fatal("Not a ranger forest buffer (expected the magic bytes FLRF).");
  }
  ReadArchive a(buffer + sizeof(kMagic), buffer_len - sizeof(kMagic));
  uint32_t version = 0;
  a.Scalar(version);
  if (version != kVersion) Log::Fatal("Unsupported ranger forest format version %u.", version);
  auto model = std::make_unique<RangerForestModel>();
  VisitModel(&a, model.get());
  if (a.left() != 0) Log::Fatal("Ranger forest buffer has %zu trailing bytes.", a.left());
  Validate(*model);
  *out_model = std::move(model);
}

}  // namespace Falcata
