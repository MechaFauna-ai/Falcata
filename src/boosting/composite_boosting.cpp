/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "composite_boosting.hpp"

#include <Falcata/prediction_early_stop.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/file_io.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cerrno>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "falb.h"
#include "signed_magnitude.hpp"

namespace Falcata {

namespace {

bool ParseStrictDouble(const std::string& s, double* out) {
  if (s.empty()) return false;
  char* endp = nullptr;
  errno = 0;
  const double v = std::strtod(s.c_str(), &endp);
  if (endp == s.c_str() || *endp != '\0' || errno == ERANGE) {
    return false;
  }
  *out = v;
  return true;
}

bool ParseStrictInt32(const std::string& s, int32_t* out) {
  if (s.empty()) return false;
  char* endp = nullptr;
  errno = 0;
  const long long v = std::strtoll(s.c_str(), &endp, 10);  // NOLINT(runtime/int)
  if (endp == s.c_str() || *endp != '\0' || errno == ERANGE ||
      v < std::numeric_limits<int32_t>::min() || v > std::numeric_limits<int32_t>::max()) {
    return false;
  }
  *out = static_cast<int32_t>(v);
  return true;
}

bool ParseStrictUint64(const std::string& s, uint64_t* out) {
  if (s.empty() || s[0] == '-') return false;
  char* endp = nullptr;
  errno = 0;
  const unsigned long long v = std::strtoull(s.c_str(), &endp, 10);  // NOLINT(runtime/int)
  if (endp == s.c_str() || *endp != '\0' || errno == ERANGE) {
    return false;
  }
  *out = static_cast<uint64_t>(v);
  return true;
}

std::string NormalizeObjectiveString(const std::string& raw, int num_class) {
  if (raw.empty()) {
    return raw;
  }
  for (char c : raw) {
    if (c == '\n' || c == '\r' || c == '\0') {
      Log::Fatal("CompositeBoosting: objective string must not contain control characters");
    }
  }
  auto toks = Common::Split(raw.c_str(), ' ');
  if (toks.empty()) {
    return raw;
  }
  const std::string& head = toks[0];
  std::string mapped = head;
  if (head == "l2" || head == "mean_squared_error" || head == "mse" || head == "l2_root" ||
      head == "rmse" || head == "regression_l2") {
    mapped = "regression";
  } else if (head == "l1" || head == "mean_absolute_error" || head == "mae") {
    mapped = "regression_l1";
  } else if (head == "binary_logloss") {
    mapped = "binary";
  } else if (head == "softmax") {
    mapped = "multiclass";
  } else if (head == "ovr" || head == "ova" || head == "one_vs_all" || head == "multiclassova") {
    mapped = "multiclassova";
  } else if (head == "xentropy" || head == "cross_entropy") {
    mapped = "cross_entropy";
  } else if (head == "xentlambda" || head == "cross_entropy_lambda") {
    mapped = "cross_entropy_lambda";
  }
  bool has_sigmoid = false;
  bool has_num_class = false;
  std::string out = mapped;
  for (size_t i = 1; i < toks.size(); ++i) {
    const std::string& tk = toks[i];
    if (tk.find('=') != std::string::npos) {
      Log::Fatal("CompositeBoosting: invalid objective parameter token '%s' (use 'key:value' syntax)", tk.c_str());
    }
    if (tk.rfind("sigmoid:", 0) == 0) {
      double sig = 0.0;
      if (!ParseStrictDouble(tk.substr(8), &sig) || !std::isfinite(sig) || !(sig > 0.0)) {
        Log::Fatal("CompositeBoosting: invalid sigmoid value in objective '%s'", raw.c_str());
      }
      has_sigmoid = true;
    } else if (tk.rfind("num_class:", 0) == 0) {
      int32_t nc = 0;
      if (!ParseStrictInt32(tk.substr(10), &nc) || nc <= 0) {
        Log::Fatal("CompositeBoosting: invalid num_class value in objective '%s'", raw.c_str());
      }
      has_num_class = true;
    }
    out += ' ';
    out += tk;
  }
  if ((mapped == "binary" || mapped == "multiclassova") && !has_sigmoid) {
    out += " sigmoid:1";
  }
  if ((mapped == "multiclass" || mapped == "multiclassova") && !has_num_class && num_class > 1) {
    out += " num_class:" + std::to_string(num_class);
  }
  return out;
}

std::unique_ptr<GBDT> CloneGBDT(const GBDT* src) {
  if (src == nullptr) {
    return nullptr;
  }
  std::unique_ptr<Boosting> cloned = src->Clone(0, -1);
  GBDT* raw_ptr = dynamic_cast<GBDT*>(cloned.get());
  CHECK_NOTNULL(raw_ptr);
  cloned.release();
  return std::unique_ptr<GBDT>(raw_ptr);
}

std::vector<std::string> ExtractRawFeatureNames(const GBDT* ref, int num_raw_features) {
  std::vector<std::string> names;
  names.reserve(static_cast<size_t>(std::max(0, num_raw_features)));
  if (ref != nullptr) {
    const auto all_names = ref->FeatureNames();
    const int n_copy = std::min<int>(num_raw_features, static_cast<int>(all_names.size()));
    for (int i = 0; i < n_copy; ++i) {
      names.push_back(all_names[static_cast<size_t>(i)]);
    }
  }
  while (static_cast<int>(names.size()) < num_raw_features) {
    names.push_back("Column_" + std::to_string(names.size()));
  }
  return names;
}

std::string EscapeJsonComposite(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (char c : s) {
    if (c == '\\') {
      out.append("\\\\");
    } else if (c == '"') {
      out.append("\\\"");
    } else if (c == '\n') {
      out.append("\\n");
    } else {
      out.push_back(c);
    }
  }
  return out;
}

std::string Base64Encode(const uint8_t* data, size_t len) {
  static constexpr char kTable[65] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((len + 2) / 3) * 4);
  size_t i = 0;
  while (i + 3 <= len) {
    const uint32_t v = (static_cast<uint32_t>(data[i]) << 16) |
                       (static_cast<uint32_t>(data[i + 1]) << 8) |
                       static_cast<uint32_t>(data[i + 2]);
    out.push_back(kTable[(v >> 18) & 0x3Fu]);
    out.push_back(kTable[(v >> 12) & 0x3Fu]);
    out.push_back(kTable[(v >> 6) & 0x3Fu]);
    out.push_back(kTable[v & 0x3Fu]);
    i += 3;
  }
  const size_t rem = len - i;
  if (rem == 1) {
    const uint32_t v = static_cast<uint32_t>(data[i]) << 16;
    out.push_back(kTable[(v >> 18) & 0x3Fu]);
    out.push_back(kTable[(v >> 12) & 0x3Fu]);
    out.push_back('=');
    out.push_back('=');
  } else if (rem == 2) {
    const uint32_t v = (static_cast<uint32_t>(data[i]) << 16) |
                       (static_cast<uint32_t>(data[i + 1]) << 8);
    out.push_back(kTable[(v >> 18) & 0x3Fu]);
    out.push_back(kTable[(v >> 12) & 0x3Fu]);
    out.push_back(kTable[(v >> 6) & 0x3Fu]);
    out.push_back('=');
  }
  return out;
}

bool Base64Decode(const char* data, size_t len, std::vector<uint8_t>* out) {
  out->clear();
  if (len == 0) return true;
  if ((len & 3u) != 0) return false;
  auto dec_char = [](unsigned char c) -> int {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return 26 + (c - 'a');
    if (c >= '0' && c <= '9') return 52 + (c - '0');
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
  };
  out->reserve((len / 4) * 3);
  for (size_t i = 0; i < len; i += 4) {
    const bool is_last = (i + 4 == len);
    const unsigned char c0 = static_cast<unsigned char>(data[i]);
    const unsigned char c1 = static_cast<unsigned char>(data[i + 1]);
    const unsigned char c2 = static_cast<unsigned char>(data[i + 2]);
    const unsigned char c3 = static_cast<unsigned char>(data[i + 3]);
    const int v0 = dec_char(c0);
    const int v1 = dec_char(c1);
    if (v0 < 0 || v1 < 0) return false;
    if (c2 == '=' && c3 == '=') {
      if (!is_last || (v1 & 0x0F) != 0) return false;
      out->push_back(static_cast<uint8_t>((v0 << 2) | (v1 >> 4)));
    } else if (c3 == '=') {
      const int v2 = dec_char(c2);
      if (!is_last || v2 < 0 || (v2 & 0x03) != 0) return false;
      out->push_back(static_cast<uint8_t>((v0 << 2) | (v1 >> 4)));
      out->push_back(static_cast<uint8_t>(((v1 & 0x0F) << 4) | (v2 >> 2)));
    } else {
      const int v2 = dec_char(c2);
      const int v3 = dec_char(c3);
      if (v2 < 0 || v3 < 0) return false;
      out->push_back(static_cast<uint8_t>((v0 << 2) | (v1 >> 4)));
      out->push_back(static_cast<uint8_t>(((v1 & 0x0F) << 4) | (v2 >> 2)));
      out->push_back(static_cast<uint8_t>(((v2 & 0x03) << 6) | v3));
    }
  }
  return true;
}

}  // namespace

constexpr char CompositeBoosting::kBinaryMagic[4];
constexpr uint32_t CompositeBoosting::kBinaryVersionV1;
constexpr uint32_t CompositeBoosting::kBinaryVersion;
constexpr uint32_t CompositeBoosting::kBinaryVersionV3;

void CompositeBoosting::ResetAllFields() {
  contrib_ready_.store(false);
  contrib_terms_.clear();
  kind_ = CompositeKind::kAdditiveResidual;
  num_raw_features_ = 0;
  num_class_ = 1;
  feature_names_.clear();
  objective_str_.clear();
  loaded_parameter_.clear();
  objective_function_.reset();
  primary_.reset();
  secondary_.reset();
  has_clip_bounds_ = false;
  clip_lo_ = 0.0;
  clip_hi_ = 0.0;
  linear_weight_ = 1.0;
  fallback_intercept_ = 0.0;
  sig_scale_ = 1.0;
  l2_intercept_ = 0.0;
  l2_weights_.clear();
  l2_top_col_indices_.clear();
  log1p_terms_.clear();
  rff_term_.reset();
  neural_terms_.clear();
  signed_terms_.clear();
  hybrid_scalar_intercept_ = 0.0;
  hybrid_class_intercepts_.clear();
  temperature_ = 1.0;
}

const GBDT* CompositeBoosting::SchemaReference() const {
  if (primary_ != nullptr) return primary_.get();
  if (secondary_ != nullptr) return secondary_.get();
  if (!log1p_terms_.empty()) return log1p_terms_[0].booster.get();
  if (!signed_terms_.empty()) return signed_terms_[0].size.get();
  return nullptr;
}

std::string CompositeBoosting::EmbeddedDeviceParam() const {
  std::vector<const GBDT*> members{primary_.get(), secondary_.get()};
  for (const auto& term : log1p_terms_) members.push_back(term.booster.get());
  for (const auto& term : signed_terms_) {
    members.push_back(term.size.get());
    members.push_back(term.direction.get());
  }
  bool any_cuda = false;
  for (const GBDT* member : members) {
    if (member == nullptr) continue;
    const std::string params = member->GetLoadedParam();
    if (params.find("\"device_type\": \"metal\"") != std::string::npos) return "{\"device_type\": \"metal\"}";
    any_cuda |= params.find("\"device_type\": \"cuda\"") != std::string::npos;
  }
  return any_cuda ? "{\"device_type\": \"cuda\"}" : "{}";
}

void CompositeBoosting::InitObjectiveFromString() {
  objective_function_.reset();
  if (objective_str_.empty()) {
    return;
  }
  const std::string normalized = NormalizeObjectiveString(objective_str_, num_class_);
  objective_function_.reset(ObjectiveFunction::CreateObjectiveFunction(normalized));
  if (objective_function_ != nullptr && objective_function_->NumPredictOneRow() != num_class_) {
    Log::Fatal("CompositeBoosting: objective '%s' predicts %d outputs, expected num_class=%d",
               objective_str_.c_str(), objective_function_->NumPredictOneRow(), num_class_);
  }
}

void CompositeBoosting::ValidateState() const {
  if (num_raw_features_ <= 0 || num_raw_features_ > kMaxRawFeatures) {
    Log::Fatal("CompositeBoosting: num_raw_features (%d) must lie in [1, %d]",
               num_raw_features_, kMaxRawFeatures);
  }
  if (num_class_ <= 0) {
    Log::Fatal("CompositeBoosting: num_class (%d) must be > 0", num_class_);
  }
  if (kind_ == CompositeKind::kAdditiveResidual) {
    if (secondary_ == nullptr) {
      Log::Fatal("CompositeBoosting: secondary booster must be non-null");
    }
    if (!std::isfinite(fallback_intercept_)) {
      Log::Fatal("CompositeBoosting: fallback_intercept must be finite");
    }
    if (has_clip_bounds_) {
      if (!std::isfinite(clip_lo_) || !std::isfinite(clip_hi_) || clip_lo_ > clip_hi_) {
        Log::Fatal("CompositeBoosting: invalid clip bounds [%g, %g]", clip_lo_, clip_hi_);
      }
    }
    if (secondary_->ExpectedInputNumFeatures() != num_raw_features_) {
      Log::Fatal("CompositeBoosting (additive): secondary expects %d raw features, got %d",
                 secondary_->ExpectedInputNumFeatures(), num_raw_features_);
    }
    if (secondary_->NumberOfClasses() != num_class_ ||
        secondary_->NumModelPerIteration() != num_class_ ||
        secondary_->LeafValueDim() != 1) {
      Log::Fatal("CompositeBoosting (additive): secondary output layout mismatch (num_class=%d, tpi=%d, leaf_dim=%d)",
                 secondary_->NumberOfClasses(), secondary_->NumModelPerIteration(), secondary_->LeafValueDim());
    }
    if (primary_ != nullptr) {
      if (primary_->ExpectedInputNumFeatures() != num_raw_features_) {
        Log::Fatal("CompositeBoosting (additive): primary expects %d raw features, got %d",
                   primary_->ExpectedInputNumFeatures(), num_raw_features_);
      }
      if (primary_->NumberOfClasses() != num_class_ ||
          primary_->NumModelPerIteration() != num_class_ ||
          primary_->LeafValueDim() != 1) {
        Log::Fatal("CompositeBoosting (additive): primary output layout mismatch (num_class=%d, tpi=%d, leaf_dim=%d)",
                   primary_->NumberOfClasses(), primary_->NumModelPerIteration(), primary_->LeafValueDim());
      }
    }
  } else if (kind_ == CompositeKind::kL2ResidualStack) {
    if (secondary_ == nullptr) {
      Log::Fatal("CompositeBoosting: secondary booster must be non-null");
    }
    if (primary_ == nullptr) {
      Log::Fatal("CompositeBoosting (l2_stack): primary L1 strided booster must be non-null");
    }
    if (num_class_ != 1) {
      Log::Fatal("CompositeBoosting (l2_stack): only single-output (num_class=1) is supported, got %d", num_class_);
    }
    if (!std::isfinite(sig_scale_) || !(sig_scale_ > 0.0)) {
      Log::Fatal("CompositeBoosting (l2_stack): sig_scale (%g) must be finite and > 0", sig_scale_);
    }
    if (!std::isfinite(l2_intercept_)) {
      Log::Fatal("CompositeBoosting (l2_stack): l2_intercept must be finite");
    }
    const int k_fam = static_cast<int>(l2_weights_.size());
    if (k_fam <= 0) {
      Log::Fatal("CompositeBoosting (l2_stack): l2_weights must be non-empty");
    }
    for (int j = 0; j < k_fam; ++j) {
      if (!std::isfinite(l2_weights_[static_cast<size_t>(j)])) {
        Log::Fatal("CompositeBoosting (l2_stack): l2_weights[%d] must be finite", j);
      }
    }
    if (primary_->NumberOfClasses() != k_fam || primary_->NumModelPerIteration() != k_fam) {
      Log::Fatal("CompositeBoosting (l2_stack): L1 strided booster outputs %d margins/row, expected %d (len(weights))",
                 primary_->NumberOfClasses(), k_fam);
    }
    if (primary_->ExpectedInputNumFeatures() != num_raw_features_) {
      Log::Fatal("CompositeBoosting (l2_stack): L1 strided booster expects %d raw features, got %d",
                 primary_->ExpectedInputNumFeatures(), num_raw_features_);
    }
    for (size_t i = 0; i < l2_top_col_indices_.size(); ++i) {
      const int32_t c = l2_top_col_indices_[i];
      if (c < 0 || c >= num_raw_features_) {
        Log::Fatal("CompositeBoosting (l2_stack): top_col_indices[%zu]=%d out of range [0, %d)",
                   i, c, num_raw_features_);
      }
    }
    if (secondary_->NumberOfClasses() != 1 || secondary_->NumModelPerIteration() != 1 ||
        secondary_->LeafValueDim() != 1) {
      Log::Fatal("CompositeBoosting (l2_stack): L2 residual booster must be scalar single-output");
    }
    const int expected_l2_cols = 5 + k_fam + static_cast<int>(l2_top_col_indices_.size());
    if (secondary_->ExpectedInputNumFeatures() != expected_l2_cols) {
      Log::Fatal("CompositeBoosting (l2_stack): L2 residual booster expects %d features, expected 5 + %d + %zu = %d",
                 secondary_->ExpectedInputNumFeatures(), k_fam, l2_top_col_indices_.size(), expected_l2_cols);
    }
  } else if (kind_ == CompositeKind::kHybridAdditive) {
    if (num_class_ <= 0 || num_class_ > 64) {
      Log::Fatal("CompositeBoosting (hybrid): num_class (%d) must lie in [1, 64]", num_class_);
    }
    if (objective_str_.size() > 4096) {
      Log::Fatal("CompositeBoosting (hybrid): objective string length (%zu) exceeds limit (4096)",
                 objective_str_.size());
    }
    for (size_t i = 0; i < feature_names_.size(); ++i) {
      if (feature_names_[i].size() > 4096) {
        Log::Fatal("CompositeBoosting (hybrid): feature_names[%zu] length (%zu) exceeds limit (4096)",
                   i, feature_names_[i].size());
      }
    }
    if (!std::isfinite(hybrid_scalar_intercept_)) {
      Log::Fatal("CompositeBoosting (hybrid): scalar_intercept must be finite");
    }
    if (!std::isfinite(linear_weight_)) {
      Log::Fatal("CompositeBoosting (hybrid): linear_weight must be finite");
    }
    if (!std::isfinite(temperature_) || !(temperature_ > 0.0)) {
      Log::Fatal("CompositeBoosting (hybrid): temperature (%g) must be finite and > 0", temperature_);
    }
    if (has_clip_bounds_) {
      if (!std::isfinite(clip_lo_) || !std::isfinite(clip_hi_) || clip_lo_ > clip_hi_) {
        Log::Fatal("CompositeBoosting (hybrid): invalid linear clip bounds [%g, %g]", clip_lo_, clip_hi_);
      }
    }
    if (!hybrid_class_intercepts_.empty()) {
      if (static_cast<int>(hybrid_class_intercepts_.size()) != num_class_) {
        Log::Fatal("CompositeBoosting (hybrid): class_intercepts length (%zu) must be 0 or num_class (%d)",
                   hybrid_class_intercepts_.size(), num_class_);
      }
      for (size_t c = 0; c < hybrid_class_intercepts_.size(); ++c) {
        if (!std::isfinite(hybrid_class_intercepts_[c])) {
          Log::Fatal("CompositeBoosting (hybrid): non-finite class_intercepts[%zu]", c);
        }
      }
    }
    auto check_gbdt = [&](const GBDT* g, int expected_classes, const char* role) {
      if (g->ExpectedInputNumFeatures() != num_raw_features_) {
        Log::Fatal("CompositeBoosting (hybrid): %s expects %d raw features, got %d",
                   role, g->ExpectedInputNumFeatures(), num_raw_features_);
      }
      if (g->NumberOfClasses() != expected_classes ||
          g->NumModelPerIteration() != expected_classes ||
          g->LeafValueDim() != 1) {
        Log::Fatal("CompositeBoosting (hybrid): %s output layout mismatch (num_class=%d, tpi=%d, leaf_dim=%d, expected=%d)",
                   role, g->NumberOfClasses(), g->NumModelPerIteration(), g->LeafValueDim(), expected_classes);
      }
    };
    if (primary_ != nullptr) {
      check_gbdt(primary_.get(), num_class_, "primary");
    }
    if (secondary_ != nullptr) {
      check_gbdt(secondary_.get(), num_class_, "linear");
    }
    if (log1p_terms_.size() > kMaxHybridTerms) {
      Log::Fatal("CompositeBoosting (hybrid): too many log1p terms (%zu > %u)",
                 log1p_terms_.size(), kMaxHybridTerms);
    }
    if (!log1p_terms_.empty() && num_class_ != 1) {
      Log::Fatal("CompositeBoosting (hybrid): log1p terms are only supported for scalar num_class=1, got %d",
                 num_class_);
    }
    for (size_t i = 0; i < log1p_terms_.size(); ++i) {
      const auto& t = log1p_terms_[i];
      if (t.booster == nullptr) {
        Log::Fatal("CompositeBoosting (hybrid): log1p_terms[%zu].booster must be non-null", i);
      }
      check_gbdt(t.booster.get(), 1, "log1p");
      if (!std::isfinite(t.weight) || !std::isfinite(t.smearing) || !(t.smearing > 0.0) ||
          !std::isfinite(t.z_lo) || !std::isfinite(t.z_hi) || t.z_lo > t.z_hi) {
        Log::Fatal("CompositeBoosting (hybrid): invalid log1p_terms[%zu] parameters (w=%g, smear=%g, z=[%g, %g])",
                   i, t.weight, t.smearing, t.z_lo, t.z_hi);
      }
    }
    if (signed_terms_.size() > kMaxHybridTerms) {
      Log::Fatal("CompositeBoosting (hybrid): too many signed magnitude terms (%zu > %u)", signed_terms_.size(),
                 kMaxHybridTerms);
    }
    if (!signed_terms_.empty() && num_class_ != 1) {
      Log::Fatal("CompositeBoosting (hybrid): signed magnitude terms need num_class=1, got %d", num_class_);
    }
    for (size_t i = 0; i < signed_terms_.size(); ++i) {
      const auto& t = signed_terms_[i];
      if (t.size == nullptr || t.direction == nullptr) {
        Log::Fatal("CompositeBoosting (hybrid): signed magnitude term %zu needs a size and a direction model", i);
      }
      const int pairs = t.size->NumberOfClasses();
      check_gbdt(t.size.get(), pairs, "signed magnitude size model");
      check_gbdt(t.direction.get(), pairs, "signed magnitude direction model");
      if (!std::isfinite(t.weight) || !std::isfinite(t.magnitude_cap) || t.magnitude_cap < 0.0) {
        Log::Fatal("CompositeBoosting (hybrid): invalid signed magnitude term %zu (weight=%g, magnitude_cap=%g)", i,
                   t.weight, t.magnitude_cap);
      }
    }
    if (rff_term_ != nullptr) {
      if (rff_term_->model == nullptr) {
        Log::Fatal("CompositeBoosting (hybrid): rff_term.model must be non-null");
      }
      rff_term_->model->Validate();
      if (!std::isfinite(rff_term_->weight)) {
        Log::Fatal("CompositeBoosting (hybrid): rff_term.weight must be finite");
      }
      if (rff_term_->model->num_classes != num_class_) {
        Log::Fatal("CompositeBoosting (hybrid): rff_term num_classes (%d) != composite num_class (%d)",
                   rff_term_->model->num_classes, num_class_);
      }
      if (static_cast<int32_t>(rff_term_->col_indices.size()) != rff_term_->model->n_cols) {
        Log::Fatal("CompositeBoosting (hybrid): rff_term col_indices size (%zu) != model n_cols (%d)",
                   rff_term_->col_indices.size(), rff_term_->model->n_cols);
      }
      for (size_t j = 0; j < rff_term_->col_indices.size(); ++j) {
        const int32_t c = rff_term_->col_indices[j];
        if (c < 0 || c >= num_raw_features_) {
          Log::Fatal("CompositeBoosting (hybrid): rff_term col_indices[%zu]=%d out of range [0, %d)",
                     j, c, num_raw_features_);
        }
      }
    }
    if (neural_terms_.size() > kMaxHybridTerms) {
      Log::Fatal("CompositeBoosting (hybrid): too many neural terms (%zu > %u)",
                 neural_terms_.size(), kMaxHybridTerms);
    }
    for (size_t i = 0; i < neural_terms_.size(); ++i) {
      const auto& nt = neural_terms_[i];
      if (nt.model == nullptr) {
        Log::Fatal("CompositeBoosting (hybrid): neural_terms[%zu].model must be non-null", i);
      }
      nt.model->Validate();
      if (!std::isfinite(nt.weight)) {
        Log::Fatal("CompositeBoosting (hybrid): neural_terms[%zu].weight must be finite", i);
      }
      if (nt.model->num_classes != num_class_) {
        Log::Fatal("CompositeBoosting (hybrid): neural_terms[%zu] num_classes (%d) != composite num_class (%d)",
                   i, nt.model->num_classes, num_class_);
      }
      if (static_cast<int32_t>(nt.num_col_indices.size()) != nt.model->n_num) {
        Log::Fatal("CompositeBoosting (hybrid): neural_terms[%zu] num_col_indices (%zu) != model n_num (%d)",
                   i, nt.num_col_indices.size(), nt.model->n_num);
      }
      if (static_cast<int32_t>(nt.cat_col_indices.size()) != nt.model->n_cat) {
        Log::Fatal("CompositeBoosting (hybrid): neural_terms[%zu] cat_col_indices (%zu) != model n_cat (%d)",
                   i, nt.cat_col_indices.size(), nt.model->n_cat);
      }
      for (size_t j = 0; j < nt.num_col_indices.size(); ++j) {
        const int32_t c = nt.num_col_indices[j];
        if (c < 0 || c >= num_raw_features_) {
          Log::Fatal("CompositeBoosting (hybrid): neural_terms[%zu].num_col_indices[%zu]=%d out of range [0, %d)",
                     i, j, c, num_raw_features_);
        }
      }
      for (size_t j = 0; j < nt.cat_col_indices.size(); ++j) {
        const int32_t c = nt.cat_col_indices[j];
        if (c < 0 || c >= num_raw_features_) {
          Log::Fatal("CompositeBoosting (hybrid): neural_terms[%zu].cat_col_indices[%zu]=%d out of range [0, %d)",
                     i, j, c, num_raw_features_);
        }
      }
    }
  } else {
    Log::Fatal("CompositeBoosting: unknown CompositeKind %d", static_cast<int>(kind_));
  }
}

std::unique_ptr<CompositeBoosting> CompositeBoosting::CreateAdditive(
    const GBDT* primary,
    const GBDT* secondary,
    bool has_clip_bounds,
    double clip_lo,
    double clip_hi,
    double fallback_intercept,
    const std::string& objective_str) {
  CHECK_NOTNULL(secondary);
  std::unique_ptr<CompositeBoosting> comp(new CompositeBoosting());
  comp->kind_ = CompositeKind::kAdditiveResidual;
  comp->primary_ = CloneGBDT(primary);
  comp->secondary_ = CloneGBDT(secondary);
  comp->has_clip_bounds_ = has_clip_bounds;
  comp->clip_lo_ = has_clip_bounds ? clip_lo : 0.0;
  comp->clip_hi_ = has_clip_bounds ? clip_hi : 0.0;
  comp->fallback_intercept_ = fallback_intercept;
  const GBDT* schema_ref = (comp->primary_ != nullptr) ? comp->primary_.get() : comp->secondary_.get();
  comp->num_raw_features_ = schema_ref->ExpectedInputNumFeatures();
  comp->num_class_ = schema_ref->NumberOfClasses();
  comp->feature_names_ = ExtractRawFeatureNames(schema_ref, comp->num_raw_features_);
  if (!objective_str.empty()) {
    comp->objective_str_ = objective_str;
  } else if (comp->primary_ != nullptr && !comp->primary_->ObjectiveString().empty()) {
    comp->objective_str_ = comp->primary_->ObjectiveString();
  } else {
    comp->objective_str_ = comp->secondary_->ObjectiveString();
  }
  comp->InitObjectiveFromString();
  comp->ValidateState();
  return comp;
}

std::unique_ptr<CompositeBoosting> CompositeBoosting::CreateL2Stack(
    const GBDT* l1_strided,
    const GBDT* l2_residual,
    const std::vector<double>& weights,
    double intercept,
    double sig_scale,
    const std::vector<int32_t>& top_col_indices,
    const std::string& objective_str) {
  CHECK_NOTNULL(l1_strided);
  CHECK_NOTNULL(l2_residual);
  std::unique_ptr<CompositeBoosting> comp(new CompositeBoosting());
  comp->kind_ = CompositeKind::kL2ResidualStack;
  comp->primary_ = CloneGBDT(l1_strided);
  comp->secondary_ = CloneGBDT(l2_residual);
  comp->l2_weights_ = weights;
  comp->l2_intercept_ = intercept;
  comp->sig_scale_ = sig_scale;
  comp->l2_top_col_indices_ = top_col_indices;
  comp->num_raw_features_ = comp->primary_->ExpectedInputNumFeatures();
  comp->num_class_ = 1;
  comp->feature_names_ = ExtractRawFeatureNames(comp->primary_.get(), comp->num_raw_features_);
  if (!objective_str.empty()) {
    comp->objective_str_ = objective_str;
  } else {
    comp->objective_str_ = comp->secondary_->ObjectiveString();
  }
  comp->InitObjectiveFromString();
  comp->ValidateState();
  return comp;
}

std::unique_ptr<CompositeBoosting> CompositeBoosting::CreateHybrid(
    int32_t num_raw_features,
    const GBDT* primary,
    const GBDT* linear,
    double linear_weight,
    bool has_linear_clip,
    double linear_clip_lo,
    double linear_clip_hi,
    const std::vector<HybridLog1pSpec>& log1p_specs,
    const HybridRFFSpec* rff_spec,
    const std::vector<HybridNeuralSpec>& neural_specs,
    double scalar_intercept,
    const std::vector<double>& class_intercepts,
    double temperature,
    bool is_binary,
    int32_t num_classes,
    const std::string& objective_str,
    const std::vector<std::string>& feature_names) {
  if (is_binary && num_classes != 1) {
    Log::Fatal("CompositeBoosting::CreateHybrid: is_binary=true requires num_classes=1, got %d", num_classes);
  }
  if (num_classes <= 0 || num_classes > 64) {
    Log::Fatal("CompositeBoosting::CreateHybrid: num_classes (%d) must lie in [1, 64]", num_classes);
  }
  std::unique_ptr<CompositeBoosting> comp(new CompositeBoosting());
  comp->kind_ = CompositeKind::kHybridAdditive;
  comp->num_class_ = num_classes;
  comp->primary_ = CloneGBDT(primary);
  comp->secondary_ = CloneGBDT(linear);
  comp->linear_weight_ = linear_weight;
  comp->has_clip_bounds_ = (comp->secondary_ != nullptr) && has_linear_clip;
  comp->clip_lo_ = comp->has_clip_bounds_ ? linear_clip_lo : 0.0;
  comp->clip_hi_ = comp->has_clip_bounds_ ? linear_clip_hi : 0.0;
  comp->hybrid_scalar_intercept_ = scalar_intercept;
  comp->hybrid_class_intercepts_ = class_intercepts;
  comp->temperature_ = temperature;

  comp->log1p_terms_.reserve(log1p_specs.size());
  for (const auto& sp : log1p_specs) {
    CHECK_NOTNULL(sp.booster);
    HybridLog1pTerm term;
    term.booster = CloneGBDT(sp.booster);
    term.weight = sp.weight;
    term.smearing = sp.smearing;
    term.z_lo = sp.z_lo;
    term.z_hi = sp.z_hi;
    comp->log1p_terms_.push_back(std::move(term));
  }

  const GBDT* schema_ref = comp->primary_.get();
  if (schema_ref == nullptr) schema_ref = comp->secondary_.get();
  if (schema_ref == nullptr && !comp->log1p_terms_.empty()) schema_ref = comp->log1p_terms_[0].booster.get();

  if (num_raw_features > 0) {
    comp->num_raw_features_ = num_raw_features;
  } else if (schema_ref != nullptr) {
    comp->num_raw_features_ = schema_ref->ExpectedInputNumFeatures();
  } else {
    Log::Fatal("CompositeBoosting::CreateHybrid: num_raw_features must be > 0 when no GBDT submodel is provided");
  }

  if (rff_spec != nullptr && rff_spec->model != nullptr) {
    auto rt = std::make_unique<HybridRFFTerm>();
    rt->model = std::make_unique<RFFKernelModelData>(*rff_spec->model);
    rt->weight = rff_spec->weight;
    if (!rff_spec->col_indices.empty()) {
      rt->col_indices = rff_spec->col_indices;
    } else if (!rt->model->col_indices.empty()) {
      rt->col_indices = rt->model->col_indices;
    } else if (rt->model->n_cols == comp->num_raw_features_) {
      rt->col_indices.resize(static_cast<size_t>(rt->model->n_cols));
      for (int32_t j = 0; j < rt->model->n_cols; ++j) rt->col_indices[static_cast<size_t>(j)] = j;
    }
    comp->rff_term_ = std::move(rt);
  }

  std::unordered_map<int32_t, int32_t> neural_group_counts;
  for (const auto& sp : neural_specs) {
    if (sp.group_id >= 0) {
      ++neural_group_counts[sp.group_id];
    }
  }
  comp->neural_terms_.reserve(neural_specs.size());
  for (const auto& sp : neural_specs) {
    CHECK_NOTNULL(sp.model);
    HybridNeuralTerm nt;
    nt.model = std::make_unique<NeuralTabularModelData>(*sp.model);
    nt.num_col_indices = sp.num_col_indices;
    nt.cat_col_indices = sp.cat_col_indices;
    nt.weight = (sp.group_id >= 0)
                    ? (sp.weight / static_cast<double>(neural_group_counts[sp.group_id]))
                    : sp.weight;
    comp->neural_terms_.push_back(std::move(nt));
  }

  if (!feature_names.empty() && static_cast<int>(feature_names.size()) == comp->num_raw_features_) {
    comp->feature_names_ = feature_names;
  } else {
    comp->feature_names_ = ExtractRawFeatureNames(schema_ref, comp->num_raw_features_);
  }

  if (!objective_str.empty()) {
    comp->objective_str_ = objective_str;
  } else if (num_classes > 1) {
    comp->objective_str_ = "multiclass num_class:" + std::to_string(num_classes);
  } else if (is_binary) {
    comp->objective_str_ = "binary sigmoid:1";
  } else {
    comp->objective_str_ = "regression";
  }

  comp->ValidateState();
  comp->InitObjectiveFromString();
  return comp;
}

namespace {
/*! \brief writes the row a submodel's trees read: raw columns -> embedded pools -> post-pool kZeroThreshold sanitize */
void AugmentRawRow(const GBDT& sub, const double* src, int num_raw_features, int aug_width, double* dst,
                   bool force_sanitize = false) {
  const EmbeddedCatCTRPool* ctr = sub.GetCatCTRPool();
  const EmbeddedFeaturePool* fp = sub.GetFeaturePool();
  const EmbeddedObliquePool* ob = sub.GetObliquePool();
  const bool need_san = force_sanitize || sub.NeedsZeroThresholdSanitize();
  std::memcpy(dst, src, static_cast<size_t>(num_raw_features) * sizeof(double));
  if (aug_width > num_raw_features) {
    std::memset(dst + num_raw_features, 0, static_cast<size_t>(aug_width - num_raw_features) * sizeof(double));
  }
  if (ctr != nullptr) {
    ctr->ComputeCTRRow(dst, dst + ctr->num_raw_features);
  }
  if (fp != nullptr) {
    fp->ComputeFeaturesRow(dst, dst + fp->num_input_features);
  }
  if (ob != nullptr) {
    ob->ComputeProjectionsRow(dst, dst + ob->num_raw_features);
  }
  if (need_san) {
    for (int j = 0; j < aug_width; ++j) {
      const double v = dst[j];
      if (v != 0.0 && std::fabs(v) <= kZeroThreshold) {
        dst[j] = 0.0;
      }
    }
  }
}

bool AveragesTrees(const GBDT& model) {
  return model.DescribeOutputConversion(model.ResolvePredictRange(0, -1, false)).average_divisor > 1;
}

/*! \brief Refuse heads whose raw score is not the magnitude, or not the log-odds of a positive sign. */
void CheckSignedMagnitudeHeads(const GBDT& size, const GBDT& direction) {
  for (const GBDT* head : {&size, &direction}) {
    if (AveragesTrees(*head)) {
      Log::Fatal("Signed magnitude heads that average their trees (boosting=rf) must be merged first");
    }
  }
  const auto size_out = size.DescribeOutputConversion(size.ResolvePredictRange(0, -1, false));
  if (size_out.kind != Boosting::OutputConversion::kNone) {
    Log::Fatal("The size model of a signed magnitude term needs an identity output, got objective '%s'",
               size.ObjectiveString().c_str());
  }
  for (const std::string& member : size.StridedMemberObjectives()) {
    const std::string name = member.substr(0, member.find(' '));
    static const std::unordered_set<std::string> kNotIdentity{"binary", "cross_entropy", "cross_entropy_lambda",
                                                              "multiclass", "multiclassova", "poisson", "gamma",
                                                              "tweedie", "negative_binomial"};
    if (kNotIdentity.count(name) > 0 || member.find("sqrt") != std::string::npos) {
      Log::Fatal("The size model of a signed magnitude term needs an identity output, got a merge of objective '%s'",
                 member.c_str());
    }
  }
  // strided merges carry several log-odds and no objective
  const std::string objective = direction.ObjectiveString();
  const auto direction_out = direction.DescribeOutputConversion(direction.ResolvePredictRange(0, -1, false));
  const bool is_logit = direction_out.kind == Boosting::OutputConversion::kSigmoid && direction_out.param == 1.0;
  if (!is_logit && !objective.empty()) {
    Log::Fatal("The direction model of a signed magnitude term needs objective=cross_entropy, got '%s'",
               objective.c_str());
  }
  for (const std::string& member : direction.StridedMemberObjectives()) {
    if (!member.empty() && member != "cross_entropy") {
      Log::Fatal("The direction model of a signed magnitude term needs objective=cross_entropy, got a merge of '%s'",
                 member.c_str());
    }
  }
}

}  // namespace

std::unique_ptr<CompositeBoosting> CompositeBoosting::CreateWithSignedMagnitude(
    const Boosting* base, const std::vector<HybridSignedMagnitudeSpec>& terms, double intercept) {
  if (terms.empty()) {
    Log::Fatal("A signed magnitude model needs at least one term");
  }
  std::unique_ptr<CompositeBoosting> comp;
  if (base != nullptr && base->IsComposite()) {
    const auto* hybrid = dynamic_cast<const CompositeBoosting*>(base);
    if (hybrid == nullptr || hybrid->kind_ != CompositeKind::kHybridAdditive) {
      Log::Fatal("Signed magnitude terms can only be added to a GBDT or a hybrid composite Booster");
    }
    std::unique_ptr<Boosting> copy = hybrid->Clone(0, -1);
    comp.reset(dynamic_cast<CompositeBoosting*>(copy.release()));
  } else {
    comp.reset(new CompositeBoosting());
    comp->kind_ = CompositeKind::kHybridAdditive;
    comp->objective_str_ = "regression";
    if (base != nullptr) {
      const auto* gbdt = dynamic_cast<const GBDT*>(base);
      if (gbdt == nullptr) {
        Log::Fatal("Signed magnitude terms can only be added to a GBDT or a hybrid composite Booster");
      }
      comp->primary_ = CloneGBDT(gbdt);
      if (!gbdt->ObjectiveString().empty()) comp->objective_str_ = gbdt->ObjectiveString();
      comp->num_class_ = gbdt->NumberOfClasses();
    }
  }
  CHECK_NOTNULL(comp.get());
  std::vector<const GBDT*> base_models = {comp->primary_.get(), comp->secondary_.get()};
  for (const auto& t : comp->log1p_terms_) base_models.push_back(t.booster.get());
  for (const GBDT* model : base_models) {
    // a composite adds up raw scores, which for such a model are the sum of its trees
    if (model != nullptr && AveragesTrees(*model)) {
      Log::Fatal("Signed magnitude terms cannot be added to a model that averages its trees (boosting=rf); merge it first");
    }
  }
  const bool base_has_names = comp->SchemaReference() != nullptr;
  comp->signed_terms_.reserve(comp->signed_terms_.size() + terms.size());
  for (const auto& sp : terms) {
    CHECK_NOTNULL(sp.size);
    CHECK_NOTNULL(sp.direction);
    CheckSignedMagnitudeHeads(*sp.size, *sp.direction);
    HybridSignedMagnitudeTerm term;
    term.size = CloneGBDT(sp.size);
    term.direction = CloneGBDT(sp.direction);
    term.weight = sp.weight;
    term.magnitude_cap = sp.magnitude_cap;
    comp->signed_terms_.push_back(std::move(term));
  }
  // a base may keep its intercept in either place, and prediction reads only one of them
  if (comp->hybrid_class_intercepts_.empty()) {
    comp->hybrid_scalar_intercept_ += intercept;
  } else {
    comp->hybrid_class_intercepts_[0] += intercept;
  }
  if (comp->num_raw_features_ <= 0) {
    comp->num_raw_features_ = comp->SchemaReference()->ExpectedInputNumFeatures();
    comp->feature_names_ = ExtractRawFeatureNames(comp->SchemaReference(), comp->num_raw_features_);
  } else if (!base_has_names) {
    comp->feature_names_ = ExtractRawFeatureNames(comp->SchemaReference(), comp->num_raw_features_);
  }
  comp->ValidateState();
  for (size_t i = 0; i < comp->signed_terms_.size(); ++i) {
    const auto& t = comp->signed_terms_[i];
    for (const GBDT* head : {t.size.get(), t.direction.get()}) {
      if (ExtractRawFeatureNames(head, comp->num_raw_features_) != comp->feature_names_) {
        Log::Fatal("Signed magnitude term %zu was trained on other feature names, or the same ones in another order", i);
      }
    }
  }
  if (comp->temperature_ != 1.0) {
    Log::Fatal("Signed magnitude terms need a model with temperature 1, got %g", comp->temperature_);
  }
  comp->InitObjectiveFromString();
  // the terms are in units of the target, so they can only be added to an output that is not transformed afterwards
  if (comp->objective_function_ != nullptr && comp->objective_function_->DescribeOutputTransform().kind !=
                                                  ObjectiveFunction::OutputTransformKind::kNone) {
    Log::Fatal("Signed magnitude terms need a model with an identity output, got objective '%s'",
               comp->objective_str_.c_str());
  }
  return comp;
}

void CompositeBoosting::EvalGBDTOnRawBatch(const GBDT& sub,
                                           const double* const* raw_rows,
                                           int num_rows,
                                           int num_raw_features,
                                           double* out_raw) {
  if (num_rows <= 0) {
    return;
  }
  const PredictRange full_range = sub.ResolvePredictRange(0, -1, false);
  static const PredictionEarlyStopInstance kNoEs =
      CreatePredictionEarlyStopInstance("none", PredictionEarlyStopConfig());
  const EmbeddedCatCTRPool* ctr = sub.GetCatCTRPool();
  const EmbeddedFeaturePool* fp = sub.GetFeaturePool();
  const EmbeddedObliquePool* ob = sub.GetObliquePool();
  const bool need_san = sub.NeedsZeroThresholdSanitize();
  if (ctr == nullptr && fp == nullptr && ob == nullptr && !need_san) {
    sub.PredictDenseBatchInRange(raw_rows, num_rows, out_raw, /*is_raw_score=*/true, &kNoEs, full_range);
    return;
  }
  const int aug_width = std::max(num_raw_features, sub.MaxFeatureIdx() + 1);
  thread_local std::vector<double> aug_buf;
  thread_local std::vector<const double*> aug_ptrs;
  aug_buf.resize(static_cast<size_t>(num_rows) * static_cast<size_t>(aug_width));
  aug_ptrs.resize(static_cast<size_t>(num_rows));
  for (int r = 0; r < num_rows; ++r) {
    double* dst = aug_buf.data() + static_cast<size_t>(r) * static_cast<size_t>(aug_width);
    AugmentRawRow(sub, raw_rows[r], num_raw_features, aug_width, dst);
    aug_ptrs[static_cast<size_t>(r)] = dst;
  }
  sub.PredictDenseBatchInRange(aug_ptrs.data(), num_rows, out_raw, /*is_raw_score=*/true, &kNoEs, full_range);
}

// ---- Unsupported training methods ----
void CompositeBoosting::Init(const Config*, const Dataset*, const ObjectiveFunction*,
                             const std::vector<const Metric*>&) {
  Log::Fatal("CompositeBoosting is a compiled inference-only model and cannot be trained with Init()");
}
void CompositeBoosting::MergeFrom(const Boosting*) {
  Log::Fatal("MergeFrom is not supported on CompositeBoosting");
}
void CompositeBoosting::ShuffleModels(int, int) {
  Log::Fatal("ShuffleModels is not supported on CompositeBoosting");
}
void CompositeBoosting::ResetTrainingData(const Dataset*, const ObjectiveFunction*,
                                          const std::vector<const Metric*>&) {
  Log::Fatal("ResetTrainingData is not supported on CompositeBoosting");
}
void CompositeBoosting::ResetConfig(const Config*) {
  Log::Fatal("ResetConfig is not supported on CompositeBoosting");
}
void CompositeBoosting::AddValidDataset(const Dataset*, const std::vector<const Metric*>&) {
  Log::Fatal("AddValidDataset is not supported on CompositeBoosting");
}
void CompositeBoosting::ResetValidMetrics(int, const std::vector<const Metric*>&) {
  Log::Fatal("ResetValidMetrics is not supported on CompositeBoosting");
}
void CompositeBoosting::Train(int, const std::string&) {
  Log::Fatal("Train is not supported on CompositeBoosting");
}
void CompositeBoosting::RefitTree(const int*, const size_t, const size_t) {
  Log::Fatal("RefitTree is not supported on CompositeBoosting");
}
bool CompositeBoosting::TrainOneIter(const score_t*, const score_t*) {
  Log::Fatal("TrainOneIter is not supported on CompositeBoosting");
  return true;
}
void CompositeBoosting::RollbackOneIter() {
  Log::Fatal("RollbackOneIter is not supported on CompositeBoosting");
}
void CompositeBoosting::RollbackToIteration(int) {
  Log::Fatal("RollbackToIteration is not supported on CompositeBoosting");
}
int CompositeBoosting::GetCurrentIteration() const {
  return 1;
}
std::vector<double> CompositeBoosting::GetEvalAt(int) const {
  Log::Fatal("GetEvalAt is not supported on CompositeBoosting");
  return {};
}
const double* CompositeBoosting::GetTrainingScore(int64_t*) {
  Log::Fatal("GetTrainingScore is not supported on CompositeBoosting");
  return nullptr;
}
int64_t CompositeBoosting::GetNumPredictAt(int) const {
  Log::Fatal("GetNumPredictAt is not supported on CompositeBoosting");
  return 0;
}
void CompositeBoosting::GetPredictAt(int, double*, int64_t*) {
  Log::Fatal("GetPredictAt is not supported on CompositeBoosting");
}

int CompositeBoosting::NumberOfTotalModel() const {
  int total = 0;
  if (primary_ != nullptr) total += primary_->NumberOfTotalModel();
  if (secondary_ != nullptr) total += secondary_->NumberOfTotalModel();
  for (const auto& t : log1p_terms_) {
    if (t.booster != nullptr) total += t.booster->NumberOfTotalModel();
  }
  for (const auto& t : signed_terms_) {
    total += t.size->NumberOfTotalModel() + t.direction->NumberOfTotalModel();
  }
  return total;
}

bool CompositeBoosting::IsLinear() const {
  if ((primary_ != nullptr && primary_->IsLinear()) || (secondary_ != nullptr && secondary_->IsLinear())) {
    return true;
  }
  for (const auto& t : log1p_terms_) {
    if (t.booster != nullptr && t.booster->IsLinear()) return true;
  }
  for (const auto& t : signed_terms_) {
    if (t.size->IsLinear() || t.direction->IsLinear()) return true;
  }
  return false;
}

void CompositeBoosting::InitPredict(int start_iteration, int num_iteration, bool is_pred_contrib) {
  (void)ResolvePredictRange(start_iteration, num_iteration, is_pred_contrib);
}

Boosting::PredictRange CompositeBoosting::ResolvePredictRange(int start_iteration,
                                                              int num_iteration,
                                                              bool is_pred_contrib) const {
  if (is_pred_contrib) {
    (void)ContribTerms();
  }
  const int cur_iter = GetCurrentIteration();
  if (start_iteration > 0 || (num_iteration > 0 && num_iteration != cur_iter)) {
    Log::Fatal("CompositeBoosting does not support partial iteration slicing (start_iteration=%d, num_iteration=%d); "
               "predict the full composite model with start_iteration=0, num_iteration=-1.",
               start_iteration, num_iteration);
  }
  PredictRange r;
  r.start_iteration = 0;
  r.num_iteration = cur_iter;
  return r;
}

int CompositeBoosting::NumPredictOneRow(int start_iteration, int num_iteration,
                                        bool is_pred_leaf, bool is_pred_contrib) const {
  if (is_pred_leaf) {
    Log::Fatal("PredictLeafIndex is not supported on CompositeBoosting");
  }
  (void)ResolvePredictRange(start_iteration, num_iteration, is_pred_contrib);
  if (is_pred_contrib) {
    const int64_t width = static_cast<int64_t>(num_class_) * (static_cast<int64_t>(num_raw_features_) + 1);
    if (width > std::numeric_limits<int>::max()) {
      Log::Fatal("CompositeBoosting: a row of feature contributions has %" PRId64 " values, more than fit in int32",
                 width);
    }
    return static_cast<int>(width);
  }
  return num_class_;
}

void CompositeBoosting::ExpandMapRow(const std::unordered_map<int, double>& features,
                                     std::vector<double>* dense) const {
  dense->assign(static_cast<size_t>(num_raw_features_), 0.0);
  for (const auto& kv : features) {
    if (kv.first >= 0 && kv.first < num_raw_features_) {
      (*dense)[static_cast<size_t>(kv.first)] = kv.second;
    }
  }
}

void CompositeBoosting::PredictDenseBatchInRange(const double* const* rows,
                                                 int num_rows,
                                                 double* output,
                                                 bool is_raw_score,
                                                 const PredictionEarlyStopInstance* /*early_stop*/,
                                                 const PredictRange& range) const {
  if (num_rows <= 0) {
    return;
  }
  constexpr int kChunk = 256;
  const int C = num_class_;

  if (kind_ == CompositeKind::kAdditiveResidual) {
    thread_local std::vector<double> sec_buf;
    sec_buf.resize(static_cast<size_t>(std::min(num_rows, kChunk)) * static_cast<size_t>(C));
    for (int base = 0; base < num_rows; base += kChunk) {
      const int nr = std::min(kChunk, num_rows - base);
      double* out_chunk = output + static_cast<size_t>(base) * static_cast<size_t>(C);
      if (primary_ != nullptr) {
        EvalGBDTOnRawBatch(*primary_, rows + base, nr, num_raw_features_, out_chunk);
      } else {
        std::fill(out_chunk, out_chunk + static_cast<size_t>(nr) * static_cast<size_t>(C), fallback_intercept_);
      }
      EvalGBDTOnRawBatch(*secondary_, rows + base, nr, num_raw_features_, sec_buf.data());
      const size_t n_elems = static_cast<size_t>(nr) * static_cast<size_t>(C);
      for (size_t i = 0; i < n_elems; ++i) {
        double v = sec_buf[i];
        if (has_clip_bounds_) {
          if (v < clip_lo_) v = clip_lo_;
          if (v > clip_hi_) v = clip_hi_;
        }
        out_chunk[i] += v;
      }
      if (!is_raw_score && objective_function_ != nullptr) {
        for (int r = 0; r < nr; ++r) {
          double* row_out = out_chunk + static_cast<size_t>(r) * static_cast<size_t>(C);
          objective_function_->ConvertOutput(row_out, row_out);
        }
      }
    }
  } else if (kind_ == CompositeKind::kL2ResidualStack) {
    // kL2ResidualStack (C == 1)
    const int K = static_cast<int>(l2_weights_.size());
    const int l2_width = 5 + K + static_cast<int>(l2_top_col_indices_.size());
    const int chunk_cap = std::min(num_rows, kChunk);
    thread_local std::vector<double> fam_buf;
    thread_local std::vector<double> z_l1_buf;
    thread_local std::vector<double> meta_buf;
    thread_local std::vector<const double*> meta_ptrs;
    thread_local std::vector<double> delta_buf;
    fam_buf.resize(static_cast<size_t>(chunk_cap) * static_cast<size_t>(K));
    z_l1_buf.resize(static_cast<size_t>(chunk_cap));
    meta_buf.resize(static_cast<size_t>(chunk_cap) * static_cast<size_t>(l2_width));
    meta_ptrs.resize(static_cast<size_t>(chunk_cap));
    delta_buf.resize(static_cast<size_t>(chunk_cap));

    for (int base = 0; base < num_rows; base += kChunk) {
      const int nr = std::min(kChunk, num_rows - base);
      EvalGBDTOnRawBatch(*primary_, rows + base, nr, num_raw_features_, fam_buf.data());
      for (int r = 0; r < nr; ++r) {
        const double* fraw = fam_buf.data() + static_cast<size_t>(r) * static_cast<size_t>(K);
        double* mrow = meta_buf.data() + static_cast<size_t>(r) * static_cast<size_t>(l2_width);
        z_l1_buf[static_cast<size_t>(r)] = ComputeL2Row<double, double>(
            fraw, l2_weights_.data(), K, l2_intercept_, sig_scale_, rows[base + r], l2_top_col_indices_, mrow);
        meta_ptrs[static_cast<size_t>(r)] = mrow;
      }
      EvalGBDTOnRawBatch(*secondary_, meta_ptrs.data(), nr, l2_width, delta_buf.data());
      double* out_chunk = output + static_cast<size_t>(base);
      for (int r = 0; r < nr; ++r) {
        const double z_l1 = z_l1_buf[static_cast<size_t>(r)];
        const double base_margin = (sig_scale_ != 1.0) ? (z_l1 / sig_scale_) : z_l1;
        out_chunk[r] = base_margin + delta_buf[static_cast<size_t>(r)];
      }
      if (!is_raw_score && objective_function_ != nullptr) {
        for (int r = 0; r < nr; ++r) {
          objective_function_->ConvertOutput(out_chunk + r, out_chunk + r);
        }
      }
    }
  } else {
    // kHybridAdditive
    const bool in_par = (omp_in_parallel() != 0);
    const int kHybridChunk = in_par ? kChunk : 4096;
    const int chunk_cap = std::min(num_rows, kHybridChunk);
    thread_local std::vector<double> tmp_buf;
    thread_local std::vector<float> f32_x;
    thread_local std::vector<int32_t> i32_cat;
    tmp_buf.resize(static_cast<size_t>(chunk_cap) * static_cast<size_t>(C));

    for (int base = 0; base < num_rows; base += kHybridChunk) {
      const int nr = std::min(kHybridChunk, num_rows - base);
      const int inner_threads = (!in_par && nr >= 64) ? 0 : 1;
      const size_t n_elems = static_cast<size_t>(nr) * static_cast<size_t>(C);
      double* out_chunk = output + static_cast<size_t>(base) * static_cast<size_t>(C);

      bool has_acc = false;
      if (primary_ != nullptr) {
        EvalGBDTOnRawBatch(*primary_, rows + base, nr, num_raw_features_, out_chunk);
        has_acc = true;
      }
      if (secondary_ != nullptr) {
        EvalGBDTOnRawBatch(*secondary_, rows + base, nr, num_raw_features_, tmp_buf.data());
        for (size_t i = 0; i < n_elems; ++i) {
          double v = tmp_buf[i];
          if (has_clip_bounds_) {
            if (v < clip_lo_) v = clip_lo_;
            if (v > clip_hi_) v = clip_hi_;
          }
          const double term = (linear_weight_ == 1.0) ? v : (linear_weight_ * v);
          out_chunk[i] = has_acc ? (out_chunk[i] + term) : term;
        }
        has_acc = true;
      }
      for (const auto& lt : log1p_terms_) {
        if (lt.weight == 0.0) continue;
        EvalGBDTOnRawBatch(*lt.booster, rows + base, nr, num_raw_features_, tmp_buf.data());
        for (int r = 0; r < nr; ++r) {
          double z = tmp_buf[static_cast<size_t>(r)];
          if (z < lt.z_lo) z = lt.z_lo;
          if (z > lt.z_hi) z = lt.z_hi;
          const double y_inv = lt.weight * (std::exp(z) * lt.smearing - 1.0);
          out_chunk[r] = has_acc ? (out_chunk[r] + y_inv) : y_inv;
        }
        has_acc = true;
      }
      for (const auto& st : signed_terms_) {
        if (st.weight == 0.0) continue;
        thread_local std::vector<double> size_buf;
        thread_local std::vector<double> direction_buf;
        const int pairs = st.size->NumberOfClasses();
        const size_t row_width = static_cast<size_t>(pairs);
        size_buf.resize(static_cast<size_t>(nr) * row_width);
        direction_buf.resize(static_cast<size_t>(nr) * row_width);
        EvalGBDTOnRawBatch(*st.size, rows + base, nr, num_raw_features_, size_buf.data());
        EvalGBDTOnRawBatch(*st.direction, rows + base, nr, num_raw_features_, direction_buf.data());
        AddSignedMagnitudeTerm(size_buf.data(), direction_buf.data(), nr, pairs, st.weight, st.magnitude_cap, has_acc,
                               out_chunk);
        has_acc = true;
      }
      if (rff_term_ != nullptr && rff_term_->weight != 0.0) {
        const int32_t d_rff = rff_term_->model->n_cols;
        f32_x.resize(static_cast<size_t>(nr) * static_cast<size_t>(d_rff));
        for (int r = 0; r < nr; ++r) {
          const double* raw = rows[base + r];
          float* dst = f32_x.data() + static_cast<size_t>(r) * static_cast<size_t>(d_rff);
          for (int32_t j = 0; j < d_rff; ++j) {
            dst[j] = static_cast<float>(raw[rff_term_->col_indices[static_cast<size_t>(j)]]);
          }
        }
        rff_term_->model->PredictRaw(f32_x.data(), nr, inner_threads, tmp_buf.data());
        const double rw = rff_term_->weight;
        for (size_t i = 0; i < n_elems; ++i) {
          const double term = rw * tmp_buf[i];
          out_chunk[i] = has_acc ? (out_chunk[i] + term) : term;
        }
        has_acc = true;
      }
      for (const auto& nt : neural_terms_) {
        if (nt.weight == 0.0) continue;
        const int32_t n_num = nt.model->n_num;
        const int32_t n_cat = nt.model->n_cat;
        const float* x_num_ptr = nullptr;
        const int32_t* x_cat_ptr = nullptr;
        if (n_num > 0) {
          f32_x.resize(static_cast<size_t>(nr) * static_cast<size_t>(n_num));
          for (int r = 0; r < nr; ++r) {
            const double* raw = rows[base + r];
            float* dst = f32_x.data() + static_cast<size_t>(r) * static_cast<size_t>(n_num);
            for (int32_t j = 0; j < n_num; ++j) {
              dst[j] = static_cast<float>(raw[nt.num_col_indices[static_cast<size_t>(j)]]);
            }
          }
          x_num_ptr = f32_x.data();
        }
        if (n_cat > 0) {
          i32_cat.resize(static_cast<size_t>(nr) * static_cast<size_t>(n_cat));
          for (int r = 0; r < nr; ++r) {
            const double* raw = rows[base + r];
            int32_t* dst = i32_cat.data() + static_cast<size_t>(r) * static_cast<size_t>(n_cat);
            for (int32_t j = 0; j < n_cat; ++j) {
              const double v = raw[nt.cat_col_indices[static_cast<size_t>(j)]];
              if (std::isfinite(v) && v >= 0.0 && v <= 2147483647.0) {
                dst[j] = static_cast<int32_t>(std::rint(v));
              } else {
                dst[j] = -1;
              }
            }
          }
          x_cat_ptr = i32_cat.data();
        }
        PredictNeuralTabular(*nt.model, x_num_ptr, nr, n_num, x_cat_ptr, n_cat,
                             /*use_cuda=*/0, inner_threads,
                             static_cast<int64_t>(n_elems), tmp_buf.data());
        const double nw = nt.weight;
        for (size_t i = 0; i < n_elems; ++i) {
          const double term = nw * tmp_buf[i];
          out_chunk[i] = has_acc ? (out_chunk[i] + term) : term;
        }
        has_acc = true;
      }

      if (!has_acc) {
        if (!hybrid_class_intercepts_.empty()) {
          for (int r = 0; r < nr; ++r) {
            std::memcpy(out_chunk + static_cast<size_t>(r) * static_cast<size_t>(C),
                        hybrid_class_intercepts_.data(), static_cast<size_t>(C) * sizeof(double));
          }
        } else {
          std::fill(out_chunk, out_chunk + n_elems, hybrid_scalar_intercept_);
        }
      } else {
        if (!hybrid_class_intercepts_.empty()) {
          for (int r = 0; r < nr; ++r) {
            double* row_out = out_chunk + static_cast<size_t>(r) * static_cast<size_t>(C);
            for (int c = 0; c < C; ++c) {
              row_out[c] += hybrid_class_intercepts_[static_cast<size_t>(c)];
            }
          }
        } else if (hybrid_scalar_intercept_ != 0.0) {
          for (size_t i = 0; i < n_elems; ++i) {
            out_chunk[i] += hybrid_scalar_intercept_;
          }
        }
      }

      if (!is_raw_score) {
        if (temperature_ != 1.0) {
          for (size_t i = 0; i < n_elems; ++i) {
            out_chunk[i] /= temperature_;
          }
        }
        if (objective_function_ != nullptr) {
          for (int r = 0; r < nr; ++r) {
            double* row_out = out_chunk + static_cast<size_t>(r) * static_cast<size_t>(C);
            objective_function_->ConvertOutput(row_out, row_out);
          }
        }
      }
    }
  }
  (void)range;
}

void CompositeBoosting::PredictRawInRange(const double* features, double* output,
                                          const PredictionEarlyStopInstance* early_stop,
                                          const PredictRange& range) const {
  const double* row_ptr[1] = {features};
  PredictDenseBatchInRange(row_ptr, 1, output, /*is_raw_score=*/true, early_stop, range);
}

void CompositeBoosting::PredictInRange(const double* features, double* output,
                                       const PredictionEarlyStopInstance* early_stop,
                                       const PredictRange& range) const {
  const double* row_ptr[1] = {features};
  PredictDenseBatchInRange(row_ptr, 1, output, /*is_raw_score=*/false, early_stop, range);
}

void CompositeBoosting::PredictRawByMapInRange(const std::unordered_map<int, double>& features, double* output,
                                               const PredictionEarlyStopInstance* early_stop,
                                               const PredictRange& range) const {
  std::vector<double> dense;
  ExpandMapRow(features, &dense);
  PredictRawInRange(dense.data(), output, early_stop, range);
}

void CompositeBoosting::PredictByMapInRange(const std::unordered_map<int, double>& features, double* output,
                                            const PredictionEarlyStopInstance* early_stop,
                                            const PredictRange& range) const {
  std::vector<double> dense;
  ExpandMapRow(features, &dense);
  PredictInRange(dense.data(), output, early_stop, range);
}

void CompositeBoosting::PredictRaw(const double* features, double* output,
                                   const PredictionEarlyStopInstance* early_stop) const {
  PredictRawInRange(features, output, early_stop, ResolvePredictRange(0, -1, false));
}
void CompositeBoosting::PredictRawByMap(const std::unordered_map<int, double>& features, double* output,
                                        const PredictionEarlyStopInstance* early_stop) const {
  PredictRawByMapInRange(features, output, early_stop, ResolvePredictRange(0, -1, false));
}
void CompositeBoosting::Predict(const double* features, double* output,
                                const PredictionEarlyStopInstance* early_stop) const {
  PredictInRange(features, output, early_stop, ResolvePredictRange(0, -1, false));
}
void CompositeBoosting::PredictByMap(const std::unordered_map<int, double>& features, double* output,
                                     const PredictionEarlyStopInstance* early_stop) const {
  PredictByMapInRange(features, output, early_stop, ResolvePredictRange(0, -1, false));
}

void CompositeBoosting::PredictLeafIndex(const double*, double*) const {
  Log::Fatal("PredictLeafIndex is not supported on CompositeBoosting");
}
void CompositeBoosting::PredictLeafIndexByMap(const std::unordered_map<int, double>&, double*) const {
  Log::Fatal("PredictLeafIndex is not supported on CompositeBoosting");
}
void CompositeBoosting::PredictLeafIndexInRange(const double*, double*, const PredictRange&) const {
  Log::Fatal("PredictLeafIndex is not supported on CompositeBoosting");
}
void CompositeBoosting::PredictLeafIndexByMapInRange(const std::unordered_map<int, double>&, double*,
                                                     const PredictRange&) const {
  Log::Fatal("PredictLeafIndex is not supported on CompositeBoosting");
}

const std::vector<CompositeBoosting::ContribTerm>& CompositeBoosting::ContribTerms() const {
  if (contrib_ready_.load(std::memory_order_acquire)) {
    return contrib_terms_;
  }
  std::lock_guard<std::mutex> lock(contrib_mutex_);
  if (contrib_ready_.load(std::memory_order_relaxed)) {
    return contrib_terms_;
  }
  const char* reason = nullptr;
  if (kind_ == CompositeKind::kL2ResidualStack) {
    reason = "an L2 residual stack (its second stage splits on the first stage's predictions)";
  } else if (IsLinear()) {
    reason = "linear trees";
  } else if (has_clip_bounds_ && secondary_ != nullptr) {
    reason = "a clipped submodel";
  } else {
    for (const auto& term : log1p_terms_) {
      if (term.weight != 0.0) {
        reason = "log1p-target submodels";
      }
    }
    for (const auto& term : signed_terms_) {
      if (term.weight != 0.0) {
        reason = "signed magnitude submodels (a product of two models)";
      }
    }
    if (rff_term_ != nullptr && rff_term_->weight != 0.0) {
      reason = "a random Fourier feature model";
    }
    for (const auto& term : neural_terms_) {
      if (term.weight != 0.0) {
        reason = "a neural network";
      }
    }
  }
  if (reason != nullptr) {
    Log::Fatal("Feature contributions (pred_contrib) are not available for this composite model: it contains %s. "
               "Use a model-agnostic explainer on its predictions instead.", reason);
  }
  contrib_terms_.clear();
  auto add = [this](const GBDT* booster, double weight) {
    if (booster != nullptr) {
      ContribTerm term;
      term.booster = booster;
      term.weight = weight;
      term.range = booster->ResolvePredictRange(0, -1, true);
      term.to_input.reset(new InputContribMap(booster));
      contrib_terms_.push_back(std::move(term));
    }
  };
  add(primary_.get(), 1.0);
  add(secondary_.get(), kind_ == CompositeKind::kHybridAdditive ? linear_weight_ : 1.0);
  contrib_ready_.store(true, std::memory_order_release);
  return contrib_terms_;
}

void CompositeBoosting::AddContribIntercepts(double* output) const {
  const size_t stride = static_cast<size_t>(num_raw_features_) + 1;
  for (int k = 0; k < num_class_; ++k) {
    double intercept = 0.0;
    if (kind_ == CompositeKind::kHybridAdditive) {
      intercept = hybrid_class_intercepts_.empty() ? hybrid_scalar_intercept_
                                                   : hybrid_class_intercepts_[static_cast<size_t>(k)];
    } else if (primary_ == nullptr) {
      intercept = fallback_intercept_;
    }
    output[static_cast<size_t>(k) * stride + stride - 1] += intercept;
  }
}

void CompositeBoosting::PredictContrib(const double* features, double* output) const {
  PredictContribInRange(features, output, ResolvePredictRange(0, -1, true));
}

void CompositeBoosting::PredictContribByMap(const std::unordered_map<int, double>& features,
                                            std::vector<std::unordered_map<int, double>>* output) const {
  PredictContribByMapInRange(features, output, ResolvePredictRange(0, -1, true));
}

void CompositeBoosting::PredictContribInRange(const double* features, double* output, const PredictRange&) const {
  const size_t stride = static_cast<size_t>(num_raw_features_) + 1;
  std::fill(output, output + stride * static_cast<size_t>(num_class_), 0.0);
  std::vector<double> row;
  std::vector<double> contrib;
  for (const ContribTerm& term : ContribTerms()) {
    const GBDT& sub = *term.booster;
    const int aug_width = std::max(num_raw_features_, sub.MaxFeatureIdx() + 1);
    row.resize(static_cast<size_t>(aug_width));
    AugmentRawRow(sub, features, num_raw_features_, aug_width, row.data(), /*force_sanitize=*/true);
    const size_t sub_stride = static_cast<size_t>(sub.MaxFeatureIdx()) + 2;
    contrib.resize(sub_stride * static_cast<size_t>(num_class_));
    sub.PredictContribInRange(row.data(), contrib.data(), term.range);
    for (int k = 0; k < num_class_; ++k) {
      term.to_input->AddFolded(contrib.data() + static_cast<size_t>(k) * sub_stride, term.weight,
                               output + static_cast<size_t>(k) * stride);
    }
  }
  AddContribIntercepts(output);
}

void CompositeBoosting::PredictContribByMapInRange(const std::unordered_map<int, double>& features,
                                                   std::vector<std::unordered_map<int, double>>* output,
                                                   const PredictRange& range) const {
  const size_t stride = static_cast<size_t>(num_raw_features_) + 1;
  const std::vector<ContribTerm>& terms = ContribTerms();
  const bool has_pools = std::any_of(terms.begin(), terms.end(), [](const ContribTerm& term) {
    return term.booster->GetCatCTRPool() != nullptr || term.booster->GetFeaturePool() != nullptr ||
           term.booster->GetObliquePool() != nullptr;
  });
  if (!has_pools) {
    // the submodels split on the input columns only, so a wide sparse row stays sparse
    std::unordered_map<int, double> row;
    for (const auto& kv : features) {
      if (std::fabs(kv.second) > kZeroThreshold || std::isnan(kv.second)) {
        row.insert(kv);
      }
    }
    for (const ContribTerm& term : terms) {
      std::vector<std::unordered_map<int, double>> part(static_cast<size_t>(num_class_));
      term.booster->PredictContribByMapInRange(row, &part, term.range);
      const int num_features = term.booster->MaxFeatureIdx() + 1;
      for (int k = 0; k < num_class_; ++k) {
        for (const auto& kv : part[static_cast<size_t>(k)]) {
          const int column = kv.first == num_features ? num_raw_features_ : kv.first;
          (*output)[static_cast<size_t>(k)][column] += term.weight * kv.second;
        }
      }
    }
    std::vector<double> intercepts(stride * static_cast<size_t>(num_class_), 0.0);
    AddContribIntercepts(intercepts.data());
    for (int k = 0; k < num_class_; ++k) {
      (*output)[static_cast<size_t>(k)][num_raw_features_] += intercepts[static_cast<size_t>(k + 1) * stride - 1];
    }
    return;
  }
  std::vector<double> dense;
  ExpandMapRow(features, &dense);
  std::vector<double> contrib(stride * static_cast<size_t>(num_class_));
  PredictContribInRange(dense.data(), contrib.data(), range);
  for (int k = 0; k < num_class_; ++k) {
    for (size_t j = 0; j < stride; ++j) {
      const double v = contrib[static_cast<size_t>(k) * stride + j];
      if (v != 0.0) {
        (*output)[static_cast<size_t>(k)][static_cast<int>(j)] = v;
      }
    }
  }
}

void CompositeBoosting::ConvertRawToPrediction(double* output, const PredictRange&) const {
  if (kind_ == CompositeKind::kHybridAdditive && temperature_ != 1.0) {
    for (int c = 0; c < num_class_; ++c) {
      output[c] /= temperature_;
    }
  }
  if (objective_function_ != nullptr) {
    objective_function_->ConvertOutput(output, output);
  }
}

Boosting::OutputConversion CompositeBoosting::DescribeOutputConversion(const PredictRange&) const {
  OutputConversion conv;
  conv.kind = OutputConversion::kNone;
  conv.average_divisor = 0;
  if (kind_ == CompositeKind::kHybridAdditive && temperature_ != 1.0) {
    conv.kind = OutputConversion::kHostOnly;
    return conv;
  }
  if (objective_function_ == nullptr) {
    return conv;
  }
  const auto desc = objective_function_->DescribeOutputTransform();
  switch (desc.kind) {
    case ObjectiveFunction::OutputTransformKind::kNone:
      conv.kind = OutputConversion::kNone;
      break;
    case ObjectiveFunction::OutputTransformKind::kSigmoid:
      conv.kind = OutputConversion::kSigmoid;
      conv.param = desc.param;
      break;
    case ObjectiveFunction::OutputTransformKind::kSoftmax:
      conv.kind = OutputConversion::kSoftmax;
      break;
    case ObjectiveFunction::OutputTransformKind::kExp:
      conv.kind = OutputConversion::kExp;
      break;
    case ObjectiveFunction::OutputTransformKind::kRegSqrt:
      conv.kind = OutputConversion::kRegSqrt;
      break;
    case ObjectiveFunction::OutputTransformKind::kSoftplus:
      conv.kind = OutputConversion::kSoftplus;
      break;
    case ObjectiveFunction::OutputTransformKind::kNormalize:
      conv.kind = OutputConversion::kNormalize;
      break;
    case ObjectiveFunction::OutputTransformKind::kMeanVariance:
      conv.kind = OutputConversion::kMeanVariance;
      break;
    case ObjectiveFunction::OutputTransformKind::kSortQuantiles:
      conv.kind = OutputConversion::kSortQuantiles;
      break;
    case ObjectiveFunction::OutputTransformKind::kDistributional:
      conv.kind = OutputConversion::kDistributional;
      conv.param = desc.param;
      break;
    case ObjectiveFunction::OutputTransformKind::kOrdinalCDF:
      conv.kind = OutputConversion::kOrdinalCDF;
      conv.param = desc.param;
      break;
    default:
      conv.kind = OutputConversion::kHostOnly;
      break;
  }
  return conv;
}

std::vector<double> CompositeBoosting::FeatureImportance(int num_iteration, int importance_type) const {
  (void)ResolvePredictRange(0, num_iteration, false);
  std::vector<double> out(static_cast<size_t>(num_raw_features_), 0.0);
  if (primary_ != nullptr) {
    const auto imp = primary_->FeatureImportance(-1, importance_type);
    const size_t n = std::min(out.size(), imp.size());
    for (size_t i = 0; i < n; ++i) out[i] += imp[i];
  }
  if (secondary_ != nullptr) {
    const auto imp = secondary_->FeatureImportance(-1, importance_type);
    if (kind_ == CompositeKind::kAdditiveResidual || kind_ == CompositeKind::kHybridAdditive) {
      const size_t n = std::min(out.size(), imp.size());
      for (size_t i = 0; i < n; ++i) out[i] += imp[i];
    } else {
      const size_t pass_base = static_cast<size_t>(5) + l2_weights_.size();
      for (size_t i = 0; i < l2_top_col_indices_.size(); ++i) {
        const size_t l2_idx = pass_base + i;
        const int32_t raw_col = l2_top_col_indices_[i];
        if (l2_idx < imp.size() && raw_col >= 0 && static_cast<size_t>(raw_col) < out.size()) {
          out[static_cast<size_t>(raw_col)] += imp[l2_idx];
        }
      }
    }
  }
  for (const auto& lt : log1p_terms_) {
    if (lt.booster != nullptr) {
      const auto imp = lt.booster->FeatureImportance(-1, importance_type);
      const size_t n = std::min(out.size(), imp.size());
      for (size_t i = 0; i < n; ++i) out[i] += imp[i];
    }
  }
  for (const auto& st : signed_terms_) {
    for (const GBDT* head : {st.size.get(), st.direction.get()}) {
      const auto imp = head->FeatureImportance(-1, importance_type);
      const size_t n = std::min(out.size(), imp.size());
      for (size_t i = 0; i < n; ++i) out[i] += imp[i];
    }
  }
  return out;
}

std::vector<double> CompositeBoosting::FeatureImportancePerOutput(int num_iteration, int importance_type,
                                                                  int* out_num_outputs) const {
  CheckImportancePerOutput(importance_type);
  *out_num_outputs = num_class_;
  if (num_class_ == 1) {
    // also the L2 stack, whose first-level families all feed the single output
    return FeatureImportance(num_iteration, importance_type);
  }
  (void)ResolvePredictRange(0, num_iteration, false);
  // with several outputs, only the primary and the secondary booster hold trees, and ValidateState checked that both
  // have scalar leaves and one tree per output and iteration (log1p terms and the L2 stack are single-output)
  const size_t num_features = static_cast<size_t>(num_raw_features_);
  std::vector<double> out(static_cast<size_t>(num_class_) * num_features, 0.0);
  for (const GBDT* booster : {primary_.get(), secondary_.get()}) {
    if (booster == nullptr) {
      continue;
    }
    int num_outputs = 0;
    const auto imp = booster->FeatureImportancePerOutput(-1, importance_type, &num_outputs);
    CHECK_EQ(num_outputs, num_class_);
    const size_t stride = imp.size() / static_cast<size_t>(num_outputs);
    const size_t n = std::min(num_features, stride);
    for (size_t k = 0; k < static_cast<size_t>(num_class_); ++k) {
      for (size_t i = 0; i < n; ++i) {
        out[k * num_features + i] += imp[k * stride + i];
      }
    }
  }
  return out;
}

namespace {

/*! \brief Bounds of a signed magnitude term over all inputs, from the leaf bounds of its trees. */
std::pair<double, double> SignedTermBounds(const HybridSignedMagnitudeTerm& term) {
  const double kInf = std::numeric_limits<double>::infinity();
  if (term.size->IsLinear() || term.direction->IsLinear()) {
    const double b = term.magnitude_cap > 0.0 ? std::fabs(term.weight) * term.magnitude_cap : kInf;
    return {-b, b};
  }
  const size_t pairs = static_cast<size_t>(term.size->NumberOfClasses());
  auto output_bounds = [pairs](const GBDT& model) {
    std::vector<std::pair<double, double>> b(pairs, {0.0, 0.0});
    const auto view = model.TreesInRange(model.ResolvePredictRange(0, -1, false));
    for (size_t t = 0; t < view.trees.size(); ++t) {
      b[t % pairs].first += view.trees[t]->GetLowerBoundValue();
      b[t % pairs].second += view.trees[t]->GetUpperBoundValue();
    }
    return b;
  };
  const auto size_b = output_bounds(*term.size);
  const auto direction_b = output_bounds(*term.direction);
  double lo = 0.0;
  double hi = 0.0;
  for (size_t k = 0; k < pairs; ++k) {
    // the product is monotone in each head, so its extremes are at the corners
    double pair_lo = kInf;
    double pair_hi = -kInf;
    for (const double m : {size_b[k].first, size_b[k].second}) {
      for (const double d : {direction_b[k].first, direction_b[k].second}) {
        const double v = CombineSignedMagnitude(m, d, term.magnitude_cap);
        pair_lo = std::min(pair_lo, v);
        pair_hi = std::max(pair_hi, v);
      }
    }
    lo += pair_lo;
    hi += pair_hi;
  }
  const double scale = term.weight / static_cast<double>(pairs);
  return scale >= 0.0 ? std::make_pair(scale * lo, scale * hi) : std::make_pair(scale * hi, scale * lo);
}

}  // namespace

double CompositeBoosting::GetUpperBoundValue() const {
  const double kInf = std::numeric_limits<double>::infinity();
  if (kind_ == CompositeKind::kHybridAdditive) {
    if (rff_term_ != nullptr || !neural_terms_.empty()) {
      return kInf;
    }
    const size_t C = static_cast<size_t>(num_class_);
    std::vector<double> hi(C, hybrid_scalar_intercept_);
    if (!hybrid_class_intercepts_.empty()) {
      hi = hybrid_class_intercepts_;
    }
    if (primary_ != nullptr) {
      if (primary_->IsLinear()) return kInf;
      const auto view = primary_->TreesInRange(primary_->ResolvePredictRange(0, -1, false));
      for (size_t idx = 0; idx < view.trees.size(); ++idx) {
        hi[idx % C] += view.trees[idx]->GetUpperBoundValue();
      }
    }
    if (secondary_ != nullptr) {
      std::vector<double> slo(C, 0.0), shi(C, 0.0);
      if (secondary_->IsLinear()) {
        if (!has_clip_bounds_) return kInf;
        std::fill(slo.begin(), slo.end(), clip_lo_);
        std::fill(shi.begin(), shi.end(), clip_hi_);
      } else {
        const auto view = secondary_->TreesInRange(secondary_->ResolvePredictRange(0, -1, false));
        for (size_t idx = 0; idx < view.trees.size(); ++idx) {
          slo[idx % C] += view.trees[idx]->GetLowerBoundValue();
          shi[idx % C] += view.trees[idx]->GetUpperBoundValue();
        }
        if (has_clip_bounds_) {
          for (size_t c = 0; c < C; ++c) {
            slo[c] = std::min(clip_hi_, std::max(clip_lo_, slo[c]));
            shi[c] = std::min(clip_hi_, std::max(clip_lo_, shi[c]));
          }
        }
      }
      for (size_t c = 0; c < C; ++c) {
        hi[c] += (linear_weight_ >= 0.0) ? (linear_weight_ * shi[c]) : (linear_weight_ * slo[c]);
      }
    }
    for (const auto& lt : log1p_terms_) {
      const double y_lo = std::exp(lt.z_lo) * lt.smearing - 1.0;
      const double y_hi = std::exp(lt.z_hi) * lt.smearing - 1.0;
      const double add = (lt.weight >= 0.0) ? (lt.weight * y_hi) : (lt.weight * y_lo);
      for (size_t c = 0; c < C; ++c) hi[c] += add;
    }
    for (const auto& st : signed_terms_) hi[0] += SignedTermBounds(st).second;
    return *std::max_element(hi.begin(), hi.end());
  }
  if (kind_ == CompositeKind::kAdditiveResidual) {
    double p_hi = fallback_intercept_;
    if (primary_ != nullptr) {
      p_hi = primary_->IsLinear() ? kInf : primary_->GetUpperBoundValue();
    }
    double s_hi = 0.0;
    if (secondary_ != nullptr) {
      if (has_clip_bounds_) {
        s_hi = secondary_->IsLinear() ? clip_hi_ : std::min(clip_hi_, std::max(clip_lo_, secondary_->GetUpperBoundValue()));
      } else {
        s_hi = secondary_->IsLinear() ? kInf : secondary_->GetUpperBoundValue();
      }
    }
    return p_hi + s_hi;
  }
  // kL2ResidualStack: exact per-family interval arithmetic over L1 strided trees + L2 residual.
  if (primary_->IsLinear() || secondary_->IsLinear()) {
    return kInf;
  }
  const int K = static_cast<int>(l2_weights_.size());
  std::vector<double> fam_lo(static_cast<size_t>(K), 0.0);
  std::vector<double> fam_hi(static_cast<size_t>(K), 0.0);
  const auto view = primary_->TreesInRange(primary_->ResolvePredictRange(0, -1, false));
  for (size_t idx = 0; idx < view.trees.size(); ++idx) {
    const size_t j = idx % static_cast<size_t>(K);
    fam_lo[j] += view.trees[idx]->GetLowerBoundValue();
    fam_hi[j] += view.trees[idx]->GetUpperBoundValue();
  }
  double dot_hi = 0.0;
  for (int j = 0; j < K; ++j) {
    const double w = l2_weights_[static_cast<size_t>(j)];
    dot_hi += (w >= 0.0) ? (w * sig_scale_ * fam_hi[static_cast<size_t>(j)])
                         : (w * sig_scale_ * fam_lo[static_cast<size_t>(j)]);
  }
  const double z_hi = dot_hi + l2_intercept_;
  const double base_hi = (sig_scale_ != 1.0) ? (z_hi / sig_scale_) : z_hi;
  return base_hi + secondary_->GetUpperBoundValue();
}

double CompositeBoosting::GetLowerBoundValue() const {
  const double kNegInf = -std::numeric_limits<double>::infinity();
  if (kind_ == CompositeKind::kHybridAdditive) {
    if (rff_term_ != nullptr || !neural_terms_.empty()) {
      return kNegInf;
    }
    const size_t C = static_cast<size_t>(num_class_);
    std::vector<double> lo(C, hybrid_scalar_intercept_);
    if (!hybrid_class_intercepts_.empty()) {
      lo = hybrid_class_intercepts_;
    }
    if (primary_ != nullptr) {
      if (primary_->IsLinear()) return kNegInf;
      const auto view = primary_->TreesInRange(primary_->ResolvePredictRange(0, -1, false));
      for (size_t idx = 0; idx < view.trees.size(); ++idx) {
        lo[idx % C] += view.trees[idx]->GetLowerBoundValue();
      }
    }
    if (secondary_ != nullptr) {
      std::vector<double> slo(C, 0.0), shi(C, 0.0);
      if (secondary_->IsLinear()) {
        if (!has_clip_bounds_) return kNegInf;
        std::fill(slo.begin(), slo.end(), clip_lo_);
        std::fill(shi.begin(), shi.end(), clip_hi_);
      } else {
        const auto view = secondary_->TreesInRange(secondary_->ResolvePredictRange(0, -1, false));
        for (size_t idx = 0; idx < view.trees.size(); ++idx) {
          slo[idx % C] += view.trees[idx]->GetLowerBoundValue();
          shi[idx % C] += view.trees[idx]->GetUpperBoundValue();
        }
        if (has_clip_bounds_) {
          for (size_t c = 0; c < C; ++c) {
            slo[c] = std::min(clip_hi_, std::max(clip_lo_, slo[c]));
            shi[c] = std::min(clip_hi_, std::max(clip_lo_, shi[c]));
          }
        }
      }
      for (size_t c = 0; c < C; ++c) {
        lo[c] += (linear_weight_ >= 0.0) ? (linear_weight_ * slo[c]) : (linear_weight_ * shi[c]);
      }
    }
    for (const auto& lt : log1p_terms_) {
      const double y_lo = std::exp(lt.z_lo) * lt.smearing - 1.0;
      const double y_hi = std::exp(lt.z_hi) * lt.smearing - 1.0;
      const double add = (lt.weight >= 0.0) ? (lt.weight * y_lo) : (lt.weight * y_hi);
      for (size_t c = 0; c < C; ++c) lo[c] += add;
    }
    for (const auto& st : signed_terms_) lo[0] += SignedTermBounds(st).first;
    return *std::min_element(lo.begin(), lo.end());
  }
  if (kind_ == CompositeKind::kAdditiveResidual) {
    double p_lo = fallback_intercept_;
    if (primary_ != nullptr) {
      p_lo = primary_->IsLinear() ? kNegInf : primary_->GetLowerBoundValue();
    }
    double s_lo = 0.0;
    if (secondary_ != nullptr) {
      if (has_clip_bounds_) {
        s_lo = secondary_->IsLinear() ? clip_lo_ : std::min(clip_hi_, std::max(clip_lo_, secondary_->GetLowerBoundValue()));
      } else {
        s_lo = secondary_->IsLinear() ? kNegInf : secondary_->GetLowerBoundValue();
      }
    }
    return p_lo + s_lo;
  }
  if (primary_->IsLinear() || secondary_->IsLinear()) {
    return kNegInf;
  }
  const int K = static_cast<int>(l2_weights_.size());
  std::vector<double> fam_lo(static_cast<size_t>(K), 0.0);
  std::vector<double> fam_hi(static_cast<size_t>(K), 0.0);
  const auto view = primary_->TreesInRange(primary_->ResolvePredictRange(0, -1, false));
  for (size_t idx = 0; idx < view.trees.size(); ++idx) {
    const size_t j = idx % static_cast<size_t>(K);
    fam_lo[j] += view.trees[idx]->GetLowerBoundValue();
    fam_hi[j] += view.trees[idx]->GetUpperBoundValue();
  }
  double dot_lo = 0.0;
  for (int j = 0; j < K; ++j) {
    const double w = l2_weights_[static_cast<size_t>(j)];
    dot_lo += (w >= 0.0) ? (w * sig_scale_ * fam_lo[static_cast<size_t>(j)])
                         : (w * sig_scale_ * fam_hi[static_cast<size_t>(j)]);
  }
  const double z_lo = dot_lo + l2_intercept_;
  const double base_lo = (sig_scale_ != 1.0) ? (z_lo / sig_scale_) : z_lo;
  return base_lo + secondary_->GetLowerBoundValue();
}

std::string CompositeBoosting::DumpModel(int start_iteration, int num_iteration, int feature_importance_type) const {
  (void)ResolvePredictRange(start_iteration, num_iteration, false);
  const char* kind_str = "additive_residual";
  if (kind_ == CompositeKind::kL2ResidualStack) {
    kind_str = "l2_residual_stack";
  } else if (kind_ == CompositeKind::kHybridAdditive) {
    kind_str = "hybrid_additive";
  }
  std::ostringstream ss;
  ss << std::setprecision(17);
  ss << "{\"name\":\"composite\",\"kind\":\"" << kind_str
     << "\",\"num_raw_features\":" << num_raw_features_
     << ",\"num_class\":" << num_class_
     << ",\"objective\":\"" << EscapeJsonComposite(objective_str_) << "\"";
  if (kind_ == CompositeKind::kAdditiveResidual) {
    ss << ",\"has_clip_bounds\":" << (has_clip_bounds_ ? "true" : "false")
       << ",\"clip_lo\":" << clip_lo_
       << ",\"clip_hi\":" << clip_hi_
       << ",\"fallback_intercept\":" << fallback_intercept_;
  } else if (kind_ == CompositeKind::kL2ResidualStack) {
    ss << ",\"sig_scale\":" << sig_scale_
       << ",\"l2_intercept\":" << l2_intercept_
       << ",\"l2_weights\":[";
    for (size_t i = 0; i < l2_weights_.size(); ++i) {
      if (i > 0) ss << ",";
      ss << l2_weights_[i];
    }
    ss << "],\"l2_top_col_indices\":[";
    for (size_t i = 0; i < l2_top_col_indices_.size(); ++i) {
      if (i > 0) ss << ",";
      ss << l2_top_col_indices_[i];
    }
    ss << "]";
  } else {
    ss << ",\"linear_weight\":" << linear_weight_
       << ",\"has_clip_bounds\":" << (has_clip_bounds_ ? "true" : "false")
       << ",\"clip_lo\":" << clip_lo_
       << ",\"clip_hi\":" << clip_hi_
       << ",\"scalar_intercept\":" << hybrid_scalar_intercept_
       << ",\"temperature\":" << temperature_
       << ",\"class_intercepts\":[";
    for (size_t i = 0; i < hybrid_class_intercepts_.size(); ++i) {
      if (i > 0) ss << ",";
      ss << hybrid_class_intercepts_[i];
    }
    ss << "],\"log1p_terms\":[";
    for (size_t i = 0; i < log1p_terms_.size(); ++i) {
      if (i > 0) ss << ",";
      const auto& lt = log1p_terms_[i];
      ss << "{\"weight\":" << lt.weight
         << ",\"smearing\":" << lt.smearing
         << ",\"z_lo\":" << lt.z_lo
         << ",\"z_hi\":" << lt.z_hi
         << ",\"booster\":" << lt.booster->DumpModel(0, -1, feature_importance_type) << "}";
    }
    ss << "],\"has_rff\":" << (rff_term_ != nullptr ? "true" : "false");
    if (rff_term_ != nullptr) {
      ss << ",\"rff_weight\":" << rff_term_->weight
         << ",\"rff_n_cols\":" << rff_term_->model->n_cols
         << ",\"rff_n_rff\":" << rff_term_->model->n_rff;
    }
    ss << ",\"num_neural_terms\":" << neural_terms_.size();
    if (!signed_terms_.empty()) {
      ss << ",\"signed_magnitude_terms\":[";
      for (size_t i = 0; i < signed_terms_.size(); ++i) {
        const auto& st = signed_terms_[i];
        ss << (i > 0 ? "," : "") << "{\"weight\":" << st.weight << ",\"magnitude_cap\":" << st.magnitude_cap
           << ",\"num_pairs\":" << st.size->NumberOfClasses()
           << ",\"size\":" << st.size->DumpModel(0, -1, feature_importance_type)
           << ",\"direction\":" << st.direction->DumpModel(0, -1, feature_importance_type) << "}";
      }
      ss << "]";
    }
  }
  ss << ",\"primary\":"
     << (primary_ != nullptr ? primary_->DumpModel(0, -1, feature_importance_type) : "null")
     << ",\"secondary\":"
     << (secondary_ != nullptr ? secondary_->DumpModel(0, -1, feature_importance_type) : "null")
     << "}";
  return ss.str();
}

std::string CompositeBoosting::ModelToIfElse(int) const {
  Log::Fatal("if-else model export is not supported on CompositeBoosting");
  return {};
}

bool CompositeBoosting::SaveModelToIfElse(int, const char*) const {
  Log::Fatal("if-else model export is not supported on CompositeBoosting");
  return false;
}

bool CompositeBoosting::SaveModelToFile(int start_iteration, int num_iterations,
                                        int feature_importance_type, const char* filename) const {
  auto writer = VirtualFileWriter::Make(filename);
  if (!writer->Init()) {
    Log::Fatal("Could not open model file %s for writing", filename);
  }
  const std::string text = SaveModelToString(start_iteration, num_iterations, feature_importance_type);
  if (writer->Write(text.data(), text.size()) != text.size()) {
    Log::Fatal("Failed writing CompositeBoosting model to %s", filename);
  }
  return true;
}

std::string CompositeBoosting::SaveModelToString(int start_iteration, int num_iterations,
                                                 int feature_importance_type) const {
  (void)ResolvePredictRange(start_iteration, num_iterations, false);
  if (kind_ == CompositeKind::kHybridAdditive) {
    return SaveModelToStringV2(feature_importance_type);
  }
  const std::string p_str =
      (primary_ != nullptr) ? primary_->SaveModelToString(0, -1, feature_importance_type) : std::string();
  const std::string s_str = secondary_->SaveModelToString(0, -1, feature_importance_type);

  std::ostringstream ss;
  ss << std::setprecision(17);
  ss << "composite\n";
  ss << "version=1\n";
  ss << "kind=" << (kind_ == CompositeKind::kL2ResidualStack ? "l2_residual_stack" : "additive_residual") << "\n";
  ss << "num_raw_features=" << num_raw_features_ << "\n";
  ss << "num_class=" << num_class_ << "\n";
  ss << "objective=" << objective_str_ << "\n";
  ss << "has_clip_bounds=" << (has_clip_bounds_ ? 1 : 0) << "\n";
  ss << "clip_lo=" << clip_lo_ << "\n";
  ss << "clip_hi=" << clip_hi_ << "\n";
  ss << "fallback_intercept=" << fallback_intercept_ << "\n";
  ss << "sig_scale=" << sig_scale_ << "\n";
  ss << "l2_intercept=" << l2_intercept_ << "\n";
  ss << "l2_weights=";
  for (size_t i = 0; i < l2_weights_.size(); ++i) {
    if (i > 0) ss << ' ';
    ss << l2_weights_[i];
  }
  ss << "\n";
  ss << "l2_top_col_indices=";
  for (size_t i = 0; i < l2_top_col_indices_.size(); ++i) {
    if (i > 0) ss << ' ';
    ss << l2_top_col_indices_[i];
  }
  ss << "\n";
  ss << "primary_len=" << p_str.size() << "\n";
  std::string out = ss.str();
  out.reserve(out.size() + p_str.size() + s_str.size() + 64);
  out.append(p_str);
  if (!p_str.empty() && p_str.back() != '\n') {
    out.push_back('\n');
  }
  out.append("secondary_len=");
  out.append(std::to_string(s_str.size()));
  out.push_back('\n');
  out.append(s_str);
  if (!s_str.empty() && s_str.back() != '\n') {
    out.push_back('\n');
  }
  out.append("end of composite\n");
  return out;
}

std::string CompositeBoosting::SaveModelToStringV2(int feature_importance_type) const {
  const std::string p_str =
      (primary_ != nullptr) ? primary_->SaveModelToString(0, -1, feature_importance_type) : std::string();
  const std::string s_str =
      (secondary_ != nullptr) ? secondary_->SaveModelToString(0, -1, feature_importance_type) : std::string();

  std::ostringstream ss;
  ss << std::setprecision(17);
  ss << "composite\n";
  ss << "version=" << (signed_terms_.empty() ? 2 : 3) << "\n";
  ss << "kind=hybrid_additive\n";
  ss << "num_raw_features=" << num_raw_features_ << "\n";
  ss << "num_class=" << num_class_ << "\n";
  ss << "objective=" << objective_str_ << "\n";
  ss << "has_clip_bounds=" << (has_clip_bounds_ ? 1 : 0) << "\n";
  ss << "clip_lo=" << clip_lo_ << "\n";
  ss << "clip_hi=" << clip_hi_ << "\n";
  ss << "linear_weight=" << linear_weight_ << "\n";
  ss << "scalar_intercept=" << hybrid_scalar_intercept_ << "\n";
  ss << "temperature=" << temperature_ << "\n";
  ss << "class_intercepts=";
  for (size_t i = 0; i < hybrid_class_intercepts_.size(); ++i) {
    if (i > 0) ss << ' ';
    ss << hybrid_class_intercepts_[i];
  }
  ss << "\n";
  ss << "num_log1p_terms=" << log1p_terms_.size() << "\n";
  ss << "has_rff=" << (rff_term_ != nullptr ? 1 : 0) << "\n";
  ss << "num_neural_terms=" << neural_terms_.size() << "\n";
  if (!signed_terms_.empty()) {
    ss << "num_signed_magnitude_terms=" << signed_terms_.size() << "\n";
  }
  const bool emit_fnames = (static_cast<int>(feature_names_.size()) == num_raw_features_);
  ss << "num_feature_names=" << (emit_fnames ? feature_names_.size() : 0u) << "\n";
  std::string out = ss.str();

  if (emit_fnames) {
    for (const auto& fn : feature_names_) {
      out.append("fn_len=");
      out.append(std::to_string(fn.size()));
      out.push_back('\n');
      out.append(fn);
      out.push_back('\n');
    }
  }
  out.append("primary_len=");
  out.append(std::to_string(p_str.size()));
  out.push_back('\n');
  out.append(p_str);
  if (!p_str.empty() && p_str.back() != '\n') out.push_back('\n');

  out.append("secondary_len=");
  out.append(std::to_string(s_str.size()));
  out.push_back('\n');
  out.append(s_str);
  if (!s_str.empty() && s_str.back() != '\n') out.push_back('\n');

  for (const auto& lt : log1p_terms_) {
    const std::string l_str = lt.booster->SaveModelToString(0, -1, feature_importance_type);
    std::ostringstream lss;
    lss << std::setprecision(17) << "log1p_meta=" << lt.weight << ' ' << lt.smearing << ' '
        << lt.z_lo << ' ' << lt.z_hi << ' ' << l_str.size() << "\n";
    out.append(lss.str());
    out.append(l_str);
    if (!l_str.empty() && l_str.back() != '\n') out.push_back('\n');
  }

  if (rff_term_ != nullptr) {
    const std::vector<uint8_t> rff_raw = rff_term_->model->ToBytes();
    const std::string rff_b64 = Base64Encode(rff_raw.data(), rff_raw.size());
    std::ostringstream rss;
    rss << std::setprecision(17) << "rff_weight=" << rff_term_->weight << "\n";
    rss << "rff_col_indices=";
    for (size_t i = 0; i < rff_term_->col_indices.size(); ++i) {
      if (i > 0) rss << ' ';
      rss << rff_term_->col_indices[i];
    }
    rss << "\nrff_b64_len=" << rff_b64.size() << "\n";
    out.append(rss.str());
    out.append(rff_b64);
    out.push_back('\n');
  }

  for (const auto& nt : neural_terms_) {
    const std::vector<uint8_t> nt_raw = nt.model->ToBytes();
    const std::string nt_b64 = Base64Encode(nt_raw.data(), nt_raw.size());
    std::ostringstream nss;
    nss << std::setprecision(17) << "neural_weight=" << nt.weight << "\n";
    nss << "neural_num_col_indices=";
    for (size_t i = 0; i < nt.num_col_indices.size(); ++i) {
      if (i > 0) nss << ' ';
      nss << nt.num_col_indices[i];
    }
    nss << "\nneural_cat_col_indices=";
    for (size_t i = 0; i < nt.cat_col_indices.size(); ++i) {
      if (i > 0) nss << ' ';
      nss << nt.cat_col_indices[i];
    }
    nss << "\nneural_b64_len=" << nt_b64.size() << "\n";
    out.append(nss.str());
    out.append(nt_b64);
    out.push_back('\n');
  }

  for (const auto& st : signed_terms_) {
    const std::string size_str = st.size->SaveModelToString(0, -1, feature_importance_type);
    const std::string direction_str = st.direction->SaveModelToString(0, -1, feature_importance_type);
    std::ostringstream sss;
    sss << std::setprecision(17) << "signed_magnitude_meta=" << st.weight << ' ' << st.magnitude_cap << ' '
        << size_str.size() << ' ' << direction_str.size() << "\n";
    out.append(sss.str());
    for (const std::string& head : {size_str, direction_str}) {
      out.append(head);
      if (!head.empty() && head.back() != '\n') out.push_back('\n');
    }
  }

  out.append("end of composite\n");
  return out;
}

bool CompositeBoosting::LoadModelFromString(const char* buffer, size_t len) {
  ResetAllFields();
  if (buffer == nullptr || len == 0) {
    Log::Fatal("CompositeBoosting: empty text model buffer");
  }
  const char* p = buffer;
  const char* end = buffer + len;
  auto next_line = [&](std::string* out_line) -> bool {
    if (p >= end) return false;
    const char* start = p;
    while (p < end && *p != '\n' && *p != '\r') ++p;
    out_line->assign(start, static_cast<size_t>(p - start));
    if (p < end && *p == '\r') ++p;
    if (p < end && *p == '\n') ++p;
    return true;
  };
  std::string line;
  if (!next_line(&line) || line != "composite") {
    Log::Fatal("CompositeBoosting: invalid text header (expected 'composite')");
  }
  const char* after_header = p;
  std::string ver_line;
  if (next_line(&ver_line) && (ver_line == "version=2" || ver_line == "version=3")) {
    return LoadModelFromStringV2(after_header, static_cast<size_t>(end - after_header));
  }
  p = after_header;

  static const std::unordered_set<std::string> kKnownKeys = {
      "version", "kind", "num_raw_features", "num_class", "objective",
      "has_clip_bounds", "clip_lo", "clip_hi", "fallback_intercept",
      "sig_scale", "l2_intercept", "l2_weights", "l2_top_col_indices"};
  std::unordered_map<std::string, std::string> kv;
  size_t primary_len = 0;
  bool saw_primary_len = false;
  while (next_line(&line)) {
    const size_t eq = line.find('=');
    if (eq == std::string::npos) {
      Log::Fatal("CompositeBoosting: malformed header line '%s'", line.c_str());
    }
    const std::string key = line.substr(0, eq);
    const std::string val = line.substr(eq + 1);
    if (key == "primary_len") {
      uint64_t plen = 0;
      if (!ParseStrictUint64(val, &plen)) {
        Log::Fatal("CompositeBoosting: invalid primary_len '%s'", val.c_str());
      }
      primary_len = static_cast<size_t>(plen);
      saw_primary_len = true;
      break;
    }
    if (!kKnownKeys.count(key)) {
      Log::Fatal("CompositeBoosting: unknown header key '%s'", key.c_str());
    }
    if (!kv.emplace(key, val).second) {
      Log::Fatal("CompositeBoosting: duplicate header key '%s'", key.c_str());
    }
  }
  if (!saw_primary_len) {
    Log::Fatal("CompositeBoosting: missing primary_len header");
  }
  auto require_key = [&](const char* k) -> const std::string& {
    auto it = kv.find(k);
    if (it == kv.end()) {
      Log::Fatal("CompositeBoosting: missing required header key '%s'", k);
    }
    return it->second;
  };
  if (require_key("version") != "1") {
    Log::Fatal("CompositeBoosting: unsupported text version '%s'", kv["version"].c_str());
  }
  const std::string& kind_s = require_key("kind");
  if (kind_s == "additive_residual") {
    kind_ = CompositeKind::kAdditiveResidual;
  } else if (kind_s == "l2_residual_stack") {
    kind_ = CompositeKind::kL2ResidualStack;
  } else {
    Log::Fatal("CompositeBoosting: unknown kind '%s'", kind_s.c_str());
  }
  if (!ParseStrictInt32(require_key("num_raw_features"), &num_raw_features_) ||
      !ParseStrictInt32(require_key("num_class"), &num_class_)) {
    Log::Fatal("CompositeBoosting: invalid integer header value");
  }
  objective_str_ = require_key("objective");
  int32_t clip_flag = 0;
  if (!ParseStrictInt32(require_key("has_clip_bounds"), &clip_flag) || (clip_flag != 0 && clip_flag != 1)) {
    Log::Fatal("CompositeBoosting: invalid has_clip_bounds '%s'", kv["has_clip_bounds"].c_str());
  }
  has_clip_bounds_ = (clip_flag != 0);
  if (!ParseStrictDouble(require_key("clip_lo"), &clip_lo_) ||
      !ParseStrictDouble(require_key("clip_hi"), &clip_hi_) ||
      !ParseStrictDouble(require_key("fallback_intercept"), &fallback_intercept_) ||
      !ParseStrictDouble(require_key("sig_scale"), &sig_scale_) ||
      !ParseStrictDouble(require_key("l2_intercept"), &l2_intercept_)) {
    Log::Fatal("CompositeBoosting: invalid floating-point header value");
  }
  l2_weights_.clear();
  if (kv.count("l2_weights") && !kv["l2_weights"].empty()) {
    for (const auto& tok : Common::Split(kv["l2_weights"].c_str(), ' ')) {
      double v = 0.0;
      if (!ParseStrictDouble(tok, &v)) {
        Log::Fatal("CompositeBoosting: invalid l2_weights entry '%s'", tok.c_str());
      }
      l2_weights_.push_back(v);
    }
  }
  l2_top_col_indices_.clear();
  if (kv.count("l2_top_col_indices") && !kv["l2_top_col_indices"].empty()) {
    for (const auto& tok : Common::Split(kv["l2_top_col_indices"].c_str(), ' ')) {
      int32_t v = 0;
      if (!ParseStrictInt32(tok, &v)) {
        Log::Fatal("CompositeBoosting: invalid l2_top_col_indices entry '%s'", tok.c_str());
      }
      l2_top_col_indices_.push_back(v);
    }
  }

  if (static_cast<size_t>(end - p) < primary_len) {
    Log::Fatal("CompositeBoosting: truncated primary payload");
  }
  primary_.reset();
  if (primary_len > 0) {
    primary_.reset(new GBDT());
    if (!primary_->LoadModelFromString(p, primary_len)) {
      Log::Fatal("CompositeBoosting: failed loading primary GBDT");
    }
    p += primary_len;
    if (p < end && *p == '\r') ++p;
    if (p < end && *p == '\n') ++p;
  }

  if (!next_line(&line) || !Common::StartsWith(line, "secondary_len=")) {
    Log::Fatal("CompositeBoosting: missing secondary_len header");
  }
  uint64_t slen_u64 = 0;
  if (!ParseStrictUint64(line.substr(14), &slen_u64)) {
    Log::Fatal("CompositeBoosting: invalid secondary_len '%s'", line.substr(14).c_str());
  }
  const size_t secondary_len = static_cast<size_t>(slen_u64);
  if (secondary_len == 0 || static_cast<size_t>(end - p) < secondary_len) {
    Log::Fatal("CompositeBoosting: truncated or empty secondary payload");
  }
  secondary_.reset(new GBDT());
  if (!secondary_->LoadModelFromString(p, secondary_len)) {
    Log::Fatal("CompositeBoosting: failed loading secondary GBDT");
  }
  p += secondary_len;
  if (p < end && *p == '\r') ++p;
  if (p < end && *p == '\n') ++p;
  if (!next_line(&line) || line != "end of composite") {
    Log::Fatal("CompositeBoosting: missing 'end of composite' footer");
  }

  // Validate state BEFORE allocating feature_names_ (prevents OOM on malicious num_raw_features).
  ValidateState();
  InitObjectiveFromString();
  const GBDT* schema_ref = (primary_ != nullptr) ? primary_.get() : secondary_.get();
  feature_names_ = ExtractRawFeatureNames(schema_ref, num_raw_features_);
  return true;
}

bool CompositeBoosting::LoadModelFromStringV2(const char* buffer, size_t len) {
  const char* p = buffer;
  const char* end = buffer + len;
  auto next_line = [&](std::string* out_line) -> bool {
    if (p >= end) return false;
    const char* start = p;
    while (p < end && *p != '\n' && *p != '\r') ++p;
    out_line->assign(start, static_cast<size_t>(p - start));
    if (p < end && *p == '\r') ++p;
    if (p < end && *p == '\n') ++p;
    return true;
  };
  static const std::unordered_set<std::string> kKnownV2Keys = {
      "version", "kind", "num_raw_features", "num_class", "objective",
      "has_clip_bounds", "clip_lo", "clip_hi", "linear_weight",
      "scalar_intercept", "temperature", "class_intercepts",
      "num_log1p_terms", "has_rff", "num_neural_terms", "num_signed_magnitude_terms", "num_feature_names"};
  std::unordered_map<std::string, std::string> kv;
  std::string line;
  bool saw_num_fnames = false;
  while (next_line(&line)) {
    const size_t eq = line.find('=');
    if (eq == std::string::npos) {
      Log::Fatal("CompositeBoosting (v2): malformed header line '%s'", line.c_str());
    }
    const std::string key = line.substr(0, eq);
    const std::string val = line.substr(eq + 1);
    if (!kKnownV2Keys.count(key)) {
      Log::Fatal("CompositeBoosting (v2): unknown header key '%s'", key.c_str());
    }
    if (!kv.emplace(key, val).second) {
      Log::Fatal("CompositeBoosting (v2): duplicate header key '%s'", key.c_str());
    }
    if (key == "num_feature_names") {
      saw_num_fnames = true;
      break;
    }
  }
  if (!saw_num_fnames) {
    Log::Fatal("CompositeBoosting (v2): missing num_feature_names header");
  }
  auto require_key = [&](const char* k) -> const std::string& {
    auto it = kv.find(k);
    if (it == kv.end()) {
      Log::Fatal("CompositeBoosting (v2): missing required header key '%s'", k);
    }
    return it->second;
  };
  const bool is_v3 = (require_key("version") == "3");
  if (!is_v3 && require_key("version") != "2") {
    Log::Fatal("CompositeBoosting (v2): expected version=2 or version=3");
  }
  uint64_t n_signed = 0;
  if (is_v3) {
    if (!ParseStrictUint64(require_key("num_signed_magnitude_terms"), &n_signed) || n_signed == 0 ||
        n_signed > kMaxHybridTerms) {
      Log::Fatal("CompositeBoosting (v3): num_signed_magnitude_terms must be in [1, %u]", kMaxHybridTerms);
    }
  } else if (kv.count("num_signed_magnitude_terms")) {
    Log::Fatal("CompositeBoosting (v2): num_signed_magnitude_terms needs version=3");
  }
  if (require_key("kind") != "hybrid_additive") {
    Log::Fatal("CompositeBoosting (v2): unknown kind '%s'", kv["kind"].c_str());
  }
  kind_ = CompositeKind::kHybridAdditive;
  if (!ParseStrictInt32(require_key("num_raw_features"), &num_raw_features_) ||
      !ParseStrictInt32(require_key("num_class"), &num_class_)) {
    Log::Fatal("CompositeBoosting (v2): invalid integer header value");
  }
  if (num_raw_features_ <= 0 || num_raw_features_ > kMaxRawFeatures) {
    Log::Fatal("CompositeBoosting (v2): num_raw_features (%d) out of range", num_raw_features_);
  }
  if (num_class_ <= 0 || num_class_ > 64) {
    Log::Fatal("CompositeBoosting (v2): num_class (%d) out of range", num_class_);
  }
  objective_str_ = require_key("objective");
  int32_t clip_flag = 0, has_rff_flag = 0;
  uint64_t n_log1p = 0, n_neural = 0, n_fnames = 0;
  if (!ParseStrictInt32(require_key("has_clip_bounds"), &clip_flag) || (clip_flag != 0 && clip_flag != 1) ||
      !ParseStrictInt32(require_key("has_rff"), &has_rff_flag) || (has_rff_flag != 0 && has_rff_flag != 1) ||
      !ParseStrictUint64(require_key("num_log1p_terms"), &n_log1p) ||
      !ParseStrictUint64(require_key("num_neural_terms"), &n_neural) ||
      !ParseStrictUint64(require_key("num_feature_names"), &n_fnames)) {
    Log::Fatal("CompositeBoosting (v2): invalid count/flag header value");
  }
  if (n_log1p > kMaxHybridTerms || n_neural > kMaxHybridTerms) {
    Log::Fatal("CompositeBoosting (v2): hybrid term count exceeds limit (%u)", kMaxHybridTerms);
  }
  if (n_fnames != 0 && n_fnames != static_cast<uint64_t>(num_raw_features_)) {
    Log::Fatal("CompositeBoosting (v2): num_feature_names (%" PRIu64 ") must be 0 or %d",
               n_fnames, num_raw_features_);
  }
  has_clip_bounds_ = (clip_flag != 0);
  if (!ParseStrictDouble(require_key("clip_lo"), &clip_lo_) ||
      !ParseStrictDouble(require_key("clip_hi"), &clip_hi_) ||
      !ParseStrictDouble(require_key("linear_weight"), &linear_weight_) ||
      !ParseStrictDouble(require_key("scalar_intercept"), &hybrid_scalar_intercept_) ||
      !ParseStrictDouble(require_key("temperature"), &temperature_)) {
    Log::Fatal("CompositeBoosting (v2): invalid floating-point header value");
  }
  hybrid_class_intercepts_.clear();
  if (kv.count("class_intercepts") && !kv["class_intercepts"].empty()) {
    for (const auto& tok : Common::Split(kv["class_intercepts"].c_str(), ' ')) {
      double v = 0.0;
      if (!ParseStrictDouble(tok, &v)) {
        Log::Fatal("CompositeBoosting (v2): invalid class_intercepts entry '%s'", tok.c_str());
      }
      hybrid_class_intercepts_.push_back(v);
    }
  }

  std::vector<std::string> parsed_fnames;
  if (n_fnames > 0) {
    parsed_fnames.reserve(static_cast<size_t>(n_fnames));
    for (uint64_t i = 0; i < n_fnames; ++i) {
      if (!next_line(&line) || !Common::StartsWith(line, "fn_len=")) {
        Log::Fatal("CompositeBoosting (v2): missing fn_len header");
      }
      uint64_t fn_len = 0;
      if (!ParseStrictUint64(line.substr(7), &fn_len) || fn_len > 4096 ||
          static_cast<size_t>(end - p) < static_cast<size_t>(fn_len)) {
        Log::Fatal("CompositeBoosting (v2): invalid or truncated feature name");
      }
      parsed_fnames.emplace_back(p, static_cast<size_t>(fn_len));
      p += static_cast<size_t>(fn_len);
      if (p < end && *p == '\r') ++p;
      if (p < end && *p == '\n') ++p;
    }
  }

  auto read_gbdt_section = [&](const char* prefix, std::unique_ptr<GBDT>* dst) {
    const size_t plen = std::strlen(prefix);
    if (!next_line(&line) || !Common::StartsWith(line, prefix)) {
      Log::Fatal("CompositeBoosting (v2): missing %s header", prefix);
    }
    uint64_t slen = 0;
    if (!ParseStrictUint64(line.substr(plen), &slen) ||
        static_cast<size_t>(end - p) < static_cast<size_t>(slen)) {
      Log::Fatal("CompositeBoosting (v2): invalid or truncated %s payload", prefix);
    }
    dst->reset();
    if (slen > 0) {
      dst->reset(new GBDT());
      if (!(*dst)->LoadModelFromString(p, static_cast<size_t>(slen))) {
        Log::Fatal("CompositeBoosting (v2): failed loading GBDT for %s", prefix);
      }
      p += static_cast<size_t>(slen);
      if (p < end && *p == '\r') ++p;
      if (p < end && *p == '\n') ++p;
    }
  };

  read_gbdt_section("primary_len=", &primary_);
  read_gbdt_section("secondary_len=", &secondary_);

  log1p_terms_.clear();
  log1p_terms_.reserve(static_cast<size_t>(n_log1p));
  for (uint64_t i = 0; i < n_log1p; ++i) {
    if (!next_line(&line) || !Common::StartsWith(line, "log1p_meta=")) {
      Log::Fatal("CompositeBoosting (v2): missing log1p_meta header");
    }
    const auto toks = Common::Split(line.substr(11).c_str(), ' ');
    if (toks.size() != 5) {
      Log::Fatal("CompositeBoosting (v2): malformed log1p_meta line");
    }
    HybridLog1pTerm term;
    uint64_t blen = 0;
    if (!ParseStrictDouble(toks[0], &term.weight) ||
        !ParseStrictDouble(toks[1], &term.smearing) ||
        !ParseStrictDouble(toks[2], &term.z_lo) ||
        !ParseStrictDouble(toks[3], &term.z_hi) ||
        !ParseStrictUint64(toks[4], &blen) || blen == 0 ||
        static_cast<size_t>(end - p) < static_cast<size_t>(blen)) {
      Log::Fatal("CompositeBoosting (v2): invalid or truncated log1p term");
    }
    term.booster.reset(new GBDT());
    if (!term.booster->LoadModelFromString(p, static_cast<size_t>(blen))) {
      Log::Fatal("CompositeBoosting (v2): failed loading log1p GBDT");
    }
    p += static_cast<size_t>(blen);
    if (p < end && *p == '\r') ++p;
    if (p < end && *p == '\n') ++p;
    log1p_terms_.push_back(std::move(term));
  }

  auto parse_int32_list = [](const std::string& s, std::vector<int32_t>* out, const char* what) {
    out->clear();
    if (s.empty()) return;
    for (const auto& tok : Common::Split(s.c_str(), ' ')) {
      int32_t v = 0;
      if (!ParseStrictInt32(tok, &v)) {
        Log::Fatal("CompositeBoosting (v2): invalid %s entry '%s'", what, tok.c_str());
      }
      out->push_back(v);
    }
  };

  rff_term_.reset();
  if (has_rff_flag != 0) {
    auto rt = std::make_unique<HybridRFFTerm>();
    if (!next_line(&line) || !Common::StartsWith(line, "rff_weight=") ||
        !ParseStrictDouble(line.substr(11), &rt->weight)) {
      Log::Fatal("CompositeBoosting (v2): missing/invalid rff_weight");
    }
    if (!next_line(&line) || !Common::StartsWith(line, "rff_col_indices=")) {
      Log::Fatal("CompositeBoosting (v2): missing rff_col_indices");
    }
    parse_int32_list(line.substr(16), &rt->col_indices, "rff_col_indices");
    if (!next_line(&line) || !Common::StartsWith(line, "rff_b64_len=")) {
      Log::Fatal("CompositeBoosting (v2): missing rff_b64_len");
    }
    uint64_t b64_len = 0;
    if (!ParseStrictUint64(line.substr(12), &b64_len) || b64_len == 0 ||
        static_cast<size_t>(end - p) < static_cast<size_t>(b64_len)) {
      Log::Fatal("CompositeBoosting (v2): invalid or truncated rff_b64 payload");
    }
    std::vector<uint8_t> rff_raw;
    if (!Base64Decode(p, static_cast<size_t>(b64_len), &rff_raw)) {
      Log::Fatal("CompositeBoosting (v2): invalid base64 in rff payload");
    }
    p += static_cast<size_t>(b64_len);
    if (p < end && *p == '\r') ++p;
    if (p < end && *p == '\n') ++p;
    rt->model = RFFKernelModelData::FromBytes(rff_raw.data(), static_cast<int64_t>(rff_raw.size()));
    rff_term_ = std::move(rt);
  }

  neural_terms_.clear();
  neural_terms_.reserve(static_cast<size_t>(n_neural));
  for (uint64_t i = 0; i < n_neural; ++i) {
    HybridNeuralTerm nt;
    if (!next_line(&line) || !Common::StartsWith(line, "neural_weight=") ||
        !ParseStrictDouble(line.substr(14), &nt.weight)) {
      Log::Fatal("CompositeBoosting (v2): missing/invalid neural_weight");
    }
    if (!next_line(&line) || !Common::StartsWith(line, "neural_num_col_indices=")) {
      Log::Fatal("CompositeBoosting (v2): missing neural_num_col_indices");
    }
    parse_int32_list(line.substr(23), &nt.num_col_indices, "neural_num_col_indices");
    if (!next_line(&line) || !Common::StartsWith(line, "neural_cat_col_indices=")) {
      Log::Fatal("CompositeBoosting (v2): missing neural_cat_col_indices");
    }
    parse_int32_list(line.substr(23), &nt.cat_col_indices, "neural_cat_col_indices");
    if (!next_line(&line) || !Common::StartsWith(line, "neural_b64_len=")) {
      Log::Fatal("CompositeBoosting (v2): missing neural_b64_len");
    }
    uint64_t b64_len = 0;
    if (!ParseStrictUint64(line.substr(15), &b64_len) || b64_len == 0 ||
        static_cast<size_t>(end - p) < static_cast<size_t>(b64_len)) {
      Log::Fatal("CompositeBoosting (v2): invalid or truncated neural_b64 payload");
    }
    std::vector<uint8_t> nt_raw;
    if (!Base64Decode(p, static_cast<size_t>(b64_len), &nt_raw)) {
      Log::Fatal("CompositeBoosting (v2): invalid base64 in neural payload");
    }
    p += static_cast<size_t>(b64_len);
    if (p < end && *p == '\r') ++p;
    if (p < end && *p == '\n') ++p;
    nt.model = NeuralTabularModelData::FromBytes(nt_raw.data(), static_cast<int64_t>(nt_raw.size()));
    neural_terms_.push_back(std::move(nt));
  }

  signed_terms_.clear();
  signed_terms_.reserve(static_cast<size_t>(n_signed));
  for (uint64_t i = 0; i < n_signed; ++i) {
    static const std::string kPrefix = "signed_magnitude_meta=";
    if (!next_line(&line) || !Common::StartsWith(line, kPrefix)) {
      Log::Fatal("CompositeBoosting (v3): missing signed_magnitude_meta header");
    }
    const auto toks = Common::Split(line.substr(kPrefix.size()).c_str(), ' ');
    HybridSignedMagnitudeTerm term;
    uint64_t lens[2] = {0, 0};
    if (toks.size() != 4 || !ParseStrictDouble(toks[0], &term.weight) ||
        !ParseStrictDouble(toks[1], &term.magnitude_cap) || !ParseStrictUint64(toks[2], &lens[0]) ||
        !ParseStrictUint64(toks[3], &lens[1])) {
      Log::Fatal("CompositeBoosting (v3): malformed signed_magnitude_meta line");
    }
    std::unique_ptr<GBDT>* heads[2] = {&term.size, &term.direction};
    for (int h = 0; h < 2; ++h) {
      if (lens[h] == 0 || static_cast<uint64_t>(end - p) < lens[h]) {
        Log::Fatal("CompositeBoosting (v3): invalid or truncated signed magnitude term");
      }
      heads[h]->reset(new GBDT());
      if (!(*heads[h])->LoadModelFromString(p, static_cast<size_t>(lens[h]))) {
        Log::Fatal("CompositeBoosting (v3): failed loading a signed magnitude GBDT");
      }
      p += static_cast<size_t>(lens[h]);
      if (p < end && *p == '\r') ++p;
      if (p < end && *p == '\n') ++p;
    }
    signed_terms_.push_back(std::move(term));
  }

  if (!next_line(&line) || line != "end of composite") {
    Log::Fatal("CompositeBoosting (v2): missing 'end of composite' footer");
  }

  ValidateState();
  InitObjectiveFromString();
  if (!parsed_fnames.empty()) {
    feature_names_ = std::move(parsed_fnames);
  } else {
    feature_names_ = ExtractRawFeatureNames(SchemaReference(), num_raw_features_);
  }
  return true;
}

std::string CompositeBoosting::SaveModelToBinary(int start_iteration, int num_iterations,
                                                 int feature_importance_type,
                                                 bool with_stats, bool with_diagnostics,
                                                 bool f32_leaves, int compress_level) const {
  (void)ResolvePredictRange(start_iteration, num_iterations, false);
  if (kind_ == CompositeKind::kHybridAdditive) {
    return SaveModelToBinaryV2(feature_importance_type, with_stats, with_diagnostics, f32_leaves, compress_level);
  }
  const std::string p_bin =
      (primary_ != nullptr)
          ? primary_->SaveModelToBinary(0, -1, feature_importance_type, with_stats, with_diagnostics, f32_leaves,
                                        compress_level)
          : std::string();
  const std::string s_bin =
      secondary_->SaveModelToBinary(0, -1, feature_importance_type, with_stats, with_diagnostics, f32_leaves,
                                    compress_level);

  FALB::ByteWriter w;
  w.Reserve(128 + objective_str_.size() + l2_weights_.size() * sizeof(double) +
            l2_top_col_indices_.size() * sizeof(int32_t) + p_bin.size() + s_bin.size());
  w.WriteBytes(kBinaryMagic, 4);
  w.Write(static_cast<uint32_t>(kBinaryVersionV1));
  w.Write(static_cast<uint32_t>(kind_));
  w.Write(static_cast<int32_t>(num_raw_features_));
  w.Write(static_cast<int32_t>(num_class_));
  w.Write(static_cast<uint8_t>(has_clip_bounds_ ? 1u : 0u));
  w.Write(static_cast<uint8_t>(0u));
  w.Write(static_cast<uint16_t>(0u));
  w.Write(clip_lo_);
  w.Write(clip_hi_);
  w.Write(fallback_intercept_);
  w.Write(sig_scale_);
  w.Write(l2_intercept_);
  w.Write(static_cast<uint32_t>(objective_str_.size()));
  w.Write(static_cast<uint32_t>(l2_weights_.size()));
  w.Write(static_cast<uint32_t>(l2_top_col_indices_.size()));
  w.Write(static_cast<uint64_t>(p_bin.size()));
  w.Write(static_cast<uint64_t>(s_bin.size()));
  if (!objective_str_.empty()) {
    w.WriteBytes(objective_str_.data(), objective_str_.size());
  }
  if (!l2_weights_.empty()) {
    w.WriteArray(l2_weights_.data(), l2_weights_.size());
  }
  if (!l2_top_col_indices_.empty()) {
    w.WriteArray(l2_top_col_indices_.data(), l2_top_col_indices_.size());
  }
  if (!p_bin.empty()) {
    w.WriteBytes(p_bin.data(), p_bin.size());
  }
  if (!s_bin.empty()) {
    w.WriteBytes(s_bin.data(), s_bin.size());
  }
  const auto& buf = w.buffer();
  return std::string(buf.data(), buf.size());
}

std::string CompositeBoosting::SaveModelToBinaryV2(int feature_importance_type,
                                                   bool with_stats, bool with_diagnostics,
                                                   bool f32_leaves, int compress_level) const {
  const std::string p_bin =
      (primary_ != nullptr)
          ? primary_->SaveModelToBinary(0, -1, feature_importance_type, with_stats, with_diagnostics, f32_leaves,
                                        compress_level)
          : std::string();
  const std::string s_bin =
      (secondary_ != nullptr)
          ? secondary_->SaveModelToBinary(0, -1, feature_importance_type, with_stats, with_diagnostics, f32_leaves,
                                          compress_level)
          : std::string();

  std::vector<std::string> log1p_bins;
  log1p_bins.reserve(log1p_terms_.size());
  for (const auto& lt : log1p_terms_) {
    log1p_bins.push_back(lt.booster->SaveModelToBinary(0, -1, feature_importance_type, with_stats, with_diagnostics,
                                                       f32_leaves, compress_level));
  }
  std::vector<uint8_t> rff_bin;
  if (rff_term_ != nullptr) {
    rff_bin = rff_term_->model->ToBytes();
  }
  std::vector<std::vector<uint8_t>> neural_bins;
  neural_bins.reserve(neural_terms_.size());
  for (const auto& nt : neural_terms_) {
    neural_bins.push_back(nt.model->ToBytes());
  }

  const bool emit_fnames = (static_cast<int>(feature_names_.size()) == num_raw_features_);
  FALB::ByteWriter w;
  w.Reserve(256 + objective_str_.size() + p_bin.size() + s_bin.size() + rff_bin.size());
  // 112-byte fixed v2 header
  w.WriteBytes(kBinaryMagic, 4);                                       // [0..4)
  w.Write(static_cast<uint32_t>(signed_terms_.empty() ? kBinaryVersion : kBinaryVersionV3));  // [4..8)
  w.Write(static_cast<uint64_t>(0u));                                  // [8..16) patched with total_payload_bytes
  w.Write(static_cast<uint32_t>(kind_));                               // [16..20)
  w.Write(static_cast<int32_t>(num_raw_features_));                    // [20..24)
  w.Write(static_cast<int32_t>(num_class_));                           // [24..28)
  w.Write(static_cast<uint8_t>(has_clip_bounds_ ? 1u : 0u));           // [28..29)
  w.Write(static_cast<uint8_t>(rff_term_ != nullptr ? 1u : 0u));       // [29..30)
  w.Write(static_cast<uint16_t>(0u));                                  // [30..32)
  w.Write(clip_lo_);                                                   // [32..40)
  w.Write(clip_hi_);                                                   // [40..48)
  w.Write(linear_weight_);                                             // [48..56)
  w.Write(hybrid_scalar_intercept_);                                   // [56..64)
  w.Write(temperature_);                                               // [64..72)
  w.Write(static_cast<uint32_t>(objective_str_.size()));               // [72..76)
  w.Write(static_cast<uint32_t>(hybrid_class_intercepts_.size()));     // [76..80)
  w.Write(static_cast<uint32_t>(log1p_terms_.size()));                 // [80..84)
  w.Write(static_cast<uint32_t>(neural_terms_.size()));                // [84..88)
  w.Write(static_cast<uint32_t>(emit_fnames ? feature_names_.size() : 0u));  // [88..92)
  w.Write(static_cast<uint32_t>(signed_terms_.size()));                // [92..96) 0 in v2, > 0 in v3
  w.Write(static_cast<uint64_t>(p_bin.size()));                        // [96..104)
  w.Write(static_cast<uint64_t>(s_bin.size()));                        // [104..112)

  if (!objective_str_.empty()) {
    w.WriteBytes(objective_str_.data(), objective_str_.size());
  }
  if (!hybrid_class_intercepts_.empty()) {
    w.WriteArray(hybrid_class_intercepts_.data(), hybrid_class_intercepts_.size());
  }
  if (emit_fnames) {
    for (const auto& fn : feature_names_) {
      w.Write(static_cast<uint32_t>(fn.size()));
      if (!fn.empty()) w.WriteBytes(fn.data(), fn.size());
    }
  }
  if (!p_bin.empty()) {
    w.WriteBytes(p_bin.data(), p_bin.size());
  }
  if (!s_bin.empty()) {
    w.WriteBytes(s_bin.data(), s_bin.size());
  }
  for (size_t i = 0; i < log1p_terms_.size(); ++i) {
    const auto& lt = log1p_terms_[i];
    const auto& lb = log1p_bins[i];
    w.Write(lt.weight);
    w.Write(lt.smearing);
    w.Write(lt.z_lo);
    w.Write(lt.z_hi);
    w.Write(static_cast<uint64_t>(lb.size()));
    if (!lb.empty()) w.WriteBytes(lb.data(), lb.size());
  }
  if (rff_term_ != nullptr) {
    w.Write(rff_term_->weight);
    w.Write(static_cast<uint32_t>(rff_term_->col_indices.size()));
    if (!rff_term_->col_indices.empty()) {
      w.WriteArray(rff_term_->col_indices.data(), rff_term_->col_indices.size());
    }
    w.Write(static_cast<uint64_t>(rff_bin.size()));
    if (!rff_bin.empty()) {
      w.WriteBytes(reinterpret_cast<const char*>(rff_bin.data()), rff_bin.size());
    }
  }
  for (size_t i = 0; i < neural_terms_.size(); ++i) {
    const auto& nt = neural_terms_[i];
    const auto& nb = neural_bins[i];
    w.Write(nt.weight);
    w.Write(static_cast<uint32_t>(nt.num_col_indices.size()));
    w.Write(static_cast<uint32_t>(nt.cat_col_indices.size()));
    if (!nt.num_col_indices.empty()) {
      w.WriteArray(nt.num_col_indices.data(), nt.num_col_indices.size());
    }
    if (!nt.cat_col_indices.empty()) {
      w.WriteArray(nt.cat_col_indices.data(), nt.cat_col_indices.size());
    }
    w.Write(static_cast<uint64_t>(nb.size()));
    if (!nb.empty()) {
      w.WriteBytes(reinterpret_cast<const char*>(nb.data()), nb.size());
    }
  }
  for (const auto& st : signed_terms_) {
    w.Write(st.weight);
    w.Write(st.magnitude_cap);
    for (const GBDT* head : {st.size.get(), st.direction.get()}) {
      const std::string bin = head->SaveModelToBinary(0, -1, feature_importance_type, with_stats, with_diagnostics,
                                                      f32_leaves, compress_level);
      w.Write(static_cast<uint64_t>(bin.size()));
      w.WriteBytes(bin.data(), bin.size());
    }
  }

  const auto& buf = w.buffer();
  std::string out(buf.data(), buf.size());
  const uint64_t total_payload_bytes = static_cast<uint64_t>(out.size());
  std::memcpy(&out[8], &total_payload_bytes, sizeof(uint64_t));
  return out;
}

bool CompositeBoosting::LoadModelFromBinary(const char* buffer, size_t len) {
  ResetAllFields();
  if (buffer == nullptr || len < 8 || std::memcmp(buffer, kBinaryMagic, 4) != 0) {
    Log::Fatal("CompositeBoosting: not a valid FLCC composite binary model (bad magic)");
  }
  uint32_t version = 0;
  std::memcpy(&version, buffer + 4, sizeof(uint32_t));
  if (version == kBinaryVersion || version == kBinaryVersionV3) {
    return LoadModelFromBinaryV2(buffer, len);
  }
  if (version != kBinaryVersionV1) {
    Log::Fatal("CompositeBoosting: unsupported FLCC binary version %u (expected 1 to %u)",
               version, kBinaryVersionV3);
  }

  FALB::ByteReader r(buffer, len);
  size_t off = 8;
  auto read_pod = [&](auto* dst, const char* what) {
    const auto view = r.View<std::decay_t<decltype(*dst)>>(off, 1, what);
    *dst = view[0];
    off += sizeof(*dst);
  };
  uint32_t kind_u32 = 0;
  uint8_t clip_u8 = 0, pad_u8 = 0;
  uint16_t pad_u16 = 0;
  uint32_t obj_len = 0, w_len = 0, top_len = 0;
  uint64_t p_len = 0, s_len = 0;

  read_pod(&kind_u32, "kind");
  if (kind_u32 != static_cast<uint32_t>(CompositeKind::kAdditiveResidual) &&
      kind_u32 != static_cast<uint32_t>(CompositeKind::kL2ResidualStack)) {
    Log::Fatal("CompositeBoosting: unknown v1 binary kind %u", kind_u32);
  }
  kind_ = static_cast<CompositeKind>(kind_u32);
  read_pod(&num_raw_features_, "num_raw_features");
  read_pod(&num_class_, "num_class");
  read_pod(&clip_u8, "has_clip_bounds");
  read_pod(&pad_u8, "pad_u8");
  read_pod(&pad_u16, "pad_u16");
  has_clip_bounds_ = (clip_u8 != 0);
  read_pod(&clip_lo_, "clip_lo");
  read_pod(&clip_hi_, "clip_hi");
  read_pod(&fallback_intercept_, "fallback_intercept");
  read_pod(&sig_scale_, "sig_scale");
  read_pod(&l2_intercept_, "l2_intercept");
  read_pod(&obj_len, "obj_len");
  read_pod(&w_len, "w_len");
  read_pod(&top_len, "top_len");
  read_pod(&p_len, "p_len");
  read_pod(&s_len, "s_len");

  objective_str_.assign(r.Bytes(off, obj_len, "objective_str"), obj_len);
  off += obj_len;

  if (w_len > 0) {
    const auto w_view = r.View<double>(off, w_len, "l2_weights");
    l2_weights_.resize(w_len);
    w_view.CopyTo(l2_weights_.data());
    off += static_cast<size_t>(w_len) * sizeof(double);
  }
  if (top_len > 0) {
    const auto top_view = r.View<int32_t>(off, top_len, "l2_top_col_indices");
    l2_top_col_indices_.resize(top_len);
    top_view.CopyTo(l2_top_col_indices_.data());
    off += static_cast<size_t>(top_len) * sizeof(int32_t);
  }

  primary_.reset();
  if (p_len > 0) {
    const char* p_bytes = r.Bytes(off, p_len, "primary_falb");
    off += static_cast<size_t>(p_len);
    primary_.reset(new GBDT());
    if (!primary_->LoadModelFromBinary(p_bytes, static_cast<size_t>(p_len))) {
      Log::Fatal("CompositeBoosting: failed loading primary FALB payload");
    }
  }
  if (s_len == 0) {
    Log::Fatal("CompositeBoosting: corrupt FLCC binary (empty secondary FALB payload)");
  }
  const char* s_bytes = r.Bytes(off, s_len, "secondary_falb");
  off += static_cast<size_t>(s_len);
  secondary_.reset(new GBDT());
  if (!secondary_->LoadModelFromBinary(s_bytes, static_cast<size_t>(s_len))) {
    Log::Fatal("CompositeBoosting: failed loading secondary FALB payload");
  }

  // Validate state BEFORE allocating feature_names_ (prevents OOM on malicious num_raw_features).
  ValidateState();
  InitObjectiveFromString();
  const GBDT* schema_ref = (primary_ != nullptr) ? primary_.get() : secondary_.get();
  feature_names_ = ExtractRawFeatureNames(schema_ref, num_raw_features_);
  return true;
}

bool CompositeBoosting::LoadModelFromBinaryV2(const char* buffer, size_t len) {
  constexpr size_t kV2HeaderSize = 112;
  if (len < kV2HeaderSize) {
    Log::Fatal("CompositeBoosting (v2): truncated FLCC v2 header (%zu < %zu bytes)", len, kV2HeaderSize);
  }
  uint64_t total_payload_bytes = 0;
  std::memcpy(&total_payload_bytes, buffer + 8, sizeof(uint64_t));
  if (total_payload_bytes < kV2HeaderSize || total_payload_bytes > static_cast<uint64_t>(len)) {
    Log::Fatal("CompositeBoosting (v2): invalid total_payload_bytes %" PRIu64 " (buffer len=%zu)",
               total_payload_bytes, len);
  }
  FALB::ByteReader r(buffer, static_cast<size_t>(total_payload_bytes));
  size_t off = 16;
  auto read_pod = [&](auto* dst, const char* what) {
    const auto view = r.View<std::decay_t<decltype(*dst)>>(off, 1, what);
    *dst = view[0];
    off += sizeof(*dst);
  };

  uint32_t kind_u32 = 0;
  uint8_t clip_u8 = 0, rff_u8 = 0;
  uint16_t reserved = 0;
  uint32_t obj_len = 0, ci_len = 0, n_log1p = 0, n_neural = 0, n_fnames = 0, n_signed = 0, version = 0;
  std::memcpy(&version, buffer + 4, sizeof(uint32_t));
  uint64_t p_len = 0, s_len = 0;

  read_pod(&kind_u32, "kind");
  if (kind_u32 != static_cast<uint32_t>(CompositeKind::kHybridAdditive)) {
    Log::Fatal("CompositeBoosting (v2): unsupported FLCC v2 kind %u", kind_u32);
  }
  kind_ = static_cast<CompositeKind>(kind_u32);
  read_pod(&num_raw_features_, "num_raw_features");
  read_pod(&num_class_, "num_class");
  read_pod(&clip_u8, "has_clip_bounds");
  read_pod(&rff_u8, "has_rff");
  read_pod(&reserved, "reserved");
  if ((clip_u8 != 0 && clip_u8 != 1) || (rff_u8 != 0 && rff_u8 != 1) || reserved != 0) {
    Log::Fatal("CompositeBoosting (v2): invalid header flags/reserved bits");
  }
  has_clip_bounds_ = (clip_u8 != 0);
  read_pod(&clip_lo_, "clip_lo");
  read_pod(&clip_hi_, "clip_hi");
  read_pod(&linear_weight_, "linear_weight");
  read_pod(&hybrid_scalar_intercept_, "scalar_intercept");
  read_pod(&temperature_, "temperature");
  read_pod(&obj_len, "obj_len");
  read_pod(&ci_len, "class_intercepts_len");
  read_pod(&n_log1p, "num_log1p_terms");
  read_pod(&n_neural, "num_neural_terms");
  read_pod(&n_fnames, "num_feature_names");
  read_pod(&n_signed, "num_signed_magnitude_terms");
  read_pod(&p_len, "primary_len");
  read_pod(&s_len, "secondary_len");

  if ((version == kBinaryVersionV3) != (n_signed != 0) || n_signed > kMaxHybridTerms) {
    Log::Fatal("CompositeBoosting (v%u): invalid number of signed magnitude terms (%u)", version, n_signed);
  }
  if (num_raw_features_ <= 0 || num_raw_features_ > kMaxRawFeatures) {
    Log::Fatal("CompositeBoosting (v2): num_raw_features (%d) out of range", num_raw_features_);
  }
  if (num_class_ <= 0 || num_class_ > 64) {
    Log::Fatal("CompositeBoosting (v2): num_class (%d) out of range", num_class_);
  }
  if (obj_len > 4096) {
    Log::Fatal("CompositeBoosting (v2): objective_str length (%u) exceeds limit", obj_len);
  }
  if (ci_len != 0 && ci_len != static_cast<uint32_t>(num_class_)) {
    Log::Fatal("CompositeBoosting (v2): class_intercepts_len (%u) must be 0 or num_class (%d)", ci_len, num_class_);
  }
  if (n_log1p > kMaxHybridTerms || n_neural > kMaxHybridTerms) {
    Log::Fatal("CompositeBoosting (v2): term count exceeds limit (%u)", kMaxHybridTerms);
  }
  if (n_fnames != 0 && n_fnames != static_cast<uint32_t>(num_raw_features_)) {
    Log::Fatal("CompositeBoosting (v2): num_feature_names (%u) must be 0 or num_raw_features (%d)",
               n_fnames, num_raw_features_);
  }

  objective_str_.assign(r.Bytes(off, obj_len, "objective_str"), obj_len);
  off += obj_len;

  hybrid_class_intercepts_.resize(ci_len);
  if (ci_len > 0) {
    r.View<double>(off, ci_len, "class_intercepts").CopyTo(hybrid_class_intercepts_.data());
    off += static_cast<size_t>(ci_len) * sizeof(double);
  }

  std::vector<std::string> parsed_fnames;
  if (n_fnames > 0) {
    parsed_fnames.reserve(n_fnames);
    for (uint32_t i = 0; i < n_fnames; ++i) {
      uint32_t fn_len = 0;
      read_pod(&fn_len, "feature_name_len");
      if (fn_len > 4096) {
        Log::Fatal("CompositeBoosting (v2): feature name length (%u) exceeds limit", fn_len);
      }
      const char* fn_ptr = r.Bytes(off, fn_len, "feature_name");
      off += fn_len;
      parsed_fnames.emplace_back(fn_ptr, fn_len);
    }
  }

  if (p_len > 0) {
    const char* p_bytes = r.Bytes(off, p_len, "primary_falb");
    off += static_cast<size_t>(p_len);
    primary_.reset(new GBDT());
    if (!primary_->LoadModelFromBinary(p_bytes, static_cast<size_t>(p_len))) {
      Log::Fatal("CompositeBoosting (v2): failed loading primary FALB payload");
    }
  }
  if (s_len > 0) {
    const char* s_bytes = r.Bytes(off, s_len, "secondary_falb");
    off += static_cast<size_t>(s_len);
    secondary_.reset(new GBDT());
    if (!secondary_->LoadModelFromBinary(s_bytes, static_cast<size_t>(s_len))) {
      Log::Fatal("CompositeBoosting (v2): failed loading secondary FALB payload");
    }
  }

  log1p_terms_.reserve(n_log1p);
  for (uint32_t i = 0; i < n_log1p; ++i) {
    HybridLog1pTerm lt;
    uint64_t l_len = 0;
    read_pod(&lt.weight, "log1p_weight");
    read_pod(&lt.smearing, "log1p_smearing");
    read_pod(&lt.z_lo, "log1p_z_lo");
    read_pod(&lt.z_hi, "log1p_z_hi");
    read_pod(&l_len, "log1p_falb_len");
    if (l_len == 0) {
      Log::Fatal("CompositeBoosting (v2): empty log1p FALB payload");
    }
    const char* l_bytes = r.Bytes(off, l_len, "log1p_falb");
    off += static_cast<size_t>(l_len);
    lt.booster.reset(new GBDT());
    if (!lt.booster->LoadModelFromBinary(l_bytes, static_cast<size_t>(l_len))) {
      Log::Fatal("CompositeBoosting (v2): failed loading log1p FALB payload");
    }
    log1p_terms_.push_back(std::move(lt));
  }

  if (rff_u8 != 0) {
    auto rt = std::make_unique<HybridRFFTerm>();
    uint32_t n_cols = 0;
    uint64_t rff_len = 0;
    read_pod(&rt->weight, "rff_weight");
    read_pod(&n_cols, "rff_num_cols");
    if (n_cols == 0 || n_cols > static_cast<uint32_t>(rff_detail::kMaxTotalFeatures)) {
      Log::Fatal("CompositeBoosting (v2): invalid rff_num_cols %u", n_cols);
    }
    rt->col_indices.resize(n_cols);
    r.View<int32_t>(off, n_cols, "rff_col_indices").CopyTo(rt->col_indices.data());
    off += static_cast<size_t>(n_cols) * sizeof(int32_t);
    read_pod(&rff_len, "rff_bytes_len");
    if (rff_len == 0) {
      Log::Fatal("CompositeBoosting (v2): empty RFF payload");
    }
    const char* rff_ptr = r.Bytes(off, rff_len, "rff_bytes");
    off += static_cast<size_t>(rff_len);
    rt->model = RFFKernelModelData::FromBytes(reinterpret_cast<const uint8_t*>(rff_ptr),
                                              static_cast<int64_t>(rff_len));
    rff_term_ = std::move(rt);
  }

  neural_terms_.reserve(n_neural);
  for (uint32_t i = 0; i < n_neural; ++i) {
    HybridNeuralTerm nt;
    uint32_t n_num_cols = 0, n_cat_cols = 0;
    uint64_t nt_len = 0;
    read_pod(&nt.weight, "neural_weight");
    read_pod(&n_num_cols, "neural_n_num_cols");
    read_pod(&n_cat_cols, "neural_n_cat_cols");
    if (n_num_cols > static_cast<uint32_t>(NeuralTabularModelData::kMaxDIn) ||
        n_cat_cols > static_cast<uint32_t>(NeuralTabularModelData::kMaxDIn)) {
      Log::Fatal("CompositeBoosting (v2): neural column count exceeds limit");
    }
    nt.num_col_indices.resize(n_num_cols);
    if (n_num_cols > 0) {
      r.View<int32_t>(off, n_num_cols, "neural_num_col_indices").CopyTo(nt.num_col_indices.data());
      off += static_cast<size_t>(n_num_cols) * sizeof(int32_t);
    }
    nt.cat_col_indices.resize(n_cat_cols);
    if (n_cat_cols > 0) {
      r.View<int32_t>(off, n_cat_cols, "neural_cat_col_indices").CopyTo(nt.cat_col_indices.data());
      off += static_cast<size_t>(n_cat_cols) * sizeof(int32_t);
    }
    read_pod(&nt_len, "neural_bytes_len");
    if (nt_len == 0) {
      Log::Fatal("CompositeBoosting (v2): empty neural payload");
    }
    const char* nt_ptr = r.Bytes(off, nt_len, "neural_bytes");
    off += static_cast<size_t>(nt_len);
    nt.model = NeuralTabularModelData::FromBytes(reinterpret_cast<const uint8_t*>(nt_ptr),
                                                 static_cast<int64_t>(nt_len));
    neural_terms_.push_back(std::move(nt));
  }

  signed_terms_.reserve(n_signed);
  for (uint32_t i = 0; i < n_signed; ++i) {
    HybridSignedMagnitudeTerm term;
    read_pod(&term.weight, "signed_magnitude_weight");
    read_pod(&term.magnitude_cap, "signed_magnitude_cap");
    for (std::unique_ptr<GBDT>* head : {&term.size, &term.direction}) {
      uint64_t head_len = 0;
      read_pod(&head_len, "signed_magnitude_falb_len");
      if (head_len == 0) {
        Log::Fatal("CompositeBoosting (v3): empty signed magnitude FALB payload");
      }
      const char* head_bytes = r.Bytes(off, head_len, "signed_magnitude_falb");
      off += static_cast<size_t>(head_len);
      head->reset(new GBDT());
      if (!(*head)->LoadModelFromBinary(head_bytes, static_cast<size_t>(head_len))) {
        Log::Fatal("CompositeBoosting (v3): failed loading a signed magnitude FALB payload");
      }
    }
    signed_terms_.push_back(std::move(term));
  }

  if (off != static_cast<size_t>(total_payload_bytes)) {
    Log::Fatal("CompositeBoosting (v2): unconsumed bytes inside FLCC v2 payload (consumed %zu, expected %" PRIu64 ")",
               off, total_payload_bytes);
  }

  ValidateState();
  InitObjectiveFromString();
  if (!parsed_fnames.empty()) {
    feature_names_ = std::move(parsed_fnames);
  } else {
    feature_names_ = ExtractRawFeatureNames(SchemaReference(), num_raw_features_);
  }
  return true;
}

std::unique_ptr<Boosting> CompositeBoosting::Clone(int start_iteration, int num_iteration) const {
  (void)ResolvePredictRange(start_iteration, num_iteration, false);
  if (kind_ == CompositeKind::kAdditiveResidual) {
    return CreateAdditive(primary_.get(), secondary_.get(), has_clip_bounds_, clip_lo_, clip_hi_,
                          fallback_intercept_, objective_str_);
  }
  if (kind_ == CompositeKind::kL2ResidualStack) {
    return CreateL2Stack(primary_.get(), secondary_.get(), l2_weights_, l2_intercept_, sig_scale_,
                         l2_top_col_indices_, objective_str_);
  }
  std::vector<HybridLog1pSpec> log_specs;
  log_specs.reserve(log1p_terms_.size());
  for (const auto& lt : log1p_terms_) {
    HybridLog1pSpec sp;
    sp.booster = lt.booster.get();
    sp.weight = lt.weight;
    sp.smearing = lt.smearing;
    sp.z_lo = lt.z_lo;
    sp.z_hi = lt.z_hi;
    log_specs.push_back(sp);
  }
  HybridRFFSpec rff_sp;
  const HybridRFFSpec* rff_ptr = nullptr;
  if (rff_term_ != nullptr) {
    rff_sp.model = rff_term_->model.get();
    rff_sp.col_indices = rff_term_->col_indices;
    rff_sp.weight = rff_term_->weight;
    rff_ptr = &rff_sp;
  }
  std::vector<HybridNeuralSpec> nt_specs;
  nt_specs.reserve(neural_terms_.size());
  for (const auto& nt : neural_terms_) {
    HybridNeuralSpec sp;
    sp.model = nt.model.get();
    sp.num_col_indices = nt.num_col_indices;
    sp.cat_col_indices = nt.cat_col_indices;
    sp.weight = nt.weight;
    nt_specs.push_back(std::move(sp));
  }
  const bool is_bin = (num_class_ == 1 && Common::StartsWith(objective_str_, "binary"));
  std::unique_ptr<CompositeBoosting> copy =
      CreateHybrid(num_raw_features_, primary_.get(), secondary_.get(), linear_weight_,
                   has_clip_bounds_, clip_lo_, clip_hi_, log_specs, rff_ptr, nt_specs,
                   hybrid_scalar_intercept_, hybrid_class_intercepts_, temperature_,
                   is_bin, num_class_, objective_str_, feature_names_);
  copy->signed_terms_.reserve(signed_terms_.size());
  for (const auto& st : signed_terms_) {
    HybridSignedMagnitudeTerm term;
    term.size = CloneGBDT(st.size.get());
    term.direction = CloneGBDT(st.direction.get());
    term.weight = st.weight;
    term.magnitude_cap = st.magnitude_cap;
    copy->signed_terms_.push_back(std::move(term));
  }
  return copy;
}

}  // namespace Falcata
