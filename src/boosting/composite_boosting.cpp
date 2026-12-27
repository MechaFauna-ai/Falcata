/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "composite_boosting.hpp"

#include <Falcata/prediction_early_stop.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/file_io.h>
#include <Falcata/utils/log.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "falb.h"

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

}  // namespace

constexpr char CompositeBoosting::kBinaryMagic[4];
constexpr uint32_t CompositeBoosting::kBinaryVersion;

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
  if (num_raw_features_ <= 0) {
    Log::Fatal("CompositeBoosting: num_raw_features (%d) must be > 0", num_raw_features_);
  }
  if (num_class_ <= 0) {
    Log::Fatal("CompositeBoosting: num_class (%d) must be > 0", num_class_);
  }
  if (secondary_ == nullptr) {
    Log::Fatal("CompositeBoosting: secondary booster must be non-null");
  }
  if (kind_ == CompositeKind::kAdditiveResidual) {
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
  if (ctr == nullptr && fp == nullptr && ob == nullptr) {
    sub.PredictDenseBatchInRange(raw_rows, num_rows, out_raw, /*is_raw_score=*/true, &kNoEs, full_range);
    return;
  }
  const int aug_width = sub.MaxFeatureIdx() + 1;
  thread_local std::vector<double> aug_buf;
  thread_local std::vector<const double*> aug_ptrs;
  aug_buf.resize(static_cast<size_t>(num_rows) * static_cast<size_t>(aug_width));
  aug_ptrs.resize(static_cast<size_t>(num_rows));
  for (int r = 0; r < num_rows; ++r) {
    double* dst = aug_buf.data() + static_cast<size_t>(r) * static_cast<size_t>(aug_width);
    std::memcpy(dst, raw_rows[r], static_cast<size_t>(num_raw_features) * sizeof(double));
    if (ctr != nullptr) {
      ctr->ComputeCTRRow(dst, dst + ctr->num_raw_features);
    }
    if (fp != nullptr) {
      fp->ComputeFeaturesRow(dst, dst + fp->num_input_features);
    }
    if (ob != nullptr) {
      ob->ComputeProjectionsRow(dst, dst + ob->num_raw_features);
    }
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
  return total;
}

bool CompositeBoosting::IsLinear() const {
  return (primary_ != nullptr && primary_->IsLinear()) || (secondary_ != nullptr && secondary_->IsLinear());
}

void CompositeBoosting::InitPredict(int start_iteration, int num_iteration, bool is_pred_contrib) {
  (void)ResolvePredictRange(start_iteration, num_iteration, is_pred_contrib);
}

Boosting::PredictRange CompositeBoosting::ResolvePredictRange(int start_iteration,
                                                              int num_iteration,
                                                              bool is_pred_contrib) const {
  if (is_pred_contrib) {
    Log::Fatal("PredictContrib is not supported on CompositeBoosting");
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
  if (is_pred_contrib) {
    Log::Fatal("PredictContrib is not supported on CompositeBoosting");
  }
  (void)ResolvePredictRange(start_iteration, num_iteration, false);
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
  } else {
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
void CompositeBoosting::PredictContrib(const double*, double*) const {
  Log::Fatal("PredictContrib is not supported on CompositeBoosting");
}
void CompositeBoosting::PredictContribByMap(const std::unordered_map<int, double>&,
                                            std::vector<std::unordered_map<int, double>>*) const {
  Log::Fatal("PredictContrib is not supported on CompositeBoosting");
}
void CompositeBoosting::PredictContribInRange(const double*, double*, const PredictRange&) const {
  Log::Fatal("PredictContrib is not supported on CompositeBoosting");
}
void CompositeBoosting::PredictContribByMapInRange(const std::unordered_map<int, double>&,
                                                   std::vector<std::unordered_map<int, double>>*,
                                                   const PredictRange&) const {
  Log::Fatal("PredictContrib is not supported on CompositeBoosting");
}

void CompositeBoosting::ConvertRawToPrediction(double* output, const PredictRange&) const {
  if (objective_function_ != nullptr) {
    objective_function_->ConvertOutput(output, output);
  }
}

Boosting::OutputConversion CompositeBoosting::DescribeOutputConversion(const PredictRange&) const {
  OutputConversion conv;
  conv.kind = OutputConversion::kNone;
  conv.average_divisor = 0;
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
    if (kind_ == CompositeKind::kAdditiveResidual) {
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
  return out;
}

double CompositeBoosting::GetUpperBoundValue() const {
  const double kInf = std::numeric_limits<double>::infinity();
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
  std::ostringstream ss;
  ss << std::setprecision(17);
  ss << "{\"name\":\"composite\",\"kind\":\""
     << (kind_ == CompositeKind::kL2ResidualStack ? "l2_residual_stack" : "additive_residual")
     << "\",\"num_raw_features\":" << num_raw_features_
     << ",\"num_class\":" << num_class_
     << ",\"objective\":\"" << EscapeJsonComposite(objective_str_) << "\"";
  if (kind_ == CompositeKind::kAdditiveResidual) {
    ss << ",\"has_clip_bounds\":" << (has_clip_bounds_ ? "true" : "false")
       << ",\"clip_lo\":" << clip_lo_
       << ",\"clip_hi\":" << clip_hi_
       << ",\"fallback_intercept\":" << fallback_intercept_;
  } else {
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
  }
  ss << ",\"primary\":"
     << (primary_ != nullptr ? primary_->DumpModel(0, -1, feature_importance_type) : "null")
     << ",\"secondary\":"
     << secondary_->DumpModel(0, -1, feature_importance_type)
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

bool CompositeBoosting::LoadModelFromString(const char* buffer, size_t len) {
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

std::string CompositeBoosting::SaveModelToBinary(int start_iteration, int num_iterations,
                                                 int feature_importance_type,
                                                 bool with_stats, bool with_diagnostics,
                                                 bool f32_leaves, int compress_level) const {
  (void)ResolvePredictRange(start_iteration, num_iterations, false);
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
  w.Write(static_cast<uint32_t>(kBinaryVersion));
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

bool CompositeBoosting::LoadModelFromBinary(const char* buffer, size_t len) {
  if (buffer == nullptr || len < 4 || std::memcmp(buffer, kBinaryMagic, 4) != 0) {
    Log::Fatal("CompositeBoosting: not a valid FLCC composite binary model (bad magic)");
  }
  FALB::ByteReader r(buffer, len);
  size_t off = 4;
  auto read_pod = [&](auto* dst, const char* what) {
    const auto view = r.View<std::decay_t<decltype(*dst)>>(off, 1, what);
    *dst = view[0];
    off += sizeof(*dst);
  };
  uint32_t version = 0;
  uint32_t kind_u32 = 0;
  uint8_t clip_u8 = 0, pad_u8 = 0;
  uint16_t pad_u16 = 0;
  uint32_t obj_len = 0, w_len = 0, top_len = 0;
  uint64_t p_len = 0, s_len = 0;

  read_pod(&version, "version");
  if (version != kBinaryVersion) {
    Log::Fatal("CompositeBoosting: unsupported FLCC binary version %u (expected %u)", version, kBinaryVersion);
  }
  read_pod(&kind_u32, "kind");
  if (kind_u32 != static_cast<uint32_t>(CompositeKind::kAdditiveResidual) &&
      kind_u32 != static_cast<uint32_t>(CompositeKind::kL2ResidualStack)) {
    Log::Fatal("CompositeBoosting: unknown binary kind %u", kind_u32);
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

  l2_weights_.resize(w_len);
  if (w_len > 0) {
    r.View<double>(off, w_len, "l2_weights").CopyTo(l2_weights_.data());
    off += static_cast<size_t>(w_len) * sizeof(double);
  }
  l2_top_col_indices_.resize(top_len);
  if (top_len > 0) {
    r.View<int32_t>(off, top_len, "l2_top_col_indices").CopyTo(l2_top_col_indices_.data());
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

std::unique_ptr<Boosting> CompositeBoosting::Clone(int start_iteration, int num_iteration) const {
  (void)ResolvePredictRange(start_iteration, num_iteration, false);
  if (kind_ == CompositeKind::kAdditiveResidual) {
    return CreateAdditive(primary_.get(), secondary_.get(), has_clip_bounds_, clip_lo_, clip_hi_,
                          fallback_intercept_, objective_str_);
  }
  return CreateL2Stack(primary_.get(), secondary_.get(), l2_weights_, l2_intercept_, sig_scale_,
                       l2_top_col_indices_, objective_str_);
}

}  // namespace Falcata
