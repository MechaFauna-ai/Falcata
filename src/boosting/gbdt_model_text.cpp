/*!
 * Copyright (c) 2017-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2017-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/config.h>
#include <Falcata/metric.h>
#include <Falcata/objective_function.h>
#include <Falcata/utils/array_args.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cinttypes>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../objective/rank_objective.hpp"
#include "gbdt.h"

namespace Falcata {

const char* kModelVersion = "v4";

namespace {

// Multiclass forests whose leaves hold class shares: stock LightGBM ignores the class_share token of the objective line
// and would apply a softmax, so the model text names an objective that LightGBM refuses. Only text
// models use this name; the metadata of .falb files, which LightGBM cannot read, keeps the objective's own string.
const char* kClassShareObjective = "multiclass_class_share";

std::string ObjectiveToModelText(const ObjectiveFunction& objective) {
  const std::string str = objective.ToString();
  const std::string name = objective.GetName();
  if (name == "multiclass" &&
      objective.DescribeOutputTransform().kind == ObjectiveFunction::OutputTransformKind::kNormalize) {
    return kClassShareObjective + str.substr(name.size());
  }
  return str;
}

std::string ObjectiveFromModelText(const std::string& str) {
  const std::string name = kClassShareObjective;
  if (str.compare(0, name.size() + 1, name + " ") == 0) {
    const std::string own = "multiclass" + str.substr(name.size());
    return own.find(" class_share") == std::string::npos ? own + " class_share" : own;
  }
  return str;
}

// Quote a feature name as a JSON string. The dataset only rejects the JSON
// structural characters in names, so a backslash or a control character
// (a tab, say) can still reach the dump and would break the JSON or decode
// to a different name.
std::string JSONQuote(const std::string& s) {
  static const char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(s.size() + 2);
  out.push_back('"');
  for (const char c : s) {
    const unsigned char u = static_cast<unsigned char>(c);
    if (c == '"' || c == '\\') {
      out.push_back('\\');
      out.push_back(c);
    } else if (u < 0x20) {
      out += "\\u00";
      out.push_back(kHex[u >> 4]);
      out.push_back(kHex[u & 0xF]);
    } else {
      out.push_back(c);
    }
  }
  out.push_back('"');
  return out;
}

// Compute the clamped [start_model, end_model) range in 64-bit arithmetic so
// large start_iteration / num_iteration (e.g. INT_MAX) cannot overflow int.
std::pair<int, int> ClampModelIterationRange(size_t num_models,
                                             int num_tree_per_iteration,
                                             int start_iteration,
                                             int num_iteration) {
  const int64_t total_models = static_cast<int64_t>(num_models);
  if (total_models <= 0 || num_tree_per_iteration <= 0) {
    return {0, 0};
  }
  const int64_t trees_per_iter = static_cast<int64_t>(num_tree_per_iteration);
  const int64_t total_iteration = total_models / trees_per_iter;
  const int64_t clamped_start_iter = std::min<int64_t>(
      std::max<int64_t>(static_cast<int64_t>(start_iteration), 0),
      total_iteration);
  const int64_t start_model = std::min<int64_t>(clamped_start_iter * trees_per_iter, total_models);
  int64_t end_model = total_models;
  if (num_iteration > 0) {
    const int64_t end_iter = clamped_start_iter + static_cast<int64_t>(num_iteration);
    if (end_iter <= total_iteration) {
      end_model = std::min<int64_t>(end_iter * trees_per_iter, total_models);
    }
  }
  end_model = std::max(start_model, end_model);
  return {static_cast<int>(start_model), static_cast<int>(end_model)};
}

}  // namespace

void GBDT::WriteModelJsonHeader(std::ostream* str_buf) const {
  *str_buf << "{";
  *str_buf << "\"name\":\"" << SubModelName() << "\"," << '\n';
  *str_buf << "\"version\":\"" << kModelVersion << "\"," << '\n';
  *str_buf << "\"num_class\":" << num_class_ << "," << '\n';
  *str_buf << "\"num_tree_per_iteration\":" << num_tree_per_iteration_ << "," << '\n';
  *str_buf << "\"label_index\":" << label_idx_ << "," << '\n';
  *str_buf << "\"max_feature_idx\":" << max_feature_idx_ << "," << '\n';
  if (objective_function_ != nullptr) {
    *str_buf << "\"objective\":\"" << objective_function_->ToString() << "\",\n";
  }

  *str_buf << "\"average_output\":" << (average_output_ ? "true" : "false") << ",\n";

  *str_buf << "\"feature_names\":[";
  for (size_t i = 0; i < feature_names_.size(); ++i) {
    if (i > 0) {
      *str_buf << ",";
    }
    *str_buf << JSONQuote(feature_names_[i]);
  }
  *str_buf << "]," << '\n';

  *str_buf << "\"monotone_constraints\":["
           << CommonC::Join(monotone_constraints_, ",") << "]," << '\n';
}

std::string GBDT::DumpModel(int start_iteration, int num_iteration, int feature_importance_type) const {
  FlushLazyShrinkage();
  std::stringstream str_buf;
  Common::C_stringstream(str_buf);

  WriteModelJsonHeader(&str_buf);

  str_buf << "\"feature_infos\":" << "{";
  bool first_obj = true;
  for (size_t i = 0; i < feature_infos_.size(); ++i) {
    std::stringstream json_str_buf;
    Common::C_stringstream(json_str_buf);
    auto strs = Common::Split(feature_infos_[i].c_str(), ":");
    if (strs.empty() || strs[0].empty()) {
      Log::Fatal("Invalid feature_infos entry for feature %zu", i);
    }
    if (strs[0][0] == '[') {
      if (strs.size() != 2 || strs[0].size() < 2 ||
          strs[1].size() < 2 || strs[1].back() != ']') {
        Log::Fatal("Invalid numeric feature_infos entry for feature %zu", i);
      }
      strs[0].erase(0, 1);  // remove '['
      strs[1].erase(strs[1].size() - 1);  // remove ']'
      double max_, min_;
      Common::Atof(strs[0].c_str(), &min_);
      Common::Atof(strs[1].c_str(), &max_);
      json_str_buf << std::setprecision(std::numeric_limits<double>::digits10 + 2);
      json_str_buf << "{\"min_value\":" << Common::AvoidInf(min_) << ",";
      json_str_buf << "\"max_value\":" << Common::AvoidInf(max_) << ",";
      json_str_buf << "\"values\":[]}";
    } else if (strs[0] != "none") {  // categorical feature
      auto vals = CommonC::StringToArray<int>(feature_infos_[i], ':');
      auto max_idx = ArrayArgs<int>::ArgMax(vals);
      auto min_idx = ArrayArgs<int>::ArgMin(vals);
      json_str_buf << "{\"min_value\":" << vals[min_idx] << ",";
      json_str_buf << "\"max_value\":" << vals[max_idx] << ",";
      json_str_buf << "\"values\":[" << CommonC::Join(vals, ",") << "]}";
    } else {  // unused feature
      continue;
    }
    if (!first_obj) {
      str_buf << ",";
    }
    str_buf << JSONQuote(feature_names_[i]) << ":";
    str_buf << json_str_buf.str();
    first_obj = false;
  }
  str_buf << "}," << '\n';

  str_buf << "\"tree_info\":[";
  const auto model_range = ClampModelIterationRange(models_.size(), num_tree_per_iteration_, start_iteration, num_iteration);
  const int start_model = model_range.first;
  const int num_used_model = model_range.second;
  for (int i = start_model; i < num_used_model; ++i) {
    if (i > start_model) {
      str_buf << ",";
    }
    str_buf << "{";
    str_buf << "\"tree_index\":" << i << ",";
    str_buf << models_[i]->ToJSON();
    str_buf << "}";
  }
  str_buf << "]," << '\n';

  std::vector<double> feature_importances = FeatureImportance(
      num_iteration, feature_importance_type);
  // store the importance first
  std::vector<std::pair<size_t, std::string>> pairs;
  for (size_t i = 0; i < feature_importances.size(); ++i) {
    size_t feature_importances_int = static_cast<size_t>(feature_importances[i]);
    if (feature_importances_int > 0) {
      pairs.emplace_back(feature_importances_int, feature_names_[i]);
    }
  }
  str_buf << '\n' << "\"feature_importances\":" << "{";
  for (size_t i = 0; i < pairs.size(); ++i) {
    if (i > 0) {
      str_buf << ",";
    }
    str_buf << JSONQuote(pairs[i].second) << ":" << std::to_string(pairs[i].first);
  }
  str_buf << "}" << '\n';

  str_buf << "}" << '\n';

  return str_buf.str();
}

std::string GBDT::DumpSingleTree(int tree_index) const {
  FlushLazyShrinkage();
  if (tree_index < 0 || static_cast<size_t>(tree_index) >= models_.size()) {
    Log::Fatal("Tree index %d is out of range (num_trees=%zu)", tree_index, models_.size());
  }
  std::stringstream str_buf;
  Common::C_stringstream(str_buf);

  WriteModelJsonHeader(&str_buf);

  str_buf << "\"tree_info\":[{";
  str_buf << "\"tree_index\":" << tree_index << ",";
  str_buf << models_[tree_index]->ToJSON();
  str_buf << "}]" << '\n';
  str_buf << "}" << '\n';

  return str_buf.str();
}

void GBDT::GetTreesToDataFrameSizes(int start_iteration,
                                    int num_iteration,
                                    int64_t* out_num_nodes,
                                    int64_t* out_node_index_buf_len,
                                    int64_t* out_cat_threshold_buf_len) const {
  const auto model_range = ClampModelIterationRange(
      models_.size(), num_tree_per_iteration_, start_iteration, num_iteration);
  const int start_model = model_range.first;
  const int end_model = model_range.second;
  int64_t total_nodes = 0;
  int64_t total_node_bytes = 0;
  int64_t total_cat_bytes = 0;
  for (int i = start_model; i < end_model; ++i) {
    int64_t n_nodes = 0;
    int64_t n_node_bytes = 0;
    int64_t n_cat_bytes = 0;
    models_[i]->GetDataFrameExportSizes(i, &n_nodes, &n_node_bytes, &n_cat_bytes);
    total_nodes += n_nodes;
    total_node_bytes += n_node_bytes;
    total_cat_bytes += n_cat_bytes;
  }
  *out_num_nodes = total_nodes;
  *out_node_index_buf_len = total_node_bytes;
  *out_cat_threshold_buf_len = total_cat_bytes;
}

void GBDT::TreesToDataFrame(int start_iteration,
                            int num_iteration,
                            int64_t num_nodes,
                            int64_t node_index_buf_len,
                            int64_t cat_threshold_buf_len,
                            const TreeDataFrameBuffers& bufs,
                            uint32_t* out_flags) const {
  FlushLazyShrinkage();
  const auto model_range = ClampModelIterationRange(
      models_.size(), num_tree_per_iteration_, start_iteration, num_iteration);
  const int start_model = model_range.first;
  const int end_model = model_range.second;
  const int num_trees = end_model - start_model;

  std::vector<int64_t> row_offsets(static_cast<size_t>(num_trees) + 1, 0);
  std::vector<int64_t> node_byte_offsets(static_cast<size_t>(num_trees) + 1, 0);
  std::vector<int64_t> cat_byte_offsets(static_cast<size_t>(num_trees) + 1, 0);

  for (int t = 0; t < num_trees; ++t) {
    int64_t n_nodes = 0;
    int64_t n_node_bytes = 0;
    int64_t n_cat_bytes = 0;
    models_[start_model + t]->GetDataFrameExportSizes(
        start_model + t, &n_nodes, &n_node_bytes, &n_cat_bytes);
    row_offsets[t + 1] = row_offsets[t] + n_nodes;
    node_byte_offsets[t + 1] = node_byte_offsets[t] + n_node_bytes;
    cat_byte_offsets[t + 1] = cat_byte_offsets[t] + n_cat_bytes;
  }

  const int64_t total_nodes = row_offsets[num_trees];
  const int64_t total_node_bytes = node_byte_offsets[num_trees];
  const int64_t total_cat_bytes = cat_byte_offsets[num_trees];

  if (num_nodes != total_nodes) {
    Log::Fatal(
        "TreesToDataFrame num_nodes mismatch: provided %" PRId64 ", required %" PRId64,
        num_nodes, total_nodes);
  }
  if (node_index_buf_len != total_node_bytes) {
    Log::Fatal(
        "TreesToDataFrame node_index_buf_len mismatch: provided %" PRId64 ", required %" PRId64,
        node_index_buf_len, total_node_bytes);
  }
  if (cat_threshold_buf_len != total_cat_bytes) {
    Log::Fatal(
        "TreesToDataFrame cat_threshold_buf_len mismatch: provided %" PRId64 ", required %" PRId64,
        cat_threshold_buf_len, total_cat_bytes);
  }
  if (total_nodes > static_cast<int64_t>(std::numeric_limits<int32_t>::max() - 1)) {
    Log::Fatal(
        "TreesToDataFrame exceeded maximum supported node count (%" PRId64 ")",
        total_nodes);
  }

  if (total_nodes == 0) {
    if (bufs.node_index_offsets != nullptr) {
      bufs.node_index_offsets[0] = 0;
    }
    if (bufs.cat_threshold_offsets != nullptr) {
      bufs.cat_threshold_offsets[0] = 0;
    }
    if (out_flags != nullptr) {
      *out_flags = 0;
    }
    return;
  }

  CHECK_NOTNULL(bufs.tree_index);
  CHECK_NOTNULL(bufs.node_depth);
  CHECK_NOTNULL(bufs.node_index_offsets);
  CHECK_NOTNULL(bufs.node_index_buf);
  CHECK_NOTNULL(bufs.left_child_row);
  CHECK_NOTNULL(bufs.right_child_row);
  CHECK_NOTNULL(bufs.parent_row);
  CHECK_NOTNULL(bufs.split_feature);
  CHECK_NOTNULL(bufs.split_gain);
  CHECK_NOTNULL(bufs.threshold);
  CHECK_NOTNULL(bufs.decision_type);
  CHECK_NOTNULL(bufs.missing_direction);
  CHECK_NOTNULL(bufs.missing_type);
  CHECK_NOTNULL(bufs.value);
  CHECK_NOTNULL(bufs.weight);
  CHECK_NOTNULL(bufs.count);
  if (total_cat_bytes > 0) {
    CHECK_NOTNULL(bufs.cat_threshold_offsets);
    CHECK_NOTNULL(bufs.cat_threshold_buf);
  }
  if (bufs.leaf_value_dim < 1) {
    Log::Fatal("TreesToDataFrame: leaf_value_dim (%d) must be >= 1", bufs.leaf_value_dim);
  }
  if (bufs.leaf_value_dim > 1) {
    CHECK_NOTNULL(bufs.vector_leaf_values);
  }

  std::vector<uint32_t> tree_flags(static_cast<size_t>(num_trees), 0);
  OMP_INIT_EX();
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(dynamic, 16) if (total_nodes >= 16384 && num_trees >= 4)
  for (int t = 0; t < num_trees; ++t) {
    OMP_LOOP_EX_BEGIN();
    tree_flags[t] = models_[start_model + t]->ExportToDataFrameColumns(
        start_model + t, row_offsets[t], node_byte_offsets[t], cat_byte_offsets[t], bufs);
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();

  bufs.node_index_offsets[total_nodes] = total_node_bytes;
  if (bufs.cat_threshold_offsets != nullptr) {
    bufs.cat_threshold_offsets[total_nodes] = total_cat_bytes;
  }

  if (out_flags != nullptr) {
    constexpr uint32_t kHasMask =
        kTreeDataFrameFlagHasSplit | kTreeDataFrameFlagHasSingleNodeTree |
        kTreeDataFrameFlagHasNumericSplit | kTreeDataFrameFlagHasCategoricalSplit;
    constexpr uint32_t kAllMask =
        kTreeDataFrameFlagAllWeightsInt | kTreeDataFrameFlagAllValuesInt;
    uint32_t combined_has = 0;
    uint32_t combined_all = kAllMask;
    for (int t = 0; t < num_trees; ++t) {
      combined_has |= (tree_flags[t] & kHasMask);
      combined_all &= (tree_flags[t] & kAllMask);
    }
    *out_flags = combined_has | combined_all;
  }
}

void GBDT::GetSplitThresholds(int start_iteration,
                              int num_iteration,
                              int feature_idx,
                              std::vector<double>* out) const {
  CHECK_NOTNULL(out);
  out->clear();
  if (feature_idx < 0 || feature_idx > max_feature_idx_) {
    return;
  }
  const auto model_range = ClampModelIterationRange(
      models_.size(), num_tree_per_iteration_, start_iteration, num_iteration);
  const int start_model = model_range.first;
  const int end_model = model_range.second;
  for (int i = start_model; i < end_model; ++i) {
    models_[i]->CollectSplitThresholds(feature_idx, out);
  }
}

std::string GBDT::ModelToIfElse(int num_iteration) const {
  FlushLazyShrinkage();
  if (cat_ctr_pool_ != nullptr) {
    Log::Fatal("if-else model export does not support embedded CatCTR pools. "
               "Use native Falcata prediction instead.");
  }
  if (feature_pool_ != nullptr) {
    Log::Fatal("if-else model export does not support embedded FeaturePools. "
               "Use native Falcata prediction instead.");
  }
  if (oblique_pool_ != nullptr) {
    Log::Fatal("if-else model export does not support embedded oblique pools. "
               "Use native Falcata prediction instead.");
  }
  if (leaf_value_dim_ > 1) {
    Log::Fatal(
        "if-else model export does not support vector leaves "
        "(leaf_value_dim=%d). Use native Falcata prediction instead.",
        leaf_value_dim_);
  }
  // the generated code returns each leaf's constant output: a linear tree's per-leaf linear model would be dropped,
  // and the converted model would silently predict something else
  for (const auto& tree : models_) {
    if (tree->is_linear()) {
      Log::Fatal("if-else model export does not support linear trees (linear_tree=true). "
                 "Use native Falcata prediction instead.");
    }
    if (tree->num_oblique() > 0) {
      Log::Fatal("if-else model export does not support sparse oblique trees (split_axis=sparse_oblique). "
                 "Use native Falcata prediction instead.");
    }
  }
  std::stringstream str_buf;
  Common::C_stringstream(str_buf);

  str_buf << "#include \"gbdt.h\"" << '\n';
  str_buf << "#include <Falcata/utils/common.h>" << '\n';
  str_buf << "#include <Falcata/objective_function.h>" << '\n';
  str_buf << "#include <Falcata/metric.h>" << '\n';
  str_buf << "#include <Falcata/prediction_early_stop.h>" << '\n';
  str_buf << "#include <ctime>" << '\n';
  str_buf << "#include <sstream>" << '\n';
  str_buf << "#include <chrono>" << '\n';
  str_buf << "#include <string>" << '\n';
  str_buf << "#include <vector>" << '\n';
  str_buf << "#include <utility>" << '\n';
  str_buf << "namespace Falcata {" << '\n';

  int num_used_model = static_cast<int>(models_.size());
  if (num_iteration > 0) {
    num_used_model = std::min(num_iteration * num_tree_per_iteration_, num_used_model);
  }

  // PredictRaw
  for (int i = 0; i < num_used_model; ++i) {
    str_buf << models_[i]->ToIfElse(i, false) << '\n';
  }

  str_buf << "double (*PredictTreePtr[])(const double*) = { ";
  for (int i = 0; i < num_used_model; ++i) {
    if (i > 0) {
      str_buf << " , ";
    }
    str_buf << "PredictTree" << i;
  }
  str_buf << " };" << '\n' << '\n';

  std::stringstream pred_str_buf;
  Common::C_stringstream(pred_str_buf);

  pred_str_buf << "\t" << "int early_stop_round_counter = 0;" << '\n';
  pred_str_buf << "\t" << "std::memset(output, 0, sizeof(double) * num_tree_per_iteration_);" << '\n';
  pred_str_buf << "\t" << "for (int i = 0; i < range.num_iteration; ++i) {" << '\n';
  pred_str_buf << "\t\t" << "for (int k = 0; k < num_tree_per_iteration_; ++k) {" << '\n';
  pred_str_buf << "\t\t\t" << "output[k] += (*PredictTreePtr[i * num_tree_per_iteration_ + k])(features);" << '\n';
  pred_str_buf << "\t\t" << "}" << '\n';
  pred_str_buf << "\t\t" << "++early_stop_round_counter;" << '\n';
  pred_str_buf << "\t\t" << "if (early_stop->round_period == early_stop_round_counter) {" << '\n';
  pred_str_buf << "\t\t\t" << "if (early_stop->callback_function(output, num_tree_per_iteration_))" << '\n';
  pred_str_buf << "\t\t\t\t" << "return;" << '\n';
  pred_str_buf << "\t\t\t" << "early_stop_round_counter = 0;" << '\n';
  pred_str_buf << "\t\t" << "}" << '\n';
  pred_str_buf << "\t" << "}" << '\n';

  str_buf << "void GBDT::PredictRawInRange(const double* features, double *output, const PredictionEarlyStopInstance* early_stop, const PredictRange& range) const {" << '\n';
  str_buf << pred_str_buf.str();
  str_buf << "}" << '\n';
  str_buf << '\n';

  // PredictRawByMap
  str_buf << "double (*PredictTreeByMapPtr[])(const std::unordered_map<int, double>&) = { ";
  for (int i = 0; i < num_used_model; ++i) {
    if (i > 0) {
      str_buf << " , ";
    }
    str_buf << "PredictTree" << i << "ByMap";
  }
  str_buf << " };" << '\n' << '\n';

  std::stringstream pred_str_buf_map;
  Common::C_stringstream(pred_str_buf_map);

  pred_str_buf_map << "\t" << "int early_stop_round_counter = 0;" << '\n';
  pred_str_buf_map << "\t" << "std::memset(output, 0, sizeof(double) * num_tree_per_iteration_);" << '\n';
  pred_str_buf_map << "\t" << "for (int i = 0; i < range.num_iteration; ++i) {" << '\n';
  pred_str_buf_map << "\t\t" << "for (int k = 0; k < num_tree_per_iteration_; ++k) {" << '\n';
  pred_str_buf_map << "\t\t\t" << "output[k] += (*PredictTreeByMapPtr[i * num_tree_per_iteration_ + k])(features);" << '\n';
  pred_str_buf_map << "\t\t" << "}" << '\n';
  pred_str_buf_map << "\t\t" << "++early_stop_round_counter;" << '\n';
  pred_str_buf_map << "\t\t" << "if (early_stop->round_period == early_stop_round_counter) {" << '\n';
  pred_str_buf_map << "\t\t\t" << "if (early_stop->callback_function(output, num_tree_per_iteration_))" << '\n';
  pred_str_buf_map << "\t\t\t\t" << "return;" << '\n';
  pred_str_buf_map << "\t\t\t" << "early_stop_round_counter = 0;" << '\n';
  pred_str_buf_map << "\t\t" << "}" << '\n';
  pred_str_buf_map << "\t" << "}" << '\n';

  str_buf << "void GBDT::PredictRawByMapInRange(const std::unordered_map<int, double>& features, double* output, const PredictionEarlyStopInstance* early_stop, const PredictRange& range) const {" << '\n';
  str_buf << pred_str_buf_map.str();
  str_buf << "}" << '\n';
  str_buf << '\n';

  // Predict
  str_buf << "void GBDT::PredictInRange(const double* features, double *output, const PredictionEarlyStopInstance* early_stop, const PredictRange& range) const {" << '\n';
  str_buf << "\t" << "PredictRawInRange(features, output, early_stop, range);" << '\n';
  str_buf << "\t" << "if (average_output_ && range.num_iteration > 0) {" << '\n';
  str_buf << "\t\t" << "for (int k = 0; k < num_tree_per_iteration_; ++k) {" << '\n';
  str_buf << "\t\t\t" << "output[k] /= range.num_iteration;" << '\n';
  str_buf << "\t\t" << "}" << '\n';
  str_buf << "\t" << "}" << '\n';
  str_buf << "\t" << "if (objective_function_ != nullptr) {" << '\n';
  str_buf << "\t\t" << "objective_function_->ConvertOutput(output, output);" << '\n';
  str_buf << "\t" << "}" << '\n';
  str_buf << "}" << '\n';
  str_buf << '\n';

  // PredictByMap
  str_buf << "void GBDT::PredictByMapInRange(const std::unordered_map<int, double>& features, double* output, const PredictionEarlyStopInstance* early_stop, const PredictRange& range) const {" << '\n';
  str_buf << "\t" << "PredictRawByMapInRange(features, output, early_stop, range);" << '\n';
  str_buf << "\t" << "if (average_output_ && range.num_iteration > 0) {" << '\n';
  str_buf << "\t\t" << "for (int k = 0; k < num_tree_per_iteration_; ++k) {" << '\n';
  str_buf << "\t\t\t" << "output[k] /= range.num_iteration;" << '\n';
  str_buf << "\t\t" << "}" << '\n';
  str_buf << "\t" << "}" << '\n';
  str_buf << "\t" << "if (objective_function_ != nullptr) {" << '\n';
  str_buf << "\t\t" << "objective_function_->ConvertOutput(output, output);" << '\n';
  str_buf << "\t" << "}" << '\n';
  str_buf << "}" << '\n';
  str_buf << '\n';


  // PredictLeafIndex
  for (int i = 0; i < num_used_model; ++i) {
    str_buf << models_[i]->ToIfElse(i, true) << '\n';
  }

  str_buf << "double (*PredictTreeLeafPtr[])(const double*) = { ";
  for (int i = 0; i < num_used_model; ++i) {
    if (i > 0) {
      str_buf << " , ";
    }
    str_buf << "PredictTree" << i << "Leaf";
  }
  str_buf << " };" << '\n' << '\n';

  str_buf << "void GBDT::PredictLeafIndexInRange(const double* features, double *output, const PredictRange& range) const {" << '\n';
  str_buf << "\t" << "int total_tree = range.num_iteration * num_tree_per_iteration_;" << '\n';
  str_buf << "\t" << "for (int i = 0; i < total_tree; ++i) {" << '\n';
  str_buf << "\t\t" << "output[i] = (*PredictTreeLeafPtr[i])(features);" << '\n';
  str_buf << "\t" << "}" << '\n';
  str_buf << "}" << '\n';

  str_buf << "void GBDT::PredictLeafIndexBatchInRange(const double* const* rows, int num_rows, double* output, const PredictRange& range) const {" << '\n';
  str_buf << "\t" << "int total_tree = range.num_iteration * num_tree_per_iteration_;" << '\n';
  str_buf << "\t" << "for (int r = 0; r < num_rows; ++r) {" << '\n';
  str_buf << "\t\t" << "PredictLeafIndexInRange(rows[r], output + static_cast<size_t>(r) * static_cast<size_t>(total_tree), range);" << '\n';
  str_buf << "\t" << "}" << '\n';
  str_buf << "}" << '\n';

  // PredictLeafIndexByMap
  str_buf << "double (*PredictTreeLeafByMapPtr[])(const std::unordered_map<int, double>&) = { ";
  for (int i = 0; i < num_used_model; ++i) {
    if (i > 0) {
      str_buf << " , ";
    }
    str_buf << "PredictTree" << i << "LeafByMap";
  }
  str_buf << " };" << '\n' << '\n';

  str_buf << "void GBDT::PredictLeafIndexByMapInRange(const std::unordered_map<int, double>& features, double* output, const PredictRange& range) const {" << '\n';
  str_buf << "\t" << "int total_tree = range.num_iteration * num_tree_per_iteration_;" << '\n';
  str_buf << "\t" << "for (int i = 0; i < total_tree; ++i) {" << '\n';
  str_buf << "\t\t" << "output[i] = (*PredictTreeLeafByMapPtr[i])(features);" << '\n';
  str_buf << "\t" << "}" << '\n';
  str_buf << "}" << '\n';

  // the legacy entry points predict over the range set by the last InitPredict
  str_buf << "void GBDT::PredictRaw(const double* features, double *output, const PredictionEarlyStopInstance* early_stop) const {" << '\n';
  str_buf << "\t" << "PredictRawInRange(features, output, early_stop, InitializedPredictRange());" << '\n';
  str_buf << "}" << '\n' << '\n';
  str_buf << "void GBDT::PredictRawByMap(const std::unordered_map<int, double>& features, double* output, const PredictionEarlyStopInstance* early_stop) const {" << '\n';
  str_buf << "\t" << "PredictRawByMapInRange(features, output, early_stop, InitializedPredictRange());" << '\n';
  str_buf << "}" << '\n' << '\n';
  str_buf << "void GBDT::Predict(const double* features, double *output, const PredictionEarlyStopInstance* early_stop) const {" << '\n';
  str_buf << "\t" << "PredictInRange(features, output, early_stop, InitializedPredictRange());" << '\n';
  str_buf << "}" << '\n' << '\n';
  str_buf << "void GBDT::PredictByMap(const std::unordered_map<int, double>& features, double* output, const PredictionEarlyStopInstance* early_stop) const {" << '\n';
  str_buf << "\t" << "PredictByMapInRange(features, output, early_stop, InitializedPredictRange());" << '\n';
  str_buf << "}" << '\n' << '\n';
  str_buf << "void GBDT::PredictLeafIndex(const double* features, double *output) const {" << '\n';
  str_buf << "\t" << "PredictLeafIndexInRange(features, output, InitializedPredictRange());" << '\n';
  str_buf << "}" << '\n' << '\n';
  str_buf << "void GBDT::PredictLeafIndexByMap(const std::unordered_map<int, double>& features, double* output) const {" << '\n';
  str_buf << "\t" << "PredictLeafIndexByMapInRange(features, output, InitializedPredictRange());" << '\n';
  str_buf << "}" << '\n';

  str_buf << "}  // namespace Falcata" << '\n';

  return str_buf.str();
}

bool GBDT::SaveModelToIfElse(int num_iteration, const char* filename) const {
  /*! \brief File to write models */
  std::ofstream output_file;
  std::ifstream ifs(filename);
  if (ifs.good()) {
    std::string origin((std::istreambuf_iterator<char>(ifs)),
      (std::istreambuf_iterator<char>()));
    output_file.open(filename);
    output_file << "#define USE_HARD_CODE 0" << '\n';
    output_file << "#ifndef USE_HARD_CODE" << '\n';
    output_file << origin << '\n';
    output_file << "#else" << '\n';
    output_file << ModelToIfElse(num_iteration);
    output_file << "#endif" << '\n';
  } else {
    output_file.open(filename);
    output_file << ModelToIfElse(num_iteration);
  }

  ifs.close();
  output_file.close();
  // the CLI callers (convert_model) ignore the return value: a full disk or an unwritable path must not pass silently
  if (!output_file) {
    Log::Fatal("Cannot write the if-else model to %s (disk full or I/O error); the file is incomplete", filename);
  }
  return true;
}

std::string GBDT::SaveModelToString(int start_iteration, int num_iteration, int feature_importance_type) const {
  const int total_iters =
      (num_tree_per_iteration_ > 0) ? static_cast<int>(models_.size()) / num_tree_per_iteration_ : 0;
  if (start_iteration <= 0 && num_iteration > 0 && num_iteration < total_iters &&
      HasPrefixTreeRescaling(num_iteration)) {
    auto prefix_clone = Clone(0, num_iteration);
    return prefix_clone->SaveModelToString(0, -1, feature_importance_type);
  }
  return CurrentModelToString(start_iteration, num_iteration, feature_importance_type);
}

std::string GBDT::CurrentModelToString(int start_iteration, int num_iteration, int feature_importance_type) const {
  FlushLazyShrinkage();
  auto append_joined_strings = [](const std::vector<std::string>& strs, std::string* out) {
    for (size_t i = 0; i < strs.size(); ++i) {
      if (i > 0) {
        out->push_back(' ');
      }
      out->append(strs[i]);
    }
  };

  std::string header;
  header.reserve(256 + feature_names_.size() * 16 + feature_infos_.size() * 24);

  // output model type
  header.append(SubModelName());
  header.append("\nversion=");
  header.append(kModelVersion);
  // output number of class
  header.append("\nnum_class=");
  CommonC::AppendIntToString(num_class_, &header);
  header.append("\nnum_tree_per_iteration=");
  CommonC::AppendIntToString(num_tree_per_iteration_, &header);
  // output label index
  header.append("\nlabel_index=");
  CommonC::AppendIntToString(label_idx_, &header);
  // output max_feature_idx
  header.append("\nmax_feature_idx=");
  CommonC::AppendIntToString(max_feature_idx_, &header);
  header.push_back('\n');
  // output objective
  if (objective_function_ != nullptr) {
    header.append("objective=");
    header.append(ObjectiveToModelText(*objective_function_));
    header.push_back('\n');
  }

  if (average_output_) {
    header.append("average_output\n");
  }

  const auto model_range = ClampModelIterationRange(
      models_.size(), num_tree_per_iteration_, start_iteration, num_iteration);
  const int start_model = model_range.first;
  const int num_used_model = model_range.second;
  const int num_trees = std::max(0, num_used_model - start_model);
  if (HasForestTreeScalesForRange(start_model, num_used_model)) {
    header.append("merged_forest=");
    header.append(ForestTreeScalesToString(start_model, num_used_model));
    header.push_back('\n');
  } else if (forest_scales_unknown_ && !average_output_ && num_trees > 0) {
    header.append("merged_forest=unknown\n");
  } else if (HasMergedMemberTreesForRange(start_model, num_used_model)) {
    header.append("merged_members=");
    header.append(MergedMemberTreesToString(start_model, num_used_model));
    header.push_back('\n');
  }

  bool any_leaf_var = false;
  for (const auto& t : models_) {
    if (t != nullptr && t->has_leaf_var()) {
      any_leaf_var = true;
      break;
    }
  }
  if (pgbm_init_var_ > 0.0 || any_leaf_var) {
    std::stringstream pv_buf;
    Common::C_stringstream(pv_buf);
    const double save_iv = (start_model > 0 && start_model < num_used_model) ? 0.0 : pgbm_init_var_;
    pv_buf << std::setprecision(std::numeric_limits<double>::max_digits10) << save_iv;
    header.append("pgbm_init_var=");
    header.append(pv_buf.str());
    header.push_back('\n');

    std::stringstream pc_buf;
    Common::C_stringstream(pc_buf);
    pc_buf << std::setprecision(std::numeric_limits<double>::max_digits10) << pgbm_tree_correlation_;
    header.append("pgbm_tree_correlation=");
    header.append(pc_buf.str());
    header.push_back('\n');
  }

  header.append("feature_names=");
  append_joined_strings(feature_names_, &header);
  header.push_back('\n');

  if (!monotone_constraints_.empty()) {
    header.append("monotone_constraints=");
    CommonC::AppendArrayToString(monotone_constraints_, monotone_constraints_.size(), &header);
    header.push_back('\n');
  }

  header.append("feature_infos=");
  append_joined_strings(feature_infos_, &header);
  header.push_back('\n');

  // Pre-format the common shrinkage once on the main thread so worker threads
  // avoid per-tree std::stringstream + std::locale::classic() contention while
  // staying 100% byte-identical for every double bit pattern.
  double common_shrinkage = 1.0;
  std::string common_shrinkage_str;
  if (num_trees > 0) {
    common_shrinkage = models_[num_trees > 1 ? start_model + 1 : start_model]->shrinkage();
    std::stringstream shrink_buf;
    Common::C_stringstream(shrink_buf);
    shrink_buf << common_shrinkage;
    common_shrinkage_str = shrink_buf.str();
  }

  std::vector<std::string> tree_strs(num_trees);
  std::vector<size_t> tree_sizes(num_trees);
  // output tree models
  // An exception escaping an OpenMP region calls std::terminate, and a tree
  // string can be huge (a categorical bitset over large category ids), so a
  // std::bad_alloc here must reach the API boundary as an error.
  OMP_INIT_EX();
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
  for (int i = start_model; i < num_used_model; ++i) {
    OMP_LOOP_EX_BEGIN();
    const int idx = i - start_model;
    std::string& tree_str = tree_strs[idx];
    tree_str.reserve(models_[i]->EstimateTextSize() + 24);
    tree_str.append("Tree=");
    CommonC::AppendIntToString(idx, &tree_str);
    tree_str.push_back('\n');
    const double s = models_[i]->shrinkage();
    const std::string* preformatted =
        (std::memcmp(&s, &common_shrinkage, sizeof(double)) == 0) ? &common_shrinkage_str : nullptr;
    models_[i]->AppendToString(&tree_str, preformatted);
    tree_str.push_back('\n');
    tree_sizes[idx] = tree_str.size();
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();

  // Stock LightGBM must refuse trees with oblique nodes (see Tree::AppendToString). With a tree_sizes line it parses
  // trees in parallel, where that error ends the process; without one it raises, so these models rename the line.
  const bool any_oblique = std::any_of(models_.begin() + start_model, models_.begin() + start_model + num_trees,
                                       [](const std::unique_ptr<Tree>& t) { return t->num_oblique() > 0; });
  header.append(any_oblique ? "oblique_tree_sizes=" : "tree_sizes=");
  CommonC::AppendArrayToString(tree_sizes, tree_sizes.size(), &header);
  header.append("\n\n");

  std::string footer;
  footer.reserve(512);
  footer.append("end of trees\n");
  std::vector<double> feature_importances = FeatureImportance(
      num_iteration, feature_importance_type);
  // store the importance first
  std::vector<std::pair<size_t, std::string>> pairs;
  for (size_t i = 0; i < feature_importances.size(); ++i) {
    size_t feature_importances_int = static_cast<size_t>(feature_importances[i]);
    if (feature_importances_int > 0) {
      pairs.emplace_back(feature_importances_int, feature_names_[i]);
    }
  }
  // sort the importance
  std::stable_sort(pairs.begin(), pairs.end(),
                   [](const std::pair<size_t, std::string>& lhs,
                      const std::pair<size_t, std::string>& rhs) {
    return lhs.first > rhs.first;
  });
  footer.append("\nfeature_importances:\n");
  for (size_t i = 0; i < pairs.size(); ++i) {
    footer.append(pairs[i].second);
    footer.push_back('=');
    CommonC::AppendIntToString(pairs[i].first, &footer);
    footer.push_back('\n');
  }
  const std::string param_dump = FormatLoadedParameter();
  if (!param_dump.empty()) {
    footer.append("\nparameters:\n");
    footer.append(param_dump);
    footer.append("\nend of parameters\n");
  }
  if (!parser_config_str_.empty()) {
    footer.append("\nparser:\n");
    footer.append(parser_config_str_);
    footer.append("\nend of parser\n");
  }
  if (cat_ctr_pool_ != nullptr) {
    cat_ctr_pool_->AppendToModelString(&footer);
  }
  if (feature_pool_ != nullptr) {
    feature_pool_->AppendToModelString(&footer);
  }
  if (oblique_pool_ != nullptr) {
    oblique_pool_->AppendToModelString(&footer);
  }

  size_t total_size = header.size() + footer.size();
  for (size_t sz : tree_sizes) {
    total_size += sz;
  }

  std::string result;
  result.reserve(total_size);
  result.append(header);
  for (int i = 0; i < num_trees; ++i) {
    result.append(tree_strs[i]);
    std::string().swap(tree_strs[i]);
  }
  result.append(footer);
  return result;
}

namespace {

// Parameters stock LightGBM 4.x reads from a model file. It warns about every other one. The parameters that list
// columns (label_column, categorical_feature, interaction_constraints, ...) are left out: they matter for training only,
// and LightGBM writes broken JSON for some of their forms. For the same reason FilterLightGBMParameters drops values
// with a backslash or a quote, such as Windows paths.
const std::unordered_set<std::string>& LightGBMParameters() {
  static const std::unordered_set<std::string> kNames = {
    "alpha", "auc_mu_weights", "bagging_by_query", "bagging_fraction", "bagging_freq", "bagging_seed",
    "bin_construct_sample_cnt", "boost_from_average", "boosting", "cat_l2", "cat_smooth",
    "cegb_penalty_feature_coupled", "cegb_penalty_feature_lazy", "cegb_penalty_split", "cegb_tradeoff", "data",
    "data_random_seed", "data_sample_strategy", "deterministic", "device_type", "drop_rate", "drop_seed",
    "early_stopping_min_delta", "early_stopping_round", "enable_bundle", "eval_at", "extra_seed", "extra_trees",
    "fair_c", "feature_contri", "feature_fraction", "feature_fraction_bynode", "feature_fraction_seed",
    "feature_pre_filter", "first_metric_only", "force_col_wise", "force_row_wise", "forcedbins_filename",
    "forcedsplits_filename", "gpu_device_id", "gpu_device_id_list", "gpu_platform_id", "gpu_use_dp",
    "header", "histogram_pool_size", "is_enable_sparse", "is_unbalance",
    "label_gain", "lambda_l1", "lambda_l2", "lambdarank_norm",
    "lambdarank_position_bias_regularization", "lambdarank_truncation_level", "learning_rate", "linear_lambda",
    "linear_tree", "local_listen_port", "machine_list_filename", "machines", "max_bin", "max_bin_by_feature",
    "max_cat_threshold", "max_cat_to_onehot", "max_delta_step", "max_depth", "max_drop", "metric", "min_data_in_bin",
    "min_data_in_leaf", "min_data_per_group", "min_gain_to_split", "min_sum_hessian_in_leaf", "monotone_constraints",
    "monotone_constraints_method", "monotone_penalty", "multi_error_top_k", "neg_bagging_fraction", "num_class",
    "num_gpu", "num_grad_quant_bins", "num_iterations", "num_leaves", "num_machines", "num_threads", "objective",
    "objective_seed", "other_rate", "parser_config_file", "path_smooth", "poisson_max_delta_step",
    "pos_bagging_fraction", "pre_partition", "precise_float_parser", "quant_train_renew_leaf", "refit_decay_rate",
    "reg_sqrt", "saved_feature_importance_type", "scale_pos_weight", "seed", "sigmoid", "skip_drop",
    "stochastic_rounding", "time_out", "top_k", "top_rate", "tree_learner", "tweedie_variance_power", "two_round",
    "uniform_drop", "use_missing", "use_quantized_grad", "valid", "verbosity", "xgboost_dart_mode",
    "zero_as_missing",
  };
  return kNames;
}

// Objectives whose model line stock LightGBM parses and whose output it converts as Falcata does.
bool IsLightGBMObjective(const std::string& name) {
  static const std::unordered_set<std::string> kNames = {
    "regression", "regression_l1", "quantile", "huber", "fair", "poisson", "mape", "gamma", "tweedie", "binary",
    "multiclass", "multiclassova", "cross_entropy", "cross_entropy_lambda", "lambdarank", "rank_xendcg",
  };
  return kNames.count(name) > 0;
}

// Keep the "[name: value]" lines LightGBM knows, make the model loadable on a CPU-only LightGBM build, and name the
// objective as the model does (focal loss is a parameter of Falcata's binary objective).
std::string FilterLightGBMParameters(const std::string& section, const std::string& objective) {
  std::string out;
  for (const auto& line : Common::Split(section.c_str(), '\n')) {
    const size_t colon = line.find(": ");
    if (line.empty() || line.front() != '[' || colon == std::string::npos) {
      continue;
    }
    const std::string name = line.substr(1, colon - 1);
    if (name == "device_type") {
      out += "[device_type: cpu]\n";
    } else if (name == "objective" && !objective.empty()) {
      out += "[objective: " + objective + "]\n";
    } else if (name == "data_sample_strategy" && line.find("bagging") == std::string::npos &&
               line.find("goss") == std::string::npos) {
      continue;
    } else if (LightGBMParameters().count(name) > 0 && line.find_first_of("\\\"") == std::string::npos) {
      out += line + "\n";
    }
  }
  return out;
}

}  // namespace

std::string GBDT::ExportLightGBMModel(int start_iteration, int num_iteration, int feature_importance_type,
                                      std::vector<std::string>* warnings) const {
  const char* kPrefix = "Stock LightGBM cannot represent this model:";
  if (cat_ctr_pool_ != nullptr || feature_pool_ != nullptr || oblique_pool_ != nullptr) {
    Log::Fatal("%s it computes extra features inside the model (CatCTRPool, FeaturePool or ObliquePool), as "
               "DiverseEnsemble does. export_onnx() and export_pmml() support some of these models.", kPrefix);
  }
  if (vector_leaf_mode_ || leaf_value_dim_ > 1) {
    Log::Fatal("%s its leaves hold one value per output (vector_leaf).", kPrefix);
  }
  std::string objective;
  if (objective_function_ != nullptr) {
    objective = objective_function_->GetName();
    if (!IsLightGBMObjective(objective)) {
      Log::Fatal("%s LightGBM has no objective '%s'.", kPrefix, objective.c_str());
    }
    if (objective_function_->DescribeOutputTransform().kind == ObjectiveFunction::OutputTransformKind::kNormalize) {
      Log::Fatal("%s its leaves hold class shares, to which LightGBM would apply a softmax.", kPrefix);
    }
  }
  const auto model_range = ClampModelIterationRange(
      models_.size(), num_tree_per_iteration_, start_iteration, num_iteration);
  if (model_range.first >= model_range.second) {
    Log::Fatal("%s it has no trees in the requested iteration range.", kPrefix);
  }
  FlushLazyShrinkage();
  bool has_empty_leaf = false;
  double max_margin = 0.0;
  for (int i = model_range.first; i < model_range.second; ++i) {
    double max_leaf = -std::numeric_limits<double>::infinity();
    for (int leaf = 0; leaf < models_[i]->num_leaves(); ++leaf) {
      has_empty_leaf |= models_[i]->num_leaves() > 1 && models_[i]->data_count(~leaf) <= 0;
      max_leaf = std::max(max_leaf, models_[i]->LeafOutput(leaf));
      if (models_[i]->is_linear() && !models_[i]->LeafFeatures(leaf).empty()) {
        Log::Fatal("%s it has linear leaves. LightGBM predicts them differently for infinite feature values and "
                   "values beyond the float32 range, where Falcata uses the leaf's constant.", kPrefix);
      }
    }
    max_margin += max_leaf;
    if (models_[i]->num_oblique() > 0) {
      Log::Fatal("%s it has sparse oblique splits.", kPrefix);
    }
    if (models_[i]->leaf_value_dim() > 1) {
      Log::Fatal("%s its leaves hold one value per output (vector_leaf).", kPrefix);
    }
  }
  if (average_output_) {
    max_margin /= static_cast<double>(model_range.second - model_range.first) / num_tree_per_iteration_;
  }
  // LightGBM computes log(1 + exp(margin)), which is infinite from a margin of about 709
  if (objective == "cross_entropy_lambda" && !(max_margin < 700.0)) {
    Log::Fatal("%s its cross_entropy_lambda margins can be large enough for LightGBM to predict infinity.", kPrefix);
  }
  const auto needs_escape = [](char c) { return c == '\\' || static_cast<unsigned char>(c) < 0x20; };
  for (const auto& name : feature_names_) {
    if (name.find_first_not_of('=') == std::string::npos) {
      Log::Fatal("%s LightGBM cannot read a feature name made of '=' only.", kPrefix);
    }
  }
  for (const auto& name : feature_names_) {
    if (std::any_of(name.begin(), name.end(), needs_escape) ||
        (!name.empty() && (name.front() == '=' || name.back() == '='))) {
      warnings->push_back(
          "A feature name has a backslash or a control character, or starts or ends with '=': LightGBM's model text "
          "and its dump_model(), which SHAP and dtreeviz read, do not keep such names. Rename the feature.");
      break;
    }
  }
  if (falb_without_diagnostics_) {
    warnings->push_back(
        "The model was loaded from a FALB file without split gains: LightGBM predicts it correctly, but reports a "
        "feature importance of 0 for every feature. Save it with with_diagnostics=true.");
  }
  if (falb_without_stats_) {
    warnings->push_back(
        "The model was loaded from a FALB file without tree statistics: LightGBM predicts it correctly, but feature "
        "contributions (SHAP values) need them. Save it with with_stats=true.");
  } else if (has_empty_leaf) {
    warnings->push_back(
        "The model has leaves that no training row reached, as oblivious trees often do: LightGBM predicts it "
        "correctly, but returns NaN feature contributions (SHAP values). Falcata's pred_contrib handles them.");
  }

  // the trees as predict() uses them: SaveModelToString gives a prefix of a Nesterov booster in training other weights
  std::string text = CurrentModelToString(start_iteration, num_iteration, feature_importance_type);
  const std::string begin_mark = "\nparameters:\n";
  const size_t begin = text.find(begin_mark, text.find("\nend of trees\n"));
  if (begin != std::string::npos) {
    const size_t body = begin + begin_mark.size();
    const size_t end = text.find("\nend of parameters\n", body);
    if (end != std::string::npos) {
      text.replace(body, end - body, FilterLightGBMParameters(text.substr(body, end - body), objective));
    }
  }
  return text;
}

bool GBDT::SaveModelToFile(int start_iteration, int num_iteration, int feature_importance_type, const char* filename) const {
  /*! \brief File to write models */
  auto writer = VirtualFileWriter::Make(filename);
  if (!writer->Init()) {
    Log::Fatal("Model file %s is not available for writes", filename);
  }
  std::string str_to_write = SaveModelToString(start_iteration, num_iteration, feature_importance_type);
  auto size = writer->Write(str_to_write.c_str(), str_to_write.size());
  if (size != str_to_write.size() || !writer->Close()) {
    Log::Fatal("Cannot write model to %s (disk full or I/O error); the file is incomplete", filename);
  }
  return size > 0;
}

int GBDT::CheckLeafValueDimensions(const std::vector<const Tree*>& models) const {
  // checked even without trees: every load divides by num_tree_per_iteration_
  if (num_tree_per_iteration_ <= 0 || num_class_ <= 0) {
    Log::Fatal(
        "Model has invalid output metadata: num_tree_per_iteration=%d, "
        "num_class=%d",
        num_tree_per_iteration_, num_class_);
  }
  if (models.empty()) {
    // no tree fixes the leaf dimension; a zero-tree model still predicts
    // num_class outputs into a num_class-wide buffer. When num_tree_per_iteration==1
    // and num_class>1 (an empty vector-leaf model), preserve leaf_value_dim=num_class
    // so prediction initializes all num_class outputs per row.
    if (num_tree_per_iteration_ != num_class_ && num_tree_per_iteration_ != 1) {
      Log::Fatal(
          "Model metadata is inconsistent: num_tree_per_iteration=%d but "
          "num_class=%d",
          num_tree_per_iteration_, num_class_);
    }
    return (num_tree_per_iteration_ == 1 && num_class_ > 1) ? num_class_ : 1;
  }
  if (models.size() % static_cast<size_t>(num_tree_per_iteration_) != 0) {
    Log::Fatal(
        "Model contains %zu trees, which is not divisible by "
        "num_tree_per_iteration=%d",
        models.size(), num_tree_per_iteration_);
  }

  const int leaf_value_dim = models.front()->leaf_value_dim();
  if (leaf_value_dim == 1 && num_tree_per_iteration_ != num_class_) {
    // predictions are sized by num_class but each iteration writes one
    // output per tree: a mismatch overflows the caller's buffer
    Log::Fatal(
        "Model metadata is inconsistent: num_tree_per_iteration=%d but "
        "num_class=%d",
        num_tree_per_iteration_, num_class_);
  }
  for (size_t tree = 1; tree < models.size(); ++tree) {
    if (models[tree]->leaf_value_dim() != leaf_value_dim) {
      Log::Fatal(
          "Model mixes leaf dimensions: tree 0 has leaf_value_dim=%d but tree "
          "%zu has leaf_value_dim=%d",
          leaf_value_dim, tree, models[tree]->leaf_value_dim());
    }
  }

  if (leaf_value_dim > 1) {
    if (num_tree_per_iteration_ != 1 || num_class_ != leaf_value_dim) {
      Log::Fatal(
          "Vector-leaf model metadata is inconsistent: leaf_value_dim=%d "
          "requires num_tree_per_iteration=1 and num_class=%d, got %d and %d",
          leaf_value_dim, leaf_value_dim, num_tree_per_iteration_, num_class_);
    }
    if (objective_function_ != nullptr) {
      const std::string obj_name(objective_function_->GetName());
      if (obj_name != std::string("multi_regression") &&
          obj_name != std::string("multi_quantile") &&
          obj_name != std::string("multiclass") &&
          obj_name != std::string("multiclassova") &&
          obj_name != std::string("multi_label") &&
          obj_name != std::string("ordinal_cdf") &&
          obj_name != std::string("distributional") &&
          obj_name != std::string("era_corr") &&
          obj_name != std::string("era_sharpe")) {
        Log::Fatal(
            "Vector-leaf models require objective=multi_regression, multi_quantile, multiclass, "
            "multiclassova, multi_label, ordinal_cdf, distributional, era_corr, or era_sharpe (or no stored objective for raw-score-only models), got objective=%s",
            objective_function_->GetName());
      }
    }
  }
  return leaf_value_dim;
}

void GBDT::ValidateLeafValueDimensions() {
  std::vector<const Tree*> model_trees;
  model_trees.reserve(models_.size());
  for (const auto& tree : models_) {
    tree->CheckLoadedStructure(max_feature_idx_ + 1);
    model_trees.push_back(tree.get());
  }
  leaf_value_dim_ = CheckLeafValueDimensions(model_trees);
  vector_leaf_mode_ = leaf_value_dim_ > 1;
  if (objective_function_ != nullptr && objective_function_->NumPredictOneRow() != num_class_) {
    Log::Fatal("Model metadata is inconsistent: objective '%s' produces %d outputs per row, but num_class=%d",
               objective_function_->GetName(), objective_function_->NumPredictOneRow(), num_class_);
  }
}

bool GBDT::LoadModelFromString(const char* buffer, size_t len) {
  // use serialized string to restore this object
  models_.clear();
  monotone_constraints_.clear();  // the header of an unconstrained model has none
  loaded_objective_.reset();
  objective_function_ = nullptr;
  cat_ctr_pool_.reset();
  feature_pool_.reset();
  oblique_pool_.reset();
  pgbm_init_var_ = 0.0;
  pgbm_tree_correlation_ = 0.03;
  InvalidateFlatForest();
  falb_without_diagnostics_ = false;
  // A serialized model is text and never contains a NUL byte. The line
  // cursors below advance across '\n'/'\r' only, and GetLine/SkipNewLine
  // both stop AT a NUL without consuming it -- so a NUL inside [buffer,
  // buffer+len) would stall the cursor forever. Rejecting it here bounds
  // every line-scanning loop in this function.
  if (std::memchr(buffer, '\0', len) != nullptr) {
    Log::Fatal("Model file is corrupt: the model text contains a NUL byte");
  }
  // tree_sizes counts the bytes of each tree block as written, with '\n'
  // line ends. A model file that went through a CRLF conversion (Windows
  // editors, git autocrlf) has an extra '\r' per line, so every offset is
  // off and the load failed with "expect a tree here". Parse the text with
  // its "\r\n" pairs folded back to "\n".
  std::string lf_text;
  {
    static const char kCrlf[] = {'\r', '\n'};
    const char* crlf = std::search(buffer, buffer + len, kCrlf, kCrlf + 2);
    if (crlf != buffer + len) {
      lf_text.reserve(len);
      for (size_t i = 0; i < len; ++i) {
        if (!(buffer[i] == '\r' && i + 1 < len && buffer[i + 1] == '\n')) {
          lf_text.push_back(buffer[i]);
        }
      }
      buffer = lf_text.data();
      len = lf_text.size();
    }
  }
  auto c_str = buffer;
  auto p = c_str;
  auto end = p + len;
  std::unordered_map<std::string, std::string> key_vals;
  bool saw_end_of_trees = false;
  // LightGBM 2.1 wrote version v2 files without "end of trees" and "end of parameters". Its importance section, which later
  // versions write with an underscore or after the marker, shows that no tree is missing.
  bool is_lightgbm_2_1 = false;
  const auto is_2_1_footer = [&](const std::string& line) {
    return line == "feature importances:" && !saw_end_of_trees && key_vals.count("version") && key_vals["version"] == "v2";
  };
  while (p < end) {
    auto line_len = Common::GetLine(p);
    if (line_len > 0) {
      std::string cur_line(p, line_len);
      // A model with no trees has no "Tree=" line to end the header, and the
      // lines after "end of trees" are not header keys: a feature importance
      // line for a feature named "a=b" reads "a=b=3" and must not be parsed
      // as one. This is every FALB metadata block, which is a zero-tree model.
      if (cur_line == "end of trees") {
        saw_end_of_trees = true;
        break;
      }
      if (is_2_1_footer(cur_line)) {
        is_lightgbm_2_1 = true;
        break;
      }
      if (!Common::StartsWith(cur_line, "Tree=")) {
        auto strs = Common::Split(cur_line.c_str(), '=');
        if (strs.size() == 1) {
          key_vals[strs[0]] = "";
        } else if (strs.size() == 2) {
          key_vals[strs[0]] = strs[1];
        } else if (strs.size() > 2) {
          if (strs[0] == "feature_names") {
            key_vals[strs[0]] = cur_line.substr(std::strlen("feature_names="));
          } else if (strs[0] == "monotone_constraints") {
            key_vals[strs[0]] = cur_line.substr(std::strlen("monotone_constraints="));
          } else {
            // Use first 128 chars to avoid exceed the message buffer.
            Log::Fatal("Wrong line at model file: %s", cur_line.substr(0, std::min<size_t>(128, cur_line.size())).c_str());
          }
        }
      } else {
        break;
      }
    }
    p += line_len;
    p = Common::SkipNewLine(p);
  }

  // get number of classes
  if (key_vals.count("num_class")) {
    Common::Atoi(key_vals["num_class"].c_str(), &num_class_);
  } else {
    Log::Fatal("Model file doesn't specify the number of classes");
    return false;
  }

  if (key_vals.count("num_tree_per_iteration")) {
    Common::Atoi(key_vals["num_tree_per_iteration"].c_str(), &num_tree_per_iteration_);
  } else {
    num_tree_per_iteration_ = num_class_;
  }

  // get index of label
  if (key_vals.count("label_index")) {
    Common::Atoi(key_vals["label_index"].c_str(), &label_idx_);
  } else {
    Log::Fatal("Model file doesn't specify the label index");
    return false;
  }

  // get max_feature_idx first
  if (key_vals.count("max_feature_idx")) {
    Common::Atoi(key_vals["max_feature_idx"].c_str(), &max_feature_idx_);
    // every consumer works with max_feature_idx_ + 1 features
    if (max_feature_idx_ < -1 || max_feature_idx_ == std::numeric_limits<int>::max()) {
      Log::Fatal("Model file has invalid max_feature_idx=%d", max_feature_idx_);
    }
  } else {
    Log::Fatal("Model file doesn't specify max_feature_idx");
    return false;
  }

  // get average_output
  // (assigned in both cases: an RF starts with true, and a merged forest is a plain sum)
  average_output_ = key_vals.count("average_output") > 0;
  forest_tree_scales_.clear();
  forest_scales_unknown_ = false;
  merged_member_trees_.clear();
  if (key_vals.count("merged_forest")) {
    ParseForestTreeScales(key_vals["merged_forest"]);
  }
  if (key_vals.count("merged_members")) {
    ParseMergedMemberTrees(key_vals["merged_members"]);
  }

  // get feature names
  if (key_vals.count("feature_names")) {
    feature_names_ = Common::Split(key_vals["feature_names"].c_str(), ' ');
    if (feature_names_.size() != static_cast<size_t>(max_feature_idx_ + 1)) {
      Log::Fatal("Wrong size of feature_names");
      return false;
    }
  } else {
    Log::Fatal("Model file doesn't contain feature_names");
    return false;
  }

  // get monotone_constraints
  if (key_vals.count("monotone_constraints")) {
    monotone_constraints_ = CommonC::StringToArray<int8_t>(key_vals["monotone_constraints"].c_str(), ' ');
    if (monotone_constraints_.size() != static_cast<size_t>(max_feature_idx_ + 1)) {
      Log::Fatal("Wrong size of monotone_constraints");
      return false;
    }
  }

  if (key_vals.count("feature_infos")) {
    feature_infos_ = Common::Split(key_vals["feature_infos"].c_str(), ' ');
    if (feature_infos_.size() != static_cast<size_t>(max_feature_idx_ + 1)) {
      Log::Fatal("Wrong size of feature_infos");
      return false;
    }
  } else {
    Log::Fatal("Model file doesn't contain feature_infos");
    return false;
  }

  auto parse_strict_double = [](const std::string& raw, const char* key) -> double {
    const std::string trimmed = Common::Trim(raw);
    if (trimmed.empty()) {
      Log::Fatal("Model format error: empty %s", key);
    }
    char* end = nullptr;
    const double val = std::strtod(trimmed.c_str(), &end);
    if (end == trimmed.c_str() || *end != '\0' || !std::isfinite(val)) {
      Log::Fatal("Model format error: invalid %s=%s", key, raw.c_str());
    }
    return val;
  };
  if (key_vals.count("pgbm_init_var")) {
    const double loaded_iv = parse_strict_double(key_vals["pgbm_init_var"], "pgbm_init_var");
    if (loaded_iv < 0.0) {
      Log::Fatal("Model format error: invalid pgbm_init_var=%g", loaded_iv);
    }
    pgbm_init_var_ = loaded_iv;
  }
  if (key_vals.count("pgbm_tree_correlation")) {
    const double loaded_corr = parse_strict_double(key_vals["pgbm_tree_correlation"], "pgbm_tree_correlation");
    if (loaded_corr < -1.0 || loaded_corr > 0.5) {
      Log::Fatal("Model format error: invalid pgbm_tree_correlation=%g", loaded_corr);
    }
    pgbm_tree_correlation_ = loaded_corr;
  }

  if (key_vals.count("objective")) {
    const std::string str = ObjectiveFromModelText(key_vals["objective"]);
    loaded_objective_.reset(ObjectiveFunction::CreateObjectiveFunction(ParseObjectiveAlias(str)));
    objective_function_ = loaded_objective_.get();
    // the objective converts num_class outputs in place; one that converts
    // more (e.g. "multiclass num_class:5" in a num_class=3 model) overruns
    // the caller's prediction buffer
    if (objective_function_ != nullptr && objective_function_->NumPredictOneRow() != num_class_) {
      Log::Fatal("Model metadata is inconsistent: the objective '%s' predicts %d outputs but num_class=%d",
                 str.c_str(), objective_function_->NumPredictOneRow(), num_class_);
    }
  }

  const std::string tree_sizes_key = key_vals.count("oblique_tree_sizes") ? "oblique_tree_sizes" : "tree_sizes";
  if (!key_vals.count(tree_sizes_key)) {
    while (p < end) {
      auto line_len = Common::GetLine(p);
      if (line_len > 0) {
        std::string cur_line(p, line_len);
        if (Common::StartsWith(cur_line, "Tree=")) {
          p += line_len;
          p = Common::SkipNewLine(p);
          size_t used_len = 0;
          models_.emplace_back(new Tree(p, &used_len));
          p += used_len;
        } else {
          break;
        }
      }
      p = Common::SkipNewLine(p);
    }
  } else {
    const std::string& raw_tree_sizes = key_vals[tree_sizes_key];
    const auto size_tokens = Common::Split(raw_tree_sizes.c_str(), ' ');
    std::vector<size_t> tree_sizes;
    tree_sizes.reserve(size_tokens.size());
    for (size_t i = 0; i < size_tokens.size(); ++i) {
      const std::string& tok = size_tokens[i];
      if (tok.empty() ||
          !std::all_of(tok.begin(), tok.end(), [](unsigned char ch) { return std::isdigit(ch) != 0; })) {
        Log::Fatal("Model format error: invalid tree_sizes entry at tree %zu", i);
      }
      uint64_t val = 0;
      const char* end_ptr = Common::Atoi(tok.c_str(), &val);
      if (end_ptr == tok.c_str() || *end_ptr != '\0' || val == 0 ||
          val > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        Log::Fatal("Model format error: invalid tree_sizes entry at tree %zu", i);
      }
      // Also catch uint64_t wraparound during decimal parsing (e.g. > UINT64_MAX).
      if (tok.size() >= 20) {
        char* strtoull_end = nullptr;
        errno = 0;
        const auto checked = std::strtoull(tok.c_str(), &strtoull_end, 10);
        if (errno == ERANGE || strtoull_end != tok.c_str() + tok.size() || static_cast<uint64_t>(checked) != val) {
          Log::Fatal("Model format error: invalid tree_sizes entry at tree %zu", i);
        }
      }
      tree_sizes.push_back(static_cast<size_t>(val));
    }
    std::vector<size_t> tree_boundaries(tree_sizes.size() + 1, 0);
    int num_trees = static_cast<int>(tree_sizes.size());
    const size_t remaining = static_cast<size_t>(end - p);
    for (int i = 0; i < num_trees; ++i) {
      // Check before adding: corrupt sizes can overflow size_t as well as
      // advance the parallel parser beyond the supplied model buffer.
      if (tree_sizes[i] == 0 || tree_sizes[i] > remaining - tree_boundaries[i]) {
        Log::Fatal("Model format error: invalid tree_sizes entry at tree %d", i);
      }
      tree_boundaries[i + 1] = tree_boundaries[i] + tree_sizes[i];
      models_.emplace_back(nullptr);
    }
    // tree_sizes accounts for every tree the text carries, so the byte after
    // the last one it lists is never the start of another. A line listing
    // fewer -- an EMPTY one lists none -- would otherwise leave the trailing
    // blocks unread and load a shorter model in silence: at zero trees every
    // prediction becomes the init score. A model with genuinely no trees
    // writes the empty line too and still loads, since "end of trees" follows
    // it immediately.
    {
      const size_t consumed = tree_boundaries[num_trees];
      const size_t remaining = static_cast<size_t>(end - p);
      if (remaining - consumed >= 5 && std::strncmp(p + consumed, "Tree=", 5) == 0) {
        Log::Fatal(
            "Model format error: tree_sizes lists %d tree(s) but the model "
            "text holds more -- loading it would silently drop the rest",
            num_trees);
      }
    }
    size_t last_tree_end = tree_boundaries[num_trees];
    OMP_INIT_EX();
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
    for (int i = 0; i < num_trees; ++i) {
      OMP_LOOP_EX_BEGIN();
      auto cur_p = p + tree_boundaries[i];
      auto line_len = Common::GetLine(cur_p);
      std::string cur_line(cur_p, line_len);
      if (Common::StartsWith(cur_line, "Tree=")) {
        cur_p += line_len;
        cur_p = Common::SkipNewLine(cur_p);
        size_t used_len = 0;
        models_[i].reset(new Tree(cur_p, &used_len));
        if (i == num_trees - 1) {
          last_tree_end = static_cast<size_t>((cur_p - p) + used_len);
        }
      } else {
        Log::Fatal("Model format error, expect a tree here. met %s", cur_line.c_str());
      }
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
    p += std::min(tree_boundaries[num_trees], last_tree_end);
  }
  if (models_.empty() && !saw_end_of_trees && !is_lightgbm_2_1) {
    Log::Fatal("Model format error: unexpected end of model before trees or 'end of trees'");
  }
  ValidateLeafValueDimensions();
  ResetLazyShrinkage();
  InvalidateFlatForest();
  num_iteration_for_pred_ = static_cast<int>(models_.size()) / num_tree_per_iteration_;
  num_init_iteration_ = num_iteration_for_pred_;
  init_iterations_need_scoring_ = false;
  continued_from_averaged_rf_ = false;
  continued_from_init_score_ = false;
  refitted_dropped_init_score_ = false;
  boost_from_average_bias_.clear();
  shrink_factors_.clear();
  iter_ = 0;
  enum FooterSection { kFooterNone, kFooterParameters, kFooterParser, kFooterOblique, kFooterCatCTR, kFooterFeaturePool };
  FooterSection section = kFooterNone;
  bool saw_oblique = false;
  bool closed_oblique = false;
  std::vector<std::string> oblique_lines;
  bool saw_cat_ctr = false;
  bool closed_cat_ctr = false;
  std::vector<std::string> cat_ctr_lines;
  bool saw_feature_pool = false;
  bool closed_feature_pool = false;
  std::vector<std::string> feature_pool_lines;
  std::stringstream param_ss;
  std::stringstream parser_ss;
  Common::C_stringstream(param_ss);
  Common::C_stringstream(parser_ss);
  while (p < end) {
    auto line_len = Common::GetLine(p);
    if (line_len > 0) {
      std::string cur_line(p, line_len);
      if (section == kFooterNone) {
        if (cur_line == std::string("end of trees")) {
          saw_end_of_trees = true;
        } else if (is_2_1_footer(cur_line)) {
          is_lightgbm_2_1 = true;
        } else if (cur_line == std::string("parameters:")) {
          section = kFooterParameters;
        } else if (cur_line == std::string("parser:")) {
          section = kFooterParser;
        } else if (cur_line == std::string("oblique_pool:")) {
          if (saw_oblique) {
            Log::Fatal("Model format error: duplicate oblique_pool section");
          }
          section = kFooterOblique;
          saw_oblique = true;
        } else if (cur_line == std::string("cat_ctr_pool:")) {
          if (saw_cat_ctr) {
            Log::Fatal("Model format error: duplicate cat_ctr_pool section");
          }
          section = kFooterCatCTR;
          saw_cat_ctr = true;
        } else if (cur_line == std::string("feature_pool:")) {
          if (saw_feature_pool) {
            Log::Fatal("Model format error: duplicate feature_pool section");
          }
          section = kFooterFeaturePool;
          saw_feature_pool = true;
        }
      } else if (section == kFooterParameters) {
        if (cur_line == std::string("end of parameters") ||
            (is_lightgbm_2_1 && Common::StartsWith(cur_line, "pandas_categorical:"))) {
          section = kFooterNone;
        } else {
          param_ss << cur_line << "\n";
          if (Common::StartsWith(cur_line, "[linear_tree: ")) {
            int is_linear = 0;
            Common::Atoi(cur_line.substr(14, 1).c_str(), &is_linear);
            linear_tree_ = static_cast<bool>(is_linear);
          }
        }
      } else if (section == kFooterParser) {
        if (cur_line == std::string("end of parser")) {
          section = kFooterNone;
        } else {
          parser_ss << cur_line << "\n";
        }
      } else if (section == kFooterOblique) {
        if (cur_line == std::string("end of oblique_pool")) {
          section = kFooterNone;
          closed_oblique = true;
        } else {
          oblique_lines.push_back(std::move(cur_line));
        }
      } else if (section == kFooterCatCTR) {
        if (cur_line == std::string("end of cat_ctr_pool")) {
          section = kFooterNone;
          closed_cat_ctr = true;
        } else {
          cat_ctr_lines.push_back(std::move(cur_line));
        }
      } else if (section == kFooterFeaturePool) {
        if (cur_line == std::string("end of feature_pool")) {
          section = kFooterNone;
          closed_feature_pool = true;
        } else {
          feature_pool_lines.push_back(std::move(cur_line));
        }
      }
    }
    p += line_len;
    p = Common::SkipNewLine(p);
  }
  if (key_vals.count(tree_sizes_key) && !saw_end_of_trees && !is_lightgbm_2_1) {
    Log::Fatal("Model format error: missing 'end of trees' marker");
  }
  if (section == kFooterParameters && !is_lightgbm_2_1) {
    Log::Fatal("Model format error: unterminated parameters section");
  }
  if (section == kFooterParser) {
    Log::Fatal("Model format error: unterminated parser section");
  }
  if (!param_ss.str().empty()) {
    loaded_parameter_ = param_ss.str();
  }
  parser_config_str_ = parser_ss.str();
  if (saw_oblique) {
    if (!closed_oblique) {
      Log::Fatal("Model format error: unterminated oblique_pool section");
    }
    oblique_pool_ = EmbeddedObliquePool::ParseFromLines(oblique_lines, max_feature_idx_ + 1);
  }
  if (saw_feature_pool) {
    if (!closed_feature_pool) {
      Log::Fatal("Model format error: unterminated feature_pool section");
    }
    const int32_t expected_fp_out =
        (oblique_pool_ != nullptr) ? oblique_pool_->num_raw_features : (max_feature_idx_ + 1);
    feature_pool_ = EmbeddedFeaturePool::ParseFromLines(feature_pool_lines, expected_fp_out);
    if (feature_pool_->TotalAugmentedFeatures() != expected_fp_out) {
      Log::Fatal("Model format error: feature_pool augmented feature count (%d) does not match expected (%d)",
                 feature_pool_->TotalAugmentedFeatures(), expected_fp_out);
    }
  }
  if (saw_cat_ctr) {
    if (!closed_cat_ctr) {
      Log::Fatal("Model format error: unterminated cat_ctr_pool section");
    }
    const int32_t expected_ctr_out =
        (feature_pool_ != nullptr)
            ? feature_pool_->num_input_features
            : ((oblique_pool_ != nullptr) ? oblique_pool_->num_raw_features : (max_feature_idx_ + 1));
    cat_ctr_pool_ = EmbeddedCatCTRPool::ParseFromLines(cat_ctr_lines, expected_ctr_out);
    if (cat_ctr_pool_->TotalAugmentedFeatures() != expected_ctr_out) {
      Log::Fatal("Model format error: cat_ctr_pool augmented feature count (%d) does not match expected (%d)",
                 cat_ctr_pool_->TotalAugmentedFeatures(), expected_ctr_out);
    }
  }
  if (!linear_tree_) {
    for (const auto& t : models_) {
      if (t != nullptr && t->is_linear()) {
        linear_tree_ = true;
        break;
      }
    }
  }
  CheckLoadedForestTreeScales();
  return true;
}

std::string GBDT::ForestTreeScalesToString(int start_model, int end_model) const {
  std::stringstream buf;
  Common::C_stringstream(buf);
  buf << std::setprecision(std::numeric_limits<double>::max_digits10);
  // runs of equal trees, as number_of_trees:scale:bias
  for (int i = start_model; i < end_model;) {
    int next = i + 1;
    while (next < end_model && forest_tree_scales_[next] == forest_tree_scales_[i]) ++next;
    buf << (i == start_model ? "" : " ") << (next - i) << ":" << forest_tree_scales_[i].scale << ":"
        << forest_tree_scales_[i].bias;
    i = next;
  }
  return buf.str();
}

void GBDT::ParseForestTreeScales(const std::string& text) {
  if (text == "unknown") {
    forest_scales_unknown_ = true;
    return;
  }
  constexpr int64_t kMaxTrees = 1 << 24;  // a corrupt count must not allocate all memory
  for (const auto& run : Common::Split(text.c_str(), ' ')) {
    const auto parts = Common::Split(run.c_str(), ':');
    int count = 0;
    ForestTreeScale tree{0.0, 0.0};
    if (parts.size() != 3 || !Common::AtoiAndCheck(parts[0].c_str(), &count) ||
        *Common::AtofPrecise(parts[1].c_str(), &tree.scale) != '\0' ||
        *Common::AtofPrecise(parts[2].c_str(), &tree.bias) != '\0' || count <= 0 || !tree.IsValid() ||
        static_cast<int64_t>(forest_tree_scales_.size()) + count > kMaxTrees) {
      Log::Fatal("Model file has an invalid merged_forest entry '%s'", run.substr(0, 64).c_str());
    }
    forest_tree_scales_.insert(forest_tree_scales_.end(), static_cast<size_t>(count), tree);
  }
}

void GBDT::CheckLoadedForestTreeScales() {
  if (models_.empty()) {
    return;  // also the header of a binary model, whose trees follow
  }
  if ((!forest_tree_scales_.empty() || forest_scales_unknown_) && !merged_member_trees_.empty()) {
    Log::Fatal("Model file cannot specify both merged_forest and merged_members");
  }
  if (forest_scales_unknown_) {
    if (average_output_ || !forest_tree_scales_.empty()) {
      Log::Fatal("Model file has an invalid merged_forest=unknown entry");
    }
    return;
  }
  if (!forest_tree_scales_.empty()) {
    if (average_output_ || forest_tree_scales_.size() != models_.size()) {
      Log::Fatal("Model file has an invalid merged_forest entry: %zu trees, but the model %s %zu",
                 forest_tree_scales_.size(), average_output_ ? "averages its" : "has", models_.size());
    }
    return;
  }
  if (!merged_member_trees_.empty()) {
    if (average_output_ || merged_member_trees_.size() != models_.size()) {
      Log::Fatal("Model file has an invalid merged_members entry: %zu trees, but the model %s %zu",
                 merged_member_trees_.size(), average_output_ ? "averages its" : "has", models_.size());
    }
    return;
  }
  // Models merged before 1.5.0 do not have the entry. Trees of equal weights with sum 1 are the average of forests of
  // one size without an intercept, such as a single forest. One tree of weight 1 can also have an intercept.
  const int num_iterations = static_cast<int>(models_.size()) / num_tree_per_iteration_;
  if (average_output_ || num_iterations < 2 || objective_function_ == nullptr ||
      !strided_member_objectives_.empty() || !HasForestParameters()) {
    return;
  }
  for (const auto& tree : models_) {
    if (std::fabs(tree->shrinkage() * num_iterations - 1.0) > 1e-4) {  // model text keeps 6 digits
      return;
    }
  }
  forest_tree_scales_.assign(models_.size(), {1.0 / num_iterations, 0.0});
}

std::string GBDT::MergedMemberTreesToString(int start_model, int end_model) const {
  std::stringstream buf;
  Common::C_stringstream(buf);
  buf << std::setprecision(std::numeric_limits<double>::max_digits10);
  // runs of equal entries, as count:member_id:kind:scale:bias:learning_rate:orig_shrinkage
  for (int i = start_model; i < end_model;) {
    int next = i + 1;
    while (next < end_model && merged_member_trees_[next] == merged_member_trees_[i]) ++next;
    const MergedMemberTree& m = merged_member_trees_[i];
    const char kind_ch = (m.kind == MergedMemberKind::kForestBreiman) ? 'b'
                       : (m.kind == MergedMemberKind::kForestNoAvg)   ? 'o'
                       : (m.kind == MergedMemberKind::kForest)        ? 'f'
                       : (m.kind == MergedMemberKind::kDART)          ? 'd'
                       : (m.kind == MergedMemberKind::kGBDTNoAvg)     ? 'n'
                                                                      : 'g';
    buf << (i == start_model ? "" : " ") << (next - i) << ":" << m.member_id << ":" << kind_ch << ":" << m.scale
        << ":" << m.bias << ":" << m.learning_rate << ":" << m.orig_shrinkage;
    i = next;
  }
  return buf.str();
}

void GBDT::ParseMergedMemberTrees(const std::string& text) {
  constexpr int64_t kMaxTrees = 1 << 24;
  for (const auto& run : Common::Split(text.c_str(), ' ')) {
    const auto parts = Common::Split(run.c_str(), ':');
    int count = 0;
    MergedMemberTree entry;
    bool kind_ok = false;
    if (parts.size() == 7 && parts[2].size() == 1) {
      if (parts[2][0] == 'g') {
        entry.kind = MergedMemberKind::kGBDT;
        kind_ok = true;
      } else if (parts[2][0] == 'n') {
        entry.kind = MergedMemberKind::kGBDTNoAvg;
        kind_ok = true;
      } else if (parts[2][0] == 'd') {
        entry.kind = MergedMemberKind::kDART;
        kind_ok = true;
      } else if (parts[2][0] == 'f') {
        entry.kind = MergedMemberKind::kForest;
        kind_ok = true;
      } else if (parts[2][0] == 'o') {
        entry.kind = MergedMemberKind::kForestNoAvg;
        kind_ok = true;
      } else if (parts[2][0] == 'b') {
        entry.kind = MergedMemberKind::kForestBreiman;
        kind_ok = true;
      }
    }
    if (!kind_ok || !Common::AtoiAndCheck(parts[0].c_str(), &count) ||
        !Common::AtoiAndCheck(parts[1].c_str(), &entry.member_id) ||
        *Common::AtofPrecise(parts[3].c_str(), &entry.scale) != '\0' ||
        *Common::AtofPrecise(parts[4].c_str(), &entry.bias) != '\0' ||
        *Common::AtofPrecise(parts[5].c_str(), &entry.learning_rate) != '\0' ||
        *Common::AtofPrecise(parts[6].c_str(), &entry.orig_shrinkage) != '\0' ||
        count <= 0 || !entry.IsValid() ||
        static_cast<int64_t>(merged_member_trees_.size()) + count > kMaxTrees) {
      Log::Fatal("Model file has an invalid merged_members entry '%s'", run.substr(0, 64).c_str());
    }
    merged_member_trees_.insert(merged_member_trees_.end(), static_cast<size_t>(count), entry);
  }
}

bool GBDT::HasBreimanForestParameters(double* out_smoothing) const {
  bool is_breiman = false;
  double smoothing = 1.0;
  if (HasModelConfig()) {
    is_breiman = config_->rf_breiman_leaves && num_tree_per_iteration_ == 1 &&
                 (config_->objective == std::string("binary") ||
                  config_->objective == std::string("binary_logloss")) &&
                 config_->focal_gamma <= 0.0 && config_->focal_alpha < 0.0 &&
                 config_->asl_gamma_neg <= 0.0 && config_->binary_pos_margin <= 0.0;
    smoothing = config_->rf_leaf_smoothing;
  } else {
    const std::string param_str = FormatLoadedParameter();
    const bool obj_bin = (objective_function_ != nullptr &&
                          std::string(objective_function_->GetName()) == std::string("binary"));
    is_breiman = (num_tree_per_iteration_ == 1) && obj_bin &&
                 param_str.find("[rf_breiman_leaves: 1]") != std::string::npos;
    if (is_breiman) {
      const std::string key = "[rf_leaf_smoothing: ";
      const size_t pos = param_str.find(key);
      if (pos != std::string::npos) {
        const size_t val_start = pos + key.size();
        const size_t val_end = param_str.find(']', val_start);
        if (val_end != std::string::npos) {
          double parsed = 1.0;
          const std::string val = param_str.substr(val_start, val_end - val_start);
          if (*Common::AtofPrecise(val.c_str(), &parsed) == '\0' && std::isfinite(parsed) && parsed >= 0.0) {
            smoothing = parsed;
          }
        }
      }
    }
  }
  if (out_smoothing != nullptr) {
    *out_smoothing = (std::isfinite(smoothing) && smoothing >= 0.0) ? smoothing : 1.0;
  }
  return is_breiman;
}

double GBDT::MemberLearningRate() const {
  if (HasModelConfig() && config_->learning_rate > 0.0 && std::isfinite(config_->learning_rate)) {
    // DART's shrinkage_rate_ is that of its last iteration, lowered by the trees dropped there
    return HasDartParameters() ? BatchedShrinkage(config_->learning_rate, config_->trees_per_gradient) : TreeShrinkage();
  }
  const std::string param_str = FormatLoadedParameter();
  auto parse_param = [&](const std::string& name, double* out) -> bool {
    const std::string key = "[" + name + ": ";
    const size_t pos = param_str.find(key);
    if (pos == std::string::npos) {
      return false;
    }
    const size_t val_start = pos + key.size();
    const size_t val_end = param_str.find(']', val_start);
    if (val_end == std::string::npos) {
      return false;
    }
    const std::string val = param_str.substr(val_start, val_end - val_start);
    return *Common::AtofPrecise(val.c_str(), out) == '\0' && std::isfinite(*out);
  };
  double lr = 0.0;
  if (parse_param("learning_rate", &lr) && lr > 0.0) {
    double tpg = 1.0;
    int trees_per_gradient = 1;
    if (parse_param("trees_per_gradient", &tpg) && tpg >= 2.0) {
      trees_per_gradient = static_cast<int>(tpg);
    }
    return BatchedShrinkage(lr, trees_per_gradient);
  }
  if (num_tree_per_iteration_ > 0 && models_.size() > static_cast<size_t>(num_tree_per_iteration_)) {
    const double s = models_[static_cast<size_t>(num_tree_per_iteration_)]->shrinkage();
    if (s > 0.0 && std::isfinite(s)) {
      return s;
    }
  }
  return 0.0;
}

static std::string FormatModelParameters(const Config& config) {
  std::string param_dump = config.ToString();
  if (config.device_type_from_auto) {
    // the device was chosen by the unset-means-auto probe on THIS machine;
    // a saved model is device-portable and must not pin that choice
    const std::string from = "[device_type: " + config.device_type + "]";
    const size_t pos = param_dump.find(from);
    if (pos != std::string::npos) {
      param_dump.replace(pos, from.size(), "[device_type: cpu]");
    }
  }
  if (config.trees_per_gradient > 1) {
    // a [no-save] parameter, written only when it shaped the trees: refit needs their shrinkage
    if (!param_dump.empty() && param_dump.back() != '\n') {
      param_dump += '\n';
    }
    param_dump += "[trees_per_gradient: " + std::to_string(config.trees_per_gradient) + "]\n";
  }
  if (config.oob_early_stopping_window > 0) {
    if (!param_dump.empty() && param_dump.back() != '\n') {
      param_dump += '\n';
    }
    param_dump += "[oob_early_stopping_window: " + std::to_string(config.oob_early_stopping_window) + "]\n";
  }
  if (!config.target_weights.empty()) {
    // also [no-save]: target_weights is only valid together with it, and loaded parameters can be reused
    if (!param_dump.empty() && param_dump.back() != '\n') {
      param_dump += '\n';
    }
    param_dump += "[tree_mode: " + config.tree_mode + "]\n";
  }
  return param_dump;
}

std::string GBDT::FormatLoadedParameter() const {
  return HasModelConfig() ? FormatModelParameters(*config_) : loaded_parameter_;
}

std::string GBDT::ParametersAfterReset(
    const Config& config, const std::unordered_map<std::string, std::string>& requested) const {
  if (loaded_parameter_.empty()) return {};
  const auto key_of = [](const std::string& line) {
    const auto sep = line.find(": ");
    return sep != std::string::npos && sep > 1 && line.front() == '[' && line.back() == ']'
               ? line.substr(1, sep - 1) : std::string();
  };
  // Serialize validated values, including aliases, in the same form as a newly trained model.
  std::map<std::string, std::string> replacements;
  std::istringstream normalized(FormatModelParameters(config));
  std::string line;
  while (std::getline(normalized, line)) {
    const auto key = key_of(line);
    if (requested.count(key)) replacements[key] = line;
  }
  // These optional entries disappear from the serializer at their default values.
  for (const auto* key : {"trees_per_gradient", "oob_early_stopping_window"}) {
    if (requested.count(key)) replacements.emplace(key, "");
  }
  std::string result;
  std::istringstream stored(loaded_parameter_);
  while (std::getline(stored, line)) {
    auto replacement = replacements.find(key_of(line));
    if (replacement != replacements.end()) {
      line = replacement->second;
      replacements.erase(replacement);
      if (line.empty()) continue;
    }
    result += line;
    if (!stored.eof()) result += '\n';
  }
  for (const auto& entry : replacements) {
    if (entry.second.empty()) continue;
    if (!result.empty() && result.back() != '\n') result += '\n';
    result += entry.second + "\n";
  }
  return result;
}

std::unique_ptr<Boosting> GBDT::Clone(int start_iteration, int num_iteration) const {
  CHECK_GT(num_tree_per_iteration_, 0);
  // Hold instance_mutex_ so a concurrent FlushLazyShrinkage() cannot mutate models_ or
  // tree_birth_log_scale_ while we read them. Do NOT flush the source before cloning:
  // computing prefix scale directly in log-space from unmaterialized trees avoids
  // floating-point cancellation and MaybeRoundToZero loss under long-patience early stopping.
  std::lock_guard<std::mutex> lock(instance_mutex_);
  std::unique_ptr<GBDT> cloned(new GBDT());
  cloned->num_data_ = 0;
  cloned->start_iteration_for_pred_ = 0;
  cloned->is_constant_hessian_ = false;
  cloned->need_re_bagging_ = false;
  cloned->balanced_bagging_ = false;

  cloned->num_class_ = num_class_;
  cloned->num_tree_per_iteration_ = num_tree_per_iteration_;
  cloned->label_idx_ = label_idx_;
  cloned->max_feature_idx_ = max_feature_idx_;
  cloned->average_output_ = average_output_;
  cloned->feature_names_ = feature_names_;
  cloned->monotone_constraints_ = monotone_constraints_;
  cloned->feature_infos_ = feature_infos_;
  cloned->linear_tree_ = linear_tree_;
  cloned->loaded_parameter_ = FormatLoadedParameter();
  cloned->strided_member_objectives_ = strided_member_objectives_;
  cloned->parser_config_str_ = parser_config_str_;
  if (cat_ctr_pool_ != nullptr) {
    cloned->cat_ctr_pool_ = cat_ctr_pool_->Clone();
  }
  if (feature_pool_ != nullptr) {
    cloned->feature_pool_ = feature_pool_->Clone();
  }
  if (oblique_pool_ != nullptr) {
    cloned->oblique_pool_ = oblique_pool_->Clone();
  }
  // Preserve FALB provenance flags so clones of models loaded without stats or
  // diagnostics keep the TreeSHAP guard and split-importance fallback.
  cloned->falb_without_stats_ = falb_without_stats_;
  cloned->falb_without_diagnostics_ = falb_without_diagnostics_;

  if (objective_function_ != nullptr) {
    const std::string obj_str = objective_function_->ToString();
    cloned->loaded_objective_.reset(
        ObjectiveFunction::CreateObjectiveFunction(ParseObjectiveAlias(obj_str)));
    cloned->objective_function_ = cloned->loaded_objective_.get();
  }

  const auto model_range = ClampModelIterationRange(
      models_.size(), num_tree_per_iteration_, start_iteration, num_iteration);
  const int start_model = model_range.first;
  const int end_model = model_range.second;
  if (start_model == 0) {
    cloned->oob_early_stopping_ = oob_early_stopping_;
    cloned->oob_early_stopping_.Truncate(end_model / num_tree_per_iteration_);
  } else {
    // a slice from the middle has no iteration to report a stop at
    cloned->oob_early_stopping_.Reset(oob_early_stopping_.window(), num_tree_per_iteration_);
  }
  const int num_trees = std::max(0, end_model - start_model);
  cloned->models_.resize(static_cast<size_t>(num_trees));
  if (HasForestTreeScalesForRange(start_model, end_model)) {
    cloned->forest_tree_scales_.assign(forest_tree_scales_.begin() + start_model, forest_tree_scales_.begin() + end_model);
  } else if (forest_scales_unknown_ && !average_output_ && num_trees > 0) {
    cloned->forest_scales_unknown_ = true;
  }
  if (HasMergedMemberTreesForRange(start_model, end_model)) {
    cloned->merged_member_trees_.assign(merged_member_trees_.begin() + start_model,
                                        merged_member_trees_.begin() + end_model);
  }

  // Compute the target log-scale for the cloned range directly in log-space:
  // if cloning a prefix [0, end_iter) of a model trained with model_shrink_rate > 0
  // (e.g. Python early stopping restoring best_iteration), subtract the discarded tail's log-shrink.
  double target_log_scale = lazy_log_scale_;
  if (start_model == 0 && !shrink_factors_.empty() && num_trees > 0 && num_tree_per_iteration_ > 0) {
    const int end_iter = end_model / num_tree_per_iteration_;
    const int end_new_iter = std::max(0, end_iter - num_init_iteration_);
    const int total_recorded = static_cast<int>(shrink_factors_.size());
    if (end_new_iter < total_recorded) {
      double tail_log_shrink = 0.0;
      for (int it = end_new_iter; it < total_recorded; ++it) {
        const double f = shrink_factors_[static_cast<size_t>(it)];
        if (f > 0.0 && f != 1.0) {
          tail_log_shrink += std::log(f);
        }
      }
      target_log_scale -= tail_log_shrink;
    }
  }
  // Compute exact total desired Nesterov weights for the cloned prefix [0, end_iter)
  // (including archived phases from prior reset_parameter toggles), or current weights otherwise.
  std::vector<double> target_nesterov_w;
  const bool has_nesterov_weights = (start_model == 0 && static_cast<size_t>(end_model) <= models_.size())
      ? ComputeDesiredNesterovWeights(static_cast<size_t>(end_model), &target_nesterov_w)
      : ComputeDesiredNesterovWeights(models_.size(), &target_nesterov_w);
  std::vector<double> extra_prefix_scales;
  const bool has_extra_prefix_scales =
      ComputeExtraPrefixScale(static_cast<size_t>(start_model), static_cast<size_t>(end_model), &extra_prefix_scales);
  const int num_outputs = NumOutputPerIteration();

  OMP_INIT_EX();
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static) if (num_trees >= 64)
  for (int i = 0; i < num_trees; ++i) {
    OMP_LOOP_EX_BEGIN();
    const size_t src_idx = static_cast<size_t>(start_model + i);
    auto copy = models_[src_idx]->Clone();
    double desired_scale = 1.0;
    const double birth = (src_idx < tree_birth_log_scale_.size()) ? tree_birth_log_scale_[src_idx] : 0.0;
    const double log_ratio = target_log_scale - birth;
    if (log_ratio != 0.0) {
      if (log_ratio > 709.0) {
        Log::Fatal("Clone prefix restoration overflow (log_ratio=%g).", log_ratio);
      }
      desired_scale *= std::exp(log_ratio);
    }
    if (has_nesterov_weights && src_idx < target_nesterov_w.size()) {
      desired_scale *= target_nesterov_w[src_idx];
    }
    const double cur_scale =
        (src_idx < tree_materialized_scale_.size()) ? tree_materialized_scale_[src_idx] : 1.0;
    if (std::fabs(desired_scale - cur_scale) > 1e-15 * std::max(1.0, std::fabs(desired_scale))) {
      if (src_idx < tree_unscaled_snapshots_.size() && tree_unscaled_snapshots_[src_idx] != nullptr) {
        copy->RestoreScaleSnapshot(*tree_unscaled_snapshots_[src_idx]);
      }
      if (std::fabs(desired_scale - 1.0) > 1e-15) {
        copy->Shrinkage(desired_scale);
        if (vector_leaf_mode_) {
          if (src_idx == 0) {
            RestoreVectorLeafLazyBias(copy.get(), desired_scale);
          }
        } else if (src_idx < static_cast<size_t>(num_outputs) && src_idx < boost_from_average_bias_.size()) {
          const double bias = boost_from_average_bias_[src_idx];
          if (std::fabs(bias) > kEpsilon) {
            copy->AddBias(bias * (1.0 - desired_scale));
          }
        }
      }
    }
    if (has_extra_prefix_scales && src_idx < extra_prefix_scales.size() &&
        std::fabs(extra_prefix_scales[src_idx] - 1.0) > 1e-15) {
      const double extra_scale = extra_prefix_scales[src_idx];
      copy->Shrinkage(extra_scale);
      const double scaled_shrink = copy->shrinkage();
      const size_t bias_iter =
          (boost_from_average_iter_ >= 0) ? static_cast<size_t>(boost_from_average_iter_) : 0;
      if (vector_leaf_mode_) {
        if (src_idx == bias_iter) {
          RestoreVectorLeafLazyBias(copy.get(), extra_scale);
          copy->SetShrinkage(scaled_shrink);
        }
      } else {
        const size_t per_iter = static_cast<size_t>(num_tree_per_iteration_);
        const size_t base = bias_iter * per_iter;
        if (src_idx >= base && src_idx < base + per_iter) {
          const size_t out_idx = src_idx - base;
          if (out_idx < boost_from_average_bias_.size()) {
            const double bias = boost_from_average_bias_[out_idx];
            if (std::fabs(bias) > kEpsilon) {
              copy->AddBias(bias * (1.0 - extra_scale));
              copy->SetShrinkage(scaled_shrink);
            }
          }
        }
      }
    }
    cloned->models_[static_cast<size_t>(i)] = std::move(copy);
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();

  bool cloned_any_linear = false;
  for (const auto& t : cloned->models_) {
    if (t != nullptr && t->is_linear()) {
      cloned_any_linear = true;
      break;
    }
  }
  cloned->linear_tree_ = cloned_any_linear;
  {
    const std::string want = cloned_any_linear ? "[linear_tree: 1]" : "[linear_tree: 0]";
    const std::string other = cloned_any_linear ? "[linear_tree: 0]" : "[linear_tree: 1]";
    const size_t pos = cloned->loaded_parameter_.find(other);
    if (pos != std::string::npos) {
      cloned->loaded_parameter_.replace(pos, other.size(), want);
    } else if (cloned_any_linear && cloned->loaded_parameter_.find(want) == std::string::npos) {
      if (!cloned->loaded_parameter_.empty() && cloned->loaded_parameter_.back() != '\n') {
        cloned->loaded_parameter_ += '\n';
      }
      cloned->loaded_parameter_ += want + "\n";
    }
    if (!cloned_any_linear) {
      // valid only together with linear_tree
      const std::string split_gain = "[linear_split_gain: 1]";
      const size_t split_gain_pos = cloned->loaded_parameter_.find(split_gain);
      if (split_gain_pos != std::string::npos) {
        cloned->loaded_parameter_.replace(split_gain_pos, split_gain.size(), "[linear_split_gain: 0]");
      }
    }
  }

  // Preserve source output layout even when the cloned iteration range is empty
  // (e.g. a 0-tree or past-the-end slice of a vector-leaf model).
  cloned->leaf_value_dim_ =
      cloned->models_.empty() ? leaf_value_dim_ : cloned->models_.front()->leaf_value_dim();
  cloned->vector_leaf_mode_ =
      cloned->models_.empty() ? vector_leaf_mode_ : (cloned->leaf_value_dim_ > 1);
  cloned->num_iteration_for_pred_ =
      static_cast<int>(cloned->models_.size()) / cloned->num_tree_per_iteration_;
  cloned->num_init_iteration_ = cloned->num_iteration_for_pred_;
  cloned->pgbm_init_var_ = (start_model == 0) ? pgbm_init_var_ : 0.0;
  cloned->pgbm_tree_correlation_ = pgbm_tree_correlation_;
  cloned->ResetLazyShrinkage();
  cloned->iter_ = 0;

  return cloned;
}

std::unique_ptr<GBDT> GBDT::BuildFromTrainedTrees(
    const Config& config, const Dataset& train_data, const ObjectiveFunction* objective_function,
    std::vector<std::unique_ptr<Tree>>&& trees, int num_tree_per_iteration) {
  CHECK_GT(num_tree_per_iteration, 0);
  std::unique_ptr<GBDT> model(new GBDT());
  model->num_data_ = 0;
  model->start_iteration_for_pred_ = 0;
  model->is_constant_hessian_ = false;
  model->need_re_bagging_ = false;
  model->balanced_bagging_ = false;

  model->config_.reset(new Config(config));
  // CUDA trees keep their leaf values on the device they were trained on
  model->cuda_device_id_ = config.gpu_device_id >= 0 ? config.gpu_device_id : 0;
  model->num_class_ = num_tree_per_iteration;
  model->num_tree_per_iteration_ = num_tree_per_iteration;
  model->label_idx_ = train_data.label_idx();
  model->max_feature_idx_ = train_data.num_total_features() - 1;
  model->average_output_ = (config.boosting == "rf");
  model->feature_names_ = train_data.feature_names();
  model->monotone_constraints_ = config.monotone_constraints;
  model->feature_infos_ = train_data.feature_infos();
  model->linear_tree_ = config.linear_tree;
  model->parser_config_str_ = train_data.parser_config_str();
  model->loaded_parameter_ = model->FormatLoadedParameter();

  if (objective_function != nullptr) {
    const std::string obj_str = objective_function->ToString();
    model->loaded_objective_.reset(
        ObjectiveFunction::CreateObjectiveFunction(ParseObjectiveAlias(obj_str)));
    model->objective_function_ = model->loaded_objective_.get();
  }

  model->models_ = std::move(trees);
  model->leaf_value_dim_ =
      model->models_.empty() ? 1 : model->models_.front()->leaf_value_dim();
  model->vector_leaf_mode_ = model->leaf_value_dim_ > 1;
  model->num_iteration_for_pred_ =
      static_cast<int>(model->models_.size()) / model->num_tree_per_iteration_;
  model->num_init_iteration_ = model->num_iteration_for_pred_;
  model->ResetLazyShrinkage();
  model->iter_ = 0;
  return model;
}

std::unique_ptr<GBDT> GBDT::BuildMergedEnsemble(
    const std::vector<const GBDT*>& members, const std::vector<double>& weights, const bool strided_members,
    const std::vector<int>& num_iterations, const double intercept,
    const std::vector<double>& class_intercepts, const bool forest_shares_as_margins,
    const bool multiclass_softmax_output) {
  CHECK(!members.empty());
  const int K = static_cast<int>(members.size());
  CHECK_EQ(static_cast<int>(weights.size()), K);
  if (!std::isfinite(intercept)) {
    Log::Fatal("BuildMergedEnsemble: intercept must be finite.");
  }
  if (!num_iterations.empty() && static_cast<int>(num_iterations.size()) != K) {
    Log::Fatal("BuildMergedEnsemble: num_iterations length (%zu) must be 0 or %d.",
               num_iterations.size(), K);
  }
  const GBDT* ref = members[0];
  CHECK_NOTNULL(ref);
  const int ref_num_tree_per_iter = ref->num_tree_per_iteration_;
  const int ref_num_class = ref->num_class_;
  if (ref_num_tree_per_iter <= 0) {
    Log::Fatal("BuildMergedEnsemble: reference member has invalid num_tree_per_iteration=%d.",
               ref_num_tree_per_iter);
  }
  if (strided_members && ref_num_tree_per_iter != 1) {
    Log::Fatal("BuildMergedEnsemble (strided): requires single-output boosters (got num_tree_per_iteration=%d).",
               ref_num_tree_per_iter);
  }
  if (!class_intercepts.empty()) {
    if (strided_members) {
      Log::Fatal("BuildMergedEnsemble: class_intercepts is only supported when strided_members == false.");
    }
    if (static_cast<int>(class_intercepts.size()) != ref_num_tree_per_iter) {
      Log::Fatal("BuildMergedEnsemble: class_intercepts length (%zu) must match num_tree_per_iteration (%d).",
                 class_intercepts.size(), ref_num_tree_per_iter);
    }
    for (size_t c = 0; c < class_intercepts.size(); ++c) {
      if (!std::isfinite(class_intercepts[c])) {
        Log::Fatal("BuildMergedEnsemble: class_intercepts[%zu] must be finite.", c);
      }
    }
  }
  if (forest_shares_as_margins && strided_members) {
    Log::Fatal("BuildMergedEnsemble: forest_shares_as_margins is only supported when strided_members == false.");
  }
  if (multiclass_softmax_output && strided_members) {
    Log::Fatal("BuildMergedEnsemble: multiclass_softmax_output is only supported when strided_members == false.");
  }
  if (multiclass_softmax_output && intercept != 0.0) {
    Log::Fatal("BuildMergedEnsemble: multiclass_softmax_output does not support non-zero scalar intercept; "
               "use class_intercepts instead.");
  }
  auto objective_string = [forest_shares_as_margins, multiclass_softmax_output, ref_num_class](
      const ObjectiveFunction* obj) {
    std::string str = (obj != nullptr) ? obj->ToString() : std::string();
    if (obj == nullptr) {
      return str;
    }
    const std::string name(obj->GetName());
    if (multiclass_softmax_output && (name == "multiclass" || name == "multiclassova")) {
      return std::string("multiclass num_class:") + std::to_string(ref_num_class);
    }
    static const std::string kClassShare = " class_share";
    if (forest_shares_as_margins && name == "multiclass" &&
        str.size() > kClassShare.size() &&
        str.compare(str.size() - kClassShare.size(), kClassShare.size(), kClassShare) == 0) {
      str.resize(str.size() - kClassShare.size());
    }
    return str;
  };
  const std::string ref_obj_str = objective_string(ref->objective_function_);
  const std::string ref_obj_name =
      (ref->objective_function_ != nullptr) ? std::string(ref->objective_function_->GetName()) : std::string();
  if (multiclass_softmax_output) {
    if ((ref_obj_name != "multiclass" && ref_obj_name != "multiclassova") ||
        ref_num_class < 2 || ref_num_tree_per_iter != ref_num_class) {
      Log::Fatal("BuildMergedEnsemble: multiclass_softmax_output needs multiclass/multiclassova members with "
                 "num_class >= 2, got '%s' (num_class=%d, num_tree_per_iteration=%d).",
                 ref_obj_name.c_str(), ref_num_class, ref_num_tree_per_iter);
    }
  } else if (forest_shares_as_margins && ref_obj_name != "multiclass") {
    Log::Fatal("BuildMergedEnsemble: forest_shares_as_margins needs members with objective=multiclass, got '%s'.",
               ref_obj_name.c_str());
  }
  auto is_identity_reg_obj = [](const ObjectiveFunction* obj) {
    if (obj == nullptr) {
      return false;
    }
    if (obj->DescribeOutputTransform().kind != ObjectiveFunction::OutputTransformKind::kNone) {
      return false;
    }
    const std::string name(obj->GetName());
    return name == "regression" || name == "huber" || name == "regression_l1" || name == "fair" ||
           name == "quantile" || name == "mape";
  };
  const bool ref_is_id_reg = is_identity_reg_obj(ref->objective_function_);
  // Ranking objectives serialize parameters that only training reads (yetirank seed, query_softmax beta, ...).
  auto is_identity_rank_obj = [](const ObjectiveFunction* obj) {
    return obj != nullptr && obj->DescribeOutputTransform().kind == ObjectiveFunction::OutputTransformKind::kNone &&
           dynamic_cast<const RankingObjective*>(obj) != nullptr;
  };
  const bool ref_is_id_rank = is_identity_rank_obj(ref->objective_function_);
  std::vector<size_t> member_tree_counts(static_cast<size_t>(K), 0);
  for (int k = 0; k < K; ++k) {
    CHECK_NOTNULL(members[k]);
    members[k]->FlushLazyShrinkage();
    if (members[k]->leaf_value_dim_ != 1) {
      Log::Fatal("BuildMergedEnsemble requires scalar-leaf boosters (member %d has leaf_value_dim=%d).",
                 k, members[k]->leaf_value_dim_);
    }
    if (members[k]->num_tree_per_iteration_ != ref_num_tree_per_iter ||
        members[k]->num_class_ != ref_num_class) {
      Log::Fatal("BuildMergedEnsemble: member %d has (num_tree_per_iteration=%d, num_class=%d), "
                 "expected (%d, %d).",
                 k, members[k]->num_tree_per_iteration_, members[k]->num_class_,
                 ref_num_tree_per_iter, ref_num_class);
    }
    if (members[k]->max_feature_idx_ != ref->max_feature_idx_) {
      Log::Fatal("BuildMergedEnsemble: member %d has max_feature_idx=%d, expected %d.",
                 k, members[k]->max_feature_idx_, ref->max_feature_idx_);
    }
    if (members[k]->feature_names_ != ref->feature_names_) {
      Log::Fatal("BuildMergedEnsemble: member %d has mismatched feature_names.", k);
    }
    if ((members[k]->cat_ctr_pool_ == nullptr) != (ref->cat_ctr_pool_ == nullptr) ||
        (ref->cat_ctr_pool_ != nullptr && *members[k]->cat_ctr_pool_ != *ref->cat_ctr_pool_)) {
      Log::Fatal("BuildMergedEnsemble: member %d has incompatible embedded CatCTR pool.", k);
    }
    if ((members[k]->feature_pool_ == nullptr) != (ref->feature_pool_ == nullptr) ||
        (ref->feature_pool_ != nullptr && *members[k]->feature_pool_ != *ref->feature_pool_)) {
      Log::Fatal("BuildMergedEnsemble: member %d has incompatible embedded FeaturePool.", k);
    }
    if ((members[k]->oblique_pool_ == nullptr) != (ref->oblique_pool_ == nullptr) ||
        (ref->oblique_pool_ != nullptr && *members[k]->oblique_pool_ != *ref->oblique_pool_)) {
      Log::Fatal("BuildMergedEnsemble: member %d has incompatible embedded oblique pool.", k);
    }
    const std::string obj_name =
        (members[k]->objective_function_ != nullptr) ? std::string(members[k]->objective_function_->GetName())
                                                     : std::string();
    const bool both_id_reg = ref_is_id_reg && is_identity_reg_obj(members[k]->objective_function_);
    if (!strided_members) {
      const std::string obj_str = objective_string(members[k]->objective_function_);
      const bool same_id_rank =
          ref_is_id_rank && obj_name == ref_obj_name && is_identity_rank_obj(members[k]->objective_function_);
      const bool same_negbin =
          (obj_name == "negative_binomial" && ref_obj_name == "negative_binomial");
      if (obj_str != ref_obj_str && !both_id_reg && !same_id_rank && !same_negbin) {
        Log::Fatal("BuildMergedEnsemble (margin_mean): member %d has objective '%s', expected '%s'.",
                   k, obj_str.c_str(), ref_obj_str.c_str());
      }
    } else {
      if (obj_name != ref_obj_name && !both_id_reg) {
        Log::Fatal("BuildMergedEnsemble (strided): member %d has objective family '%s', expected '%s'.",
                   k, obj_name.c_str(), ref_obj_name.c_str());
      }
    }
    if (!std::isfinite(weights[k])) {
      Log::Fatal("BuildMergedEnsemble: weight[%d] must be finite.", k);
    }
    const size_t C = static_cast<size_t>(ref_num_tree_per_iter);
    size_t n_iters = members[k]->models_.size() / C;
    if (!num_iterations.empty() && num_iterations[static_cast<size_t>(k)] > 0) {
      n_iters = std::min(n_iters, static_cast<size_t>(num_iterations[static_cast<size_t>(k)]));
    }
    member_tree_counts[static_cast<size_t>(k)] = n_iters * C;
  }

  std::unique_ptr<GBDT> merged(new GBDT());
  merged->num_data_ = 0;
  merged->start_iteration_for_pred_ = 0;
  merged->is_constant_hessian_ = false;
  merged->need_re_bagging_ = false;
  merged->balanced_bagging_ = false;
  merged->label_idx_ = ref->label_idx_;
  merged->max_feature_idx_ = ref->max_feature_idx_;
  merged->average_output_ = false;
  merged->feature_names_ = ref->feature_names_;
  merged->monotone_constraints_ = ref->monotone_constraints_;
  merged->feature_infos_ = ref->feature_infos_;
  merged->linear_tree_ = false;
  merged->parser_config_str_ = ref->parser_config_str_;
  if (ref->cat_ctr_pool_ != nullptr) {
    merged->cat_ctr_pool_ = ref->cat_ctr_pool_->Clone();
  }
  if (ref->feature_pool_ != nullptr) {
    merged->feature_pool_ = ref->feature_pool_->Clone();
  }
  if (ref->oblique_pool_ != nullptr) {
    merged->oblique_pool_ = ref->oblique_pool_->Clone();
  }
  merged->loaded_parameter_ = ref->FormatLoadedParameter();
  // The trees of merged forests carry the weight of their forest, divided by its number of trees, so the merged model is
  // a sum and no average. Refit treats it as forests only if every member is one: the scales recorded below undo the
  // division. With other members (or softmax-margin merges) it is a boosted model. Forests merged before 1.5.0 can lack
  // the scales.
  static const std::string kClassShare = " class_share";
  const bool ref_is_class_share =
      ref_obj_str.size() > kClassShare.size() &&
      ref_obj_str.compare(ref_obj_str.size() - kClassShare.size(), kClassShare.size(), kClassShare) == 0;
  bool only_forests = !strided_members && !forest_shares_as_margins && !multiclass_softmax_output;
  bool all_members_are_forests = only_forests;
  bool scales_known = true;
  bool forest_policy_seen = false;
  bool forest_policy_breiman = false;
  double forest_policy_smoothing = 1.0;
  bool forest_policy_boost_avg = true;
  bool forest_policy_linear = false;
  bool forest_policy_mismatch = false;
  bool any_merged_forest_members = false;
  const GBDT* first_used = nullptr;
  for (int k = 0; k < K; ++k) {
    if (weights[k] != 0.0 && member_tree_counts[static_cast<size_t>(k)] > 0) {
      const bool has_merged_k = members[k]->HasMergedMemberTrees();
      const bool merged_only_forests_k =
          has_merged_k &&
          std::all_of(members[k]->merged_member_trees_.begin(),
                      members[k]->merged_member_trees_.end(),
                      [](const MergedMemberTree& e) { return IsForestMemberKind(e.kind); });
      const bool scales_known_k =
          members[k]->average_output_ || members[k]->HasForestTreeScales() || merged_only_forests_k;
      const bool is_forest_k =
          scales_known_k || (!has_merged_k && members[k]->HasForestParameters());
      all_members_are_forests = all_members_are_forests && is_forest_k;
      only_forests = only_forests && is_forest_k;
      scales_known = scales_known && scales_known_k;
      if (has_merged_k && merged_only_forests_k) {
        any_merged_forest_members = true;
      }
      if (only_forests && !ref_is_class_share && !has_merged_k) {
        double smooth_k = 1.0;
        const bool breiman_k = members[k]->HasBreimanForestParameters(&smooth_k);
        const bool boost_avg_k = members[k]->HasBoostFromAverage();
        const bool linear_k = members[k]->IsLinear();
        if (!forest_policy_seen) {
          forest_policy_seen = true;
          forest_policy_breiman = breiman_k;
          forest_policy_smoothing = smooth_k;
          forest_policy_boost_avg = boost_avg_k;
          forest_policy_linear = linear_k;
        } else if (breiman_k != forest_policy_breiman ||
                   (breiman_k && std::fabs(smooth_k - forest_policy_smoothing) > 1e-12) ||
                   boost_avg_k != forest_policy_boost_avg ||
                   linear_k != forest_policy_linear) {
          forest_policy_mismatch = true;
        }
      }
      first_used = (first_used == nullptr) ? members[k] : first_used;
    }
  }
  // Heterogeneous forest merges (e.g. Breiman + Newton/honest/linear/different smoothing) track each
  // member's leaf policy in merged_member_trees_ when every member's scale is known and the objective
  // is compatible with GBDT-style member refit (not multiclass class_share). When any forest lacks
  // recorded scales (pre-1.5 merged forest), keep only_forests=true so RF::BeginRefitTrees retains
  // its missing-scale guard for decay_rate < 1.
  if (only_forests && scales_known && !ref_is_class_share &&
      (forest_policy_mismatch || any_merged_forest_members)) {
    only_forests = false;
  }
  if ((only_forests || all_members_are_forests) && first_used != nullptr) {
    merged->loaded_parameter_ = first_used->FormatLoadedParameter();  // the first member can be a boosted one of weight 0
  }
  if (only_forests && (!scales_known || ref_is_class_share)) {
    // Ensure a scaleless or class_share forest-only merge always retains boosting=rf even if
    // first_used came from a heterogeneous merged forest whose loaded_parameter_ said gbdt.
    const std::string from_gbdt = "[boosting: gbdt]";
    const size_t pos_gbdt = merged->loaded_parameter_.find(from_gbdt);
    if (pos_gbdt != std::string::npos) {
      merged->loaded_parameter_.replace(pos_gbdt, from_gbdt.size(), "[boosting: rf]");
    }
  }
  if (!only_forests) {
    // With boosting=rf, refit would average the sum again and create an objective for class shares.
    const std::string from = "[boosting: rf]";
    const size_t pos = merged->loaded_parameter_.find(from);
    if (pos != std::string::npos) {
      merged->loaded_parameter_.replace(pos, from.size(), "[boosting: gbdt]");
    }
    const std::string from_breiman = "[rf_breiman_leaves: 1]";
    const size_t pos_breiman = merged->loaded_parameter_.find(from_breiman);
    if (pos_breiman != std::string::npos) {
      merged->loaded_parameter_.replace(pos_breiman, from_breiman.size(), "[rf_breiman_leaves: 0]");
    }
    if (multiclass_softmax_output) {
      for (const char* ova_tag : {"[objective: multiclassova]", "[objective: multiclass_ova]",
                                  "[objective: ova]", "[objective: ovr]"}) {
        const std::string from_obj(ova_tag);
        const size_t pos_obj = merged->loaded_parameter_.find(from_obj);
        if (pos_obj != std::string::npos) {
          merged->loaded_parameter_.replace(pos_obj, from_obj.size(), "[objective: multiclass]");
          break;
        }
      }
    }
  }
  if (strided_members) {
    for (int k = 0; k < K; ++k) merged->strided_member_objectives_.push_back(members[k]->ObjectiveString());
  }
  bool any_without_stats = false;
  bool any_without_diag = false;
  for (int k = 0; k < K; ++k) {
    if ((strided_members || weights[k] != 0.0) && member_tree_counts[static_cast<size_t>(k)] > 0) {
      any_without_stats = any_without_stats || members[k]->falb_without_stats_;
      any_without_diag = any_without_diag || members[k]->falb_without_diagnostics_;
    }
  }
  merged->falb_without_stats_ = any_without_stats;
  merged->falb_without_diagnostics_ = any_without_diag;
  merged->leaf_value_dim_ = 1;
  merged->vector_leaf_mode_ = false;

  if (!strided_members) {
    if (ref->objective_function_ != nullptr) {
      merged->loaded_objective_.reset(
          ObjectiveFunction::CreateObjectiveFunction(ParseObjectiveAlias(ref_obj_str)));
      merged->objective_function_ = merged->loaded_objective_.get();
    }
    const size_t C = static_cast<size_t>(ref_num_tree_per_iter);
    merged->num_class_ = ref_num_class;
    merged->num_tree_per_iteration_ = ref_num_tree_per_iter;
    size_t total_trees = 0;
    struct MergeJob {
      int member_idx;
      size_t tree_idx;
      double eff_w;
    };
    for (int k = 0; k < K; ++k) {
      if (weights[k] != 0.0) {
        total_trees += member_tree_counts[static_cast<size_t>(k)];
      }
    }
    if (total_trees == 0) {
      for (size_t c = 0; c < C; ++c) {
        const double b_c = !class_intercepts.empty() ? class_intercepts[c] : intercept;
        std::unique_ptr<Tree> bias_tree(new Tree(2, false, false));
        bias_tree->AsConstantTree(b_c, 1);
        merged->models_.push_back(std::move(bias_tree));
      }
      if (only_forests) {
        merged->forest_tree_scales_.assign(C, ForestTreeScale{1.0, 0.0});
      }
    } else {
      std::vector<MergeJob> jobs;
      jobs.reserve(total_trees);
      for (int k = 0; k < K; ++k) {
        const double w = weights[k];
        const size_t n_trees = member_tree_counts[static_cast<size_t>(k)];
        if (w == 0.0 || n_trees == 0) {
          // Prune zero-weight members so selected ensembles carry zero dead trees.
          continue;
        }
        const size_t n_iters_k = n_trees / C;
        // Fold 1/n_iters directly into RF/average_output members so RF/ERT + GBDT/DART merge seamlessly.
        const double eff_w = members[k]->average_output_ ? (w / static_cast<double>(n_iters_k)) : w;
        for (size_t t = 0; t < n_trees; ++t) {
          jobs.push_back(MergeJob{k, t, eff_w});
        }
      }
      merged->models_.resize(jobs.size());
      bool member_scales_known = !forest_shares_as_margins;
      if (only_forests && scales_known) {
        merged->forest_tree_scales_.reserve(jobs.size());
        for (const MergeJob& job : jobs) {
          const GBDT* member = members[job.member_idx];
          ForestTreeScale tree{job.eff_w, 0.0};
          if (!member->average_output_) {
            if (member->HasForestTreeScales()) {
              const ForestTreeScale& inner = member->forest_tree_scales_[job.tree_idx];
              tree = {job.eff_w * inner.scale, job.eff_w * inner.bias};
            } else if (member->HasMergedMemberTrees()) {
              const MergedMemberTree& inner = member->merged_member_trees_[job.tree_idx];
              tree = {job.eff_w * inner.scale, job.eff_w * inner.bias};
            }
          }
          merged->forest_tree_scales_.push_back(tree);
        }
        for (size_t c = 0; c < C; ++c) {
          merged->forest_tree_scales_[c].bias += !class_intercepts.empty() ? class_intercepts[c] : intercept;
        }
        for (const ForestTreeScale& tree : merged->forest_tree_scales_) {
          if (!tree.IsValid()) {  // a weight that underflows
            merged->forest_tree_scales_.clear();
            merged->forest_scales_unknown_ = true;
            break;
          }
        }
      } else if (only_forests && !scales_known) {
        merged->forest_scales_unknown_ = true;
      } else if (!only_forests && member_scales_known) {
        for (int k = 0; k < K; ++k) {
          if (weights[k] != 0.0 && member_tree_counts[static_cast<size_t>(k)] > 0) {
            const GBDT* m = members[k];
            if (!m->average_output_ && !m->HasForestTreeScales() && !m->HasMergedMemberTrees() &&
                m->HasForestParameters()) {
              // Pre-1.5.0 merged forest without recorded scales: cannot safely invert its scale.
              member_scales_known = false;
              break;
            }
          }
        }
      }
      const int nthreads = (jobs.size() >= 256) ? OMP_NUM_THREADS() : 1;
      OMP_INIT_EX();
      #pragma omp parallel for num_threads(nthreads) schedule(static)
      for (int64_t idx = 0; idx < static_cast<int64_t>(jobs.size()); ++idx) {
        OMP_LOOP_EX_BEGIN();
        const MergeJob& job = jobs[static_cast<size_t>(idx)];
        std::unique_ptr<Tree> copy = members[job.member_idx]->models_[job.tree_idx]->Clone();
        if (job.eff_w != 1.0) {
          copy->Shrinkage(job.eff_w);
        }
        merged->models_[static_cast<size_t>(idx)] = std::move(copy);
        OMP_LOOP_EX_END();
      }
      OMP_THROW_EX();
      if (!only_forests && member_scales_known) {
        merged->merged_member_trees_.reserve(jobs.size());
        int next_member_id = 0;
        int cur_k = -1;
        int cur_base_id = 0;
        std::unordered_map<int, int> inner_id_map;
        double cur_member_lr = 0.0;
        MergedMemberKind cur_kind = MergedMemberKind::kGBDT;
        for (size_t idx = 0; idx < jobs.size(); ++idx) {
          const MergeJob& job = jobs[idx];
          const GBDT* member = members[job.member_idx];
          if (job.member_idx != cur_k) {
            cur_k = job.member_idx;
            inner_id_map.clear();
            if (!member->HasMergedMemberTrees()) {
              cur_base_id = next_member_id++;
              if (member->average_output_ || member->HasForestTreeScales()) {
                double breiman_smooth = 1.0;
                if (member->HasBreimanForestParameters(&breiman_smooth)) {
                  cur_kind = MergedMemberKind::kForestBreiman;
                  cur_member_lr = breiman_smooth;
                } else {
                  cur_kind = member->HasBoostFromAverage() ? MergedMemberKind::kForest : MergedMemberKind::kForestNoAvg;
                  cur_member_lr = 0.0;
                }
              } else if (member->HasDartParameters() && member->HasBoostFromAverage()) {
                cur_kind = MergedMemberKind::kDART;
                cur_member_lr = member->MemberLearningRate();
              } else {
                cur_kind = member->HasBoostFromAverage() ? MergedMemberKind::kGBDT : MergedMemberKind::kGBDTNoAvg;
                cur_member_lr = member->MemberLearningRate();
              }
            }
          }
          MergedMemberTree entry;
          if (member->HasMergedMemberTrees()) {
            const MergedMemberTree& inner = member->merged_member_trees_[job.tree_idx];
            auto it = inner_id_map.find(inner.member_id);
            if (it == inner_id_map.end()) {
              const int mapped = next_member_id++;
              inner_id_map[inner.member_id] = mapped;
              entry.member_id = mapped;
            } else {
              entry.member_id = it->second;
            }
            entry.kind = inner.kind;
            entry.scale = job.eff_w * inner.scale;
            entry.bias = job.eff_w * inner.bias;
            entry.learning_rate = inner.learning_rate;
            entry.orig_shrinkage = inner.orig_shrinkage;
          } else if (member->HasForestTreeScales()) {
            const ForestTreeScale& inner = member->forest_tree_scales_[job.tree_idx];
            entry.member_id = cur_base_id;
            entry.kind = cur_kind;
            entry.scale = job.eff_w * inner.scale;
            entry.bias = job.eff_w * inner.bias;
            entry.learning_rate = cur_member_lr;
            entry.orig_shrinkage = 1.0;
          } else {
            entry.member_id = cur_base_id;
            entry.kind = cur_kind;
            entry.scale = job.eff_w;
            entry.bias = 0.0;
            entry.learning_rate = cur_member_lr;
            if (IsForestMemberKind(cur_kind)) {
              entry.orig_shrinkage = 1.0;
            } else {
              const double src_shrink = member->models_[job.tree_idx]->shrinkage();
              entry.orig_shrinkage = (std::isfinite(src_shrink) && src_shrink > 0.0) ? src_shrink : 0.0;
            }
          }
          merged->merged_member_trees_.push_back(entry);
        }
        for (size_t c = 0; c < C; ++c) {
          const double b_c = !class_intercepts.empty() ? class_intercepts[c] : intercept;
          if (b_c != 0.0) {
            MergedMemberTree& entry = merged->merged_member_trees_[c];
            if (entry.orig_shrinkage == 0.0 && entry.IsValid()) {
              const double inferred = merged->models_[c]->shrinkage() / entry.scale;
              if (std::isfinite(inferred) && inferred > 0.0) {
                entry.orig_shrinkage = inferred;
              }
            }
            entry.bias += b_c;
          }
        }
        for (const MergedMemberTree& entry : merged->merged_member_trees_) {
          if (!entry.IsValid()) {
            merged->merged_member_trees_.clear();
            break;
          }
        }
      }
      if (!class_intercepts.empty()) {
        for (size_t c = 0; c < C; ++c) {
          if (class_intercepts[c] != 0.0) {
            merged->models_[c]->AddBias(class_intercepts[c]);
          }
        }
      } else if (intercept != 0.0) {
        for (size_t c = 0; c < C; ++c) {
          merged->models_[c]->AddBias(intercept);
        }
      }
    }
  } else {
    // Strided per-member layout outputs K raw margins per row (no single-class objective conversion).
    merged->num_class_ = K;
    merged->num_tree_per_iteration_ = K;
    size_t max_iters = 0;
    for (int k = 0; k < K; ++k) {
      max_iters = std::max(max_iters, member_tree_counts[static_cast<size_t>(k)]);
    }
    const size_t total_strided = max_iters * static_cast<size_t>(K);
    merged->models_.resize(total_strided);
    const int nthreads = (total_strided >= 256) ? OMP_NUM_THREADS() : 1;
    OMP_INIT_EX();
    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int64_t pos = 0; pos < static_cast<int64_t>(total_strided); ++pos) {
      OMP_LOOP_EX_BEGIN();
      const size_t it = static_cast<size_t>(pos) / static_cast<size_t>(K);
      const int k = static_cast<int>(static_cast<size_t>(pos) % static_cast<size_t>(K));
      const size_t n_trees = member_tree_counts[static_cast<size_t>(k)];
      if (it < n_trees) {
        std::unique_ptr<Tree> copy = members[k]->models_[it]->Clone();
        if (members[k]->average_output_ && n_trees > 0) {
          copy->Shrinkage(1.0 / static_cast<double>(n_trees));
        }
        merged->models_[static_cast<size_t>(pos)] = std::move(copy);
      } else {
        std::unique_ptr<Tree> pad(new Tree(2, false, false));
        pad->AsConstantTree(0.0, 1);
        merged->models_[static_cast<size_t>(pos)] = std::move(pad);
      }
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
  }

  bool any_linear_kept = false;
  for (const auto& t : merged->models_) {
    if (t != nullptr && t->is_linear()) {
      any_linear_kept = true;
      break;
    }
  }
  merged->linear_tree_ = any_linear_kept;
  {
    const std::string want = any_linear_kept ? "[linear_tree: 1]" : "[linear_tree: 0]";
    const std::string other = any_linear_kept ? "[linear_tree: 0]" : "[linear_tree: 1]";
    const size_t pos = merged->loaded_parameter_.find(other);
    if (pos != std::string::npos) {
      merged->loaded_parameter_.replace(pos, other.size(), want);
    } else if (any_linear_kept && merged->loaded_parameter_.find(want) == std::string::npos) {
      if (!merged->loaded_parameter_.empty() && merged->loaded_parameter_.back() != '\n') {
        merged->loaded_parameter_ += '\n';
      }
      merged->loaded_parameter_ += want + "\n";
    }
    if (!any_linear_kept) {
      // valid only together with linear_tree
      const std::string split_gain = "[linear_split_gain: 1]";
      const size_t split_gain_pos = merged->loaded_parameter_.find(split_gain);
      if (split_gain_pos != std::string::npos) {
        merged->loaded_parameter_.replace(split_gain_pos, split_gain.size(), "[linear_split_gain: 0]");
      }
    }
  }

  merged->num_iteration_for_pred_ =
      static_cast<int>(merged->models_.size()) / merged->num_tree_per_iteration_;
  merged->num_init_iteration_ = merged->num_iteration_for_pred_;
  merged->ResetLazyShrinkage();
  merged->iter_ = 0;
  return merged;
}

std::vector<double> GBDT::FeatureImportance(int num_iteration, int importance_type) const {
  int num_used_model = static_cast<int>(models_.size());
  if (num_iteration > 0) {
    // no start_iteration: importance always counts from iteration 0, as in LightGBM,
    // even when DumpModel/SaveModelToString start later
    num_used_model = static_cast<int>(
        std::min<int64_t>(static_cast<int64_t>(num_iteration) * num_tree_per_iteration_, num_used_model));
  }

  std::vector<double> feature_importances(max_feature_idx_ + 1, 0.0);
  if (importance_type == 0) {
    for (int iter = 0; iter < num_used_model; ++iter) {
      for (int split_idx = 0; split_idx < models_[iter]->num_leaves() - 1; ++split_idx) {
        // a FALB file saved without diagnostics has no split gains (all read
        // 0): count every split rather than none
        if (falb_without_diagnostics_ || models_[iter]->split_gain(split_idx) > 0) {
#ifdef DEBUG
          CHECK_GE(models_[iter]->split_feature(split_idx), 0);
#endif
          feature_importances[models_[iter]->split_feature(split_idx)] += 1.0;
        }
      }
    }
  } else if (importance_type == 1) {
    for (int iter = 0; iter < num_used_model; ++iter) {
      for (int split_idx = 0; split_idx < models_[iter]->num_leaves() - 1; ++split_idx) {
        if (models_[iter]->split_gain(split_idx) > 0) {
#ifdef DEBUG
          CHECK_GE(models_[iter]->split_feature(split_idx), 0);
#endif
          feature_importances[models_[iter]->split_feature(split_idx)] += models_[iter]->split_gain(split_idx);
        }
      }
    }
  } else {
    Log::Fatal("Unknown importance type: only support split=0 and gain=1");
  }
  return feature_importances;
}

std::vector<double> GBDT::FeatureImportancePerOutput(int num_iteration, int importance_type,
                                                     int* out_num_outputs) const {
  CheckImportancePerOutput(importance_type);
  const bool vector_leaf = leaf_value_dim_ > 1;
  // Pending shrinkage scales all leaves of a tree alike and so does not matter here. It is not applied: a query must not
  // change the model, and early stopping restores its best iteration from the unscaled trees.
  // The lock keeps a concurrent FlushLazyShrinkage from rescaling the leaves meanwhile.
  std::lock_guard<std::mutex> lock(instance_mutex_);
  int64_t num_used_model = static_cast<int64_t>(models_.size());
  if (num_iteration > 0) {
    num_used_model = std::min(static_cast<int64_t>(num_iteration) * num_tree_per_iteration_, num_used_model);
  }
  const int num_outputs = vector_leaf ? leaf_value_dim_ : num_tree_per_iteration_;
  const size_t num_features = static_cast<size_t>(max_feature_idx_ + 1);
  std::vector<double> importances(static_cast<size_t>(num_outputs) * num_features, 0.0);
  for (int64_t i = 0; i < num_used_model; ++i) {
    const Tree* tree = models_[i].get();
    if (vector_leaf) {
      tree->AddSplitGainPerTarget(num_features, importances.data());
      continue;
    }
    // the trees of one iteration are stored in output order
    double* row = importances.data() + static_cast<size_t>(i % num_tree_per_iteration_) * num_features;
    for (int split_idx = 0; split_idx < tree->num_leaves() - 1; ++split_idx) {
      const double gain = tree->split_gain(split_idx);
      if (importance_type == 1) {
        if (gain > 0) {
          row[tree->split_feature(split_idx)] += gain;
        }
      } else if (falb_without_diagnostics_ || gain > 0) {  // as in FeatureImportance
        row[tree->split_feature(split_idx)] += 1.0;
      }
    }
  }
  *out_num_outputs = num_outputs;
  return importances;
}

}  // namespace Falcata
