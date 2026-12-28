/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/c_api.h>
#include <Falcata/config.h>

#include <algorithm>
#include <cinttypes>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>

#include "boosting/cross_fit_teacher.hpp"
#include "c_api_internal.hpp"

namespace Common = Falcata::Common;
using Falcata::Config;
using Falcata::FLC_APIHandleException;
using Falcata::Log;

int FLC_CrossFitTeacherTrainEx(
    const void* x, int x_data_type, int32_t x_num_col, int x_is_row_major, const void* z, int z_data_type,
    int32_t z_num_col, int z_is_row_major, int32_t num_row, const float* label, const float* weight,
    const uint8_t* z_available, const int32_t* fold_ids, const int64_t* group_ids, const char* const* feature_names,
    const void* extra_x, int extra_x_data_type, int extra_x_is_row_major, const void* extra_z, int extra_z_data_type,
    int extra_z_is_row_major, int32_t num_extra, const int32_t* extra_parents, int32_t num_extra_parents,
    const int64_t* extra_group_ids, const float* extra_weight, const char* student_parameters,
    const char* teacher_parameters, const char* parameters, int32_t out_fold_students_len,
    BoosterHandle* out_fold_students, BoosterHandle* out_final_student, int32_t* out_fold_ids,
    double* out_oof_predictions, float* out_outer_targets, float* out_final_targets, double* out_stats,
    int32_t* out_extra_fold_ids, float* out_outer_extra_targets, float* out_final_extra_targets) {
  API_BEGIN();
  CHECK_NOTNULL(out_fold_students);
  Falcata::CrossFitTeacherInput input;
  input.x.data = x;
  input.x.data_type = x_data_type;
  input.x.num_rows = num_row;
  input.x.num_cols = x_num_col;
  input.x.is_row_major = x_is_row_major != 0;
  input.z.data = z;
  input.z.data_type = z_data_type;
  input.z.num_rows = num_row;
  input.z.num_cols = z_num_col;
  input.z.is_row_major = z_is_row_major != 0;
  input.label = label;
  input.weight = weight;
  input.z_available = z_available;
  input.fold_ids = fold_ids;
  input.group_ids = group_ids;
  input.feature_names = feature_names;
  input.extra_x.data = extra_x;
  input.extra_x.data_type = extra_x_data_type;
  input.extra_x.num_rows = num_extra;
  input.extra_x.num_cols = x_num_col;
  input.extra_x.is_row_major = extra_x_is_row_major != 0;
  input.extra_z.data = extra_z;
  input.extra_z.data_type = extra_z_data_type;
  input.extra_z.num_rows = num_extra;
  input.extra_z.num_cols = z_num_col;
  input.extra_z.is_row_major = extra_z_is_row_major != 0;
  input.extra_parents = extra_parents;
  input.num_extra_parents = num_extra_parents;
  input.extra_group_ids = extra_group_ids;
  input.extra_weight = extra_weight;
  input.student_params = student_parameters == nullptr ? "" : student_parameters;
  input.teacher_params = teacher_parameters == nullptr ? "" : teacher_parameters;
  input.train_final_student = out_final_student != nullptr;
  if (!input.train_final_student && (out_final_targets != nullptr || out_final_extra_targets != nullptr)) {
    Log::Fatal("Cross-fitted teacher: targets of the final student need out_final_student");
  }
  if (num_extra < 0) {
    Log::Fatal("Cross-fitted teacher: num_extra must not be negative, got %d", num_extra);
  }

  std::unordered_map<std::string, std::string> given;
  for (const auto& token : Common::Split(parameters == nullptr ? "" : parameters, " \t\n\r")) {
    const size_t eq = token.find('=');
    const std::string key = token.substr(0, eq);
    if (eq == std::string::npos || (key != "alpha" && key != "nfold" && key != "seed") ||
        !given.emplace(key, token.substr(eq + 1)).second) {
      Log::Fatal("Cross-fitted teacher: malformed, unknown or repeated parameter: %s", token.c_str());
    }
  }
  if (!Config::GetDouble(given, "alpha", &input.alpha)) {
    Log::Fatal("Cross-fitted teacher: alpha, the share of the teacher in the student's targets, must be given");
  }
  const std::string seed = given.count("seed") ? given["seed"] : "0";
  Config::GetInt(given, "nfold", &input.nfold);
  if (seed.empty() || seed.size() > 10 || seed.find_first_not_of("0123456789") != std::string::npos ||
      std::stoull(seed) > std::numeric_limits<uint32_t>::max()) {
    Log::Fatal("Cross-fitted teacher: seed must be an integer from 0 to 4294967295, got %s", seed.c_str());
  }
  input.seed = std::stoull(seed);
  // The caller's array must be large enough before anything is trained or written.
  int64_t needed = input.nfold > 0 ? input.nfold : 5;
  if (fold_ids != nullptr && num_row > 0) {
    needed = static_cast<int64_t>(*std::max_element(fold_ids, fold_ids + num_row)) + 1;
  }
  if (needed <= 255 && out_fold_students_len < needed) {  // more folds are refused below
    Log::Fatal("Cross-fitted teacher: out_fold_students holds %d models, but there are %" PRId64 " folds",
               out_fold_students_len, needed);
  }

  Falcata::CrossFitTeacherResult result = Falcata::TrainCrossFitTeacher(input);

  std::fill(out_fold_students, out_fold_students + out_fold_students_len, nullptr);
  std::copy(result.fold_students.begin(), result.fold_students.end(), out_fold_students);
  if (out_final_student != nullptr) {
    *out_final_student = result.final_student;
  }
  if (out_fold_ids != nullptr) {
    std::copy(result.fold_ids.begin(), result.fold_ids.end(), out_fold_ids);
  }
  if (out_oof_predictions != nullptr) {
    std::copy(result.oof_predictions.begin(), result.oof_predictions.end(), out_oof_predictions);
  }
  if (out_outer_targets != nullptr) {
    std::copy(result.outer_targets.begin(), result.outer_targets.end(), out_outer_targets);
  }
  if (out_final_targets != nullptr) {
    std::copy(result.final_targets.begin(), result.final_targets.end(), out_final_targets);
  }
  if (out_stats != nullptr) {
    out_stats[0] = result.nfold;
    out_stats[1] = result.num_teacher_fits;
    out_stats[2] = result.dataset_seconds;
    out_stats[3] = result.teacher_seconds;
    out_stats[4] = result.student_seconds;
    out_stats[5] = result.predict_seconds;
  }
  if (out_extra_fold_ids != nullptr) {
    std::copy(result.extra_fold_ids.begin(), result.extra_fold_ids.end(), out_extra_fold_ids);
  }
  if (out_outer_extra_targets != nullptr) {
    std::copy(result.outer_extra_targets.begin(), result.outer_extra_targets.end(), out_outer_extra_targets);
  }
  if (out_final_extra_targets != nullptr) {
    std::copy(result.final_extra_targets.begin(), result.final_extra_targets.end(), out_final_extra_targets);
  }
  API_END();
}

int FLC_CrossFitTeacherTrain(const void* x, int x_data_type, int32_t x_num_col, int x_is_row_major, const void* z,
                             int z_data_type, int32_t z_num_col, int z_is_row_major, int32_t num_row,
                             const float* label, const float* weight, const uint8_t* z_available,
                             const int32_t* fold_ids, const int64_t* group_ids, const char* const* feature_names,
                             const char* student_parameters, const char* teacher_parameters, const char* parameters,
                             int32_t out_fold_students_len, BoosterHandle* out_fold_students,
                             BoosterHandle* out_final_student, int32_t* out_fold_ids, double* out_oof_predictions,
                             float* out_outer_targets, float* out_final_targets, double* out_stats) {
  return FLC_CrossFitTeacherTrainEx(
      x, x_data_type, x_num_col, x_is_row_major, z, z_data_type, z_num_col, z_is_row_major, num_row, label, weight,
      z_available, fold_ids, group_ids, feature_names, nullptr, C_API_DTYPE_FLOAT32, 1, nullptr, C_API_DTYPE_FLOAT32, 1,
      0, nullptr, 0, nullptr, nullptr, student_parameters, teacher_parameters, parameters, out_fold_students_len,
      out_fold_students, out_final_student, out_fold_ids, out_oof_predictions, out_outer_targets, out_final_targets,
      out_stats, nullptr, nullptr, nullptr);
}
