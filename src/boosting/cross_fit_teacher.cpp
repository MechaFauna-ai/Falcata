/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "cross_fit_teacher.hpp"

#include <Falcata/config.h>
#include <Falcata/network.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Falcata {

namespace {

using Clock = std::chrono::steady_clock;

double SecondsSince(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

void CheckCall(int status, const char* what) {
  if (status != 0) {
    Log::Fatal("Cross-fitted teacher: %s failed: %s", what, FLC_GetLastError());
  }
}

struct DatasetFree {
  void operator()(void* handle) const { FLC_DatasetFree(handle); }
};
struct BoosterFree {
  void operator()(void* handle) const { FLC_BoosterFree(handle); }
};
using DatasetPtr = std::unique_ptr<void, DatasetFree>;
using BoosterPtr = std::unique_ptr<void, BoosterFree>;

/*! \brief Datasets silently clip labels and weights from here on. */
constexpr float kMaxLabel = 1e38f;

/*! \brief Parameters of the teacher or of the student, checked once. */
struct ModelParams {
  std::string text;
  int num_iterations = 100;
  int num_threads = 0;
  int64_t min_rows = 2;  // fewest training rows that can be split
  bool on_cuda = false;
};

ModelParams ParseModelParams(const std::string& text, const char* role) {
  auto map = Config::Str2Map(text.c_str());
  ParameterAlias::KeyAliasTransform(&map);
  Config config;
  config.Set(map);
  if (config.objective != "regression" || config.reg_sqrt) {
    Log::Fatal("Cross-fitted teacher: the %s must use squared loss (objective=regression without reg_sqrt), got "
               "objective=%s%s", role, config.objective.c_str(), config.reg_sqrt ? " with reg_sqrt" : "");
  }
  if (config.num_class != 1 || config.task != TaskType::kTrain) {  // checked by Config for task=train only
    Log::Fatal("Cross-fitted teacher: the %s needs num_class=1 and task=train", role);
  }
  if (config.early_stopping_round > 0) {
    Log::Fatal("Cross-fitted teacher: early_stopping_round is not supported for the %s. Stopping on a held-out fold "
               "would let its labels choose the model; set a fixed num_iterations", role);
  }
  if (config.num_iterations < 1) {
    Log::Fatal("Cross-fitted teacher: num_iterations of the %s must be positive", role);
  }
  if (config.num_machines > 1 || Network::num_machines() > 1) {
    Log::Fatal("Cross-fitted teacher: distributed training (num_machines > 1 or an active network) is not supported");
  }
  ModelParams params;
  params.text = text;
  params.num_iterations = config.num_iterations;
  params.num_threads = config.num_threads;
  params.min_rows = 2 * static_cast<int64_t>(std::max(1, config.min_data_in_leaf));
  params.on_cuda = config.device_type == "cuda";
  return params;
}

/*! \brief Selected rows of one or more matrices side by side, copied to a row-major buffer. */
class RowBuffer {
 public:
  RowBuffer(const std::vector<DenseMatrixView>& matrices, const std::vector<int32_t>& rows)
      : num_rows_(static_cast<int32_t>(rows.size())) {
    for (const auto& m : matrices) {
      num_cols_ += m.num_cols;
      is_double_ = is_double_ || m.data_type == C_API_DTYPE_FLOAT64;
    }
    if (is_double_) {
      Fill(matrices, rows, &f64_);
    } else {
      Fill(matrices, rows, &f32_);
    }
  }
  const void* data() const {
    return is_double_ ? static_cast<const void*>(f64_.data()) : static_cast<const void*>(f32_.data());
  }
  int data_type() const { return is_double_ ? C_API_DTYPE_FLOAT64 : C_API_DTYPE_FLOAT32; }
  int32_t num_rows() const { return num_rows_; }
  int32_t num_cols() const { return num_cols_; }

 private:
  template <typename T>
  void Fill(const std::vector<DenseMatrixView>& matrices, const std::vector<int32_t>& rows, std::vector<T>* out) {
    out->resize(static_cast<size_t>(num_rows_) * static_cast<size_t>(num_cols_));
    size_t offset = 0;
    for (const auto& m : matrices) {
      if (m.data_type == C_API_DTYPE_FLOAT64) {
        Copy(static_cast<const double*>(m.data), m, rows, offset, out);
      } else {
        Copy(static_cast<const float*>(m.data), m, rows, offset, out);
      }
      offset += static_cast<size_t>(m.num_cols);
    }
  }
  template <typename S, typename T>
  void Copy(const S* source, const DenseMatrixView& m, const std::vector<int32_t>& rows, size_t offset,
            std::vector<T>* out) {
    const size_t row_step = m.is_row_major ? static_cast<size_t>(m.num_cols) : 1;
    const size_t col_step = m.is_row_major ? 1 : static_cast<size_t>(m.num_rows);
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
    for (int32_t i = 0; i < num_rows_; ++i) {
      const S* from = source + static_cast<size_t>(rows[static_cast<size_t>(i)]) * row_step;
      T* to = out->data() + static_cast<size_t>(i) * static_cast<size_t>(num_cols_) + offset;
      for (int32_t j = 0; j < m.num_cols; ++j) {
        to[j] = static_cast<T>(from[static_cast<size_t>(j) * col_step]);
      }
    }
  }

  int32_t num_rows_ = 0;
  int32_t num_cols_ = 0;
  bool is_double_ = false;
  std::vector<float> f32_;
  std::vector<double> f64_;
};

class Trainer {
 public:
  Trainer(const CrossFitTeacherInput& input, CrossFitTeacherResult* result) : input_(input), result_(result) {}

  /*! \brief Fit one model on the given rows only: its bin boundaries see no other row either. */
  BoosterPtr Fit(const ModelParams& params, const std::vector<DenseMatrixView>& matrices,
                 const std::vector<int32_t>& rows, const float* targets, const char* const* feature_names,
                 double* seconds) {
    std::vector<float> label(rows.size());
    std::vector<float> weight(input_.weight != nullptr ? rows.size() : 0);
    double weight_sum = 0.0;
    for (size_t i = 0; i < rows.size(); ++i) {
      label[i] = targets[rows[i]];
      if (!weight.empty()) {
        weight[i] = input_.weight[rows[i]];
        weight_sum += weight[i];
      }
    }
    if (!weight.empty() && !(weight_sum > 0.0)) {
      Log::Fatal("Cross-fitted teacher: the training rows of one split all have zero weight");
    }
    OMP_SET_NUM_THREADS(params.num_threads);  // the row copies follow the model's num_threads as well
    auto start = Clock::now();
    DatasetHandle raw_dataset = nullptr;
    {
      const RowBuffer buffer(matrices, rows);
      CheckCall(FLC_DatasetCreateFromMat(buffer.data(), buffer.data_type(), buffer.num_rows(), buffer.num_cols(), 1,
                                         params.text.c_str(), nullptr, &raw_dataset),
                "building a dataset");
    }
    DatasetPtr dataset(raw_dataset);
    const int num_rows = static_cast<int>(rows.size());
    CheckCall(FLC_DatasetSetField(dataset.get(), "label", label.data(), num_rows, C_API_DTYPE_FLOAT32),
              "setting labels");
    if (!weight.empty()) {
      CheckCall(FLC_DatasetSetField(dataset.get(), "weight", weight.data(), num_rows, C_API_DTYPE_FLOAT32),
                "setting weights");
    }
    if (feature_names != nullptr) {
      CheckCall(FLC_DatasetSetFeatureNames(dataset.get(), const_cast<const char**>(feature_names), input_.x.num_cols),
                "setting feature names");
    }
    result_->dataset_seconds += SecondsSince(start);

    start = Clock::now();
    BoosterHandle raw_booster = nullptr;
    CheckCall(FLC_BoosterCreate(dataset.get(), params.text.c_str(), &raw_booster), "creating a model");
    BoosterPtr training(raw_booster);
    CheckCall(FLC_BoosterUpdateManyIters(training.get(), params.num_iterations, 0, nullptr, nullptr), "training");
    BoosterHandle raw_model = nullptr;  // without the reference to the dataset freed below
    CheckCall(FLC_BoosterClone(training.get(), 0, -1, &raw_model), "copying a model");
    BoosterPtr model(raw_model);
    training.reset();
    *seconds += SecondsSince(start);
    return model;
  }

  std::vector<double> Predict(const ModelParams& params, const BoosterPtr& model,
                              const std::vector<DenseMatrixView>& matrices, const std::vector<int32_t>& rows) {
    OMP_SET_NUM_THREADS(params.num_threads);
    const auto start = Clock::now();
    const RowBuffer buffer(matrices, rows);
    std::vector<double> predictions(rows.size());
    int64_t length = 0;
    if (params.on_cuda) {
      CheckCall(FLC_BoosterPredictForMatCUDA(model.get(), buffer.data(), buffer.data_type(), buffer.num_rows(),
                                             buffer.num_cols(), buffer.num_cols(), 1, 0, nullptr, C_API_PREDICT_NORMAL,
                                             0, -1, params.text.c_str(), 1, &length, predictions.data(), nullptr),
                "predicting");
    } else {
      const std::string threads = "num_threads=" + std::to_string(params.num_threads);
      CheckCall(FLC_BoosterPredictForMat(model.get(), buffer.data(), buffer.data_type(), buffer.num_rows(),
                                         buffer.num_cols(), 1, C_API_PREDICT_NORMAL, 0, -1, threads.c_str(), &length,
                                         predictions.data()),
                "predicting");
    }
    if (length != static_cast<int64_t>(rows.size())) {
      Log::Fatal("Cross-fitted teacher: expected %zu predictions, got %" PRId64, rows.size(), length);
    }
    result_->predict_seconds += SecondsSince(start);
    return predictions;
  }

 private:
  const CrossFitTeacherInput& input_;
  CrossFitTeacherResult* result_;
};

/*! \brief Refuse the prediction of a teacher that diverged instead of letting the dataset clip it. */
float CheckedTarget(float label, double teacher_prediction, double alpha, int32_t row) {
  const float target = MixTeacherTarget(label, teacher_prediction, alpha);
  if (!(std::fabs(target) < kMaxLabel)) {
    Log::Fatal("Cross-fitted teacher: the teacher's prediction for row %d is %g, which cannot be a label. The teacher "
               "diverged; lower its learning rate", row, teacher_prediction);
  }
  return target;
}

void CheckMatrix(const DenseMatrixView& m, const char* name) {
  CHECK_NOTNULL(m.data);
  if (m.data_type != C_API_DTYPE_FLOAT32 && m.data_type != C_API_DTYPE_FLOAT64) {
    Log::Fatal("Cross-fitted teacher: %s must be float32 or float64", name);
  }
  if (m.num_cols < 1) {
    Log::Fatal("Cross-fitted teacher: %s needs at least one column", name);
  }
}

}  // namespace

std::vector<int32_t> ResolveCrossFitFolds(const int32_t* fold_ids, const int64_t* group_ids, int32_t num_rows,
                                          int nfold, uint64_t seed, int* out_nfold) {
  std::vector<int32_t> folds(static_cast<size_t>(num_rows));
  if (fold_ids != nullptr) {
    std::copy(fold_ids, fold_ids + num_rows, folds.begin());
    const auto range = std::minmax_element(folds.begin(), folds.end());
    if (*range.first < 0) {
      Log::Fatal("Cross-fitted teacher: fold_ids must not be negative, got %d", *range.first);
    }
    if (*range.second > 254) {
      Log::Fatal("Cross-fitted teacher: at most 255 folds are supported, got fold id %d", *range.second);
    }
    const int found = *range.second + 1;
    if (nfold > 0 && nfold != found) {
      Log::Fatal("Cross-fitted teacher: fold_ids has %d folds, but nfold is %d", found, nfold);
    }
    nfold = found;
  } else if (nfold <= 0) {
    nfold = 5;
  }
  if (nfold < 3 || nfold > 255) {
    Log::Fatal("Cross-fitted teacher: need 3 to 255 folds, got %d. The teacher of an outer and an inner fold is "
               "trained on the remaining ones", nfold);
  }
  if (fold_ids == nullptr) {
    // neither mode reads the labels, so the folds cannot depend on them
    CheckCall(group_ids != nullptr
                  ? FLC_BuildFoldIds(num_rows, nfold, C_API_CV_FOLD_GROUP, 0, 0, nullptr, group_ids, folds.data())
                  : FLC_BuildFoldIds(num_rows, nfold, C_API_CV_FOLD_KFOLD, 1, seed, nullptr, nullptr, folds.data()),
              "building folds");
  }
  std::vector<int32_t> counts(static_cast<size_t>(nfold), 0);
  for (const int32_t f : folds) {
    ++counts[static_cast<size_t>(f)];
  }
  for (int f = 0; f < nfold; ++f) {
    if (counts[static_cast<size_t>(f)] == 0) {
      Log::Fatal("Cross-fitted teacher: fold %d has no rows", f);
    }
  }
  if (group_ids != nullptr) {
    std::unordered_map<int64_t, int32_t> fold_of_group;
    for (int32_t i = 0; i < num_rows; ++i) {
      const auto entry = fold_of_group.emplace(group_ids[i], folds[static_cast<size_t>(i)]);
      if (entry.first->second != folds[static_cast<size_t>(i)]) {
        Log::Fatal("Cross-fitted teacher: group %" PRId64 " is in folds %d and %d; a group must stay in one fold",
                   group_ids[i], entry.first->second, folds[static_cast<size_t>(i)]);
      }
    }
  }
  *out_nfold = nfold;
  return folds;
}

CrossFitTeacherResult TrainCrossFitTeacher(const CrossFitTeacherInput& input) {
  CheckMatrix(input.x, "X");
  CheckMatrix(input.z, "Z");
  CHECK_NOTNULL(input.label);
  const int32_t num_rows = input.x.num_rows;
  if (num_rows < 3 || input.z.num_rows != num_rows) {
    Log::Fatal("Cross-fitted teacher: X and Z need the same number of rows, at least 3 (got %d and %d)", num_rows,
               input.z.num_rows);
  }
  if (input.z.num_cols > std::numeric_limits<int32_t>::max() - input.x.num_cols) {
    Log::Fatal("Cross-fitted teacher: too many columns");
  }
  if (!(input.alpha >= 0.0 && input.alpha <= 1.0)) {
    Log::Fatal("Cross-fitted teacher: alpha must lie in [0, 1], got %g", input.alpha);
  }
  for (int32_t i = 0; i < num_rows; ++i) {
    if (!(std::fabs(input.label[i]) < kMaxLabel)) {
      Log::Fatal("Cross-fitted teacher: the label of row %d is not finite or not below 1e38", i);
    }
    if (input.weight != nullptr && !(input.weight[i] >= 0.0f && input.weight[i] < kMaxLabel)) {
      Log::Fatal("Cross-fitted teacher: the weight of row %d must not be negative and must be below 1e38", i);
    }
  }
  const ModelParams student = ParseModelParams(input.student_params, "student");
  const ModelParams teacher = ParseModelParams(input.teacher_params, "teacher");

  CrossFitTeacherResult result;
  result.fold_ids =
      ResolveCrossFitFolds(input.fold_ids, input.group_ids, num_rows, input.nfold, input.seed, &result.nfold);
  const int nfold = result.nfold;
  const size_t stride = static_cast<size_t>(num_rows);

  std::vector<std::vector<int32_t>> eligible(static_cast<size_t>(nfold));  // rows with Z, by fold
  int32_t num_eligible = 0;
  if (input.alpha > 0.0) {
    for (int32_t i = 0; i < num_rows; ++i) {
      if (input.z_available == nullptr || input.z_available[i] != 0) {
        eligible[static_cast<size_t>(result.fold_ids[static_cast<size_t>(i)])].push_back(i);
        ++num_eligible;
      }
    }
  }
  auto eligible_count = [&](int f) { return static_cast<int32_t>(eligible[static_cast<size_t>(f)].size()); };
  // Check every split before the first fit.
  for (int a = 0; a < nfold; ++a) {
    for (int b = a; b < nfold; ++b) {
      const int32_t to_label = eligible_count(a) + (b != a ? eligible_count(b) : 0);
      if (to_label == 0 || (b == a && !input.train_final_student)) continue;
      if (num_eligible - to_label < teacher.min_rows) {
        if (b == a) {
          Log::Fatal("Cross-fitted teacher: without fold %d only %d rows with training-only features are left, but the "
                     "teacher needs %" PRId64 " (twice min_data_in_leaf)", a, num_eligible - to_label, teacher.min_rows);
        }
        Log::Fatal("Cross-fitted teacher: without folds %d and %d only %d rows with training-only features are left, "
                   "but the teacher needs %" PRId64 " (twice min_data_in_leaf)", a, b, num_eligible - to_label,
                   teacher.min_rows);
      }
    }
  }

  Trainer trainer(input, &result);
  const std::vector<DenseMatrixView> teacher_features = {input.x, input.z};
  const std::vector<DenseMatrixView> student_features = {input.x};

  // Predictions of a teacher fitted without folds a and b (a == b: without one fold) for the rows of these folds.
  auto teacher_predictions = [&](int a, int b, std::vector<int32_t>* rows) {
    rows->clear();
    std::vector<int32_t> training_rows;
    for (int f = 0; f < nfold; ++f) {
      auto* into = (f == a || f == b) ? rows : &training_rows;
      into->insert(into->end(), eligible[static_cast<size_t>(f)].begin(), eligible[static_cast<size_t>(f)].end());
    }
    if (rows->empty()) {
      return std::vector<double>();
    }
    std::sort(training_rows.begin(), training_rows.end());
    const BoosterPtr model =
        trainer.Fit(teacher, teacher_features, training_rows, input.label, nullptr, &result.teacher_seconds);
    ++result.num_teacher_fits;
    return trainer.Predict(teacher, model, teacher_features, *rows);
  };

  // Outer targets: the rows of the outer fold itself stay NaN, so nothing can train on them unnoticed.
  result.outer_targets.assign(static_cast<size_t>(nfold) * stride, std::numeric_limits<float>::quiet_NaN());
  for (int f = 0; f < nfold; ++f) {
    float* target = result.outer_targets.data() + static_cast<size_t>(f) * stride;
    for (int32_t i = 0; i < num_rows; ++i) {
      if (result.fold_ids[static_cast<size_t>(i)] != f) {
        target[i] = input.label[i];
      }
    }
  }
  std::vector<int32_t> rows;
  for (int a = 0; a < nfold; ++a) {
    for (int b = a + 1; b < nfold; ++b) {
      const std::vector<double> q = teacher_predictions(a, b, &rows);
      for (size_t i = 0; i < rows.size(); ++i) {
        const int32_t row = rows[i];
        const int outer = result.fold_ids[static_cast<size_t>(row)] == a ? b : a;
        result.outer_targets[static_cast<size_t>(outer) * stride + static_cast<size_t>(row)] =
            CheckedTarget(input.label[row], q[i], input.alpha, row);
      }
    }
  }

  std::vector<BoosterPtr> fold_students;
  result.oof_predictions.assign(stride, std::numeric_limits<double>::quiet_NaN());
  for (int f = 0; f < nfold; ++f) {
    std::vector<int32_t> training_rows, held_out;
    for (int32_t i = 0; i < num_rows; ++i) {
      (result.fold_ids[static_cast<size_t>(i)] == f ? held_out : training_rows).push_back(i);
    }
    fold_students.push_back(trainer.Fit(student, student_features, training_rows,
                                        result.outer_targets.data() + static_cast<size_t>(f) * stride,
                                        input.feature_names, &result.student_seconds));
    const std::vector<double> p = trainer.Predict(student, fold_students.back(), student_features, held_out);
    for (size_t i = 0; i < held_out.size(); ++i) {
      result.oof_predictions[static_cast<size_t>(held_out[i])] = p[i];
    }
  }

  BoosterPtr final_student;
  if (input.train_final_student) {
    result.final_targets.assign(input.label, input.label + num_rows);
    for (int k = 0; k < nfold; ++k) {
      const std::vector<double> q = teacher_predictions(k, k, &rows);
      for (size_t i = 0; i < rows.size(); ++i) {
        result.final_targets[static_cast<size_t>(rows[i])] =
            CheckedTarget(input.label[rows[i]], q[i], input.alpha, rows[i]);
      }
    }
    std::vector<int32_t> all_rows(stride);
    for (int32_t i = 0; i < num_rows; ++i) {
      all_rows[static_cast<size_t>(i)] = i;
    }
    final_student = trainer.Fit(student, student_features, all_rows, result.final_targets.data(), input.feature_names,
                                &result.student_seconds);
  }

  result.fold_students.reserve(fold_students.size());
  for (auto& model : fold_students) {
    result.fold_students.push_back(model.release());
  }
  result.final_student = final_student.release();
  return result;
}

}  // namespace Falcata
