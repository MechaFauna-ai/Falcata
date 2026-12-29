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
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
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

/*! \brief Rows of matrices side by side, with the targets and weights that go with them. */
struct RowBlock {
  std::vector<DenseMatrixView> matrices;
  const std::vector<int32_t>* rows;
  const float* targets = nullptr;
  const float* weight = nullptr;  // nullable: ones
};

/*! \brief The rows of one or more blocks below each other, copied to a row-major buffer. */
class RowBuffer {
 public:
  explicit RowBuffer(const std::vector<RowBlock>& blocks) {
    for (const auto& m : blocks.front().matrices) {
      num_cols_ += m.num_cols;
    }
    for (const auto& block : blocks) {
      num_rows_ += static_cast<int32_t>(block.rows->size());
      for (const auto& m : block.matrices) {
        is_double_ = is_double_ || m.data_type == C_API_DTYPE_FLOAT64;
      }
    }
    if (is_double_) {
      Fill(blocks, &f64_);
    } else {
      Fill(blocks, &f32_);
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
  void Fill(const std::vector<RowBlock>& blocks, std::vector<T>* out) {
    out->resize(static_cast<size_t>(num_rows_) * static_cast<size_t>(num_cols_));
    size_t first_row = 0;
    for (const auto& block : blocks) {
      size_t offset = first_row * static_cast<size_t>(num_cols_);
      for (const auto& m : block.matrices) {
        if (m.data_type == C_API_DTYPE_FLOAT64) {
          Copy(static_cast<const double*>(m.data), m, *block.rows, out->data() + offset);
        } else {
          Copy(static_cast<const float*>(m.data), m, *block.rows, out->data() + offset);
        }
        offset += static_cast<size_t>(m.num_cols);
      }
      first_row += block.rows->size();
    }
  }
  template <typename S, typename T>
  void Copy(const S* source, const DenseMatrixView& m, const std::vector<int32_t>& rows, T* out) {
    const size_t row_step = m.is_row_major ? static_cast<size_t>(m.num_cols) : 1;
    const size_t col_step = m.is_row_major ? 1 : static_cast<size_t>(m.num_rows);
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
    for (int32_t i = 0; i < static_cast<int32_t>(rows.size()); ++i) {
      const S* from = source + static_cast<size_t>(rows[static_cast<size_t>(i)]) * row_step;
      T* to = out + static_cast<size_t>(i) * static_cast<size_t>(num_cols_);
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
  BoosterPtr Fit(const ModelParams& params, const std::vector<RowBlock>& blocks, const char* const* feature_names,
                 double* seconds) {
    std::vector<float> label, weight;
    const bool weighted =
        std::any_of(blocks.begin(), blocks.end(), [](const RowBlock& block) { return block.weight != nullptr; });
    double weight_sum = 0.0;
    for (const auto& block : blocks) {
      for (const int32_t row : *block.rows) {
        label.push_back(block.targets[row]);
        if (weighted) {
          weight.push_back(block.weight != nullptr ? block.weight[row] : 1.0f);
          weight_sum += weight.back();
        }
      }
    }
    if (!weight.empty() && !(weight_sum > 0.0)) {
      Log::Fatal("Cross-fitted teacher: the training rows of one split all have zero weight");
    }
    const ScopedOmpNumThreads omp_guard(params.num_threads);  // the row copies follow the model's num_threads as well
    auto start = Clock::now();
    DatasetHandle raw_dataset = nullptr;
    {
      const RowBuffer buffer(blocks);
      CheckCall(FLC_DatasetCreateFromMat(buffer.data(), buffer.data_type(), buffer.num_rows(), buffer.num_cols(), 1,
                                         params.text.c_str(), nullptr, &raw_dataset),
                "building a dataset");
    }
    DatasetPtr dataset(raw_dataset);
    const int num_rows = static_cast<int>(label.size());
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
    const ScopedOmpNumThreads omp_guard(params.num_threads);
    const auto start = Clock::now();
    const RowBuffer buffer({RowBlock{matrices, &rows}});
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
float CheckedTarget(float label, double teacher_prediction, double alpha, const char* what, int32_t row) {
  const float target = MixTeacherTarget(label, teacher_prediction, alpha);
  if (!(std::fabs(target) < kMaxLabel)) {
    Log::Fatal("Cross-fitted teacher: the teacher's prediction for %s %d is %g, which cannot be a label. The teacher "
               "diverged; lower its learning rate", what, row, teacher_prediction);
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

std::vector<int32_t> ResolveExtraFolds(const CrossFitTeacherInput& input, const std::vector<int32_t>& fold_ids) {
  const int32_t num_extra = input.extra_x.num_rows;
  if (input.extra_parents == nullptr && input.extra_group_ids == nullptr) {
    Log::Fatal("Cross-fitted teacher: extra examples need their parent rows or groups to be kept out of their fold");
  }
  if (input.extra_parents != nullptr && input.num_extra_parents < 1) {
    Log::Fatal("Cross-fitted teacher: extra examples need at least one parent column");
  }
  if (input.extra_group_ids != nullptr && input.group_ids == nullptr) {
    Log::Fatal("Cross-fitted teacher: groups of extra examples need the groups of the labeled rows");
  }
  std::unordered_map<int64_t, int32_t> fold_of_group;
  if (input.extra_group_ids != nullptr) {
    for (int32_t i = 0; i < input.x.num_rows; ++i) {
      fold_of_group.emplace(input.group_ids[i], fold_ids[static_cast<size_t>(i)]);
    }
  }
  std::vector<int32_t> folds(static_cast<size_t>(num_extra));
  for (int32_t i = 0; i < num_extra; ++i) {
    int32_t fold = -1;
    if (input.extra_group_ids != nullptr) {
      const auto found = fold_of_group.find(input.extra_group_ids[i]);
      if (found == fold_of_group.end()) {
        Log::Fatal("Cross-fitted teacher: the group of extra example %d has no labeled row, so its fold is unknown", i);
      }
      fold = found->second;
    }
    if (input.extra_parents != nullptr) {
      const int32_t* parents =
          input.extra_parents + static_cast<size_t>(i) * static_cast<size_t>(input.num_extra_parents);
      int32_t first = -1;
      for (int32_t j = 0; j < input.num_extra_parents; ++j) {
        const int32_t parent = parents[j];
        if (parent == -1) continue;
        if (parent < 0 || parent >= input.x.num_rows) {
          Log::Fatal("Cross-fitted teacher: extra example %d has the parent row %d, which does not exist", i, parent);
        }
        if (first < 0) first = parent;
        if (input.group_ids != nullptr &&
            (input.group_ids[parent] != input.group_ids[first] ||
             (input.extra_group_ids != nullptr && input.group_ids[parent] != input.extra_group_ids[i]))) {
          Log::Fatal("Cross-fitted teacher: extra example %d is made from more than one group", i);
        }
        if (fold >= 0 && fold_ids[static_cast<size_t>(parent)] != fold) {
          Log::Fatal("Cross-fitted teacher: extra example %d is made from rows of folds %d and %d", i, fold,
                     fold_ids[static_cast<size_t>(parent)]);
        }
        fold = fold_ids[static_cast<size_t>(parent)];
      }
      if (first < 0) {
        Log::Fatal("Cross-fitted teacher: extra example %d has no parent row", i);
      }
    }
    folds[static_cast<size_t>(i)] = fold;
  }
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
  const int32_t num_extra = input.extra_x.num_rows;
  if (num_extra > 0) {
    CheckMatrix(input.extra_x, "extra X");
    CheckMatrix(input.extra_z, "extra Z");
    if (input.extra_x.num_cols != input.x.num_cols || input.extra_z.num_cols != input.z.num_cols) {
      Log::Fatal("Cross-fitted teacher: extra examples need the columns of X and Z (%d and %d), got %d and %d",
                 input.x.num_cols, input.z.num_cols, input.extra_x.num_cols, input.extra_z.num_cols);
    }
    if (input.extra_z.num_rows != num_extra || num_extra > std::numeric_limits<int32_t>::max() - num_rows) {
      Log::Fatal("Cross-fitted teacher: extra X and Z need the same rows, and at most 2^31 - 1 with the labeled ones");
    }
    for (int32_t i = 0; input.extra_weight != nullptr && i < num_extra; ++i) {
      if (!(input.extra_weight[i] >= 0.0f && input.extra_weight[i] < kMaxLabel)) {
        Log::Fatal("Cross-fitted teacher: the weight of extra example %d must not be negative and must be below 1e38", i);
      }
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
  std::vector<std::vector<int32_t>> extras(static_cast<size_t>(nfold));    // extra examples, by fold
  int32_t num_eligible = 0;
  for (int32_t i = 0; i < num_rows; ++i) {
    if (input.z_available == nullptr || input.z_available[i] != 0) {
      eligible[static_cast<size_t>(result.fold_ids[static_cast<size_t>(i)])].push_back(i);
      ++num_eligible;
    }
  }
  if (num_extra > 0) {
    result.extra_fold_ids = ResolveExtraFolds(input, result.fold_ids);
    for (int32_t i = 0; i < num_extra; ++i) {
      extras[static_cast<size_t>(result.extra_fold_ids[static_cast<size_t>(i)])].push_back(i);
    }
  }
  const bool mix_labels = input.alpha > 0.0;
  auto eligible_count = [&](int f) { return static_cast<int32_t>(eligible[static_cast<size_t>(f)].size()); };
  auto needs_teacher = [&](int f) {
    return (mix_labels && eligible_count(f) > 0) || !extras[static_cast<size_t>(f)].empty();
  };
  // Check every split before the first fit.
  for (int a = 0; a < nfold; ++a) {
    for (int b = a; b < nfold; ++b) {
      if (!(needs_teacher(a) || needs_teacher(b)) || (b == a && !input.train_final_student)) continue;
      const int32_t held_out = eligible_count(a) + (b != a ? eligible_count(b) : 0);
      if (num_eligible - held_out < teacher.min_rows) {
        if (b == a) {
          Log::Fatal("Cross-fitted teacher: without fold %d only %d rows with training-only features are left, but the "
                     "teacher needs %" PRId64 " (twice min_data_in_leaf)", a, num_eligible - held_out, teacher.min_rows);
        }
        Log::Fatal("Cross-fitted teacher: without folds %d and %d only %d rows with training-only features are left, "
                   "but the teacher needs %" PRId64 " (twice min_data_in_leaf)", a, b, num_eligible - held_out,
                   teacher.min_rows);
      }
    }
  }

  Trainer trainer(input, &result);
  const std::vector<DenseMatrixView> teacher_features = {input.x, input.z};
  const std::vector<DenseMatrixView> extra_teacher_features = {input.extra_x, input.extra_z};
  const std::vector<DenseMatrixView> student_features = {input.x};
  const std::vector<DenseMatrixView> extra_student_features = {input.extra_x};

  // Fit a teacher without folds a and b (a == b: without one fold) and pass on its predictions for these folds:
  // on_label(row, prediction) for labeled rows with Z, on_extra(example, prediction) for extra examples.
  auto teach = [&](int a, int b, const std::function<void(int32_t, double)>& on_label,
                   const std::function<void(int32_t, double)>& on_extra) {
    if (!needs_teacher(a) && !needs_teacher(b)) return;
    std::vector<int32_t> training_rows, rows, extra_rows;
    for (int f = 0; f < nfold; ++f) {
      const auto& with_z = eligible[static_cast<size_t>(f)];
      const auto& extra = extras[static_cast<size_t>(f)];
      if (f != a && f != b) {
        training_rows.insert(training_rows.end(), with_z.begin(), with_z.end());
        continue;
      }
      if (mix_labels) rows.insert(rows.end(), with_z.begin(), with_z.end());
      extra_rows.insert(extra_rows.end(), extra.begin(), extra.end());
    }
    std::sort(training_rows.begin(), training_rows.end());
    const BoosterPtr model =
        trainer.Fit(teacher, {RowBlock{teacher_features, &training_rows, input.label, input.weight}}, nullptr,
                    &result.teacher_seconds);
    ++result.num_teacher_fits;
    if (!rows.empty()) {
      const std::vector<double> q = trainer.Predict(teacher, model, teacher_features, rows);
      for (size_t i = 0; i < rows.size(); ++i) on_label(rows[i], q[i]);
    }
    if (!extra_rows.empty()) {
      const std::vector<double> q = trainer.Predict(teacher, model, extra_teacher_features, extra_rows);
      for (size_t i = 0; i < extra_rows.size(); ++i) on_extra(extra_rows[i], q[i]);
    }
  };
  // Labeled rows first, in their order, then the extra examples.
  auto fit_student = [&](const std::vector<int32_t>& rows, const float* targets, const std::vector<int32_t>& extra_rows,
                         const float* extra_targets) {
    std::vector<RowBlock> blocks = {RowBlock{student_features, &rows, targets, input.weight}};
    if (!extra_rows.empty()) {
      blocks.push_back(RowBlock{extra_student_features, &extra_rows, extra_targets, input.extra_weight});
    }
    return trainer.Fit(student, blocks, input.feature_names, &result.student_seconds);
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
  const size_t extra_stride = static_cast<size_t>(num_extra);
  result.outer_extra_targets.assign(static_cast<size_t>(nfold) * extra_stride, std::numeric_limits<float>::quiet_NaN());
  for (int a = 0; a < nfold; ++a) {
    for (int b = a + 1; b < nfold; ++b) {
      teach(a, b,
            [&](int32_t row, double q) {
              const int outer = result.fold_ids[static_cast<size_t>(row)] == a ? b : a;
              result.outer_targets[static_cast<size_t>(outer) * stride + static_cast<size_t>(row)] =
                  CheckedTarget(input.label[row], q, input.alpha, "row", row);
            },
            [&](int32_t row, double q) {
              const int outer = result.extra_fold_ids[static_cast<size_t>(row)] == a ? b : a;
              result.outer_extra_targets[static_cast<size_t>(outer) * extra_stride + static_cast<size_t>(row)] =
                  CheckedTarget(0.0f, q, 1.0, "extra example", row);
            });
    }
  }

  std::vector<BoosterPtr> fold_students;
  result.oof_predictions.assign(stride, std::numeric_limits<double>::quiet_NaN());
  for (int f = 0; f < nfold; ++f) {
    std::vector<int32_t> training_rows, held_out;
    for (int32_t i = 0; i < num_rows; ++i) {
      (result.fold_ids[static_cast<size_t>(i)] == f ? held_out : training_rows).push_back(i);
    }
    std::vector<int32_t> extra_rows;
    for (int32_t i = 0; i < num_extra; ++i) {
      if (result.extra_fold_ids[static_cast<size_t>(i)] != f) extra_rows.push_back(i);
    }
    fold_students.push_back(fit_student(training_rows, result.outer_targets.data() + static_cast<size_t>(f) * stride,
                                        extra_rows,
                                        result.outer_extra_targets.data() + static_cast<size_t>(f) * extra_stride));
    const std::vector<double> p = trainer.Predict(student, fold_students.back(), student_features, held_out);
    for (size_t i = 0; i < held_out.size(); ++i) {
      result.oof_predictions[static_cast<size_t>(held_out[i])] = p[i];
    }
  }

  BoosterPtr final_student;
  if (input.train_final_student) {
    result.final_targets.assign(input.label, input.label + num_rows);
    result.final_extra_targets.assign(extra_stride, std::numeric_limits<float>::quiet_NaN());
    for (int k = 0; k < nfold; ++k) {
      teach(k, k,
            [&](int32_t row, double q) {
              result.final_targets[static_cast<size_t>(row)] = CheckedTarget(input.label[row], q, input.alpha, "row", row);
            },
            [&](int32_t row, double q) {
              result.final_extra_targets[static_cast<size_t>(row)] = CheckedTarget(0.0f, q, 1.0, "extra example", row);
            });
    }
    std::vector<int32_t> all_rows(stride), all_extra(extra_stride);
    std::iota(all_rows.begin(), all_rows.end(), 0);
    std::iota(all_extra.begin(), all_extra.end(), 0);
    final_student = fit_student(all_rows, result.final_targets.data(), all_extra, result.final_extra_targets.data());
  }

  result.fold_students.reserve(fold_students.size());
  for (auto& model : fold_students) {
    result.fold_students.push_back(model.release());
  }
  result.final_student = final_student.release();
  return result;
}

}  // namespace Falcata
