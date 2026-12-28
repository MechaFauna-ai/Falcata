/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_BOOSTING_CROSS_FIT_TEACHER_HPP_
#define FALCATA_SRC_BOOSTING_CROSS_FIT_TEACHER_HPP_

#include <Falcata/c_api.h>

#include <cstdint>
#include <string>
#include <vector>

namespace Falcata {

/*! \brief A dense float32 or float64 matrix owned by the caller. */
struct DenseMatrixView {
  const void* data = nullptr;
  int data_type = C_API_DTYPE_FLOAT32;
  int32_t num_rows = 0;
  int32_t num_cols = 0;
  bool is_row_major = true;
};

/*! \brief Everything the cross-fitted teacher and its students are trained on. */
struct CrossFitTeacherInput {
  DenseMatrixView x;                    // features of the student (and of the teacher)
  DenseMatrixView z;                    // training-only features of the teacher
  const float* label = nullptr;
  const float* weight = nullptr;        // nullable
  const uint8_t* z_available = nullptr;  // nullable: every row has Z
  const int32_t* fold_ids = nullptr;    // nullable: folds are drawn without looking at the labels
  const int64_t* group_ids = nullptr;   // nullable
  const char* const* feature_names = nullptr;  // nullable; names of the student's features
  std::string student_params;
  std::string teacher_params;
  double alpha = 0.0;
  int nfold = 0;  // <= 0: number of folds in fold_ids, or 5
  uint64_t seed = 0;
  bool train_final_student = true;

  // Optional training examples without a label; the teacher provides it.
  DenseMatrixView extra_x;               // no rows: none
  DenseMatrixView extra_z;
  const int32_t* extra_parents = nullptr;  // nullable; [extra rows, num_extra_parents], -1 for unused entries
  int32_t num_extra_parents = 0;
  const int64_t* extra_group_ids = nullptr;  // nullable; each must be a group of the labeled rows
  const float* extra_weight = nullptr;       // nullable
};

struct CrossFitTeacherResult {
  std::vector<int32_t> fold_ids;
  int nfold = 0;
  std::vector<BoosterHandle> fold_students;  // one per fold; owned by the caller after a successful run
  BoosterHandle final_student = nullptr;
  std::vector<double> oof_predictions;       // the student of fold f on the rows of fold f
  std::vector<float> outer_targets;          // [nfold, num_rows]; NaN on the rows of the outer fold itself
  std::vector<float> final_targets;          // [num_rows]; empty without a final student
  std::vector<int32_t> extra_fold_ids;       // [extra rows]
  std::vector<float> outer_extra_targets;    // [nfold, extra rows]; NaN for the examples of the outer fold
  std::vector<float> final_extra_targets;    // [extra rows]; empty without a final student
  double dataset_seconds = 0.0;
  double teacher_seconds = 0.0;
  double student_seconds = 0.0;
  double predict_seconds = 0.0;
  int num_teacher_fits = 0;
};

/*!
 * \brief Check user folds, or build them, for a nested split whose inner folds are the other outer folds.
 *
 * Needs at least three folds, none empty, and with groups no group in two folds.
 */
std::vector<int32_t> ResolveCrossFitFolds(const int32_t* fold_ids, const int64_t* group_ids, int32_t num_rows,
                                          int nfold, uint64_t seed, int* out_nfold);

/*!
 * \brief Fold of every extra example: the one that holds its parent rows and its group.
 *
 * An example whose parents lie in several folds or groups, or whose group is unknown, is refused.
 */
std::vector<int32_t> ResolveExtraFolds(const CrossFitTeacherInput& input, const std::vector<int32_t>& fold_ids);

/*! \brief (1 - alpha) * label + alpha * teacher_prediction, computed in double. */
inline float MixTeacherTarget(float label, double teacher_prediction, double alpha) {
  return static_cast<float>((1.0 - alpha) * static_cast<double>(label) + alpha * teacher_prediction);
}

/*!
 * \brief Train cross-fitted teachers on [X, Z] and students on X.
 *
 * For outer fold F, the target of a row in fold K is mixed with the prediction of a teacher that was fitted without
 * F and without K. That teacher also serves the rows of F when K is the outer fold. The final student has its own
 * teachers, each fitted without one fold only; their predictions never reach the students of the outer folds.
 *
 * Extra examples belong to the fold of their parents. The student of F trains on those of the other folds, with the
 * predictions of the same teachers as labels. They are never validated, predicted or scored.
 */
CrossFitTeacherResult TrainCrossFitTeacher(const CrossFitTeacherInput& input);

}  // namespace Falcata

#endif  // FALCATA_SRC_BOOSTING_CROSS_FIT_TEACHER_HPP_
