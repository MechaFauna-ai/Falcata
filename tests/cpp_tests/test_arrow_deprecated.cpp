/*!
 * Copyright (c) 2026-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2026-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 *
 * Author: Oliver Borchert
 */

#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#elif defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif

#include <gtest/gtest.h>

#include <Falcata/c_api.h>

#include <string>
#include <vector>

#include "arrow_test_utils.hpp"

using Falcata::ArrowType;
using Falcata::UniqueArrowArray;
using Falcata::UniqueArrowSchema;
using Falcata::arrow_test::MakePrimitiveArray;
using Falcata::arrow_test::MakePrimitiveSchema;
using Falcata::arrow_test::MakeStructArray;
using Falcata::arrow_test::MakeStructSchema;

namespace {

UniqueArrowSchema MakeFloatStructSchema(int n_fields) {
  return MakeStructSchema(std::vector<ArrowType>(static_cast<size_t>(n_fields), ArrowType::FLOAT));
}

UniqueArrowArray MakeFloatArray(const std::vector<float>& values) {
  return MakePrimitiveArray<float>(ArrowType::FLOAT, values);
}

UniqueArrowArray MakeFloatStructArray(const std::vector<std::vector<float>>& columns) {
  return MakeStructArray<float>(
      std::vector<ArrowType>(columns.size(), ArrowType::FLOAT), columns);
}

}  // namespace

TEST(ArrowDeprecatedTest, DatasetCreateFromArrow) {
  auto schema = MakeFloatStructSchema(2);
  std::vector<std::vector<float>> columns = {
      {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f},
      {6.0f, 5.0f, 4.0f, 3.0f, 2.0f, 1.0f}};
  auto array = MakeFloatStructArray(columns);

  // Move ownership of schema and array out of the unique wrappers; the
  // deprecated API takes ownership of both.
  ArrowSchema raw_schema;
  schema.move(&raw_schema);
  std::vector<ArrowArray> raw_chunks(1);
  array.move(&raw_chunks[0]);

  DatasetHandle handle = nullptr;
  int result = FLC_DatasetCreateFromArrow(
      static_cast<int64_t>(raw_chunks.size()), raw_chunks.data(), &raw_schema,
      "max_bin=15", nullptr, &handle);
  ASSERT_EQ(result, 0);
  ASSERT_NE(handle, nullptr);

  int num_data = 0;
  int num_feature = 0;
  ASSERT_EQ(FLC_DatasetGetNumData(handle, &num_data), 0);
  ASSERT_EQ(FLC_DatasetGetNumFeature(handle, &num_feature), 0);
  EXPECT_EQ(num_data, 6);
  EXPECT_EQ(num_feature, 2);

  ASSERT_EQ(FLC_DatasetFree(handle), 0);
}

TEST(ArrowDeprecatedTest, DatasetSetFieldFromArrow) {
  // Create a small dataset from a dense matrix.
  std::vector<double> data = {1.0, 2.0,
                              3.0, 4.0,
                              5.0, 6.0,
                              7.0, 8.0};
  DatasetHandle handle = nullptr;
  ASSERT_EQ(FLC_DatasetCreateFromMat(data.data(), C_API_DTYPE_FLOAT64, 4, 2, 1,
                                      "max_bin=15", nullptr, &handle),
            0);

  // Set the label using the deprecated Arrow API.
  std::vector<float> label_values = {0.0f, 1.0f, 0.0f, 1.0f};
  auto label_schema = MakePrimitiveSchema(ArrowType::FLOAT);
  auto label_array = MakeFloatArray(label_values);

  ArrowSchema raw_schema;
  label_schema.move(&raw_schema);
  std::vector<ArrowArray> raw_chunks(1);
  label_array.move(&raw_chunks[0]);

  ASSERT_EQ(FLC_DatasetSetFieldFromArrow(
                handle, "label", static_cast<int64_t>(raw_chunks.size()),
                raw_chunks.data(), &raw_schema),
            0);

  int out_len = 0;
  const void* out_ptr = nullptr;
  int out_type = 0;
  ASSERT_EQ(FLC_DatasetGetField(handle, "label", &out_len, &out_ptr, &out_type), 0);
  EXPECT_EQ(out_type, C_API_DTYPE_FLOAT32);
  ASSERT_EQ(out_len, static_cast<int>(label_values.size()));
  const float* read = static_cast<const float*>(out_ptr);
  for (size_t i = 0; i < label_values.size(); ++i) {
    EXPECT_FLOAT_EQ(read[i], label_values[i]);
  }

  ASSERT_EQ(FLC_DatasetFree(handle), 0);
}

TEST(ArrowDeprecatedTest, BoosterPredictForArrow) {
  // Train a tiny booster.
  const int nrow = 8;
  const int ncol = 2;
  std::vector<double> data = {1.0, 1.0,
                              2.0, 2.0,
                              3.0, 3.0,
                              4.0, 4.0,
                              5.0, 5.0,
                              6.0, 6.0,
                              7.0, 7.0,
                              8.0, 8.0};
  std::vector<float> labels = {0, 0, 0, 0, 1, 1, 1, 1};

  DatasetHandle dataset = nullptr;
  ASSERT_EQ(FLC_DatasetCreateFromMat(data.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1,
                                      "max_bin=15", nullptr, &dataset),
            0);
  ASSERT_EQ(FLC_DatasetSetField(dataset, "label", labels.data(),
                                 static_cast<int>(labels.size()), C_API_DTYPE_FLOAT32),
            0);

  BoosterHandle booster = nullptr;
  ASSERT_EQ(FLC_BoosterCreate(dataset,
                               "objective=binary metric=auc num_leaves=3 verbose=-1",
                               &booster),
            0);
  for (int i = 0; i < 3; ++i) {
    int finished = 0;
    ASSERT_EQ(FLC_BoosterUpdateOneIter(booster, &finished), 0);
  }

  // Predict using the deprecated Arrow API.
  auto schema = MakeFloatStructSchema(ncol);
  std::vector<std::vector<float>> columns = {
      {1.0f, 4.0f, 8.0f},
      {1.0f, 4.0f, 8.0f}};
  auto array = MakeFloatStructArray(columns);

  ArrowSchema raw_schema;
  schema.move(&raw_schema);
  std::vector<ArrowArray> raw_chunks(1);
  array.move(&raw_chunks[0]);

  const int n_predict_rows = static_cast<int>(columns[0].size());
  std::vector<double> arrow_out(n_predict_rows, 0.0);
  int64_t arrow_written = 0;
  ASSERT_EQ(FLC_BoosterPredictForArrow(
                booster, static_cast<int64_t>(raw_chunks.size()), raw_chunks.data(),
                &raw_schema, C_API_PREDICT_NORMAL, 0, -1, "", &arrow_written,
                arrow_out.data()),
            0);
  ASSERT_EQ(arrow_written, n_predict_rows);

  // Compare against FLC_BoosterPredictForMat with equivalent data.
  std::vector<double> mat_data = {1.0, 1.0,
                                  4.0, 4.0,
                                  8.0, 8.0};
  std::vector<double> mat_out(n_predict_rows, 0.0);
  int64_t mat_written = 0;
  ASSERT_EQ(FLC_BoosterPredictForMat(booster, mat_data.data(), C_API_DTYPE_FLOAT64,
                                      n_predict_rows, ncol, 1, C_API_PREDICT_NORMAL, 0,
                                      -1, "", &mat_written, mat_out.data()),
            0);
  ASSERT_EQ(mat_written, n_predict_rows);
  for (int i = 0; i < n_predict_rows; ++i) {
    EXPECT_DOUBLE_EQ(arrow_out[i], mat_out[i]);
  }

  ASSERT_EQ(FLC_BoosterFree(booster), 0);
  ASSERT_EQ(FLC_DatasetFree(dataset), 0);
}

namespace {

// Chunks that claim 2^30 rows each over a one-row buffer, 3 * 2^30 rows in all: past INT32_MAX,
// which a Dataset or a prediction cannot hold. The count must be rejected before any row is read
// (it used to be cast to int: -2^30 here).
std::vector<ArrowArray> MakeHugeFloatStructChunks(int n_chunks) {
  std::vector<ArrowArray> raw_chunks(n_chunks);
  for (int i = 0; i < n_chunks; ++i) {
    auto array = MakeFloatStructArray({{1.0f}, {2.0f}});
    array->length = int64_t{1} << 30;
    array->children[0]->length = array->length;
    array->children[1]->length = array->length;
    array.move(&raw_chunks[i]);
  }
  return raw_chunks;
}

}  // namespace

TEST(ArrowDeprecatedTest, DatasetCreateFromArrowRejectsRowCountPastInt32) {
  auto schema = MakeFloatStructSchema(2);
  auto raw_chunks = MakeHugeFloatStructChunks(3);
  ArrowSchema raw_schema;
  schema.move(&raw_schema);

  DatasetHandle handle = nullptr;
  EXPECT_NE(FLC_DatasetCreateFromArrow(static_cast<int64_t>(raw_chunks.size()), raw_chunks.data(),
                                       &raw_schema, "max_bin=15 verbose=-1", nullptr, &handle),
            0);
  EXPECT_NE(std::string(FLC_GetLastError()).find("3221225472 rows is outside the supported range"),
            std::string::npos)
      << FLC_GetLastError();
  EXPECT_EQ(handle, nullptr);
}

TEST(ArrowDeprecatedTest, BoosterPredictForArrowRejectsRowCountPastInt32) {
  std::vector<double> data = {1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0};
  std::vector<float> labels = {0, 0, 1, 1};
  DatasetHandle dataset = nullptr;
  ASSERT_EQ(FLC_DatasetCreateFromMat(data.data(), C_API_DTYPE_FLOAT64, 4, 2, 1,
                                     "max_bin=15 min_data_in_bin=1 verbose=-1", nullptr, &dataset),
            0);
  ASSERT_EQ(FLC_DatasetSetField(dataset, "label", labels.data(), 4, C_API_DTYPE_FLOAT32), 0);
  BoosterHandle booster = nullptr;
  ASSERT_EQ(FLC_BoosterCreate(dataset, "objective=binary min_data_in_leaf=1 verbose=-1", &booster), 0);
  int finished = 0;
  ASSERT_EQ(FLC_BoosterUpdateOneIter(booster, &finished), 0);

  auto schema = MakeFloatStructSchema(2);
  auto raw_chunks = MakeHugeFloatStructChunks(3);
  ArrowSchema raw_schema;
  schema.move(&raw_schema);
  std::vector<double> out(4, 0.0);
  int64_t written = 0;
  EXPECT_NE(FLC_BoosterPredictForArrow(booster, static_cast<int64_t>(raw_chunks.size()), raw_chunks.data(),
                                       &raw_schema, C_API_PREDICT_NORMAL, 0, -1, "", &written, out.data()),
            0);
  EXPECT_NE(std::string(FLC_GetLastError()).find("3221225472 rows is outside the supported range"),
            std::string::npos)
      << FLC_GetLastError();
  EXPECT_EQ(written, 0);

  ASSERT_EQ(FLC_BoosterFree(booster), 0);
  ASSERT_EQ(FLC_DatasetFree(dataset), 0);
}

#if defined(_MSC_VER)
#pragma warning(pop)
#elif defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
