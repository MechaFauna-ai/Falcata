/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <gtest/gtest.h>

#include <Falcata/c_api.h>
#include <Falcata/utils/common.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <nanoarrow/nanoarrow.hpp>

namespace {

void ExpectBitIdentical(const std::vector<double>& a, const std::vector<double>& b, const std::string& ctx) {
  ASSERT_EQ(a.size(), b.size()) << ctx;
  if (!a.empty()) {
    ASSERT_EQ(0, std::memcmp(a.data(), b.data(), a.size() * sizeof(double))) << ctx;
  }
}

BoosterHandle TrainTestBooster(int n_train, int n_features, const std::string& objective,
                               int num_class, int num_rounds, bool zero_heavy = false) {
  std::vector<double> X(static_cast<size_t>(n_train) * static_cast<size_t>(n_features), 0.0);
  std::vector<float> y(static_cast<size_t>(n_train), 0.0f);
  for (int i = 0; i < n_train; ++i) {
    for (int j = 0; j < n_features; ++j) {
      double v = std::sin(0.31 * i + 1.17 * j) + 0.25 * std::cos(0.13 * i * (j % 5 + 1));
      if (zero_heavy && j == 0 && (i % 2 == 0)) {
        v = 0.0;
      }
      X[static_cast<size_t>(i) * static_cast<size_t>(n_features) + static_cast<size_t>(j)] = v;
    }
    double score = X[static_cast<size_t>(i) * static_cast<size_t>(n_features)] -
                   0.5 * X[static_cast<size_t>(i) * static_cast<size_t>(n_features) + (n_features > 1 ? 1 : 0)];
    if (objective == "binary") {
      y[static_cast<size_t>(i)] = score > 0.0 ? 1.0f : 0.0f;
    } else if (objective == "multiclass") {
      y[static_cast<size_t>(i)] = static_cast<float>((i + (score > 0.0 ? 1 : 0)) % num_class);
    } else {
      y[static_cast<size_t>(i)] = static_cast<float>(score);
    }
  }
  DatasetHandle ds = nullptr;
  std::string ds_params = "verbosity=-1 min_data_in_bin=1 num_threads=2";
  if (zero_heavy) {
    ds_params += " linear_tree=true";
  }
  EXPECT_EQ(0, FLC_DatasetCreateFromMat(X.data(), C_API_DTYPE_FLOAT64, n_train, n_features, 1,
                                        ds_params.c_str(), nullptr, &ds));
  EXPECT_EQ(0, FLC_DatasetSetField(ds, "label", y.data(), n_train, C_API_DTYPE_FLOAT32));

  std::string params = "device_type=cpu verbosity=-1 num_threads=2 num_leaves=15 min_data_in_leaf=5 "
                       "learning_rate=0.1 seed=42 objective=" + objective;
  if (objective == "multiclass") {
    params += " num_class=" + std::to_string(num_class);
  }
  if (zero_heavy) {
    params += " linear_tree=true";
  }
  BoosterHandle booster = nullptr;
  EXPECT_EQ(0, FLC_BoosterCreate(ds, params.c_str(), &booster));
  for (int it = 0; it < num_rounds; ++it) {
    int finished = 0;
    EXPECT_EQ(0, FLC_BoosterUpdateOneIter(booster, &finished));
  }
  EXPECT_EQ(0, FLC_DatasetFree(ds));
  return booster;
}

template <typename T>
std::vector<T> ToColMajor(const std::vector<T>& row_major, int nrow, int ncol) {
  std::vector<T> col_major(row_major.size());
  for (int r = 0; r < nrow; ++r) {
    for (int c = 0; c < ncol; ++c) {
      col_major[static_cast<size_t>(c) * static_cast<size_t>(nrow) + static_cast<size_t>(r)] =
          row_major[static_cast<size_t>(r) * static_cast<size_t>(ncol) + static_cast<size_t>(c)];
    }
  }
  return col_major;
}

// Encode small exact float values to IEEE-754 binary16 bits for testing C_API_DTYPE_FLOAT16.
uint16_t FloatToHalfBitsSimple(float f) {
  uint32_t bits = 0;
  std::memcpy(&bits, &f, sizeof(bits));
  uint32_t sign = (bits >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((bits >> 23) & 0xffu) - 127 + 15;
  uint32_t mant = bits & 0x007fffffu;
  if ((bits & 0x7fffffffu) == 0) {
    return static_cast<uint16_t>(sign);
  }
  if (((bits >> 23) & 0xffu) == 0xffu) {
    return static_cast<uint16_t>(sign | 0x7c00u | (mant != 0 ? 0x0200u : 0u));
  }
  if (exp <= 0) {
    return static_cast<uint16_t>(sign);
  }
  if (exp >= 31) {
    return static_cast<uint16_t>(sign | 0x7c00u);
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

template <typename T>
void CheckColMajorMatchesRowMajor(BoosterHandle booster, const std::vector<T>& row_major,
                                  int data_type, int nrow, int ncol, int num_out,
                                  int predict_type, const char* param, const std::string& ctx) {
  std::vector<T> col_major = ToColMajor(row_major, nrow, ncol);
  std::vector<double> out_row(static_cast<size_t>(nrow) * static_cast<size_t>(num_out), -1.0);
  std::vector<double> out_col(static_cast<size_t>(nrow) * static_cast<size_t>(num_out), -2.0);
  int64_t len_row = 0, len_col = 0;
  ASSERT_EQ(0, FLC_BoosterPredictForMat(booster, row_major.data(), data_type, nrow, ncol, 1,
                                        predict_type, 0, -1, param, &len_row, out_row.data())) << ctx;
  ASSERT_EQ(0, FLC_BoosterPredictForMat(booster, col_major.data(), data_type, nrow, ncol, 0,
                                        predict_type, 0, -1, param, &len_col, out_col.data())) << ctx;
  ASSERT_EQ(len_row, len_col) << ctx;
  ExpectBitIdentical(out_row, out_col, ctx);
}

nanoarrow::UniqueSchema MakeArrowStructSchema(const std::vector<ArrowType>& types) {
  nanoarrow::UniqueSchema schema;
  ArrowSchemaInit(schema.get());
  EXPECT_EQ(ArrowSchemaSetTypeStruct(schema.get(), static_cast<int64_t>(types.size())), NANOARROW_OK);
  for (size_t i = 0; i < types.size(); ++i) {
    EXPECT_EQ(ArrowSchemaSetType(schema->children[i], types[i]), NANOARROW_OK);
  }
  return schema;
}

nanoarrow::UniqueArray MakeArrowStructChunk(const std::vector<ArrowType>& types,
                                            const std::vector<double>& dense_rows,
                                            int64_t row_start, int64_t chunk_len,
                                            int ncol, int64_t slice_prefix) {
  auto schema = MakeArrowStructSchema(types);
  nanoarrow::UniqueArray arr;
  EXPECT_EQ(ArrowArrayInitFromSchema(arr.get(), schema.get(), nullptr), NANOARROW_OK);
  EXPECT_EQ(ArrowArrayStartAppending(arr.get()), NANOARROW_OK);
  // Prepend dummy prefix rows and slice them off afterwards to exercise non-zero Arrow offsets.
  for (int64_t p = 0; p < slice_prefix; ++p) {
    for (int j = 0; j < ncol; ++j) {
      EXPECT_EQ(ArrowArrayAppendNull(arr->children[j], 1), NANOARROW_OK);
    }
    EXPECT_EQ(ArrowArrayFinishElement(arr.get()), NANOARROW_OK);
  }
  for (int64_t r = 0; r < chunk_len; ++r) {
    for (int j = 0; j < ncol; ++j) {
      double v = dense_rows[static_cast<size_t>(row_start + r) * static_cast<size_t>(ncol) +
                            static_cast<size_t>(j)];
      if (std::isnan(v)) {
        EXPECT_EQ(ArrowArrayAppendNull(arr->children[j], 1), NANOARROW_OK);
      } else if (types[static_cast<size_t>(j)] == NANOARROW_TYPE_BOOL) {
        EXPECT_EQ(ArrowArrayAppendInt(arr->children[j], v != 0.0 ? 1 : 0), NANOARROW_OK);
      } else if (types[static_cast<size_t>(j)] == NANOARROW_TYPE_FLOAT ||
                 types[static_cast<size_t>(j)] == NANOARROW_TYPE_DOUBLE) {
        EXPECT_EQ(ArrowArrayAppendDouble(arr->children[j], v), NANOARROW_OK);
      } else if (types[static_cast<size_t>(j)] == NANOARROW_TYPE_UINT8 ||
                 types[static_cast<size_t>(j)] == NANOARROW_TYPE_UINT32) {
        EXPECT_EQ(ArrowArrayAppendUInt(arr->children[j], static_cast<uint64_t>(v)), NANOARROW_OK);
      } else {
        EXPECT_EQ(ArrowArrayAppendInt(arr->children[j], static_cast<int64_t>(v)), NANOARROW_OK);
      }
    }
    EXPECT_EQ(ArrowArrayFinishElement(arr.get()), NANOARROW_OK);
  }
  EXPECT_EQ(ArrowArrayFinishBuildingDefault(arr.get(), nullptr), NANOARROW_OK);
  if (slice_prefix > 0) {
    arr->offset += slice_prefix;
    arr->length -= slice_prefix;
  }
  return arr;
}

}  // namespace

TEST(PredictColMajorAndArrowBatch, ColMajorBitIdenticalAcrossDtypesAndEdgeCases) {
  struct ModelSpec {
    std::string objective;
    int num_class;
    int n_features;
    bool zero_heavy;
  };
  const std::vector<ModelSpec> specs = {
      {"regression", 1, 11, false},
      {"regression", 1, 11, true},   // linear_tree => needs_zero_threshold_sanitize == true
      {"regression", 1, 64, false},  // multiple of 64 => padded row_stride path
      {"binary", 1, 133, false},     // > 128 features => wide tree-tiled path + remainder cols
      {"multiclass", 3, 19, false},
  };

  for (const auto& spec : specs) {
    BoosterHandle booster =
        TrainTestBooster(240, spec.n_features, spec.objective, spec.num_class, 8, spec.zero_heavy);
    const int num_out = spec.num_class;

    for (const int nrow : {4, 7, 8, 63, 64, 65, 135}) {
      std::vector<double> f64(static_cast<size_t>(nrow) * static_cast<size_t>(spec.n_features));
      std::vector<float> f32(f64.size());
      for (int r = 0; r < nrow; ++r) {
        for (int c = 0; c < spec.n_features; ++c) {
          size_t idx = static_cast<size_t>(r) * static_cast<size_t>(spec.n_features) + static_cast<size_t>(c);
          double v = std::sin(0.23 * r + 0.71 * c);
          if ((r + c) % 29 == 0) v = std::numeric_limits<double>::quiet_NaN();
          else if ((r + c) % 23 == 0) v = -0.0;
          else if ((r + c) % 19 == 0) v = 1e-36;
          else if ((r + c) % 17 == 0) v = -1e-36;
          else if ((r + c) % 13 == 0) v = 1e-35;
          f64[idx] = v;
          f32[idx] = static_cast<float>(v);
        }
      }

      for (const int ptype : {C_API_PREDICT_NORMAL, C_API_PREDICT_RAW_SCORE}) {
        for (const char* param : {"num_threads=1", "num_threads=4"}) {
          std::string tag = spec.objective + "_nf" + std::to_string(spec.n_features) +
                            "_zh" + std::to_string(spec.zero_heavy) + "_n" + std::to_string(nrow) +
                            "_pt" + std::to_string(ptype) + "_" + param;
          CheckColMajorMatchesRowMajor(booster, f64, C_API_DTYPE_FLOAT64, nrow, spec.n_features,
                                       num_out, ptype, param, tag + "_f64");
          CheckColMajorMatchesRowMajor(booster, f32, C_API_DTYPE_FLOAT32, nrow, spec.n_features,
                                       num_out, ptype, param, tag + "_f32");
        }
      }
    }

    // Integer and float16 dtypes + copy_cols < num_feature / ncol > num_feature / ncol == 0
    {
      const int nrow = 71;
      const int nf = spec.n_features;
      std::vector<int8_t> i8(static_cast<size_t>(nrow) * static_cast<size_t>(nf));
      std::vector<uint8_t> u8(i8.size());
      std::vector<int16_t> i16(i8.size());
      std::vector<uint16_t> u16(i8.size());
      std::vector<uint16_t> f16(i8.size());
      for (size_t i = 0; i < i8.size(); ++i) {
        i8[i] = static_cast<int8_t>(static_cast<int>(i % 11) - 5);
        u8[i] = static_cast<uint8_t>(i % 20);
        i16[i] = static_cast<int16_t>(static_cast<int>(i % 21) - 10);
        u16[i] = static_cast<uint16_t>(i % 40);
        float fv = (i % 13 == 0) ? std::numeric_limits<float>::quiet_NaN()
                                 : ((i % 7 == 0) ? -0.0f : static_cast<float>(static_cast<int>(i % 9) - 4) * 0.5f);
        f16[i] = FloatToHalfBitsSimple(fv);
      }
      CheckColMajorMatchesRowMajor(booster, i8, C_API_DTYPE_INT8, nrow, nf, num_out,
                                   C_API_PREDICT_NORMAL, "num_threads=2", "i8");
      CheckColMajorMatchesRowMajor(booster, u8, C_API_DTYPE_UINT8, nrow, nf, num_out,
                                   C_API_PREDICT_NORMAL, "num_threads=2", "u8");
      CheckColMajorMatchesRowMajor(booster, i16, C_API_DTYPE_INT16, nrow, nf, num_out,
                                   C_API_PREDICT_NORMAL, "num_threads=2", "i16");
      CheckColMajorMatchesRowMajor(booster, u16, C_API_DTYPE_UINT16, nrow, nf, num_out,
                                   C_API_PREDICT_NORMAL, "num_threads=2", "u16");
      CheckColMajorMatchesRowMajor(booster, f16, C_API_DTYPE_FLOAT16, nrow, nf, num_out,
                                   C_API_PREDICT_NORMAL, "num_threads=2", "f16");

      // Fewer columns (copy_cols < num_feature) and extra columns (ncol > num_feature)
      for (const int test_cols : {0, 3, nf - 2, nf + 5}) {
        std::vector<double> mat(static_cast<size_t>(nrow) * static_cast<size_t>(test_cols), 0.25);
        for (size_t i = 0; i < mat.size(); ++i) {
          mat[i] = std::sin(0.17 * static_cast<double>(i));
        }
        CheckColMajorMatchesRowMajor(booster, mat, C_API_DTYPE_FLOAT64, nrow, test_cols, num_out,
                                     C_API_PREDICT_NORMAL,
                                     "num_threads=2 predict_disable_shape_check=true",
                                     "cols_" + std::to_string(test_cols));
      }
    }

    ASSERT_EQ(0, FLC_BoosterFree(booster));
  }
}

TEST(PredictColMajorAndArrowBatch, ArrowBatchBitIdenticalAcrossRowCountsAndObjectives) {
  const std::vector<ArrowType> col_types = {
      NANOARROW_TYPE_DOUBLE, NANOARROW_TYPE_FLOAT, NANOARROW_TYPE_INT8,  NANOARROW_TYPE_INT32,
      NANOARROW_TYPE_INT64,  NANOARROW_TYPE_UINT8, NANOARROW_TYPE_UINT32, NANOARROW_TYPE_BOOL,
      NANOARROW_TYPE_DOUBLE, NANOARROW_TYPE_FLOAT,
  };
  const int ncol = static_cast<int>(col_types.size());

  struct ObjSpec {
    std::string objective;
    int num_class;
  };
  const std::vector<ObjSpec> objs = {
      {"regression", 1},
      {"binary", 1},
      {"multiclass", 3},
  };

  for (const auto& obj : objs) {
    BoosterHandle booster = TrainTestBooster(220, ncol, obj.objective, obj.num_class, 8, false);
    const int num_out = obj.num_class;

    for (const int nrow : {1, 3, 4, 63, 64, 65, 259}) {
      std::vector<double> dense(static_cast<size_t>(nrow) * static_cast<size_t>(ncol), 0.0);
      for (int r = 0; r < nrow; ++r) {
        for (int j = 0; j < ncol; ++j) {
          double v = 0.0;
          if ((r * 7 + j * 3) % 19 == 0) {
            v = std::numeric_limits<double>::quiet_NaN();
          } else if (col_types[static_cast<size_t>(j)] == NANOARROW_TYPE_BOOL) {
            v = ((r + j) % 2 == 0) ? 1.0 : 0.0;
          } else if (col_types[static_cast<size_t>(j)] == NANOARROW_TYPE_FLOAT) {
            v = static_cast<double>(static_cast<float>(std::sin(0.19 * r + 0.53 * j)));
          } else if (col_types[static_cast<size_t>(j)] == NANOARROW_TYPE_DOUBLE) {
            v = std::cos(0.29 * r - 0.41 * j);
          } else if (col_types[static_cast<size_t>(j)] == NANOARROW_TYPE_UINT8 ||
                     col_types[static_cast<size_t>(j)] == NANOARROW_TYPE_UINT32) {
            v = static_cast<double>((r + j) % 25);
          } else {
            v = static_cast<double>(((r + j) % 21) - 10);
          }
          dense[static_cast<size_t>(r) * static_cast<size_t>(ncol) + static_cast<size_t>(j)] = v;
        }
      }

      // Split into multiple chunks (including an empty chunk and non-zero slice offsets).
      std::vector<std::pair<int64_t, int64_t>> chunk_spans;
      if (nrow <= 4) {
        chunk_spans.push_back({0, nrow});
      } else {
        int64_t c0 = nrow / 3;
        chunk_spans.push_back({0, 0});
        chunk_spans.push_back({0, c0});
        chunk_spans.push_back({c0, nrow - c0});
      }

      for (const int ptype : {C_API_PREDICT_NORMAL, C_API_PREDICT_RAW_SCORE}) {
        for (const char* param : {"num_threads=1", "num_threads=4",
                                  "num_threads=2 pred_early_stop=true pred_early_stop_freq=3 pred_early_stop_margin=0.5"}) {
          std::vector<nanoarrow::UniqueArray> chunks;
          for (size_t ci = 0; ci < chunk_spans.size(); ++ci) {
            chunks.emplace_back(MakeArrowStructChunk(
                col_types, dense, chunk_spans[ci].first, chunk_spans[ci].second, ncol,
                chunk_spans[ci].second > 0 ? static_cast<int64_t>((ci + 1) * 3) : 0));
          }
          nanoarrow::UniqueArrayStream stream;
          auto schema = MakeArrowStructSchema(col_types);
          nanoarrow::VectorArrayStream(schema.get(), std::move(chunks)).ToArrayStream(stream.get());

          std::vector<double> out_arrow(static_cast<size_t>(nrow) * static_cast<size_t>(num_out), -1.0);
          std::vector<double> out_dense(static_cast<size_t>(nrow) * static_cast<size_t>(num_out), -2.0);
          int64_t len_arrow = 0, len_dense = 0;
          ASSERT_EQ(0, FLC_BoosterPredictForArrowStream(booster, stream.get(), ptype, 0, -1, param,
                                                        &len_arrow, out_arrow.data()));
          ASSERT_EQ(0, FLC_BoosterPredictForMat(booster, dense.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1,
                                                ptype, 0, -1, param, &len_dense, out_dense.data()));
          ASSERT_EQ(len_arrow, len_dense);
          ExpectBitIdentical(out_arrow, out_dense,
                             obj.objective + "_n" + std::to_string(nrow) + "_pt" + std::to_string(ptype));
        }
      }
    }

    ASSERT_EQ(0, FLC_BoosterFree(booster));
  }
}
