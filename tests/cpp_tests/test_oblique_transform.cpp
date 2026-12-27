/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <gtest/gtest.h>

#include <Falcata/c_api.h>
#include <Falcata/utils/common.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

// Scalar reference matching ObliquePool.transform() semantics.
template <typename OutT>
void ReferenceObliqueTransform(const std::vector<double>& orig_vals,
                               int64_t nrow,
                               int32_t ncol,
                               int32_t num_proj,
                               const std::vector<int64_t>& offsets,
                               const std::vector<int32_t>& cols,
                               const std::vector<float>& weights,
                               const std::vector<float>& center,
                               const std::vector<float>& scale,
                               int copy_orig,
                               std::vector<OutT>* out) {
  const int64_t orig_cols = copy_orig ? ncol : 0;
  const int64_t out_cols = orig_cols + num_proj;
  out->assign(static_cast<size_t>(nrow * out_cols), static_cast<OutT>(0));
  for (int64_t i = 0; i < nrow; ++i) {
    if (copy_orig) {
      for (int32_t c = 0; c < ncol; ++c) {
        (*out)[static_cast<size_t>(i * out_cols + c)] =
            static_cast<OutT>(orig_vals[static_cast<size_t>(i * ncol + c)]);
      }
    }
    for (int32_t j = 0; j < num_proj; ++j) {
      float acc = 0.0f;
      for (int64_t t = offsets[j]; t < offsets[j + 1]; ++t) {
        const int32_t col = cols[t];
        float v = static_cast<float>(orig_vals[static_cast<size_t>(i * ncol + col)]);
        if (std::isnan(v)) {
          v = center[col];
        }
        acc += ((v - center[col]) / scale[col]) * weights[t];
      }
      (*out)[static_cast<size_t>(i * out_cols + orig_cols + j)] = static_cast<OutT>(acc);
    }
  }
}

template <typename T>
void ExpectArraysBitEqual(const std::vector<T>& actual, const std::vector<T>& expected) {
  ASSERT_EQ(actual.size(), expected.size());
  for (size_t i = 0; i < actual.size(); ++i) {
    if (std::isnan(expected[i])) {
      EXPECT_TRUE(std::isnan(actual[i])) << "index " << i << " expected NaN, got " << actual[i];
    } else {
      EXPECT_EQ(actual[i], expected[i]) << "mismatch at index " << i;
    }
  }
}

uint16_t FloatToHalfBits(float val) {
  // Simple IEEE 754 binary32 -> binary16 encoder sufficient for normal/zero/inf/NaN test values.
  uint32_t bits = 0;
  std::memcpy(&bits, &val, sizeof(bits));
  const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
  const uint32_t exp = (bits >> 23) & 0xFFu;
  const uint32_t mant = bits & 0x7FFFFFu;
  if (exp == 0xFFu) {
    if (mant == 0) {
      return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | 0x7E00u);
  }
  const int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;
  if (new_exp <= 0) {
    return sign;
  }
  if (new_exp >= 31) {
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  return static_cast<uint16_t>(sign | (static_cast<uint16_t>(new_exp) << 10) | static_cast<uint16_t>(mant >> 13));
}

}  // namespace

TEST(ObliqueTransform, RowMajorFloat32AndFloat64WithSpecialValues) {
  constexpr int64_t kRows = 19;  // non-multiple of 8 to hit block + tail paths
  constexpr int32_t kCols = 6;
  constexpr int32_t kProj = 10;

  std::mt19937 rng(42);
  std::uniform_real_distribution<double> dist(-5.0, 5.0);

  std::vector<double> x_f64(kRows * kCols);
  std::vector<float> x_f32(kRows * kCols);
  for (size_t i = 0; i < x_f64.size(); ++i) {
    x_f64[i] = dist(rng) + 1e-9;  // extra float64 precision bits
    x_f32[i] = static_cast<float>(x_f64[i]);
  }
  // Inject special floating-point values
  x_f64[0 * kCols + 2] = std::numeric_limits<double>::quiet_NaN();
  x_f32[0 * kCols + 2] = std::numeric_limits<float>::quiet_NaN();
  x_f64[1 * kCols + 0] = std::numeric_limits<double>::infinity();
  x_f32[1 * kCols + 0] = std::numeric_limits<float>::infinity();
  x_f64[2 * kCols + 1] = -std::numeric_limits<double>::infinity();
  x_f32[2 * kCols + 1] = -std::numeric_limits<float>::infinity();
  x_f64[9 * kCols + 4] = std::numeric_limits<double>::quiet_NaN();
  x_f32[9 * kCols + 4] = std::numeric_limits<float>::quiet_NaN();

  std::vector<float> center = {0.25f, -0.5f, 1.0f, 0.0f, -1.25f, 0.75f};
  std::vector<float> scale = {1.5f, 2.0f, 0.5f, 1.0f, 3.0f, 0.25f};

  std::vector<int64_t> offsets = {0};
  std::vector<int32_t> cols;
  std::vector<float> weights;
  for (int32_t j = 0; j < kProj; ++j) {
    const int32_t len = (j % 3) + 2;
    for (int32_t t = 0; t < len; ++t) {
      cols.push_back((j + t) % kCols);
      weights.push_back((j == 0 && t == 0) ? 0.0f : static_cast<float>((t + 1) * ((j % 2 == 0) ? 0.3 : -0.4)));
    }
    offsets.push_back(static_cast<int64_t>(cols.size()));
  }

  for (int copy_orig : {0, 1}) {
    // float32 -> float32
    std::vector<double> x_f32_as_f64(x_f32.begin(), x_f32.end());
    std::vector<float> expected_f32;
    ReferenceObliqueTransform(x_f32_as_f64, kRows, kCols, kProj, offsets, cols, weights, center, scale, copy_orig,
                              &expected_f32);
    std::vector<float> actual_f32(expected_f32.size());
    ASSERT_EQ(FLC_ObliqueTransform(x_f32.data(), C_API_DTYPE_FLOAT32, kRows, kCols, kCols, 1, kProj, offsets.data(),
                                   cols.data(), weights.data(), center.data(), scale.data(), copy_orig,
                                   C_API_DTYPE_FLOAT32, actual_f32.data(), 2),
              0)
        << FLC_GetLastError();
    ExpectArraysBitEqual(actual_f32, expected_f32);

    // float64 -> float64 (original columns must preserve full float64 precision!)
    std::vector<double> expected_f64;
    ReferenceObliqueTransform(x_f64, kRows, kCols, kProj, offsets, cols, weights, center, scale, copy_orig,
                              &expected_f64);
    std::vector<double> actual_f64(expected_f64.size());
    ASSERT_EQ(FLC_ObliqueTransform(x_f64.data(), C_API_DTYPE_FLOAT64, kRows, kCols, kCols, 1, kProj, offsets.data(),
                                   cols.data(), weights.data(), center.data(), scale.data(), copy_orig,
                                   C_API_DTYPE_FLOAT64, actual_f64.data(), 2),
              0)
        << FLC_GetLastError();
    ExpectArraysBitEqual(actual_f64, expected_f64);
  }
}

TEST(ObliqueTransform, LayoutsColMajorStridedAndNegativeStrides) {
  constexpr int64_t kRows = 25;
  constexpr int32_t kCols = 5;
  constexpr int32_t kProj = 8;

  std::vector<float> x_c(kRows * kCols);
  std::vector<double> x_ref(kRows * kCols);
  for (int64_t i = 0; i < kRows; ++i) {
    for (int32_t c = 0; c < kCols; ++c) {
      float v = static_cast<float>(i * 0.5 - c * 1.25);
      if (i == 7 && c == 3) {
        v = std::numeric_limits<float>::quiet_NaN();
      }
      x_c[static_cast<size_t>(i * kCols + c)] = v;
      x_ref[static_cast<size_t>(i * kCols + c)] = static_cast<double>(v);
    }
  }
  std::vector<float> center = {1.0f, -1.0f, 0.5f, 0.0f, 2.0f};
  std::vector<float> scale = {2.0f, 0.5f, 1.5f, 1.0f, 4.0f};
  std::vector<int64_t> offsets = {0};
  std::vector<int32_t> cols;
  std::vector<float> weights;
  for (int32_t j = 0; j < kProj; ++j) {
    cols.push_back(j % kCols);
    cols.push_back((j + 2) % kCols);
    weights.push_back(0.75f);
    weights.push_back(-0.25f * static_cast<float>(j + 1));
    offsets.push_back(static_cast<int64_t>(cols.size()));
  }

  std::vector<float> expected;
  ReferenceObliqueTransform(x_ref, kRows, kCols, kProj, offsets, cols, weights, center, scale, 1, &expected);

  // Column-major (F-contiguous)
  std::vector<float> x_f(kRows * kCols);
  for (int64_t i = 0; i < kRows; ++i) {
    for (int32_t c = 0; c < kCols; ++c) {
      x_f[static_cast<size_t>(c * kRows + i)] = x_c[static_cast<size_t>(i * kCols + c)];
    }
  }
  std::vector<float> actual(expected.size());
  ASSERT_EQ(FLC_ObliqueTransform(x_f.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1, kRows, kProj, offsets.data(),
                                 cols.data(), weights.data(), center.data(), scale.data(), 1, C_API_DTYPE_FLOAT32,
                                 actual.data(), 1),
            0);
  ExpectArraysBitEqual(actual, expected);

  // Column-strided (col_stride = 2)
  std::vector<float> x_strided(kRows * kCols * 2, -999.0f);
  for (int64_t i = 0; i < kRows; ++i) {
    for (int32_t c = 0; c < kCols; ++c) {
      x_strided[static_cast<size_t>(i * (kCols * 2) + c * 2)] = x_c[static_cast<size_t>(i * kCols + c)];
    }
  }
  ASSERT_EQ(FLC_ObliqueTransform(x_strided.data(), C_API_DTYPE_FLOAT32, kRows, kCols, kCols * 2, 2, kProj,
                                 offsets.data(), cols.data(), weights.data(), center.data(), scale.data(), 1,
                                 C_API_DTYPE_FLOAT32, actual.data(), 1),
            0);
  ExpectArraysBitEqual(actual, expected);

  // Reversed rows (negative row_stride)
  std::vector<float> x_rev_rows(kRows * kCols);
  for (int64_t i = 0; i < kRows; ++i) {
    for (int32_t c = 0; c < kCols; ++c) {
      x_rev_rows[static_cast<size_t>((kRows - 1 - i) * kCols + c)] = x_c[static_cast<size_t>(i * kCols + c)];
    }
  }
  const float* rev_start = x_rev_rows.data() + (kRows - 1) * kCols;
  ASSERT_EQ(FLC_ObliqueTransform(rev_start, C_API_DTYPE_FLOAT32, kRows, kCols, -kCols, 1, kProj, offsets.data(),
                                 cols.data(), weights.data(), center.data(), scale.data(), 1, C_API_DTYPE_FLOAT32,
                                 actual.data(), 1),
            0);
  ExpectArraysBitEqual(actual, expected);

  // Reversed rows and columns (both strides negative)
  std::vector<float> x_rev_both(kRows * kCols);
  for (int64_t i = 0; i < kRows; ++i) {
    for (int32_t c = 0; c < kCols; ++c) {
      x_rev_both[static_cast<size_t>((kRows - 1 - i) * kCols + (kCols - 1 - c))] =
          x_c[static_cast<size_t>(i * kCols + c)];
    }
  }
  const float* rev_both_start = x_rev_both.data() + (kRows * kCols - 1);
  ASSERT_EQ(FLC_ObliqueTransform(rev_both_start, C_API_DTYPE_FLOAT32, kRows, kCols, -kCols, -1, kProj, offsets.data(),
                                 cols.data(), weights.data(), center.data(), scale.data(), 1, C_API_DTYPE_FLOAT32,
                                 actual.data(), 1),
            0);
  ExpectArraysBitEqual(actual, expected);
}

TEST(ObliqueTransform, DirectPathWhenTotalTermsLessThanColsAndMultiThreadParity) {
  // Large ncol with few projection terms exercises the direct (non-norm-block) path,
  // and nrow=2000 exercises multi-threaded OpenMP partitioning.
  constexpr int64_t kRows = 2000;
  constexpr int32_t kCols = 64;
  constexpr int32_t kProj = 4;  // total_terms = 8 < kCols

  std::mt19937 rng(123);
  std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
  std::vector<float> x(kRows * kCols);
  for (auto& v : x) {
    v = dist(rng);
  }
  x[13 * kCols + 5] = std::numeric_limits<float>::quiet_NaN();

  std::vector<float> center(kCols, 0.2f);
  std::vector<float> scale(kCols, 1.3f);
  std::vector<int64_t> offsets = {0, 2, 4, 6, 8};
  std::vector<int32_t> cols = {0, 5, 10, 20, 30, 40, 50, 63};
  std::vector<float> weights = {0.5f, -0.7f, 0.2f, 0.9f, -0.3f, 0.4f, -0.8f, 0.6f};

  std::vector<float> out_1t(static_cast<size_t>(kRows * (kCols + kProj)));
  std::vector<float> out_4t(static_cast<size_t>(kRows * (kCols + kProj)));
  ASSERT_EQ(FLC_ObliqueTransform(x.data(), C_API_DTYPE_FLOAT32, kRows, kCols, kCols, 1, kProj, offsets.data(),
                                 cols.data(), weights.data(), center.data(), scale.data(), 1, C_API_DTYPE_FLOAT32,
                                 out_1t.data(), 1),
            0);
  ASSERT_EQ(FLC_ObliqueTransform(x.data(), C_API_DTYPE_FLOAT32, kRows, kCols, kCols, 1, kProj, offsets.data(),
                                 cols.data(), weights.data(), center.data(), scale.data(), 1, C_API_DTYPE_FLOAT32,
                                 out_4t.data(), 4),
            0);
  ExpectArraysBitEqual(out_4t, out_1t);

  // Also test norm-block multi-threaded parity (total_terms > kCols) on both C and F layouts.
  std::vector<int64_t> dense_offsets = {0};
  std::vector<int32_t> dense_cols;
  std::vector<float> dense_weights;
  constexpr int32_t kManyProj = 40;  // 120 terms > 64 cols
  for (int32_t j = 0; j < kManyProj; ++j) {
    for (int32_t t = 0; t < 3; ++t) {
      dense_cols.push_back((j * 3 + t) % kCols);
      dense_weights.push_back(0.1f * static_cast<float>(t + 1) - 0.2f);
    }
    dense_offsets.push_back(static_cast<int64_t>(dense_cols.size()));
  }
  std::vector<float> out_dense_1t(static_cast<size_t>(kRows * (kCols + kManyProj)));
  std::vector<float> out_dense_4t(static_cast<size_t>(kRows * (kCols + kManyProj)));
  ASSERT_EQ(FLC_ObliqueTransform(x.data(), C_API_DTYPE_FLOAT32, kRows, kCols, kCols, 1, kManyProj,
                                 dense_offsets.data(), dense_cols.data(), dense_weights.data(), center.data(),
                                 scale.data(), 1, C_API_DTYPE_FLOAT32, out_dense_1t.data(), 1),
            0);
  ASSERT_EQ(FLC_ObliqueTransform(x.data(), C_API_DTYPE_FLOAT32, kRows, kCols, kCols, 1, kManyProj,
                                 dense_offsets.data(), dense_cols.data(), dense_weights.data(), center.data(),
                                 scale.data(), 1, C_API_DTYPE_FLOAT32, out_dense_4t.data(), 4),
            0);
  ExpectArraysBitEqual(out_dense_4t, out_dense_1t);
}

TEST(ObliqueTransform, AllIntegerAndFloat16InputTypes) {
  constexpr int64_t kRows = 10;
  constexpr int32_t kCols = 4;
  constexpr int32_t kProj = 3;
  std::vector<float> center = {1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<float> scale = {2.0f, 1.0f, 0.5f, 4.0f};
  std::vector<int64_t> offsets = {0, 2, 4, 6};
  std::vector<int32_t> cols = {0, 1, 1, 2, 0, 3};
  std::vector<float> weights = {0.5f, -0.5f, 1.0f, 0.25f, -0.75f, 0.5f};

  auto check_typed = [&](auto vec, int dtype_code) {
    std::vector<double> ref_in(vec.size());
    for (size_t i = 0; i < vec.size(); ++i) {
      ref_in[i] = static_cast<double>(vec[i]);
    }
    std::vector<float> expected;
    ReferenceObliqueTransform(ref_in, kRows, kCols, kProj, offsets, cols, weights, center, scale, 1, &expected);
    std::vector<float> actual(expected.size());
    ASSERT_EQ(FLC_ObliqueTransform(vec.data(), dtype_code, kRows, kCols, kCols, 1, kProj, offsets.data(), cols.data(),
                                   weights.data(), center.data(), scale.data(), 1, C_API_DTYPE_FLOAT32, actual.data(),
                                   1),
              0)
        << "dtype=" << dtype_code << " err=" << FLC_GetLastError();
    ExpectArraysBitEqual(actual, expected);
  };

  std::vector<int8_t> v_i8(kRows * kCols);
  std::vector<int16_t> v_i16(kRows * kCols);
  std::vector<int32_t> v_i32(kRows * kCols);
  std::vector<int64_t> v_i64(kRows * kCols);
  std::vector<uint8_t> v_u8(kRows * kCols);
  std::vector<uint16_t> v_u16(kRows * kCols);
  for (size_t i = 0; i < v_i8.size(); ++i) {
    v_i8[i] = static_cast<int8_t>(static_cast<int>(i) - 20);
    v_i16[i] = static_cast<int16_t>(static_cast<int>(i) * 3 - 50);
    v_i32[i] = static_cast<int32_t>(static_cast<int>(i) * 17 - 100);
    v_i64[i] = static_cast<int64_t>(i) * 100 - 500;
    v_u8[i] = static_cast<uint8_t>(i * 2);
    v_u16[i] = static_cast<uint16_t>(i * 5);
  }
  check_typed(v_i8, C_API_DTYPE_INT8);
  check_typed(v_i16, C_API_DTYPE_INT16);
  check_typed(v_i32, C_API_DTYPE_INT32);
  check_typed(v_i64, C_API_DTYPE_INT64);
  check_typed(v_u8, C_API_DTYPE_UINT8);
  check_typed(v_u16, C_API_DTYPE_UINT16);

  // float16 input (including NaN and inf)
  std::vector<uint16_t> v_f16(kRows * kCols);
  std::vector<double> ref_f16(kRows * kCols);
  for (size_t i = 0; i < v_f16.size(); ++i) {
    float val = (i == 3) ? std::numeric_limits<float>::quiet_NaN()
                         : (i == 7 ? std::numeric_limits<float>::infinity() : static_cast<float>(i) * 0.25f - 2.0f);
    v_f16[i] = FloatToHalfBits(val);
    ref_f16[i] = static_cast<double>(Falcata::Common::HalfBitsToFloat(v_f16[i]));
  }
  std::vector<float> expected_f16;
  ReferenceObliqueTransform(ref_f16, kRows, kCols, kProj, offsets, cols, weights, center, scale, 1, &expected_f16);
  std::vector<float> actual_f16(expected_f16.size());
  ASSERT_EQ(FLC_ObliqueTransform(v_f16.data(), C_API_DTYPE_FLOAT16, kRows, kCols, kCols, 1, kProj, offsets.data(),
                                 cols.data(), weights.data(), center.data(), scale.data(), 1, C_API_DTYPE_FLOAT32,
                                 actual_f16.data(), 1),
            0);
  ExpectArraysBitEqual(actual_f16, expected_f16);
}

TEST(ObliqueTransform, EdgeCasesAndValidationErrors) {
  std::vector<float> x = {1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<float> center = {0.0f, 0.0f};
  std::vector<float> scale = {1.0f, 1.0f};
  std::vector<int64_t> offsets = {0, 2};
  std::vector<int32_t> cols = {0, 1};
  std::vector<float> weights = {1.0f, -1.0f};
  std::vector<float> out(6);

  // nrow == 0 with null data/out succeeds when metadata are valid
  EXPECT_EQ(FLC_ObliqueTransform(nullptr, C_API_DTYPE_FLOAT32, 0, 2, 2, 1, 1, offsets.data(), cols.data(),
                                 weights.data(), center.data(), scale.data(), 1, C_API_DTYPE_FLOAT32, nullptr, 0),
            0);

  // num_proj == 0 with copy_orig == 1 copies X
  std::vector<float> out_copy(4, 0.0f);
  EXPECT_EQ(FLC_ObliqueTransform(x.data(), C_API_DTYPE_FLOAT32, 2, 2, 2, 1, 0, nullptr, nullptr, nullptr, nullptr,
                                 nullptr, 1, C_API_DTYPE_FLOAT32, out_copy.data(), 0),
            0);
  EXPECT_EQ(out_copy, x);

  // Projection with 0 terms writes 0.0 (across row-major, col-major, strided, and ncol == 0 with copy_orig == 1)
  std::vector<int64_t> empty_offsets = {0, 0};
  std::vector<float> out_zero(2, 99.0f);
  EXPECT_EQ(FLC_ObliqueTransform(nullptr, C_API_DTYPE_FLOAT32, 2, 2, 2, 1, 1, empty_offsets.data(), nullptr, nullptr,
                                 nullptr, nullptr, 0, C_API_DTYPE_FLOAT32, out_zero.data(), 0),
            0);
  EXPECT_EQ(out_zero[0], 0.0f);
  EXPECT_EQ(out_zero[1], 0.0f);

  out_zero.assign(2, 99.0f);
  EXPECT_EQ(FLC_ObliqueTransform(nullptr, C_API_DTYPE_FLOAT32, 2, 2, 1, 2, 1, empty_offsets.data(), nullptr, nullptr,
                                 nullptr, nullptr, 0, C_API_DTYPE_FLOAT32, out_zero.data(), 0),
            0);
  EXPECT_EQ(out_zero[0], 0.0f);
  EXPECT_EQ(out_zero[1], 0.0f);

  out_zero.assign(2, 99.0f);
  EXPECT_EQ(FLC_ObliqueTransform(nullptr, C_API_DTYPE_FLOAT32, 2, 2, 4, 2, 1, empty_offsets.data(), nullptr, nullptr,
                                 nullptr, nullptr, 0, C_API_DTYPE_FLOAT32, out_zero.data(), 0),
            0);
  EXPECT_EQ(out_zero[0], 0.0f);
  EXPECT_EQ(out_zero[1], 0.0f);

  out_zero.assign(2, 99.0f);
  EXPECT_EQ(FLC_ObliqueTransform(nullptr, C_API_DTYPE_FLOAT32, 2, 0, 0, 1, 1, empty_offsets.data(), nullptr, nullptr,
                                 nullptr, nullptr, 1, C_API_DTYPE_FLOAT32, out_zero.data(), 0),
            0);
  EXPECT_EQ(out_zero[0], 0.0f);
  EXPECT_EQ(out_zero[1], 0.0f);

  // Invalid negative dims
  EXPECT_NE(FLC_ObliqueTransform(x.data(), C_API_DTYPE_FLOAT32, -1, 2, 2, 1, 1, offsets.data(), cols.data(),
                                 weights.data(), center.data(), scale.data(), 1, C_API_DTYPE_FLOAT32, out.data(), 0),
            0);
  EXPECT_NE(FLC_ObliqueTransform(x.data(), C_API_DTYPE_FLOAT32, 2, -1, 2, 1, 1, offsets.data(), cols.data(),
                                 weights.data(), center.data(), scale.data(), 1, C_API_DTYPE_FLOAT32, out.data(), 0),
            0);
  EXPECT_NE(FLC_ObliqueTransform(x.data(), C_API_DTYPE_FLOAT32, 2, 2, 2, 1, -1, offsets.data(), cols.data(),
                                 weights.data(), center.data(), scale.data(), 1, C_API_DTYPE_FLOAT32, out.data(), 0),
            0);

  // Invalid copy_orig, data_type, out_dtype
  EXPECT_NE(FLC_ObliqueTransform(x.data(), C_API_DTYPE_FLOAT32, 2, 2, 2, 1, 1, offsets.data(), cols.data(),
                                 weights.data(), center.data(), scale.data(), 2, C_API_DTYPE_FLOAT32, out.data(), 0),
            0);
  EXPECT_NE(FLC_ObliqueTransform(x.data(), 99, 2, 2, 2, 1, 1, offsets.data(), cols.data(), weights.data(),
                                 center.data(), scale.data(), 1, C_API_DTYPE_FLOAT32, out.data(), 0),
            0);
  EXPECT_NE(FLC_ObliqueTransform(x.data(), C_API_DTYPE_FLOAT32, 2, 2, 2, 1, 1, offsets.data(), cols.data(),
                                 weights.data(), center.data(), scale.data(), 1, C_API_DTYPE_INT32, out.data(), 0),
            0);

  // Invalid offsets
  std::vector<int64_t> bad_start = {1, 2};
  EXPECT_NE(FLC_ObliqueTransform(x.data(), C_API_DTYPE_FLOAT32, 2, 2, 2, 1, 1, bad_start.data(), cols.data(),
                                 weights.data(), center.data(), scale.data(), 1, C_API_DTYPE_FLOAT32, out.data(), 0),
            0);
  std::vector<int64_t> non_mono = {0, 2, 1};
  EXPECT_NE(FLC_ObliqueTransform(x.data(), C_API_DTYPE_FLOAT32, 2, 2, 2, 1, 2, non_mono.data(), cols.data(),
                                 weights.data(), center.data(), scale.data(), 1, C_API_DTYPE_FLOAT32, out.data(), 0),
            0);

  // OOB feature index
  std::vector<int32_t> oob_hi = {0, 2};
  EXPECT_NE(FLC_ObliqueTransform(x.data(), C_API_DTYPE_FLOAT32, 2, 2, 2, 1, 1, offsets.data(), oob_hi.data(),
                                 weights.data(), center.data(), scale.data(), 1, C_API_DTYPE_FLOAT32, out.data(), 0),
            0);
  EXPECT_NE(std::string(FLC_GetLastError()).find("projection metadata"), std::string::npos);

  std::vector<int32_t> oob_lo = {-1, 1};
  EXPECT_NE(FLC_ObliqueTransform(x.data(), C_API_DTYPE_FLOAT32, 2, 2, 2, 1, 1, offsets.data(), oob_lo.data(),
                                 weights.data(), center.data(), scale.data(), 1, C_API_DTYPE_FLOAT32, out.data(), 0),
            0);

  // Null buffers when nrow > 0
  EXPECT_NE(FLC_ObliqueTransform(nullptr, C_API_DTYPE_FLOAT32, 2, 2, 2, 1, 1, offsets.data(), cols.data(),
                                 weights.data(), center.data(), scale.data(), 1, C_API_DTYPE_FLOAT32, out.data(), 0),
            0);
  EXPECT_NE(FLC_ObliqueTransform(x.data(), C_API_DTYPE_FLOAT32, 2, 2, 2, 1, 1, offsets.data(), cols.data(),
                                 weights.data(), center.data(), scale.data(), 1, C_API_DTYPE_FLOAT32, nullptr, 0),
            0);
}

TEST(ObliquePoolFit, DeterministicStatsAndProjections) {
  constexpr int64_t kRows = 5;
  constexpr int32_t kCols = 4;
  constexpr int32_t kProj = 12;
  // Col 0: [1, 2, 3, 4, 5] -> med=3.0, q25=2.0, q75=4.0, scale=2.0
  // Col 1: [10, NaN, 20, NaN, 30] -> non-NaN [10,20,30] -> med=20.0, q25=15.0, q75=25.0, scale=10.0
  // Col 2: constant 7.5 -> med=7.5, scale=1.0
  // Col 3: all NaN -> med=0.0, scale=1.0
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  std::vector<float> x = {
      1.0f, 10.0f, 7.5f, qnan,
      2.0f, qnan,  7.5f, qnan,
      3.0f, 20.0f, 7.5f, qnan,
      4.0f, qnan,  7.5f, qnan,
      5.0f, 30.0f, 7.5f, qnan,
  };

  std::vector<double> center1(kCols), scale1(kCols), center2(kCols), scale2(kCols);
  std::vector<int64_t> off1(kProj + 1), off2(kProj + 1);
  int32_t *cols1 = nullptr, *cols2 = nullptr;
  double *w1 = nullptr, *w2 = nullptr;
  int64_t terms1 = 0, terms2 = 0;

  ASSERT_EQ(FLC_ObliquePoolFit(x.data(), C_API_DTYPE_FLOAT32, kRows, kCols, kCols, 1,
                               0, -1, nullptr, kProj, 2.5, 17ULL, 100, 0,
                               center1.data(), scale1.data(), off1.data(),
                               &cols1, &w1, &terms1),
            0);
  ASSERT_EQ(FLC_ObliquePoolFit(x.data(), C_API_DTYPE_FLOAT32, kRows, kCols, kCols, 1,
                               0, -1, nullptr, kProj, 2.5, 17ULL, 100, 1,
                               center2.data(), scale2.data(), off2.data(),
                               &cols2, &w2, &terms2),
            0);

  EXPECT_DOUBLE_EQ(center1[0], 3.0);
  EXPECT_DOUBLE_EQ(scale1[0], 2.0);
  EXPECT_DOUBLE_EQ(center1[1], 20.0);
  EXPECT_DOUBLE_EQ(scale1[1], 10.0);
  EXPECT_DOUBLE_EQ(center1[2], 7.5);
  EXPECT_DOUBLE_EQ(scale1[2], 1.0);
  EXPECT_DOUBLE_EQ(center1[3], 0.0);
  EXPECT_DOUBLE_EQ(scale1[3], 1.0);

  EXPECT_EQ(center1, center2);
  EXPECT_EQ(scale1, scale2);
  EXPECT_EQ(off1, off2);
  ASSERT_EQ(terms1, terms2);
  EXPECT_EQ(off1[0], 0);
  EXPECT_EQ(off1[kProj], terms1);
  for (int32_t j = 0; j < kProj; ++j) {
    const int64_t len = off1[j + 1] - off1[j];
    EXPECT_GE(len, 2);
    EXPECT_LE(len, kCols);
    for (int64_t t = off1[j]; t < off1[j + 1]; ++t) {
      EXPECT_GE(cols1[t], 0);
      EXPECT_LT(cols1[t], kCols);
      EXPECT_GE(w1[t], -1.0);
      EXPECT_LE(w1[t], 1.0);
      if (t > off1[j]) {
        EXPECT_GT(cols1[t], cols1[t - 1]);  // strictly sorted distinct indices
      }
      EXPECT_EQ(cols1[t], cols2[t]);
      EXPECT_EQ(w1[t], w2[t]);
    }
  }
  ASSERT_EQ(FLC_ObliquePoolFitFree(cols1, w1), 0);
  ASSERT_EQ(FLC_ObliquePoolFitFree(cols2, w2), 0);
}

TEST(ObliquePoolFit, EmptyRowsAndValidation) {
  std::vector<double> center(3), scale(3);
  std::vector<int64_t> off(5);
  int32_t* cols = nullptr;
  double* w = nullptr;
  int64_t terms = 0;

  // Empty rows allowed: center=0, scale=1, still draws valid projections
  ASSERT_EQ(FLC_ObliquePoolFit(nullptr, C_API_DTYPE_FLOAT32, 0, 3, 3, 1,
                               0, -1, nullptr, 4, 2.0, 5ULL, 100, 0,
                               center.data(), scale.data(), off.data(),
                               &cols, &w, &terms),
            0);
  for (int i = 0; i < 3; ++i) {
    EXPECT_DOUBLE_EQ(center[i], 0.0);
    EXPECT_DOUBLE_EQ(scale[i], 1.0);
  }
  EXPECT_GE(terms, 8);
  ASSERT_EQ(FLC_ObliquePoolFitFree(cols, w), 0);

  // Invalid args
  EXPECT_NE(FLC_ObliquePoolFit(nullptr, C_API_DTYPE_FLOAT32, 0, 1, 1, 1,
                               0, -1, nullptr, 4, 2.0, 5ULL, 100, 0,
                               center.data(), scale.data(), off.data(),
                               &cols, &w, &terms),
            0);
  EXPECT_NE(FLC_ObliquePoolFit(nullptr, C_API_DTYPE_FLOAT32, 0, 3, 3, 1,
                               0, -1, nullptr, 0, 2.0, 5ULL, 100, 0,
                               center.data(), scale.data(), off.data(),
                               &cols, &w, &terms),
            0);
  EXPECT_NE(FLC_ObliquePoolFit(nullptr, C_API_DTYPE_FLOAT32, 0, 3, 3, 1,
                               0, -1, nullptr, 4, 0.5, 5ULL, 100, 0,
                               center.data(), scale.data(), off.data(),
                               &cols, &w, &terms),
            0);
}

TEST(ObliquePoolFit, SupervisedRidgeObliqueRecoversDirectionAndValidates) {
  constexpr int64_t kRows = 400;
  constexpr int32_t kCols = 6;
  constexpr int32_t kProj = 16;
  std::vector<float> x(static_cast<size_t>(kRows * kCols));
  std::vector<double> y(static_cast<size_t>(kRows));
  for (int64_t r = 0; r < kRows; ++r) {
    const float x0 = std::sin(static_cast<float>(r) * 0.13f);
    const float x1 = std::cos(static_cast<float>(r) * 0.29f);
    x[static_cast<size_t>(r * kCols + 0)] = x0;
    x[static_cast<size_t>(r * kCols + 1)] = x1;
    x[static_cast<size_t>(r * kCols + 2)] = (r % 11 == 0) ? std::numeric_limits<float>::quiet_NaN() : (x0 * 0.1f);
    x[static_cast<size_t>(r * kCols + 3)] = static_cast<float>((r % 7) - 3);
    x[static_cast<size_t>(r * kCols + 4)] = static_cast<float>((r % 5) - 2);
    x[static_cast<size_t>(r * kCols + 5)] = (r % 19 == 0) ? 1e6f : 0.0f;  // extreme outlier clamped in Ridge fit
    y[static_cast<size_t>(r)] = 2.0 * static_cast<double>(x0) - 3.0 * static_cast<double>(x1);
  }

  std::vector<double> c1(kCols), s1(kCols), c2(kCols), s2(kCols);
  std::vector<int64_t> off1(kProj + 1), off2(kProj + 1);
  int32_t *cols1 = nullptr, *cols2 = nullptr;
  double *w1 = nullptr, *w2 = nullptr;
  int64_t t1 = 0, t2 = 0;

  // supervised_fraction=0.0 must match unsupervised FLC_ObliquePoolFit bit-identically.
  ASSERT_EQ(FLC_ObliquePoolFit(x.data(), C_API_DTYPE_FLOAT32, kRows, kCols, kCols, 1,
                               0, -1, nullptr, kProj, 3.0, 42ULL, 1000, 0,
                               c1.data(), s1.data(), off1.data(), &cols1, &w1, &t1),
            0);
  ASSERT_EQ(FLC_ObliquePoolFitSupervised(x.data(), C_API_DTYPE_FLOAT32, kRows, kCols, kCols, 1,
                                         0, -1, nullptr, y.data(), kProj, 3.0, 0.0, 10.0, 42ULL, 1000, 0,
                                         c2.data(), s2.data(), off2.data(), &cols2, &w2, &t2),
            0);
  EXPECT_EQ(c1, c2);
  EXPECT_EQ(s1, s2);
  EXPECT_EQ(off1, off2);
  ASSERT_EQ(t1, t2);
  for (int64_t i = 0; i < t1; ++i) {
    EXPECT_EQ(cols1[i], cols2[i]);
    EXPECT_DOUBLE_EQ(w1[i], w2[i]);
  }
  ASSERT_EQ(FLC_ObliquePoolFitFree(cols1, w1), 0);
  ASSERT_EQ(FLC_ObliquePoolFitFree(cols2, w2), 0);

  // supervised_fraction=0.5 produces unit-L2-norm supervised weights for the first 8 projections.
  ASSERT_EQ(FLC_ObliquePoolFitSupervised(x.data(), C_API_DTYPE_FLOAT32, kRows, kCols, kCols, 1,
                                         0, -1, nullptr, y.data(), kProj, 3.0, 0.5, 5.0, 42ULL, 1000, 2,
                                         c1.data(), s1.data(), off1.data(), &cols1, &w1, &t1),
            0);
  for (int32_t j = 0; j < 8; ++j) {
    double norm_sq = 0.0;
    for (int64_t t = off1[j]; t < off1[j + 1]; ++t) {
      ASSERT_TRUE(std::isfinite(w1[t]));
      norm_sq += w1[t] * w1[t];
    }
    EXPECT_NEAR(std::sqrt(norm_sq), 1.0, 1e-6);
  }
  ASSERT_EQ(FLC_ObliquePoolFitFree(cols1, w1), 0);

  // Validation errors
  EXPECT_NE(FLC_ObliquePoolFitSupervised(x.data(), C_API_DTYPE_FLOAT32, kRows, kCols, kCols, 1,
                                         0, -1, nullptr, y.data(), kProj, 3.0, 1.5, 5.0, 42ULL, 1000, 0,
                                         c1.data(), s1.data(), off1.data(), &cols1, &w1, &t1),
            0);
  EXPECT_NE(FLC_ObliquePoolFitSupervised(x.data(), C_API_DTYPE_FLOAT32, kRows, kCols, kCols, 1,
                                         0, -1, nullptr, y.data(), kProj, 3.0, 0.5, 0.0, 42ULL, 1000, 0,
                                         c1.data(), s1.data(), off1.data(), &cols1, &w1, &t1),
            0);
}

TEST(ObliqueTransform, ComputeMissingSummaryMatchesExpectedBlockCounts) {
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  // 3 rows x 8 cols, 4 blocks -> cols (0,1)=blk0, (2,3)=blk1, (4,5)=blk2, (6,7)=blk3
  std::vector<float> x = {
      qnan, 1.0f, 2.0f, 3.0f, qnan, qnan, 4.0f, 5.0f,  // total=3: [1, 0, 2, 0]
      1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f,  // total=0: [0, 0, 0, 0]
      qnan, qnan, qnan, 1.0f, 2.0f, 3.0f, qnan, qnan,  // total=5: [2, 1, 0, 2]
  };
  std::vector<float> out(3 * 5, -1.0f);
  ASSERT_EQ(FLC_ComputeMissingSummary(x.data(), C_API_DTYPE_FLOAT32, 3, 8, 8, 1, 4, C_API_DTYPE_FLOAT32, out.data(), 2),
            0);
  std::vector<float> expected = {
      3.0f, 1.0f, 0.0f, 2.0f, 0.0f,
      0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
      5.0f, 2.0f, 1.0f, 0.0f, 2.0f,
  };
  EXPECT_EQ(out, expected);
}
