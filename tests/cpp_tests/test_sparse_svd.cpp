/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include "../../src/io/sparse_svd.hpp"

namespace {

// The same algorithm written directly on the row-major matrix. OrthonormalizeRowMajor must match its bits.
void ReferenceOrthonormalize(std::vector<double>* mat, int64_t rows, int32_t cols) {
  auto at = [&](int64_t i, int32_t c) -> double& { return (*mat)[static_cast<size_t>(i * cols + c)]; };
  for (int32_t j = 0; j < cols; ++j) {
    for (int pass = 0; pass < 2; ++pass) {
      for (int32_t k = 0; k < j; ++k) {
        double dot = 0.0;
        for (int64_t i = 0; i < rows; ++i) dot += at(i, k) * at(i, j);
        for (int64_t i = 0; i < rows; ++i) at(i, j) -= dot * at(i, k);
      }
    }
    double norm_sq = 0.0;
    for (int64_t i = 0; i < rows; ++i) norm_sq += at(i, j) * at(i, j);
    const bool ok = norm_sq > 1e-24 && std::isfinite(norm_sq);
    const double inv = ok ? 1.0 / std::sqrt(norm_sq) : 0.0;
    for (int64_t i = 0; i < rows; ++i) at(i, j) = ok ? at(i, j) * inv : 0.0;
  }
}

std::vector<double> RandomMatrix(int64_t rows, int32_t cols, uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> normal;
  std::vector<double> m(static_cast<size_t>(rows * cols));
  for (double& v : m) v = normal(rng);
  return m;
}

// Checks the result against the reference bit for bit and returns the squared norm of every column.
std::vector<double> CheckAgainstReference(std::vector<double> m, int64_t rows, int32_t cols) {
  std::vector<double> expected = m;
  ReferenceOrthonormalize(&expected, rows, cols);
  EXPECT_EQ(cols, Falcata::OrthonormalizeRowMajor(&m, rows, cols));
  EXPECT_EQ(expected.size(), m.size());
  EXPECT_EQ(0, std::memcmp(expected.data(), m.data(), m.size() * sizeof(double))) << rows << " x " << cols;
  std::vector<double> norms(static_cast<size_t>(cols), 0.0);
  for (size_t i = 0; i < m.size(); ++i) norms[i % static_cast<size_t>(cols)] += m[i] * m[i];
  return norms;
}

}  // namespace

TEST(SparseSVD, OrthonormalizeMatchesRowMajorLoops) {
  for (int32_t cols : {1, 2, 9, 24, 40}) {
    for (int64_t rows : {1, 7, 40, 1000, 4097}) {
      const std::vector<double> norms = CheckAgainstReference(RandomMatrix(rows, cols, 3), rows, cols);
      if (rows >= 40) {
        for (double n : norms) EXPECT_NEAR(1.0, n, 1e-12);
      }
    }
  }
}

TEST(SparseSVD, OrthonormalizeDegenerateColumns) {
  constexpr int64_t kRows = 500;
  constexpr int32_t kCols = 8;
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  // The value put in row 3 of column 2, next to a duplicate (column 5 = column 1) and a zero column (6).
  for (double bad : {inf, -inf, nan, 1e200}) {
    std::vector<double> m = RandomMatrix(kRows, kCols, 5);
    for (int64_t i = 0; i < kRows; ++i) {
      m[static_cast<size_t>(i * kCols + 5)] = m[static_cast<size_t>(i * kCols + 1)];
      m[static_cast<size_t>(i * kCols + 6)] = 0.0;
    }
    m[3 * kCols + 2] = bad;
    const std::vector<double> norms = CheckAgainstReference(m, kRows, kCols);
    for (int32_t c = 0; c < kCols; ++c) {
      const bool zero = c == 2 || c == 5 || c == 6;
      EXPECT_NEAR(zero ? 0.0 : 1.0, norms[static_cast<size_t>(c)], 1e-12) << "column " << c << ", value " << bad;
    }
  }
  for (double n : CheckAgainstReference(std::vector<double>(kRows * kCols, 0.0), kRows, kCols)) {
    EXPECT_EQ(0.0, n);
  }
}
