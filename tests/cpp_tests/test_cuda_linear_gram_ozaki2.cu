/*!
 * Copyright (c) 2026 MechaFauna-ai. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

#include "../../src/treelearner/cuda/cuda_linear_gram_ozaki2.hpp"

namespace {

using Falcata::CUDALinearGramOzaki2Supported;
using Falcata::CUDALinearGramOzaki2Workspace;
using Falcata::CUDAVector;
using Falcata::LaunchCalcLinearGramOzaki2Leaf;
using Falcata::data_size_t;
using Falcata::score_t;

void ComputeCpuReference(
    const int nf,
    const data_size_t leaf_num,
    const std::vector<data_size_t>& leaf_indices,
    const std::vector<float>& raw_data,
    const data_size_t num_data_stride,
    const std::vector<score_t>& gradients,
    const std::vector<score_t>& hessians,
    const std::vector<int>& feat_cols,
    std::vector<double>* gram_out,
    int* nonzero_out) {
  const int m = nf + 1;
  const int entries = m + m * (m + 1) / 2;
  gram_out->assign(entries, 0.0);
  int valid = 0;
  std::vector<double> x(m, 1.0);
  for (data_size_t r = 0; r < leaf_num; ++r) {
    const data_size_t idx = leaf_indices[r];
    bool bad = false;
    for (int f = 0; f < nf; ++f) {
      const float v = raw_data[static_cast<size_t>(feat_cols[f]) * num_data_stride + idx];
      if (!std::isfinite(v)) {
        bad = true;
        break;
      }
      x[f] = static_cast<double>(v);
    }
    if (bad) continue;
    ++valid;
    const double g = static_cast<double>(static_cast<float>(gradients[idx]));
    const double h = static_cast<double>(static_cast<float>(hessians[idx]));
    for (int f = 0; f < m; ++f) {
      (*gram_out)[f] += x[f] * g;
    }
    int pos = m;
    for (int i = 0; i < m; ++i) {
      const double xh = x[i] * h;
      for (int j = i; j < m; ++j) {
        (*gram_out)[pos++] += xh * x[j];
      }
    }
  }
  *nonzero_out = valid;
}

bool RunOzaki2Case(
    const int nf,
    const data_size_t leaf_num,
    const bool leaf_has_nan,
    const bool const_hess_hint,
    const std::vector<data_size_t>& leaf_indices,
    const std::vector<float>& raw_data,
    const data_size_t num_data_stride,
    const std::vector<score_t>& gradients,
    const std::vector<score_t>& hessians,
    const std::vector<int>& feat_cols,
    CUDALinearGramOzaki2Workspace* ws,
    std::vector<double>* gram_out,
    int* nonzero_out) {
  const int m = nf + 1;
  const int entries = m + m * (m + 1) / 2;
  CUDAVector<data_size_t> d_indices;
  CUDAVector<float> d_raw;
  CUDAVector<score_t> d_g, d_h;
  CUDAVector<int> d_cols, d_nonzero;
  CUDAVector<double> d_gram;
  d_indices.InitFromHostVector(leaf_indices);
  d_raw.InitFromHostVector(raw_data);
  d_g.InitFromHostVector(gradients);
  d_h.InitFromHostVector(hessians);
  d_cols.InitFromHostVector(feat_cols);
  d_gram.Resize(static_cast<size_t>(entries));
  d_nonzero.Resize(1);

  const bool ok = LaunchCalcLinearGramOzaki2Leaf(
      0, nf, leaf_num, leaf_has_nan, const_hess_hint,
      d_indices.RawData(), d_raw.RawData(), num_data_stride,
      d_g.RawData(), d_h.RawData(), d_cols.RawData(),
      d_gram.RawData(), d_nonzero.RawData(), ws);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  if (!ok) return false;
  gram_out->resize(entries);
  EXPECT_EQ(cudaMemcpy(gram_out->data(), d_gram.RawData(),
                       static_cast<size_t>(entries) * sizeof(double), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(cudaMemcpy(nonzero_out, d_nonzero.RawData(), sizeof(int), cudaMemcpyDeviceToHost),
            cudaSuccess);
  return true;
}

double RelativeL2Error(const std::vector<double>& ref, const std::vector<double>& got,
                       const size_t begin, const size_t end) {
  double diff_sq = 0.0;
  double ref_sq = 0.0;
  for (size_t i = begin; i < end; ++i) {
    const double d = ref[i] - got[i];
    diff_sq += d * d;
    ref_sq += ref[i] * ref[i];
  }
  return std::sqrt(diff_sq) / std::max(std::sqrt(ref_sq), 1e-30);
}

}  // namespace

TEST(CUDALinearGramOzaki2, MatchesCpuFP64AcrossShapesAndNonContiguousColumns) {
  if (!CUDALinearGramOzaki2Supported(0)) {
    GTEST_SKIP() << "Requires sm_80+ CUDA device";
  }
  CUDALinearGramOzaki2Workspace ws;
  struct Shape { int nf; data_size_t n; bool const_hess; };
  const std::vector<Shape> shapes = {
      {15, 1537, false},
      {63, 2051, false},
      {64, 4099, true},
      {127, 2500, false},
      {256, 1500, false},  // exact CHECK_LE(nf, 256) boundary -> m = 257!
  };
  for (const auto& sh : shapes) {
    const int total_cols = sh.nf + 5;
    const data_size_t stride = sh.n + 37;
    std::mt19937 rng(1234 + sh.nf + sh.n);
    std::normal_distribution<float> norm_dist(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud_h(0.05f, 0.35f);
    std::uniform_int_distribution<int> exp_dist(-18, 18);

    std::vector<float> raw(static_cast<size_t>(total_cols) * stride);
    for (int c = 0; c < total_cols; ++c) {
      const float scale = std::ldexp(1.0f, exp_dist(rng));
      for (data_size_t r = 0; r < stride; ++r) {
        raw[static_cast<size_t>(c) * stride + r] = norm_dist(rng) * scale;
      }
    }
    std::vector<score_t> g(stride), h(stride);
    for (data_size_t r = 0; r < stride; ++r) {
      g[r] = static_cast<score_t>(norm_dist(rng));
      h[r] = static_cast<score_t>(sh.const_hess ? 2.5f : ud_h(rng));
    }
    std::vector<data_size_t> all_rows(stride);
    std::iota(all_rows.begin(), all_rows.end(), 0);
    std::shuffle(all_rows.begin(), all_rows.end(), rng);
    std::vector<data_size_t> leaf_indices(all_rows.begin(), all_rows.begin() + sh.n);

    std::vector<int> all_cols(total_cols);
    std::iota(all_cols.begin(), all_cols.end(), 0);
    std::shuffle(all_cols.begin(), all_cols.end(), rng);
    std::vector<int> feat_cols(all_cols.begin(), all_cols.begin() + sh.nf);

    std::vector<double> ref_gram, got_gram, got_gram_repeat;
    int ref_nz = -1, got_nz = -1, got_nz_repeat = -1;
    ComputeCpuReference(sh.nf, sh.n, leaf_indices, raw, stride, g, h, feat_cols, &ref_gram, &ref_nz);
    ASSERT_TRUE(RunOzaki2Case(sh.nf, sh.n, false, sh.const_hess, leaf_indices, raw, stride, g, h,
                              feat_cols, &ws, &got_gram, &got_nz));
    ASSERT_TRUE(RunOzaki2Case(sh.nf, sh.n, false, sh.const_hess, leaf_indices, raw, stride, g, h,
                              feat_cols, &ws, &got_gram_repeat, &got_nz_repeat));
    EXPECT_EQ(got_nz, ref_nz);
    EXPECT_EQ(got_nz_repeat, got_nz);
    // Bit-identical determinism across repeated calls
    EXPECT_EQ(got_gram, got_gram_repeat);
    const int m = sh.nf + 1;
    EXPECT_LT(RelativeL2Error(ref_gram, got_gram, 0, m), 1e-13);
    EXPECT_LT(RelativeL2Error(ref_gram, got_gram, m, ref_gram.size()), 1e-13);
    // Also verify per-entry diagonal accuracy (catches per-column scaling bugs hidden by aggregate L2).
    for (int i = 0; i < m; ++i) {
      const int diag_idx = m + i * m - (i * (i - 1)) / 2;
      const double denom = std::max(std::fabs(ref_gram[diag_idx]), 1e-30);
      EXPECT_LT(std::fabs(ref_gram[diag_idx] - got_gram[diag_idx]) / denom, 1e-13);
    }
  }
}

TEST(CUDALinearGramOzaki2, DynamicRangeGuardAndZeroHessianOutlierIsolation) {
  if (!CUDALinearGramOzaki2Supported(0)) {
    GTEST_SKIP() << "Requires sm_80+ CUDA device";
  }
  CUDALinearGramOzaki2Workspace ws;
  const int nf = 16;
  const data_size_t n = 1024;
  std::vector<data_size_t> indices(n);
  std::iota(indices.begin(), indices.end(), 0);
  std::vector<int> cols(nf);
  std::iota(cols.begin(), cols.end(), 0);

  // Case 1: Row 0 has x = 2^60, h = 0; Row 1 has x = 1, h = 1; rest 0.
  // Zero-weight row must NOT inflate max_exp_a, so Ozaki II succeeds with exact diagonal == 1.0!
  {
    std::vector<float> raw(static_cast<size_t>(nf) * n, 0.0f);
    std::vector<score_t> g(n, static_cast<score_t>(0.0f));
    std::vector<score_t> h(n, static_cast<score_t>(0.0f));
    raw[0] = std::ldexp(1.0f, 60);
    h[0] = static_cast<score_t>(0.0f);
    raw[1] = 1.0f;
    h[1] = static_cast<score_t>(1.0f);
    g[1] = static_cast<score_t>(3.0f);

    std::vector<double> ref_gram, got_gram;
    int ref_nz = -1, got_nz = -1;
    ComputeCpuReference(nf, n, indices, raw, n, g, h, cols, &ref_gram, &ref_nz);
    ASSERT_TRUE(RunOzaki2Case(nf, n, false, false, indices, raw, n, g, h, cols, &ws, &got_gram, &got_nz));
    EXPECT_EQ(got_nz, ref_nz);
    const int m = nf + 1;
    EXPECT_DOUBLE_EQ(got_gram[m], 1.0);  // (0, 0) diagonal of X^T H X must be exact 1.0
    EXPECT_DOUBLE_EQ(got_gram[0], 3.0);  // X^T g[0] == 3.0
  }

  // Case 2: Active intra-column span exceeds kMaxExpSpanA (29) -> must return false for FP64 fallback.
  {
    std::vector<float> raw(static_cast<size_t>(nf) * n, 0.0f);
    std::vector<score_t> g(n, static_cast<score_t>(1.0f));
    std::vector<score_t> h(n, static_cast<score_t>(1.0f));
    raw[0] = std::ldexp(1.0f, 32);
    raw[1] = 1.0f;

    std::vector<double> got_gram;
    int got_nz = -1;
    EXPECT_FALSE(RunOzaki2Case(nf, n, false, false, indices, raw, n, g, h, cols, &ws, &got_gram, &got_nz));
  }

  // Case 3: Accepted 29-bit hessian span preserves full float32 (2^-23) precision on feature-intercept entry.
  {
    std::vector<float> raw(static_cast<size_t>(nf) * n, 0.0f);
    std::vector<score_t> g(n, static_cast<score_t>(0.0f));
    std::vector<score_t> h(n, static_cast<score_t>(0.0f));
    h[0] = static_cast<score_t>(1.0f);
    raw[0] = 0.0f;
    h[1] = static_cast<score_t>(std::ldexp(1.0f + std::ldexp(1.0f, -23), -29));
    raw[1] = 1.0f;

    std::vector<double> ref_gram, got_gram;
    int ref_nz = -1, got_nz = -1;
    ComputeCpuReference(nf, n, indices, raw, n, g, h, cols, &ref_gram, &ref_nz);
    ASSERT_TRUE(RunOzaki2Case(nf, n, false, false, indices, raw, n, g, h, cols, &ws, &got_gram, &got_nz));
    const int m = nf + 1;
    const int off_diag = m + (m - 1);  // (0, m-1) = feature 0 x intercept
    EXPECT_DOUBLE_EQ(got_gram[off_diag], ref_gram[off_diag]);
  }
}

TEST(CUDALinearGramOzaki2, HandlesNaNMaskingAllNaNAndNonFiniteFallback) {
  if (!CUDALinearGramOzaki2Supported(0)) {
    GTEST_SKIP() << "Requires sm_80+ CUDA device";
  }
  CUDALinearGramOzaki2Workspace ws;
  const int nf = 20;
  const data_size_t n = 1200;
  std::mt19937 rng(777);
  std::normal_distribution<float> norm_dist(0.0f, 1.0f);
  std::uniform_real_distribution<float> ud_h(0.1f, 0.5f);
  std::vector<float> raw(static_cast<size_t>(nf) * n);
  for (auto& v : raw) v = norm_dist(rng);
  std::vector<score_t> g(n), h(n);
  for (data_size_t r = 0; r < n; ++r) {
    g[r] = static_cast<score_t>(norm_dist(rng));
    h[r] = static_cast<score_t>(ud_h(rng));
  }
  std::vector<data_size_t> indices(n);
  std::iota(indices.begin(), indices.end(), 0);
  std::vector<int> cols(nf);
  std::iota(cols.begin(), cols.end(), 0);

  // Poison 15% of rows with NaN in X (and even Inf/NaN in g/h on those skipped rows!).
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  const float pinf = std::numeric_limits<float>::infinity();
  for (data_size_t r = 0; r < n; r += 7) {
    raw[static_cast<size_t>(r % nf) * n + r] = qnan;
    g[r] = static_cast<score_t>(qnan);
    h[r] = static_cast<score_t>(pinf);
  }
  std::vector<double> ref_gram, got_gram;
  int ref_nz = -1, got_nz = -1;
  ComputeCpuReference(nf, n, indices, raw, n, g, h, cols, &ref_gram, &ref_nz);
  ASSERT_TRUE(RunOzaki2Case(nf, n, true, false, indices, raw, n, g, h, cols, &ws, &got_gram, &got_nz));
  EXPECT_EQ(got_nz, ref_nz);
  EXPECT_LT(RelativeL2Error(ref_gram, got_gram, 0, ref_gram.size()), 1e-13);

  // Non-finite x (Inf) is masked like NaN when has_nan=true (matching CPU !isfinite),
  // and triggers clean fallback (return false) when has_nan=false.
  raw[static_cast<size_t>(3) * n + 1] = pinf;
  ComputeCpuReference(nf, n, indices, raw, n, g, h, cols, &ref_gram, &ref_nz);
  ASSERT_TRUE(RunOzaki2Case(nf, n, true, false, indices, raw, n, g, h, cols, &ws, &got_gram, &got_nz));
  EXPECT_EQ(got_nz, ref_nz);
  EXPECT_LT(RelativeL2Error(ref_gram, got_gram, 0, ref_gram.size()), 1e-13);
  EXPECT_FALSE(RunOzaki2Case(nf, n, false, false, indices, raw, n, g, h, cols, &ws, &got_gram, &got_nz));

  // Restore finite x, poison g on a complete row -> must return false.
  raw[static_cast<size_t>(3) * n + 1] = 1.0f;
  g[1] = static_cast<score_t>(qnan);
  EXPECT_FALSE(RunOzaki2Case(nf, n, true, false, indices, raw, n, g, h, cols, &ws, &got_gram, &got_nz));

  // All-NaN leaf must succeed with nonzero == 0 and all-zero gram.
  g[1] = static_cast<score_t>(1.0f);
  for (data_size_t r = 0; r < n; ++r) raw[r] = qnan;
  ASSERT_TRUE(RunOzaki2Case(nf, n, true, false, indices, raw, n, g, h, cols, &ws, &got_gram, &got_nz));
  EXPECT_EQ(got_nz, 0);
  for (double v : got_gram) EXPECT_EQ(v, 0.0);
}

TEST(CUDALinearGramOzaki2, HandlesExtremeExponentsConstHessFallbackZeroHessAndMultiSlab) {
  if (!CUDALinearGramOzaki2Supported(0)) {
    GTEST_SKIP() << "Requires sm_80+ CUDA device";
  }
  CUDALinearGramOzaki2Workspace ws;

  // 1. Extreme float32 magnitudes where float(x*h) overflows or underflows, plus varying hessian under const_hess_hint.
  {
    const int nf = 16;
    const data_size_t n = 1024;
    std::mt19937 rng(999);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::vector<float> raw(static_cast<size_t>(nf) * n);
    for (int f = 0; f < nf; ++f) {
      const float scale = (f % 3 == 0) ? 1e25f : ((f % 3 == 1) ? 1e-40f : 1.0f);
      for (data_size_t r = 0; r < n; ++r) {
        raw[static_cast<size_t>(f) * n + r] = ud(rng) * scale;
      }
    }
    std::vector<score_t> g(n), h(n);
    for (data_size_t r = 0; r < n; ++r) {
      g[r] = static_cast<score_t>(ud(rng));
      // Large h so float(1e25f * 1e20f) would overflow float32 if not computed in integer exponents!
      h[r] = static_cast<score_t>((r == 500) ? 2e20f : 1e20f);
    }
    std::vector<data_size_t> indices(n);
    std::iota(indices.begin(), indices.end(), 0);
    std::vector<int> cols(nf);
    std::iota(cols.begin(), cols.end(), 0);

    std::vector<double> ref_gram, got_gram;
    int ref_nz = -1, got_nz = -1;
    ComputeCpuReference(nf, n, indices, raw, n, g, h, cols, &ref_gram, &ref_nz);
    // Pass const_hess_hint=true even though row 500 differs -> must detect hess_varies and re-run accurately!
    ASSERT_TRUE(RunOzaki2Case(nf, n, false, true, indices, raw, n, g, h, cols, &ws, &got_gram, &got_nz));
    EXPECT_EQ(got_nz, ref_nz);
    EXPECT_LT(RelativeL2Error(ref_gram, got_gram, 0, nf + 1), 1e-13);
    EXPECT_LT(RelativeL2Error(ref_gram, got_gram, nf + 1, ref_gram.size()), 1e-13);

    // Zero constant hessian -> X^T H X == 0, X^T g preserved.
    std::fill(h.begin(), h.end(), static_cast<score_t>(0.0f));
    ComputeCpuReference(nf, n, indices, raw, n, g, h, cols, &ref_gram, &ref_nz);
    ASSERT_TRUE(RunOzaki2Case(nf, n, false, true, indices, raw, n, g, h, cols, &ws, &got_gram, &got_nz));
    EXPECT_LT(RelativeL2Error(ref_gram, got_gram, 0, nf + 1), 1e-13);
    for (size_t i = nf + 1; i < got_gram.size(); ++i) EXPECT_EQ(got_gram[i], 0.0);
  }

  // 2. Multi-slab crossing K_max = 151,647 (triggers s = 17 moduli + 3 slabs with non-multiple-of-64 tail).
  {
    const int nf = 17;
    const data_size_t n = 160003;
    std::mt19937 rng(2026);
    std::normal_distribution<float> norm_dist(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud_h(0.05f, 0.25f);
    std::vector<float> raw(static_cast<size_t>(nf) * n);
    for (auto& v : raw) v = norm_dist(rng);
    std::vector<score_t> g(n), h(n);
    for (data_size_t r = 0; r < n; ++r) {
      g[r] = static_cast<score_t>(norm_dist(rng));
      h[r] = static_cast<score_t>(ud_h(rng));
    }
    std::vector<data_size_t> indices(n);
    std::iota(indices.begin(), indices.end(), 0);
    std::vector<int> cols(nf);
    std::iota(cols.begin(), cols.end(), 0);

    std::vector<double> ref_gram, got_gram;
    int ref_nz = -1, got_nz = -1;
    ComputeCpuReference(nf, n, indices, raw, n, g, h, cols, &ref_gram, &ref_nz);
    ASSERT_TRUE(RunOzaki2Case(nf, n, false, false, indices, raw, n, g, h, cols, &ws, &got_gram, &got_nz));
    EXPECT_EQ(got_nz, ref_nz);
    EXPECT_LT(RelativeL2Error(ref_gram, got_gram, 0, nf + 1), 1e-13);
    EXPECT_LT(RelativeL2Error(ref_gram, got_gram, nf + 1, ref_gram.size()), 1e-13);
  }
}
