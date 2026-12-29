/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifdef USE_CUDA

#include <gtest/gtest.h>

#include <Falcata/c_api.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

namespace {

bool HasUsableCudaDevice() {
  int usable = 0;
  if (FLC_HasCUDAPredictor(&usable) != 0 || usable == 0) {
    return false;
  }
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

void ExpectBitIdentical(const std::vector<double>& actual, const std::vector<double>& expected) {
  ASSERT_EQ(actual.size(), expected.size());
  for (size_t i = 0; i < actual.size(); ++i) {
    uint64_t a_bits = 0, b_bits = 0;
    std::memcpy(&a_bits, &actual[i], sizeof(double));
    std::memcpy(&b_bits, &expected[i], sizeof(double));
    EXPECT_EQ(a_bits, b_bits) << "mismatch at index " << i << " actual=" << actual[i] << " expected=" << expected[i];
  }
}

BoosterHandle TrainWithOptionalOblique(const std::vector<double>& x_raw, int32_t nrow, int32_t ncol,
                                       const std::vector<float>& y, const char* params, int rounds, int32_t n_proj) {
  std::vector<double> x_aug;
  std::vector<int64_t> proj_offsets;
  std::vector<int32_t> proj_cols;
  std::vector<double> proj_weights;
  std::vector<double> center(static_cast<size_t>(ncol), 0.0);
  std::vector<double> scale(static_cast<size_t>(ncol), 1.0);
  int32_t train_cols = ncol;

  if (n_proj > 0) {
    std::mt19937 rng(99);
    std::uniform_real_distribution<double> wdist(-1.0, 1.0);
    std::uniform_int_distribution<int32_t> cdist(0, ncol - 1);
    proj_offsets.push_back(0);
    for (int32_t p = 0; p < n_proj; ++p) {
      for (int k = 0; k < 3; ++k) {
        proj_cols.push_back(cdist(rng));
        proj_weights.push_back(wdist(rng));
      }
      proj_offsets.push_back(static_cast<int64_t>(proj_cols.size()));
    }
    train_cols = ncol + n_proj;
    x_aug.assign(static_cast<size_t>(nrow) * static_cast<size_t>(train_cols), 0.0);
    for (int32_t r = 0; r < nrow; ++r) {
      for (int32_t c = 0; c < ncol; ++c) {
        x_aug[static_cast<size_t>(r) * train_cols + c] = x_raw[static_cast<size_t>(r) * ncol + c];
      }
      for (int32_t p = 0; p < n_proj; ++p) {
        double acc = 0.0;
        for (int64_t t = proj_offsets[p]; t < proj_offsets[p + 1]; ++t) {
          const int32_t col = proj_cols[static_cast<size_t>(t)];
          acc += proj_weights[static_cast<size_t>(t)] * x_raw[static_cast<size_t>(r) * ncol + col];
        }
        x_aug[static_cast<size_t>(r) * train_cols + ncol + p] = acc;
      }
    }
  } else {
    x_aug = x_raw;
  }

  DatasetHandle ds = nullptr;
  EXPECT_EQ(0, FLC_DatasetCreateFromMat(x_aug.data(), C_API_DTYPE_FLOAT64, nrow, train_cols, 1, params, nullptr, &ds))
      << FLC_GetLastError();
  EXPECT_EQ(0, FLC_DatasetSetField(ds, "label", y.data(), nrow, C_API_DTYPE_FLOAT32)) << FLC_GetLastError();
  BoosterHandle booster = nullptr;
  EXPECT_EQ(0, FLC_BoosterCreate(ds, params, &booster)) << FLC_GetLastError();
  for (int i = 0; i < rounds; ++i) {
    int finished = 0;
    EXPECT_EQ(0, FLC_BoosterUpdateOneIter(booster, &finished)) << FLC_GetLastError();
  }
  FLC_DatasetFree(ds);
  if (n_proj > 0) {
    EXPECT_EQ(0, FLC_BoosterSetObliquePool(booster, ncol, n_proj, proj_offsets.data(), proj_cols.data(),
                                           proj_weights.data(), center.data(), scale.data()))
        << FLC_GetLastError();
  }
  return booster;
}

std::vector<double> CpuFoldedContrib(BoosterHandle booster, const std::vector<double>& x, int32_t nrow, int32_t ncol,
                                     int start_iter, int num_iter, const int32_t* column_sources,
                                     int32_t num_source_columns) {
  int64_t raw_len = 0;
  EXPECT_EQ(0, FLC_BoosterCalcNumPredict(booster, nrow, C_API_PREDICT_CONTRIB, start_iter, num_iter, &raw_len))
      << FLC_GetLastError();
  std::vector<double> raw(static_cast<size_t>(raw_len));
  int64_t wrote = 0;
  EXPECT_EQ(0, FLC_BoosterPredictForMat(booster, x.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1, C_API_PREDICT_CONTRIB,
                                        start_iter, num_iter, "", &wrote, raw.data()))
      << FLC_GetLastError();
  EXPECT_EQ(wrote, raw_len);
  int64_t out_len = 0;
  EXPECT_EQ(0, FLC_BoosterContribToInput(booster, raw.data(), raw_len, nrow, start_iter, num_iter, column_sources,
                                         num_source_columns, 0, &out_len, nullptr))
      << FLC_GetLastError();
  std::vector<double> folded(static_cast<size_t>(out_len));
  EXPECT_EQ(0, FLC_BoosterContribToInput(booster, raw.data(), raw_len, nrow, start_iter, num_iter, column_sources,
                                         num_source_columns, out_len, &out_len, folded.data()))
      << FLC_GetLastError();
  return folded;
}

TEST(CUDAShapFold, DenseDeviceSparseAndCustomSourcesMatchCPUBitExact) {
  if (!HasUsableCudaDevice()) {
    GTEST_SKIP() << "No CUDA device available";
  }
  constexpr int32_t kN = 160;
  constexpr int32_t kCol = 8;
  std::mt19937 rng(42);
  std::normal_distribution<double> dist(0.0, 1.0);
  std::vector<double> x(static_cast<size_t>(kN) * kCol);
  std::vector<float> y_reg(kN), y_mc(kN);
  for (int32_t r = 0; r < kN; ++r) {
    for (int32_t c = 0; c < kCol; ++c) {
      x[static_cast<size_t>(r) * kCol + c] = dist(rng);
    }
    const double s = x[r * kCol + 0] * x[r * kCol + 1] - 0.5 * x[r * kCol + 2];
    y_reg[r] = static_cast<float>(s);
    y_mc[r] = static_cast<float>(s < -0.4 ? 0 : (s > 0.4 ? 2 : 1));
  }

  // 1) Plain regression + ObliquePool (32 projections -> 40 internal features folding to 8)
  BoosterHandle reg_ob = TrainWithOptionalOblique(
      x, kN, kCol, y_reg, "objective=regression device_type=cpu num_leaves=15 min_data_in_leaf=5 verbosity=-1", 6, 32);
  // 2) Multiclass RF + ObliquePool (checks RF averaging scale + C=3)
  BoosterHandle mc_rf = TrainWithOptionalOblique(
      x, kN, kCol, y_mc,
      "objective=multiclass num_class=3 boosting=rf bagging_freq=1 bagging_fraction=0.7 feature_fraction=0.8 "
      "device_type=cpu num_leaves=12 min_data_in_leaf=5 verbosity=-1",
      5, 24);
  // 3) Plain RF without pools (identity fold + RF scale)
  BoosterHandle reg_rf = TrainWithOptionalOblique(
      x, kN, kCol, y_reg,
      "objective=regression boosting=rf bagging_freq=1 bagging_fraction=0.7 device_type=cpu num_leaves=12 "
      "min_data_in_leaf=5 verbosity=-1",
      5, 0);

  // Custom column_sources: map 8 input cols onto 4 source cols (including mixed pairs)
  const int32_t sources[16] = {0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 0, 3};

  // Build Fortran-order copy of x
  std::vector<double> x_col_major(x.size());
  for (int32_t r = 0; r < kN; ++r) {
    for (int32_t c = 0; c < kCol; ++c) {
      x_col_major[static_cast<size_t>(c) * kN + r] = x[static_cast<size_t>(r) * kCol + c];
    }
  }

  // Build CSR & CSC copies of x
  std::vector<int64_t> csr_indptr(kN + 1, 0);
  std::vector<int32_t> csr_indices;
  std::vector<double> csr_data;
  for (int32_t r = 0; r < kN; ++r) {
    for (int32_t c = 0; c < kCol; ++c) {
      csr_indices.push_back(c);
      csr_data.push_back(x[static_cast<size_t>(r) * kCol + c]);
    }
    csr_indptr[r + 1] = static_cast<int64_t>(csr_indices.size());
  }
  std::vector<int64_t> csc_colptr(kCol + 1, 0);
  std::vector<int32_t> csc_indices;
  std::vector<double> csc_data;
  for (int32_t c = 0; c < kCol; ++c) {
    for (int32_t r = 0; r < kN; ++r) {
      csc_indices.push_back(r);
      csc_data.push_back(x[static_cast<size_t>(r) * kCol + c]);
    }
    csc_colptr[c + 1] = static_cast<int64_t>(csc_indices.size());
  }

  // Allocate device input copy once
  double* d_x = nullptr;
  ASSERT_EQ(cudaSuccess, cudaMalloc(&d_x, x.size() * sizeof(double)));
  ASSERT_EQ(cudaSuccess, cudaMemcpy(d_x, x.data(), x.size() * sizeof(double), cudaMemcpyHostToDevice));

  auto check_booster = [&](BoosterHandle b, int start_iter, int num_iter, const int32_t* src, int32_t n_src) {
    const std::vector<double> cpu = CpuFoldedContrib(b, x, kN, kCol, start_iter, num_iter, src, n_src);

    // Host row-major (deterministic=0 and deterministic=1)
    for (int det : {0, 1}) {
      std::vector<double> gpu(cpu.size());
      int64_t out_len = 0;
      int64_t stats[4] = {};
      ASSERT_EQ(0, FLC_BoosterPredictContribToInputForMatCUDA(
                       b, x.data(), C_API_DTYPE_FLOAT64, kN, kCol, kCol, 1, 0, nullptr, start_iter, num_iter, "",
                       det, src, n_src, 0, &out_len, gpu.data(), stats))
          << FLC_GetLastError();
      ASSERT_EQ(out_len, static_cast<int64_t>(cpu.size()));
      ExpectBitIdentical(gpu, cpu);
    }

    // Host col-major
    {
      std::vector<double> gpu(cpu.size());
      int64_t out_len = 0;
      ASSERT_EQ(0, FLC_BoosterPredictContribToInputForMatCUDA(
                       b, x_col_major.data(), C_API_DTYPE_FLOAT64, kN, kCol, 1, kN, 0, nullptr, start_iter, num_iter,
                       "", 0, src, n_src, 0, &out_len, gpu.data(), nullptr))
          << FLC_GetLastError();
      ASSERT_EQ(out_len, static_cast<int64_t>(cpu.size()));
      ExpectBitIdentical(gpu, cpu);
    }

    // Device input -> host output (data_on_device=1, out_on_device=0)
    {
      std::vector<double> gpu(cpu.size());
      int64_t out_len = 0;
      ASSERT_EQ(0, FLC_BoosterPredictContribToInputForMatCUDA(
                       b, d_x, C_API_DTYPE_FLOAT64, kN, kCol, kCol, 1, 1, nullptr, start_iter, num_iter, "", 0, src,
                       n_src, 0, &out_len, gpu.data(), nullptr))
          << FLC_GetLastError();
      ASSERT_EQ(out_len, static_cast<int64_t>(cpu.size()));
      ExpectBitIdentical(gpu, cpu);
    }

    // Device input -> device output (data_on_device=1, out_on_device=1)
    {
      double* d_out = nullptr;
      ASSERT_EQ(cudaSuccess, cudaMalloc(&d_out, cpu.size() * sizeof(double)));
      int64_t out_len = 0;
      ASSERT_EQ(0, FLC_BoosterPredictContribToInputForMatCUDA(
                       b, d_x, C_API_DTYPE_FLOAT64, kN, kCol, kCol, 1, 1, nullptr, start_iter, num_iter, "", 0, src,
                       n_src, 1, &out_len, d_out, nullptr))
          << FLC_GetLastError();
      ASSERT_EQ(out_len, static_cast<int64_t>(cpu.size()));
      std::vector<double> gpu(cpu.size());
      ASSERT_EQ(cudaSuccess, cudaMemcpy(gpu.data(), d_out, cpu.size() * sizeof(double), cudaMemcpyDeviceToHost));
      cudaFree(d_out);
      ExpectBitIdentical(gpu, cpu);
    }

    // Host input -> device output (data_on_device=0, out_on_device=1)
    {
      double* d_out = nullptr;
      ASSERT_EQ(cudaSuccess, cudaMalloc(&d_out, cpu.size() * sizeof(double)));
      int64_t out_len = 0;
      ASSERT_EQ(0, FLC_BoosterPredictContribToInputForMatCUDA(
                       b, x.data(), C_API_DTYPE_FLOAT64, kN, kCol, kCol, 1, 0, nullptr, start_iter, num_iter, "", 0,
                       src, n_src, 1, &out_len, d_out, nullptr))
          << FLC_GetLastError();
      ASSERT_EQ(out_len, static_cast<int64_t>(cpu.size()));
      std::vector<double> gpu(cpu.size());
      ASSERT_EQ(cudaSuccess, cudaMemcpy(gpu.data(), d_out, cpu.size() * sizeof(double), cudaMemcpyDeviceToHost));
      cudaFree(d_out);
      ExpectBitIdentical(gpu, cpu);
    }

    // Sparse CSR
    {
      std::vector<double> gpu(cpu.size());
      int64_t out_len = 0;
      ASSERT_EQ(0, FLC_BoosterPredictContribToInputForCSRCUDA(
                       b, csr_indptr.data(), C_API_DTYPE_INT64, csr_indices.data(), csr_data.data(),
                       C_API_DTYPE_FLOAT64, static_cast<int64_t>(csr_indptr.size()),
                       static_cast<int64_t>(csr_data.size()), kCol, start_iter, num_iter, "", 0, src, n_src, &out_len,
                       gpu.data(), nullptr))
          << FLC_GetLastError();
      ASSERT_EQ(out_len, static_cast<int64_t>(cpu.size()));
      ExpectBitIdentical(gpu, cpu);
    }

    // Sparse CSC
    {
      std::vector<double> gpu(cpu.size());
      int64_t out_len = 0;
      ASSERT_EQ(0, FLC_BoosterPredictContribToInputForCSCCUDA(
                       b, csc_colptr.data(), C_API_DTYPE_INT64, csc_indices.data(), csc_data.data(),
                       C_API_DTYPE_FLOAT64, static_cast<int64_t>(csc_colptr.size()),
                       static_cast<int64_t>(csc_data.size()), kN, start_iter, num_iter, "", 0, src, n_src, &out_len,
                       gpu.data(), nullptr))
          << FLC_GetLastError();
      ASSERT_EQ(out_len, static_cast<int64_t>(cpu.size()));
      ExpectBitIdentical(gpu, cpu);
    }
  };

  check_booster(reg_ob, 0, -1, nullptr, 0);
  check_booster(reg_ob, 0, -1, sources, 4);
  check_booster(mc_rf, 0, -1, nullptr, 0);
  check_booster(mc_rf, 1, 3, sources, 4);
  check_booster(reg_rf, 0, -1, nullptr, 0);
  check_booster(reg_rf, 1, 3, sources, 4);

  // Hybrid composite with temperature != 1.0 + custom column_sources
  BoosterHandle hyb = nullptr;
  ASSERT_EQ(0, FLC_BoosterCreateCompositeHybrid(
                   kCol, reg_ob, reg_rf, -0.5, 0, 0.0, 0.0, nullptr, nullptr, nullptr, nullptr, nullptr, 0, nullptr, 0,
                   0.0, nullptr, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 1.25, nullptr, 0,
                   2.5, 0, 1, "regression", &hyb))
      << FLC_GetLastError();
  check_booster(hyb, 0, -1, nullptr, 0);
  check_booster(hyb, 0, -1, sources, 4);

  // Error validation: 0-row invalid column_sources, null pointers, negative shapes
  int64_t out_len = 0;
  double dummy = 0.0;
  const int32_t bad_sources[16] = {0, 0, 0, 99, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 0, 3};
  EXPECT_EQ(-1, FLC_BoosterPredictContribToInputForMatCUDA(reg_ob, x.data(), C_API_DTYPE_FLOAT64, 0, kCol, kCol, 1, 0,
                                                           nullptr, 0, -1, "", 0, bad_sources, 4, 0, &out_len, &dummy,
                                                           nullptr));
  EXPECT_EQ(-1, FLC_BoosterPredictContribToInputForMatCUDA(reg_ob, x.data(), C_API_DTYPE_FLOAT64, kN, kCol, kCol, 1, 0,
                                                           nullptr, 0, -1, "", 0, nullptr, 0, 0, &out_len, nullptr,
                                                           nullptr));
  EXPECT_EQ(-1, FLC_BoosterPredictContribToInputForMatCUDA(reg_ob, nullptr, C_API_DTYPE_FLOAT64, kN, kCol, kCol, 1, 0,
                                                           nullptr, 0, -1, "", 0, nullptr, 0, 0, &out_len, &dummy,
                                                           nullptr));
  EXPECT_EQ(-1, FLC_BoosterPredictContribToInputForMatCUDA(reg_ob, x.data(), C_API_DTYPE_FLOAT64, -1, kCol, kCol, 1, 0,
                                                           nullptr, 0, -1, "", 0, nullptr, 0, 0, &out_len, &dummy,
                                                           nullptr));
  // Valid 0-row calls (dense, CSR, CSC) succeed and write out_len == 0
  ASSERT_EQ(0, FLC_BoosterPredictContribToInputForMatCUDA(reg_ob, x.data(), C_API_DTYPE_FLOAT64, 0, kCol, kCol, 1, 0,
                                                          nullptr, 0, -1, "", 0, sources, 4, 0, &out_len, nullptr,
                                                          nullptr))
      << FLC_GetLastError();
  EXPECT_EQ(out_len, 0);
  const int64_t zero_indptr[1] = {0};
  ASSERT_EQ(0, FLC_BoosterPredictContribToInputForCSRCUDA(reg_ob, zero_indptr, C_API_DTYPE_INT64, nullptr, nullptr,
                                                          C_API_DTYPE_FLOAT64, 1, 0, kCol, 0, -1, "", 0, sources, 4,
                                                          &out_len, nullptr, nullptr))
      << FLC_GetLastError();
  EXPECT_EQ(out_len, 0);
  std::vector<int64_t> zero_colptr(static_cast<size_t>(kCol) + 1, 0);
  ASSERT_EQ(0, FLC_BoosterPredictContribToInputForCSCCUDA(reg_ob, zero_colptr.data(), C_API_DTYPE_INT64, nullptr,
                                                          nullptr, C_API_DTYPE_FLOAT64,
                                                          static_cast<int64_t>(zero_colptr.size()), 0, 0, 0, -1, "", 0,
                                                          sources, 4, &out_len, nullptr, nullptr))
      << FLC_GetLastError();
  EXPECT_EQ(out_len, 0);

  // Negative num_source_columns and host pointer with out_on_device=1 are rejected
  EXPECT_EQ(-1, FLC_BoosterPredictContribToInputForMatCUDA(reg_ob, x.data(), C_API_DTYPE_FLOAT64, kN, kCol, kCol, 1, 0,
                                                           nullptr, 0, -1, "", 0, sources, -1, 0, &out_len, &dummy,
                                                           nullptr));
  std::vector<double> host_out(static_cast<size_t>(kN) * (kCol + 1), 0.0);
  EXPECT_EQ(-1, FLC_BoosterPredictContribToInputForMatCUDA(reg_ob, x.data(), C_API_DTYPE_FLOAT64, kN, kCol, kCol, 1, 0,
                                                           nullptr, 0, -1, "", 0, nullptr, 0, 1, &out_len,
                                                           host_out.data(), nullptr));

  // Non-default caller stream dependency for host->device output + float32 + padded device stride
  {
    const std::vector<double> cpu_reg = CpuFoldedContrib(reg_ob, x, kN, kCol, 0, -1, nullptr, 0);
    cudaStream_t user_stream = nullptr;
    ASSERT_EQ(cudaSuccess, cudaStreamCreateWithFlags(&user_stream, cudaStreamNonBlocking));
    double* d_out = nullptr;
    ASSERT_EQ(cudaSuccess, cudaMalloc(&d_out, cpu_reg.size() * sizeof(double)));
    ASSERT_EQ(cudaSuccess, cudaMemsetAsync(d_out, 0x7f, cpu_reg.size() * sizeof(double), user_stream));
    ASSERT_EQ(0, FLC_BoosterPredictContribToInputForMatCUDA(
                     reg_ob, x.data(), C_API_DTYPE_FLOAT64, kN, kCol, kCol, 1, 0, user_stream, 0, -1, "", 0, nullptr, 0,
                     1, &out_len, d_out, nullptr))
        << FLC_GetLastError();
    std::vector<double> gpu_stream_out(cpu_reg.size());
    ASSERT_EQ(cudaSuccess, cudaMemcpy(gpu_stream_out.data(), d_out, cpu_reg.size() * sizeof(double),
                                      cudaMemcpyDeviceToHost));
    ExpectBitIdentical(gpu_stream_out, cpu_reg);
    cudaFree(d_out);
    cudaStreamDestroy(user_stream);

    // Padded device stride (row_stride = kCol + 3) + float32 input
    const int64_t pad_stride = kCol + 3;
    std::vector<float> x_pad_f32(static_cast<size_t>(kN) * static_cast<size_t>(pad_stride), 999.0f);
    std::vector<float> x_f32(static_cast<size_t>(kN) * kCol);
    for (int32_t r = 0; r < kN; ++r) {
      for (int32_t c = 0; c < kCol; ++c) {
        const float v = static_cast<float>(x[static_cast<size_t>(r) * kCol + c]);
        x_f32[static_cast<size_t>(r) * kCol + c] = v;
        x_pad_f32[static_cast<size_t>(r) * static_cast<size_t>(pad_stride) + c] = v;
      }
    }
    int64_t raw_f32_len = 0;
    ASSERT_EQ(0, FLC_BoosterCalcNumPredict(reg_ob, kN, C_API_PREDICT_CONTRIB, 0, -1, &raw_f32_len));
    std::vector<double> raw_f32(static_cast<size_t>(raw_f32_len));
    int64_t wrote_f32 = 0;
    ASSERT_EQ(0, FLC_BoosterPredictForMat(reg_ob, x_f32.data(), C_API_DTYPE_FLOAT32, kN, kCol, 1, C_API_PREDICT_CONTRIB,
                                          0, -1, "", &wrote_f32, raw_f32.data()));
    std::vector<double> cpu_f32(cpu_reg.size());
    ASSERT_EQ(0, FLC_BoosterContribToInput(reg_ob, raw_f32.data(), raw_f32_len, kN, 0, -1, nullptr, 0,
                                           static_cast<int64_t>(cpu_f32.size()), &out_len, cpu_f32.data()));
    float* d_pad_f32 = nullptr;
    ASSERT_EQ(cudaSuccess, cudaMalloc(&d_pad_f32, x_pad_f32.size() * sizeof(float)));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(d_pad_f32, x_pad_f32.data(), x_pad_f32.size() * sizeof(float),
                                      cudaMemcpyHostToDevice));
    std::vector<double> gpu_f32(cpu_f32.size());
    ASSERT_EQ(0, FLC_BoosterPredictContribToInputForMatCUDA(
                     reg_ob, d_pad_f32, C_API_DTYPE_FLOAT32, kN, kCol, pad_stride, 1, 1, nullptr, 0, -1, "", 0, nullptr,
                     0, 0, &out_len, gpu_f32.data(), nullptr))
        << FLC_GetLastError();
    cudaFree(d_pad_f32);
    ExpectBitIdentical(gpu_f32, cpu_f32);
  }

  // Replacing the attached ObliquePool invalidates cached CUDADeviceContribMap
  {
    std::vector<int64_t> new_offsets(33, 0);
    std::vector<int32_t> new_cols;
    std::vector<double> new_weights;
    for (int32_t p = 0; p < 32; ++p) {
      new_cols.push_back(p % kCol);
      new_weights.push_back(1.0);
      new_offsets[static_cast<size_t>(p) + 1] = static_cast<int64_t>(new_cols.size());
    }
    std::vector<double> zero_center(kCol, 0.0), unit_scale(kCol, 1.0);
    ASSERT_EQ(0, FLC_BoosterSetObliquePool(reg_ob, kCol, 32, new_offsets.data(), new_cols.data(), new_weights.data(),
                                           zero_center.data(), unit_scale.data()))
        << FLC_GetLastError();
    const std::vector<double> cpu_after = CpuFoldedContrib(reg_ob, x, kN, kCol, 0, -1, nullptr, 0);
    std::vector<double> gpu_after(cpu_after.size());
    ASSERT_EQ(0, FLC_BoosterPredictContribToInputForMatCUDA(
                     reg_ob, x.data(), C_API_DTYPE_FLOAT64, kN, kCol, kCol, 1, 0, nullptr, 0, -1, "", 0, nullptr, 0, 0,
                     &out_len, gpu_after.data(), nullptr))
        << FLC_GetLastError();
    ExpectBitIdentical(gpu_after, cpu_after);
  }

  cudaFree(d_x);
  FLC_BoosterFree(hyb);
  FLC_BoosterFree(reg_rf);
  FLC_BoosterFree(mc_rf);
  FLC_BoosterFree(reg_ob);
}

}  // namespace

#endif  // USE_CUDA
