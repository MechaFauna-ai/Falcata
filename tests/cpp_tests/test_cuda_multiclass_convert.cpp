/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>
#include <Falcata/config.h>
#include <Falcata/dataset.h>
#include <Falcata/falcata_plan.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "../../src/objective/cuda/cuda_multiclass_objective.hpp"
#include "../../src/treelearner/cuda/cuda_gradient_discretizer.hpp"

namespace {

struct ScopedPlanGuard {
  Falcata::FalcataPlan saved;
  ScopedPlanGuard() : saved(Falcata::FalcataPlan::Get()) {}
  ~ScopedPlanGuard() { Falcata::FalcataPlan::Mutable() = saved; }
};

uint64_t DoubleBits(const double v) {
  uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

uint32_t FloatBits(const float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

// Softmax-converts \p num_rows class-major rows (row r, class k at k * num_rows + r) on the device. Returns false
// when the objective refuses the call.
bool Convert(const Falcata::CUDAMulticlassSoftmax& objective, const int num_rows, std::vector<double>* out) {
  std::vector<double> input(static_cast<size_t>(num_rows) * 3);
  for (int r = 0; r < num_rows; ++r) {
    for (int k = 0; k < 3; ++k) input[static_cast<size_t>(k) * num_rows + r] = 0.001 * r + k;
  }
  double* d_in = nullptr;
  double* d_out = nullptr;
  EXPECT_EQ(cudaMalloc(&d_in, input.size() * sizeof(double)), cudaSuccess);
  EXPECT_EQ(cudaMalloc(&d_out, input.size() * sizeof(double)), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(d_in, input.data(), input.size() * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);
  EXPECT_EQ(cudaMemset(d_out, 0, input.size() * sizeof(double)), cudaSuccess);
  bool converted = true;
  try {
    objective.ConvertOutputCUDA(num_rows, d_in, d_out);
  } catch (const std::exception&) {
    converted = false;
  }
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  out->assign(input.size(), 0.0);
  EXPECT_EQ(cudaMemcpy(out->data(), d_out, input.size() * sizeof(double), cudaMemcpyDeviceToHost), cudaSuccess);
  EXPECT_EQ(cudaFree(d_in), cudaSuccess);
  EXPECT_EQ(cudaFree(d_out), cudaSuccess);
  return converted;
}

// Rows whose three outputs are a softmax (positive, summing to 1).
int CountConvertedRows(const std::vector<double>& out, const int num_rows) {
  int converted = 0;
  for (int r = 0; r < num_rows; ++r) {
    double sum = 0.0;
    bool positive = true;
    for (int k = 0; k < 3; ++k) {
      const double p = out[static_cast<size_t>(k) * num_rows + r];
      sum += p;
      positive = positive && p > 0.0;
    }
    converted += (positive && std::fabs(sum - 1.0) < 1e-9);
  }
  return converted;
}

}  // namespace

// CUDAMulticlassSoftmax::ConvertOutputCUDA sized its grid from the training rows instead of the rows passed in, so a
// call with more rows than the training set returned rows it never converted. Every row must be converted, or the
// call refused (its softmax scratch only holds the training rows).
TEST(CUDAMulticlassSoftmax, ConvertOutputCoversTheRowsPassedIn) {
  const int num_train = 1000;
  Falcata::Config config;
  std::unordered_map<std::string, std::string> params = {{"objective", "multiclass"}, {"num_class", "3"}};
  config.Set(params);
  Falcata::Metadata metadata;
  metadata.Init(num_train, -1, -1);
  std::vector<Falcata::label_t> labels(num_train);
  for (int i = 0; i < num_train; ++i) labels[i] = static_cast<Falcata::label_t>(i % 3);
  metadata.SetLabel(labels.data(), num_train);
  metadata.CreateCUDAMetadata(0);
  Falcata::CUDAMulticlassSoftmax objective(config);
  objective.Init(metadata, num_train);

  std::vector<double> out;
  ASSERT_TRUE(Convert(objective, 300, &out));
  EXPECT_EQ(CountConvertedRows(out, 300), 300);

  const int num_rows = 2 * num_train;
  if (Convert(objective, num_rows, &out)) {
    EXPECT_EQ(CountConvertedRows(out, num_rows), num_rows) << "rows returned without conversion";
  }
}

// Single-pass register ConvertOutputCUDA (K <= 32) must match the 2-pass scratch kernel bit-for-bit across
// every capacity tier (8 / 16 / 32), non-1024-divisible sizes, extreme logits/ties, and both out-of-place
// and in-place (input == output) invocations.
TEST(CUDAMulticlassSoftmax, ConvertOutputRegistersBitIdentical) {
  ScopedPlanGuard plan_guard;
  const int class_counts[] = {3, 7, 8, 9, 16, 17, 32, 33, 50};
  const int row_counts[] = {1, 33, 1023, 1024, 1025, 2500};

  for (const int num_class : class_counts) {
    Falcata::Config config;
    std::unordered_map<std::string, std::string> params = {
        {"objective", "multiclass"}, {"num_class", std::to_string(num_class)}};
    config.Set(params);
    Falcata::Metadata metadata;
    metadata.Init(16, -1, -1);
    std::vector<Falcata::label_t> labels(16);
    for (int i = 0; i < 16; ++i) {
      labels[i] = static_cast<Falcata::label_t>(i % num_class);
    }
    metadata.SetLabel(labels.data(), 16);
    metadata.CreateCUDAMetadata(0);
    Falcata::CUDAMulticlassSoftmax objective(config);
    objective.Init(metadata, 16);

    for (const int num_rows : row_counts) {
      std::mt19937_64 rng(static_cast<uint64_t>(num_class) * 10007ULL + static_cast<uint64_t>(num_rows));
      std::uniform_real_distribution<double> dist(-15.0, 15.0);
      const size_t total = static_cast<size_t>(num_class) * static_cast<size_t>(num_rows);
      std::vector<double> input(total);
      for (int r = 0; r < num_rows; ++r) {
        const int mode = r % 5;
        for (int k = 0; k < num_class; ++k) {
          double v = dist(rng);
          if (mode == 1) {
            v = (k == (r % num_class)) ? 500.0 : -500.0 + 0.1 * k;
          } else if (mode == 2) {
            v = (k == (r % num_class) || k == ((r + 1) % num_class)) ? 120.0 : 120.0 - 0.5 * (k + 1);
          } else if (mode == 3) {
            v = 0.0;
          }
          input[static_cast<size_t>(k) * static_cast<size_t>(num_rows) + static_cast<size_t>(r)] = v;
        }
      }

      double* d_in = nullptr;
      double* d_out_ref = nullptr;
      double* d_out_reg = nullptr;
      double* d_inout = nullptr;
      ASSERT_EQ(cudaMalloc(&d_in, total * sizeof(double)), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&d_out_ref, total * sizeof(double)), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&d_out_reg, total * sizeof(double)), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&d_inout, total * sizeof(double)), cudaSuccess);
      ASSERT_EQ(cudaMemcpy(d_in, input.data(), total * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);
      ASSERT_EQ(cudaMemcpy(d_inout, input.data(), total * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);

      Falcata::FalcataPlan::Mutable().softmax_registers = false;
      objective.ConvertOutputCUDA(num_rows, d_in, d_out_ref);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

      Falcata::FalcataPlan::Mutable().softmax_registers = true;
      objective.ConvertOutputCUDA(num_rows, d_in, d_out_reg);
      objective.ConvertOutputCUDA(num_rows, d_inout, d_inout);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

      std::vector<double> ref(total), reg(total), inplace(total);
      ASSERT_EQ(cudaMemcpy(ref.data(), d_out_ref, total * sizeof(double), cudaMemcpyDeviceToHost), cudaSuccess);
      ASSERT_EQ(cudaMemcpy(reg.data(), d_out_reg, total * sizeof(double), cudaMemcpyDeviceToHost), cudaSuccess);
      ASSERT_EQ(cudaMemcpy(inplace.data(), d_inout, total * sizeof(double), cudaMemcpyDeviceToHost), cudaSuccess);

      ASSERT_EQ(cudaFree(d_in), cudaSuccess);
      ASSERT_EQ(cudaFree(d_out_ref), cudaSuccess);
      ASSERT_EQ(cudaFree(d_out_reg), cudaSuccess);
      ASSERT_EQ(cudaFree(d_inout), cudaSuccess);

      for (size_t i = 0; i < total; ++i) {
        ASSERT_EQ(DoubleBits(reg[i]), DoubleBits(ref[i]))
            << "out-of-place mismatch at num_class=" << num_class << " num_rows=" << num_rows << " i=" << i;
        ASSERT_EQ(DoubleBits(inplace[i]), DoubleBits(ref[i]))
            << "in-place mismatch at num_class=" << num_class << " num_rows=" << num_rows << " i=" << i;
      }
    }
  }
}

// Fused 1024-row chunk min/max in GetGradientsKernel_MulticlassSoftmaxRegistersLean (K <= 32) and
// GetGradientsKernel_MulticlassSoftmaxWideLean (K = 33..256, or K <= 256 with softmax_registers off)
// must produce bit-identical gradients, hessians, per-block min/max partials, and CUDAGradientDiscretizer
// outputs/scales vs the unfused reference across weighted/unweighted, non-1024-divisible sizes, and
// mixed normal + Dekker + fallback rows inside the same warp.
TEST(CUDAMulticlassSoftmax, LeanFusedMinMaxBitIdentical) {
  ScopedPlanGuard plan_guard;
  const int class_counts[] = {3, 7, 10, 16, 32, 50, 100};
  const int row_counts[] = {1, 33, 1023, 1024, 1025, 2500};

  for (const int num_class : class_counts) {
    for (const int num_data : row_counts) {
      // Keep runtime snappy on wide K while covering every edge size on representative K
      if (num_class >= 50 && num_data == 2500) {
        continue;
      }
      for (const bool weighted : {false, true}) {
        Falcata::Config config;
        std::unordered_map<std::string, std::string> params = {
            {"objective", "multiclass"},
            {"num_class", std::to_string(num_class)},
            {"quant_mode", "stochastic"},
            {"num_grad_quant_bins", "16"}};
        config.Set(params);

        std::mt19937_64 rng(static_cast<uint64_t>(num_class) * 131071ULL +
                            static_cast<uint64_t>(num_data) * 17ULL + (weighted ? 1ULL : 0ULL));
        std::uniform_real_distribution<double> u_score(-6.0, 6.0);
        std::uniform_real_distribution<float> u_weight(0.25f, 4.0f);

        Falcata::Metadata metadata;
        metadata.Init(num_data, weighted ? 1 : -1, -1);
        std::vector<Falcata::label_t> labels(static_cast<size_t>(num_data));
        std::vector<Falcata::label_t> weights(static_cast<size_t>(num_data));
        for (int i = 0; i < num_data; ++i) {
          labels[i] = static_cast<Falcata::label_t>(i % num_class);
          weights[i] = u_weight(rng);
        }
        if (weighted && num_data > 17) {
          weights[5] = 0.0f;
          weights[17] = 1e-25f;
        }
        metadata.SetLabel(labels.data(), num_data);
        if (weighted) {
          metadata.SetWeights(weights.data(), num_data);
        }
        metadata.CreateCUDAMetadata(0);

        Falcata::CUDAMulticlassSoftmax objective(config);
        objective.Init(metadata, num_data);

        const size_t total = static_cast<size_t>(num_class) * static_cast<size_t>(num_data);
        std::vector<double> scores(total);
        for (int r = 0; r < num_data; ++r) {
          const int kmax = r % num_class;
          const int k2 = (kmax + 1) % num_class;
          const int mode = r % 9;
          for (int k = 0; k < num_class; ++k) {
            double s = u_score(rng);
            if (mode == 1) {
              // S_other < 2^-55 path
              s = (k == kmax) ? 20.0 : -30.0 - 0.1 * k;
            } else if (mode == 2) {
              // Dekker FastTwoSum band
              s = (k == kmax) ? 10.0 : -8.0 - 0.2 * k;
            } else if (mode == 3) {
              // Subnormal / fallback inside a mixed warp
              s = (k == kmax) ? 50.0 : -45.0 - 0.5 * k;
            } else if (mode == 4) {
              // Extreme cutoff crossing -650 / -700
              s = (k == kmax) ? 400.0 : -320.0 - 0.3 * k;
            } else if (mode == 5) {
              // Exact tie
              s = (k == kmax || k == k2) ? 3.5 : -2.0 - 0.1 * k;
            }
            scores[static_cast<size_t>(k) * static_cast<size_t>(num_data) + static_cast<size_t>(r)] = s;
          }
        }

        double* d_scores = nullptr;
        Falcata::score_t* d_grad_ref = nullptr;
        Falcata::score_t* d_hess_ref = nullptr;
        Falcata::score_t* d_grad_fused = nullptr;
        Falcata::score_t* d_hess_fused = nullptr;
        ASSERT_EQ(cudaMalloc(&d_scores, total * sizeof(double)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_grad_ref, total * sizeof(Falcata::score_t)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_hess_ref, total * sizeof(Falcata::score_t)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_grad_fused, total * sizeof(Falcata::score_t)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_hess_fused, total * sizeof(Falcata::score_t)), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_scores, scores.data(), total * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);

        // Reference: non-lean, unfused
        Falcata::FalcataPlan::ResolveFromConfig(config);
        Falcata::FalcataPlan::Mutable().softmax_fp64_lean = false;
        Falcata::FalcataPlan::Mutable().grad_minmax_fuse = false;
        Falcata::FalcataPlan::Mutable().quant_training = true;
        objective.GetGradients(d_scores, d_grad_ref, d_hess_ref);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        // Fused lean (RegistersLean for K <= 32, WideLean for K = 33..256)
        Falcata::FalcataPlan::Mutable().softmax_registers = true;
        Falcata::FalcataPlan::Mutable().softmax_fp64_lean = true;
        Falcata::FalcataPlan::Mutable().grad_minmax_fuse = true;
        Falcata::FalcataPlan::Mutable().quant_training = true;
        objective.GetGradients(d_scores, d_grad_fused, d_hess_fused);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        std::vector<Falcata::score_t> grad_ref(total), hess_ref(total), grad_fused(total), hess_fused(total);
        ASSERT_EQ(cudaMemcpy(grad_ref.data(), d_grad_ref, total * sizeof(Falcata::score_t), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(hess_ref.data(), d_hess_ref, total * sizeof(Falcata::score_t), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(grad_fused.data(), d_grad_fused, total * sizeof(Falcata::score_t), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(hess_fused.data(), d_hess_fused, total * sizeof(Falcata::score_t), cudaMemcpyDeviceToHost),
                  cudaSuccess);

        for (size_t i = 0; i < total; ++i) {
          ASSERT_EQ(FloatBits(static_cast<float>(grad_fused[i])), FloatBits(static_cast<float>(grad_ref[i])))
              << "grad mismatch K=" << num_class << " N=" << num_data << " w=" << weighted << " i=" << i;
          ASSERT_EQ(FloatBits(static_cast<float>(hess_fused[i])), FloatBits(static_cast<float>(hess_ref[i])))
              << "hess mismatch K=" << num_class << " N=" << num_data << " w=" << weighted << " i=" << i;
        }

        const int expected_blocks = (num_data + 1024 - 1) / 1024;
        // Verify GetPrecomputedGradMinMax for EVERY class AND exact CUDAGradientDiscretizer parity on representative classes
        for (int k = 0; k < num_class; ++k) {
          Falcata::ObjectiveFunction::CUDAPrecomputedGradMinMax mm;
          ASSERT_TRUE(objective.GetPrecomputedGradMinMax(k, &mm))
              << "expected precomputed minmax for K=" << num_class << " k=" << k;
          ASSERT_EQ(mm.num_data, num_data);
          ASSERT_EQ(mm.num_blocks, expected_blocks);
          const size_t cls_off = static_cast<size_t>(k) * static_cast<size_t>(num_data);
          ASSERT_EQ(mm.for_gradients, d_grad_fused + cls_off);
          ASSERT_EQ(mm.for_hessians, d_hess_fused + cls_off);

          std::vector<Falcata::score_t> h_gmin(expected_blocks), h_gmax(expected_blocks),
              h_hmin(expected_blocks), h_hmax(expected_blocks);
          ASSERT_EQ(cudaMemcpy(h_gmin.data(), mm.grad_min_blocks, expected_blocks * sizeof(Falcata::score_t),
                               cudaMemcpyDeviceToHost),
                    cudaSuccess);
          ASSERT_EQ(cudaMemcpy(h_gmax.data(), mm.grad_max_blocks, expected_blocks * sizeof(Falcata::score_t),
                               cudaMemcpyDeviceToHost),
                    cudaSuccess);
          ASSERT_EQ(cudaMemcpy(h_hmin.data(), mm.hess_min_blocks, expected_blocks * sizeof(Falcata::score_t),
                               cudaMemcpyDeviceToHost),
                    cudaSuccess);
          ASSERT_EQ(cudaMemcpy(h_hmax.data(), mm.hess_max_blocks, expected_blocks * sizeof(Falcata::score_t),
                               cudaMemcpyDeviceToHost),
                    cudaSuccess);

          for (int b = 0; b < expected_blocks; ++b) {
            const int start = b * 1024;
            const int end = std::min(start + 1024, num_data);
            float exp_gmin = std::numeric_limits<float>::infinity();
            float exp_gmax = -std::numeric_limits<float>::infinity();
            float exp_hmin = std::numeric_limits<float>::infinity();
            float exp_hmax = -std::numeric_limits<float>::infinity();
            for (int r = start; r < end; ++r) {
              const float gv = static_cast<float>(grad_ref[cls_off + static_cast<size_t>(r)]);
              const float hv = static_cast<float>(hess_ref[cls_off + static_cast<size_t>(r)]);
              if (gv < exp_gmin) exp_gmin = gv;
              if (gv > exp_gmax) exp_gmax = gv;
              if (hv < exp_hmin) exp_hmin = hv;
              if (hv > exp_hmax) exp_hmax = hv;
            }
            ASSERT_EQ(FloatBits(static_cast<float>(h_gmin[b])), FloatBits(exp_gmin))
                << "gmin mismatch K=" << num_class << " N=" << num_data << " k=" << k << " b=" << b;
            ASSERT_EQ(FloatBits(static_cast<float>(h_gmax[b])), FloatBits(exp_gmax))
                << "gmax mismatch K=" << num_class << " N=" << num_data << " k=" << k << " b=" << b;
            ASSERT_EQ(FloatBits(static_cast<float>(h_hmin[b])), FloatBits(exp_hmin))
                << "hmin mismatch K=" << num_class << " N=" << num_data << " k=" << k << " b=" << b;
            ASSERT_EQ(FloatBits(static_cast<float>(h_hmax[b])), FloatBits(exp_hmax))
                << "hmax mismatch K=" << num_class << " N=" << num_data << " k=" << k << " b=" << b;
          }

          if (k == 0 || k == num_class / 2 || k == num_class - 1) {
            Falcata::CUDAGradientDiscretizer disc_ref(16, 1, 7, false, false);
            Falcata::CUDAGradientDiscretizer disc_fused(16, 1, 7, false, false);
            disc_ref.Init(num_data, 16, 0, nullptr);
            disc_fused.Init(num_data, 16, 0, nullptr);

            disc_ref.DiscretizeGradients(num_data, d_grad_ref + cls_off, d_hess_ref + cls_off);
            disc_fused.SetPrecomputedBlockMinMax(
                mm.grad_min_blocks, mm.grad_max_blocks, mm.hess_min_blocks, mm.hess_max_blocks,
                mm.for_gradients, mm.for_hessians, mm.num_data, mm.num_blocks);
            disc_fused.DiscretizeGradients(num_data, d_grad_fused + cls_off, d_hess_fused + cls_off);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

            float gs_ref = 0.0f, hs_ref = 0.0f, gs_fused = 0.0f, hs_fused = 0.0f;
            ASSERT_EQ(cudaMemcpy(&gs_ref, disc_ref.grad_scale_ptr(), sizeof(float), cudaMemcpyDeviceToHost),
                      cudaSuccess);
            ASSERT_EQ(cudaMemcpy(&hs_ref, disc_ref.hess_scale_ptr(), sizeof(float), cudaMemcpyDeviceToHost),
                      cudaSuccess);
            ASSERT_EQ(cudaMemcpy(&gs_fused, disc_fused.grad_scale_ptr(), sizeof(float), cudaMemcpyDeviceToHost),
                      cudaSuccess);
            ASSERT_EQ(cudaMemcpy(&hs_fused, disc_fused.hess_scale_ptr(), sizeof(float), cudaMemcpyDeviceToHost),
                      cudaSuccess);
            ASSERT_EQ(FloatBits(gs_fused), FloatBits(gs_ref));
            ASSERT_EQ(FloatBits(hs_fused), FloatBits(hs_ref));

            std::vector<int8_t> q_ref(static_cast<size_t>(num_data) * 2);
            std::vector<int8_t> q_fused(static_cast<size_t>(num_data) * 2);
            ASSERT_EQ(cudaMemcpy(q_ref.data(), disc_ref.discretized_gradients_and_hessians(),
                                 q_ref.size() * sizeof(int8_t), cudaMemcpyDeviceToHost),
                      cudaSuccess);
            ASSERT_EQ(cudaMemcpy(q_fused.data(), disc_fused.discretized_gradients_and_hessians(),
                                 q_fused.size() * sizeof(int8_t), cudaMemcpyDeviceToHost),
                      cudaSuccess);
            ASSERT_EQ(q_fused, q_ref);
          }
        }

        ASSERT_EQ(cudaFree(d_scores), cudaSuccess);
        ASSERT_EQ(cudaFree(d_grad_ref), cudaSuccess);
        ASSERT_EQ(cudaFree(d_hess_ref), cudaSuccess);
        ASSERT_EQ(cudaFree(d_grad_fused), cudaSuccess);
        ASSERT_EQ(cudaFree(d_hess_fused), cudaSuccess);
      }
    }
  }
}

// Verify NaN parity at chunk_start (1024 * c) and interior rows between fused lean min/max and the
// discretizer's own ReduceMinMaxChunkWarpKernel across RegistersLean (K <= 32) and WideLean (K = 50).
TEST(CUDAMulticlassSoftmax, LeanFusedMinMaxNaNAtChunkStartParity) {
  ScopedPlanGuard plan_guard;
  const int num_data = 2050;  // 3 chunks: [0..1023], [1024..2047], [2048..2049]
  for (const int num_class : {7, 32, 50}) {
    Falcata::Config config;
    std::unordered_map<std::string, std::string> params = {
        {"objective", "multiclass"},
        {"num_class", std::to_string(num_class)},
        {"quant_mode", "stochastic"},
        {"num_grad_quant_bins", "16"}};
    config.Set(params);

    Falcata::Metadata metadata;
    metadata.Init(num_data, 1, -1);
    std::vector<Falcata::label_t> labels(num_data);
    std::vector<Falcata::label_t> weights(num_data, 1.0f);
    for (int i = 0; i < num_data; ++i) {
      labels[i] = static_cast<Falcata::label_t>(i % num_class);
    }
    // Give row 1025 (inside chunk 1, whose chunk_start=1024 will be NaN) a large weight so chunk 1
    // holds a larger finite |grad| than chunk 0/2; both fused and unfused must treat chunk 1 identically.
    weights[1025] = 50.0f;
    metadata.SetLabel(labels.data(), num_data);
    metadata.SetWeights(weights.data(), num_data);
    metadata.CreateCUDAMetadata(0);

    Falcata::CUDAMulticlassSoftmax objective(config);
    objective.Init(metadata, num_data);

    const size_t total = static_cast<size_t>(num_class) * static_cast<size_t>(num_data);
    std::vector<double> scores(total, 0.0);
    for (int r = 0; r < num_data; ++r) {
      for (int k = 0; k < num_class; ++k) {
        scores[static_cast<size_t>(k) * static_cast<size_t>(num_data) + static_cast<size_t>(r)] =
            0.1 * ((r + k) % 7) - 0.3;
      }
    }
    // Inject +inf at chunk 1 start (row 1024 -> NaN gradients via inf - inf in ExactFallback)
    // and NaN at interior row 17 (chunk 0, non-chunk-start).
    scores[static_cast<size_t>(0) * static_cast<size_t>(num_data) + 1024] = std::numeric_limits<double>::infinity();
    scores[static_cast<size_t>(0) * static_cast<size_t>(num_data) + 17] = std::numeric_limits<double>::quiet_NaN();

    double* d_scores = nullptr;
    Falcata::score_t* d_grad_ref = nullptr;
    Falcata::score_t* d_hess_ref = nullptr;
    Falcata::score_t* d_grad_fused = nullptr;
    Falcata::score_t* d_hess_fused = nullptr;
    ASSERT_EQ(cudaMalloc(&d_scores, total * sizeof(double)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_grad_ref, total * sizeof(Falcata::score_t)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_hess_ref, total * sizeof(Falcata::score_t)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_grad_fused, total * sizeof(Falcata::score_t)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_hess_fused, total * sizeof(Falcata::score_t)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_scores, scores.data(), total * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);

    Falcata::FalcataPlan::ResolveFromConfig(config);
    Falcata::FalcataPlan::Mutable().softmax_fp64_lean = false;
    Falcata::FalcataPlan::Mutable().grad_minmax_fuse = false;
    Falcata::FalcataPlan::Mutable().quant_training = true;
    objective.GetGradients(d_scores, d_grad_ref, d_hess_ref);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    Falcata::FalcataPlan::Mutable().softmax_fp64_lean = true;
    Falcata::FalcataPlan::Mutable().grad_minmax_fuse = true;
    Falcata::FalcataPlan::Mutable().quant_training = true;
    objective.GetGradients(d_scores, d_grad_fused, d_hess_fused);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    for (const int k : {0, 1, num_class - 1}) {
      Falcata::ObjectiveFunction::CUDAPrecomputedGradMinMax mm;
      ASSERT_TRUE(objective.GetPrecomputedGradMinMax(k, &mm));
      const size_t cls_off = static_cast<size_t>(k) * static_cast<size_t>(num_data);

      Falcata::CUDAGradientDiscretizer disc_ref(16, 1, 7, false, false);
      Falcata::CUDAGradientDiscretizer disc_fused(16, 1, 7, false, false);
      disc_ref.Init(num_data, 16, 0, nullptr);
      disc_fused.Init(num_data, 16, 0, nullptr);

      disc_ref.DiscretizeGradients(num_data, d_grad_ref + cls_off, d_hess_ref + cls_off);
      disc_fused.SetPrecomputedBlockMinMax(
          mm.grad_min_blocks, mm.grad_max_blocks, mm.hess_min_blocks, mm.hess_max_blocks,
          mm.for_gradients, mm.for_hessians, mm.num_data, mm.num_blocks);
      disc_fused.DiscretizeGradients(num_data, d_grad_fused + cls_off, d_hess_fused + cls_off);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

      float gs_ref = 0.0f, hs_ref = 0.0f, gs_fused = 0.0f, hs_fused = 0.0f;
      ASSERT_EQ(cudaMemcpy(&gs_ref, disc_ref.grad_scale_ptr(), sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
      ASSERT_EQ(cudaMemcpy(&hs_ref, disc_ref.hess_scale_ptr(), sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
      ASSERT_EQ(cudaMemcpy(&gs_fused, disc_fused.grad_scale_ptr(), sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
      ASSERT_EQ(cudaMemcpy(&hs_fused, disc_fused.hess_scale_ptr(), sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
      ASSERT_EQ(FloatBits(gs_fused), FloatBits(gs_ref)) << "grad scale NaN parity mismatch K=" << num_class << " k=" << k;
      ASSERT_EQ(FloatBits(hs_fused), FloatBits(hs_ref)) << "hess scale NaN parity mismatch K=" << num_class << " k=" << k;

      std::vector<int8_t> q_ref(static_cast<size_t>(num_data) * 2);
      std::vector<int8_t> q_fused(static_cast<size_t>(num_data) * 2);
      ASSERT_EQ(cudaMemcpy(q_ref.data(), disc_ref.discretized_gradients_and_hessians(),
                           q_ref.size() * sizeof(int8_t), cudaMemcpyDeviceToHost),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(q_fused.data(), disc_fused.discretized_gradients_and_hessians(),
                           q_fused.size() * sizeof(int8_t), cudaMemcpyDeviceToHost),
                cudaSuccess);
      ASSERT_EQ(q_fused, q_ref) << "discretized output NaN parity mismatch K=" << num_class << " k=" << k;
    }

    ASSERT_EQ(cudaFree(d_scores), cudaSuccess);
    ASSERT_EQ(cudaFree(d_grad_ref), cudaSuccess);
    ASSERT_EQ(cudaFree(d_hess_ref), cudaSuccess);
    ASSERT_EQ(cudaFree(d_grad_fused), cudaSuccess);
    ASSERT_EQ(cudaFree(d_hess_fused), cudaSuccess);
  }
}

namespace {

// Host model of ReduceMinMaxChunkWarpKernel's lane-0 result for one 32-lane tree (min keeps its left operand on NaN,
// max is fmaxf), so a test can state the reference partial of a chunk that holds NaN.
float ReferenceWarpMin(std::vector<float> v) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    std::vector<float> next = v;
    for (int lane = 0; lane + offset < 32; ++lane) {
      next[lane] = (v[lane + offset] < v[lane]) ? v[lane + offset] : v[lane];
    }
    v.swap(next);
  }
  return v[0];
}

float ReferenceWarpMax(std::vector<float> v) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    std::vector<float> next = v;
    for (int lane = 0; lane + offset < 32; ++lane) {
      next[lane] = std::fmax(v[lane], v[lane + offset]);
    }
    v.swap(next);
  }
  return v[0];
}

// The reference partials of chunk [chunk_start, chunk_start + 1024) of \p values: 32 warp trees over rows
// 32 w .. 32 w + 31 (kMaxScore / kMinScore past num_rows), then the cross-warp tree over their results.
void ReferenceChunkMinMax(const std::vector<float>& values, const size_t base, const int chunk_start,
                          const int num_rows, float* out_min, float* out_max) {
  std::vector<float> warp_min(32);
  std::vector<float> warp_max(32);
  for (int w = 0; w < 32; ++w) {
    std::vector<float> lane_min(32);
    std::vector<float> lane_max(32);
    for (int lane = 0; lane < 32; ++lane) {
      const int row = chunk_start + 32 * w + lane;
      lane_min[lane] = row < num_rows ? values[base + static_cast<size_t>(row)] : Falcata::kMaxScore;
      lane_max[lane] = row < num_rows ? values[base + static_cast<size_t>(row)] : Falcata::kMinScore;
    }
    warp_min[w] = ReferenceWarpMin(lane_min);
    warp_max[w] = ReferenceWarpMax(lane_max);
  }
  *out_min = ReferenceWarpMin(warp_min);
  *out_max = ReferenceWarpMax(warp_max);
}

bool SameScore(const float a, const float b) {
  return (std::isnan(a) && std::isnan(b)) || FloatBits(a) == FloatBits(b);
}

}  // namespace

// A NaN at an interior warp start (row 32 w of a chunk) becomes that warp tree's min in the reference reduction, and
// the cross-warp tree then keeps or drops it by position. The fused lean min/max must give each chunk the same
// partials as ReduceMinMaxChunkWarpKernel / ReduceMinMaxKernel. Each chunk holds one NaN row (NaN score -> NaN
// gradients and hessians in every class) next to a heavy row whose large |gradient| decides the chunk min when the
// NaN is dropped: chunk 0 NaN@32 heavy@33, chunk 1 NaN@1 heavy@3, chunk 2 NaN@96 heavy@97, chunk 3 NaN@32 heavy@96,
// partial chunk 4 NaN@96 heavy@33. Checks every class's partials against a host model of the reference trees,
// and the discretizer's scales and output against its own reduction.
TEST(CUDAMulticlassSoftmax, LeanFusedMinMaxNaNAtInteriorWarpStartParity) {
  ScopedPlanGuard plan_guard;
  const int num_data = 4 * 1024 + 100;
  const int nan_rows[] = {32, 1024 + 1, 2048 + 96, 3072 + 32, 4096 + 96};
  const int heavy_rows[] = {33, 1024 + 3, 2048 + 97, 3072 + 96, 4096 + 33};
  for (const int num_class : {3, 7, 32, 50}) {
    Falcata::Config config;
    std::unordered_map<std::string, std::string> params = {
        {"objective", "multiclass"},
        {"num_class", std::to_string(num_class)},
        {"quant_mode", "stochastic"},
        {"num_grad_quant_bins", "16"}};
    config.Set(params);

    Falcata::Metadata metadata;
    metadata.Init(num_data, 1, -1);
    std::vector<Falcata::label_t> labels(num_data);
    std::vector<Falcata::label_t> weights(num_data, 1.0f);
    for (int i = 0; i < num_data; ++i) {
      labels[i] = static_cast<Falcata::label_t>(i % num_class);
    }
    for (const int r : heavy_rows) {
      weights[r] = 50.0f;
    }
    metadata.SetLabel(labels.data(), num_data);
    metadata.SetWeights(weights.data(), num_data);
    metadata.CreateCUDAMetadata(0);

    Falcata::CUDAMulticlassSoftmax objective(config);
    objective.Init(metadata, num_data);

    const size_t total = static_cast<size_t>(num_class) * static_cast<size_t>(num_data);
    std::vector<double> scores(total, 0.0);
    for (int r = 0; r < num_data; ++r) {
      for (int k = 0; k < num_class; ++k) {
        scores[static_cast<size_t>(k) * static_cast<size_t>(num_data) + static_cast<size_t>(r)] =
            0.1 * ((r + k) % 7) - 0.3;
      }
    }
    for (const int r : nan_rows) {
      scores[static_cast<size_t>(r)] = std::numeric_limits<double>::quiet_NaN();
    }

    double* d_scores = nullptr;
    Falcata::score_t* d_grad_ref = nullptr;
    Falcata::score_t* d_hess_ref = nullptr;
    Falcata::score_t* d_grad_fused = nullptr;
    Falcata::score_t* d_hess_fused = nullptr;
    ASSERT_EQ(cudaMalloc(&d_scores, total * sizeof(double)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_grad_ref, total * sizeof(Falcata::score_t)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_hess_ref, total * sizeof(Falcata::score_t)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_grad_fused, total * sizeof(Falcata::score_t)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_hess_fused, total * sizeof(Falcata::score_t)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_scores, scores.data(), total * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);

    Falcata::FalcataPlan::ResolveFromConfig(config);
    Falcata::FalcataPlan::Mutable().softmax_fp64_lean = false;
    Falcata::FalcataPlan::Mutable().grad_minmax_fuse = false;
    Falcata::FalcataPlan::Mutable().quant_training = true;
    objective.GetGradients(d_scores, d_grad_ref, d_hess_ref);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    Falcata::FalcataPlan::Mutable().softmax_fp64_lean = true;
    Falcata::FalcataPlan::Mutable().grad_minmax_fuse = true;
    Falcata::FalcataPlan::Mutable().quant_training = true;
    objective.GetGradients(d_scores, d_grad_fused, d_hess_fused);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<float> grad_fused(total);
    std::vector<float> hess_fused(total);
    ASSERT_EQ(cudaMemcpy(grad_fused.data(), d_grad_fused, total * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(hess_fused.data(), d_hess_fused, total * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
    for (const int r : nan_rows) {
      ASSERT_TRUE(std::isnan(grad_fused[static_cast<size_t>(r)])) << "row " << r << " must have a NaN gradient";
    }

    for (int k = 0; k < num_class; ++k) {
      Falcata::ObjectiveFunction::CUDAPrecomputedGradMinMax mm;
      ASSERT_TRUE(objective.GetPrecomputedGradMinMax(k, &mm)) << "K=" << num_class << " k=" << k;
      ASSERT_EQ(mm.num_blocks, 5);
      const size_t cls_off = static_cast<size_t>(k) * static_cast<size_t>(num_data);

      std::vector<float> partial[4];
      const Falcata::score_t* partial_ptr[4] = {mm.grad_min_blocks, mm.grad_max_blocks, mm.hess_min_blocks,
                                                mm.hess_max_blocks};
      for (int p = 0; p < 4; ++p) {
        partial[p].resize(static_cast<size_t>(mm.num_blocks));
        ASSERT_EQ(cudaMemcpy(partial[p].data(), partial_ptr[p], partial[p].size() * sizeof(float),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
      }
      for (int c = 0; c < mm.num_blocks; ++c) {
        float g_min = 0.0f, g_max = 0.0f, h_min = 0.0f, h_max = 0.0f;
        ReferenceChunkMinMax(grad_fused, cls_off, 1024 * c, num_data, &g_min, &g_max);
        ReferenceChunkMinMax(hess_fused, cls_off, 1024 * c, num_data, &h_min, &h_max);
        EXPECT_TRUE(SameScore(partial[0][c], g_min))
            << "grad min K=" << num_class << " k=" << k << " chunk " << c << ": " << partial[0][c] << " vs " << g_min;
        EXPECT_TRUE(SameScore(partial[1][c], g_max))
            << "grad max K=" << num_class << " k=" << k << " chunk " << c << ": " << partial[1][c] << " vs " << g_max;
        EXPECT_TRUE(SameScore(partial[2][c], h_min))
            << "hess min K=" << num_class << " k=" << k << " chunk " << c << ": " << partial[2][c] << " vs " << h_min;
        EXPECT_TRUE(SameScore(partial[3][c], h_max))
            << "hess max K=" << num_class << " k=" << k << " chunk " << c << ": " << partial[3][c] << " vs " << h_max;
      }

      Falcata::CUDAGradientDiscretizer disc_ref(16, 1, 7, false, false);
      Falcata::CUDAGradientDiscretizer disc_fused(16, 1, 7, false, false);
      disc_ref.Init(num_data, 16, 0, nullptr);
      disc_fused.Init(num_data, 16, 0, nullptr);
      disc_ref.DiscretizeGradients(num_data, d_grad_ref + cls_off, d_hess_ref + cls_off);
      disc_fused.SetPrecomputedBlockMinMax(
          mm.grad_min_blocks, mm.grad_max_blocks, mm.hess_min_blocks, mm.hess_max_blocks,
          mm.for_gradients, mm.for_hessians, mm.num_data, mm.num_blocks);
      disc_fused.DiscretizeGradients(num_data, d_grad_fused + cls_off, d_hess_fused + cls_off);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

      float gs_ref = 0.0f, hs_ref = 0.0f, gs_fused = 0.0f, hs_fused = 0.0f;
      ASSERT_EQ(cudaMemcpy(&gs_ref, disc_ref.grad_scale_ptr(), sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
      ASSERT_EQ(cudaMemcpy(&hs_ref, disc_ref.hess_scale_ptr(), sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
      ASSERT_EQ(cudaMemcpy(&gs_fused, disc_fused.grad_scale_ptr(), sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
      ASSERT_EQ(cudaMemcpy(&hs_fused, disc_fused.hess_scale_ptr(), sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
      EXPECT_TRUE(SameScore(gs_fused, gs_ref)) << "grad scale K=" << num_class << " k=" << k;
      EXPECT_TRUE(SameScore(hs_fused, hs_ref)) << "hess scale K=" << num_class << " k=" << k;

      std::vector<int8_t> q_ref(static_cast<size_t>(num_data) * 2);
      std::vector<int8_t> q_fused(static_cast<size_t>(num_data) * 2);
      ASSERT_EQ(cudaMemcpy(q_ref.data(), disc_ref.discretized_gradients_and_hessians(),
                           q_ref.size() * sizeof(int8_t), cudaMemcpyDeviceToHost),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(q_fused.data(), disc_fused.discretized_gradients_and_hessians(),
                           q_fused.size() * sizeof(int8_t), cudaMemcpyDeviceToHost),
                cudaSuccess);
      EXPECT_EQ(q_fused, q_ref) << "discretized output K=" << num_class << " k=" << k;
    }

    ASSERT_EQ(cudaFree(d_scores), cudaSuccess);
    ASSERT_EQ(cudaFree(d_grad_ref), cudaSuccess);
    ASSERT_EQ(cudaFree(d_hess_ref), cudaSuccess);
    ASSERT_EQ(cudaFree(d_grad_fused), cudaSuccess);
    ASSERT_EQ(cudaFree(d_hess_fused), cudaSuccess);
  }
}
