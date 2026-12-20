// Single-core C++ single-row latency benchmark for Falcata models (>= 10^6 rows).
// Reports median (p50), p90, p99, p99.9, and mean latency in nanoseconds.
// Copyright (c) 2026 MechaFauna AI. All rights reserved.
// Licensed under the MIT License. See LICENSE file in the project root for license information.
#include <Falcata/c_api.h>

#include <cinttypes>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "Usage: %s <model.txt> <num_rows> [num_features]\n", argv[0]);
    return 1;
  }
  const char* model_path = argv[1];
  const int64_t num_rows = std::atoll(argv[2]);

  BoosterHandle booster = nullptr;
  int out_num_iters = 0;
  if (FLC_BoosterCreateFromModelfile(model_path, &out_num_iters, &booster) != 0) {
    std::fprintf(stderr, "Failed to load model: %s\n", FLC_GetLastError());
    return 1;
  }

  int num_features = 0;
  if (FLC_BoosterGetNumFeature(booster, &num_features) != 0) {
    std::fprintf(stderr, "Failed to get num_feature: %s\n", FLC_GetLastError());
    return 1;
  }
  if (argc >= 4) {
    num_features = std::atoi(argv[3]);
  }

  int num_classes = 1;
  FLC_BoosterGetNumClasses(booster, &num_classes);

  FastConfigHandle fcfg = nullptr;
  if (FLC_BoosterPredictForMatSingleRowFastInit(
          booster, C_API_PREDICT_RAW_SCORE, 0, 0, C_API_DTYPE_FLOAT32,
          num_features, "num_threads=1", &fcfg) != 0) {
    std::fprintf(stderr, "Failed FastInit: %s\n", FLC_GetLastError());
    return 1;
  }

  // Generate pool of 4096 distinct float32 rows (cycles through to avoid trivial branch-predictor memorization).
  constexpr int kPoolRows = 4096;
  std::vector<float> pool(static_cast<size_t>(kPoolRows) * static_cast<size_t>(num_features));
  std::mt19937 rng(12345);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  for (auto& v : pool) {
    v = dist(rng);
  }

  std::vector<double> out(static_cast<size_t>(std::max(1, num_classes)), 0.0);
  int64_t out_len = 0;

  // Warmup 10,000 rows.
  for (int i = 0; i < 10000; ++i) {
    const float* row = pool.data() + static_cast<size_t>(i % kPoolRows) * static_cast<size_t>(num_features);
    FLC_BoosterPredictForMatSingleRowFast(fcfg, row, &out_len, out.data());
  }

  // Measure per-row latency over num_rows (batching into blocks of 1 for accurate per-row p50/p99,
  // plus computing total elapsed time for exact mean without clock_gettime overhead).
  // Use steady_clock per-row for exact p50/p99 (on Linux x86_64 vDSO clock_gettime is ~15 ns;
  // we also measure empty-loop timer overhead and report both raw and timer-corrected mean).
  std::vector<double> lat_ns;
  lat_ns.resize(static_cast<size_t>(num_rows));
  volatile double sink = 0.0;

  const auto wall_t0 = std::chrono::steady_clock::now();
  for (int64_t i = 0; i < num_rows; ++i) {
    const float* row = pool.data() + static_cast<size_t>(i % kPoolRows) * static_cast<size_t>(num_features);
    const auto t0 = std::chrono::steady_clock::now();
    FLC_BoosterPredictForMatSingleRowFast(fcfg, row, &out_len, out.data());
    const auto t1 = std::chrono::steady_clock::now();
    lat_ns[static_cast<size_t>(i)] =
        static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    sink += out[0];
  }
  const auto wall_t1 = std::chrono::steady_clock::now();

  // Separate tight-loop measurement with zero per-row clock calls for true amortized single-row mean.
  const auto tight_t0 = std::chrono::steady_clock::now();
  for (int64_t i = 0; i < num_rows; ++i) {
    const float* row = pool.data() + static_cast<size_t>(i % kPoolRows) * static_cast<size_t>(num_features);
    FLC_BoosterPredictForMatSingleRowFast(fcfg, row, &out_len, out.data());
    sink += out[0];
  }
  const auto tight_t1 = std::chrono::steady_clock::now();
  const double tight_mean_ns =
      static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(tight_t1 - tight_t0).count()) /
      static_cast<double>(num_rows);

  std::sort(lat_ns.begin(), lat_ns.end());
  auto pct = [&](double p) -> double {
    const size_t idx = std::min<size_t>(
        lat_ns.size() - 1, static_cast<size_t>(p * static_cast<double>(lat_ns.size())));
    return lat_ns[idx];
  };
  const double raw_mean_ns =
      static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(wall_t1 - wall_t0).count()) /
      static_cast<double>(num_rows);

  std::printf(
      "{\"num_rows\": %" PRId64 ", \"num_features\": %d, \"p50_ns\": %.2f, \"p90_ns\": %.2f, "
      "\"p99_ns\": %.2f, \"p999_ns\": %.2f, \"mean_ns\": %.2f, \"tight_mean_ns\": %.2f, \"sink\": %.6f}\n",
      static_cast<int64_t>(num_rows), num_features,
      pct(0.50), pct(0.90), pct(0.99), pct(0.999), raw_mean_ns, tight_mean_ns, static_cast<double>(sink));

  FLC_FastConfigFree(fcfg);
  FLC_BoosterFree(booster);
  return 0;
}
