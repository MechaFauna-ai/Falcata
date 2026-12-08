/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>
#include <Falcata/c_api.h>
#include <Falcata/cuda/cuda_utils.hu>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <Falcata/cuda/cuda_column_data.hpp>

namespace Falcata {
void LaunchFillCompactDataFromColsKernel(
  cudaStream_t stream,
  const uint8_t* const* slot_src_col_ptr,
  const uint8_t* slot_src_bit_type,
  uint8_t* compact_data,
  const size_t* slot_dst_byte,
  const int* slot_dst_stride,
  const int* part_col_offsets,
  int num_partitions,
  int max_part_width,
  int total_compact_cols,
  data_size_t num_data);
}  // namespace Falcata

namespace {

std::string StripCudaPlanLines(const std::string& model_str) {
  std::istringstream in(model_str);
  std::ostringstream out;
  std::string line;
  while (std::getline(in, line)) {
    if (line.rfind("[cuda_plan:", 0) == 0) {
      continue;
    }
    out << line << '\n';
  }
  return out.str();
}

struct TrainResult {
  std::string model_stripped;
  std::vector<double> preds;
};

TrainResult TrainAndPredict(const std::vector<float>& x,
                            const std::vector<float>& y,
                            int num_rows,
                            int num_cols,
                            const std::string& base_params,
                            const std::string& cuda_plan,
                            int num_rounds) {
  DatasetHandle dtrain = nullptr;
  const std::string ds_params = "verbosity=-1 device_type=cuda max_bin=255 enable_bundle=false";
  EXPECT_EQ(FLC_DatasetCreateFromMat(
      x.data(), C_API_DTYPE_FLOAT32, num_rows, num_cols, 1, ds_params.c_str(), nullptr, &dtrain), 0);
  EXPECT_EQ(FLC_DatasetSetField(dtrain, "label", y.data(), num_rows, C_API_DTYPE_FLOAT32), 0);

  const std::string params = base_params + " cuda_plan=" + cuda_plan;
  BoosterHandle booster = nullptr;
  EXPECT_EQ(FLC_BoosterCreate(dtrain, params.c_str(), &booster), 0);
  for (int r = 0; r < num_rounds; ++r) {
    int is_finished = 0;
    EXPECT_EQ(FLC_BoosterUpdateOneIter(booster, &is_finished), 0);
  }

  int64_t out_len = 0;
  EXPECT_EQ(FLC_BoosterSaveModelToString(booster, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT, 0, &out_len, nullptr), 0);
  std::string model_buf(static_cast<size_t>(out_len), '\0');
  EXPECT_EQ(FLC_BoosterSaveModelToString(
      booster, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT, out_len, &out_len, &model_buf[0]), 0);
  if (!model_buf.empty() && model_buf.back() == '\0') {
    model_buf.pop_back();
  }

  std::vector<double> preds(static_cast<size_t>(num_rows), 0.0);
  int64_t pred_len = 0;
  EXPECT_EQ(FLC_BoosterPredictForMat(
      booster, x.data(), C_API_DTYPE_FLOAT32, num_rows, num_cols, 1,
      C_API_PREDICT_NORMAL, 0, -1, "verbosity=-1", &pred_len, preds.data()), 0);
  EXPECT_EQ(pred_len, num_rows);

  EXPECT_EQ(FLC_BoosterFree(booster), 0);
  EXPECT_EQ(FLC_DatasetFree(dtrain), 0);
  return {StripCudaPlanLines(model_buf), std::move(preds)};
}

void MakeMixedDataset(int num_rows, int num_cols, int wide_stride,
                      std::vector<float>* x_out, std::vector<float>* y_out) {
  x_out->resize(static_cast<size_t>(num_rows) * num_cols);
  y_out->resize(static_cast<size_t>(num_rows));
  for (int r = 0; r < num_rows; ++r) {
    double target = 0.0;
    for (int c = 0; c < num_cols; ++c) {
      float v = 0.0f;
      if (c % wide_stride == 0) {
        // 8-bit column (~200 bins)
        v = static_cast<float>((r * 37 + c * 13) % 200) / 200.0f;
      } else {
        // 4-bit nibble-packed column (5 bins, matching Numerai-like mixed datasets)
        v = static_cast<float>((r * 7 + c * 11) % 5) * 0.25f;
      }
      (*x_out)[static_cast<size_t>(r) * num_cols + c] = v;
      if (c < 16) {
        target += (c % 2 == 0 ? 1.0 : -0.7) * static_cast<double>(v);
      }
    }
    (*y_out)[static_cast<size_t>(r)] = static_cast<float>(target);
  }
}

}  // namespace

// Mixed 4-bit nibble + 8-bit columns across multiple partitions with odd row count
// (523 = 8 full 64-row tiles + 11-row tail, causing misaligned partition-1 start):
// exercises CUDAFillCompactDataFromColsRunKernel on both tree 0 (LaunchCompactFill)
// and subsequent trees (PrefillNextCompactView).
TEST(CUDACompactFillFromCols, MixedNibbleAnd8BitRunKernelBitExact) {
  const int num_rows = 523;
  const int num_cols = 220;  // ~55 200-bin + ~165 5-bin -> ~11,800 bins -> >= 2 partitions
  std::vector<float> x, y;
  MakeMixedDataset(num_rows, num_cols, /*wide_stride=*/4, &x, &y);
  const std::string base =
      "objective=regression device_type=cuda deterministic=true quant_mode=fixedpoint "
      "num_leaves=15 max_depth=4 learning_rate=0.1 feature_fraction=0.35 "
      "min_data_in_leaf=5 max_bin=255 verbosity=-1 seed=17";
  const TrainResult off = TrainAndPredict(x, y, num_rows, num_cols, base, "colmajor_fill:off", 10);
  const TrainResult on = TrainAndPredict(x, y, num_rows, num_cols, base, "colmajor_fill:on", 10);
  EXPECT_EQ(on.model_stripped, off.model_stripped);
  EXPECT_EQ(on.preds, off.preds);
}

// Wide single partition (sampled width > 128) exercises the generic 32x8 tiled
// CUDAFillCompactDataFromColsKernel fallback with mixed 4-bit/8-bit columns.
TEST(CUDACompactFillFromCols, WidePartitionFallbackBitExact) {
  const int num_rows = 317;
  const int num_cols = 220;  // 11 200-bin + 209 5-bin -> ~3,245 bins -> 1 partition; 0.75 * 220 = 165 > 128
  std::vector<float> x, y;
  MakeMixedDataset(num_rows, num_cols, /*wide_stride=*/20, &x, &y);
  const std::string base =
      "objective=regression device_type=cuda deterministic=true quant_mode=fixedpoint "
      "num_leaves=15 max_depth=4 learning_rate=0.1 feature_fraction=0.75 "
      "min_data_in_leaf=5 max_bin=255 verbosity=-1 seed=23";
  const TrainResult off = TrainAndPredict(x, y, num_rows, num_cols, base, "colmajor_fill:off", 8);
  const TrainResult on = TrainAndPredict(x, y, num_rows, num_cols, base, "colmajor_fill:on", 8);
  EXPECT_EQ(on.model_stripped, off.model_stripped);
  EXPECT_EQ(on.preds, off.preds);
}

// Multi-value feature groups (enabled bundling with dense+sparse features) must be
// rejected by InitDense8BitColPtrs so per-feature most_freq_bin remapping is preserved.
TEST(CUDACompactFillFromCols, MultiValueGroupRemappingBitExact) {
  const int num_rows = 400;
  const int num_cols = 40;
  std::vector<float> x(static_cast<size_t>(num_rows) * num_cols, 0.0f);
  std::vector<float> y(static_cast<size_t>(num_rows), 0.0f);
  for (int r = 0; r < num_rows; ++r) {
    // Disjoint sparse features encourage multi-val bundling when enable_bundle=true.
    const int active = r % 10;
    x[static_cast<size_t>(r) * num_cols + active] = static_cast<float>((r % 15) + 1);
    for (int c = 10; c < num_cols; ++c) {
      x[static_cast<size_t>(r) * num_cols + c] =
          (c % 5 == 0) ? static_cast<float>((r * 29 + c) % 180) : static_cast<float>((r + c) % 5);
    }
    y[static_cast<size_t>(r)] = static_cast<float>(active) * 0.25f + x[static_cast<size_t>(r) * num_cols + 10] * 0.01f;
  }
  auto run_bundled = [&](const std::string& plan) -> std::vector<double> {
    DatasetHandle dtrain = nullptr;
    EXPECT_EQ(FLC_DatasetCreateFromMat(
        x.data(), C_API_DTYPE_FLOAT32, num_rows, num_cols, 1,
        "verbosity=-1 device_type=cuda max_bin=255 enable_bundle=true max_conflict_rate=0.05",
        nullptr, &dtrain), 0);
    EXPECT_EQ(FLC_DatasetSetField(dtrain, "label", y.data(), num_rows, C_API_DTYPE_FLOAT32), 0);
    const std::string params =
        "objective=regression device_type=cuda deterministic=true quant_mode=fixedpoint "
        "num_leaves=15 max_depth=4 learning_rate=0.1 feature_fraction=0.5 min_data_in_leaf=3 "
        "max_bin=255 verbosity=-1 seed=41 cuda_plan=" + plan;
    BoosterHandle booster = nullptr;
    EXPECT_EQ(FLC_BoosterCreate(dtrain, params.c_str(), &booster), 0);
    for (int r = 0; r < 6; ++r) {
      int fin = 0;
      EXPECT_EQ(FLC_BoosterUpdateOneIter(booster, &fin), 0);
    }
    std::vector<double> preds(static_cast<size_t>(num_rows), 0.0);
    int64_t plen = 0;
    EXPECT_EQ(FLC_BoosterPredictForMat(
        booster, x.data(), C_API_DTYPE_FLOAT32, num_rows, num_cols, 1,
        C_API_PREDICT_NORMAL, 0, -1, "verbosity=-1", &plen, preds.data()), 0);
    EXPECT_EQ(FLC_BoosterFree(booster), 0);
    EXPECT_EQ(FLC_DatasetFree(dtrain), 0);
    return preds;
  };
  EXPECT_EQ(run_bundled("colmajor_fill:on"), run_bundled("colmajor_fill:off"));
}

// Directly invoke LaunchFillCompactDataFromColsKernel on both the partition-run path
// (width <= 128, multi-partition with an empty partition and misaligned partition starts)
// and the generic 32x8 tiled fallback (width > 128), asserting byte-for-byte identity.
TEST(CUDACompactFillFromCols, DirectRunAndFallbackKernelsMatchReferenceBytes) {
  auto verify_layout = [](const int num_rows, const std::vector<int>& part_offsets) {
    const int num_parts = static_cast<int>(part_offsets.size()) - 1;
    const int total_cols = part_offsets.back();
    int max_w = 0;
    for (int p = 0; p < num_parts; ++p) {
      max_w = std::max(max_w, part_offsets[p + 1] - part_offsets[p]);
    }

    std::vector<std::vector<uint8_t>> logical_cols(total_cols, std::vector<uint8_t>(num_rows));
    std::vector<uint8_t> bit_types(total_cols);
    std::vector<Falcata::CUDAVector<uint8_t>> dev_cols(total_cols);
    std::vector<const uint8_t*> col_ptrs(total_cols, nullptr);
    for (int c = 0; c < total_cols; ++c) {
      const bool nibble = (c % 3 != 0);
      bit_types[c] = nibble ? Falcata::kNibbleColumnBitType : static_cast<uint8_t>(8);
      for (int r = 0; r < num_rows; ++r) {
        logical_cols[c][r] = nibble
            ? static_cast<uint8_t>((r * 7 + c * 5) % 16)
            : static_cast<uint8_t>((r * 31 + c * 17) % 251);
      }
      if (nibble) {
        std::vector<uint8_t> packed((num_rows + 1) / 2, 0);
        for (int r = 0; r < num_rows; ++r) {
          packed[r >> 1] |= static_cast<uint8_t>((logical_cols[c][r] & 0xf) << ((r & 1) << 2));
        }
        dev_cols[c].InitFromHostVector(packed);
      } else {
        dev_cols[c].InitFromHostVector(logical_cols[c]);
      }
      col_ptrs[c] = dev_cols[c].RawData();
    }

    std::vector<size_t> dst_byte(total_cols);
    std::vector<int> dst_stride(total_cols);
    std::vector<uint8_t> expected(static_cast<size_t>(total_cols) * num_rows, 0);
    for (int p = 0; p < num_parts; ++p) {
      const int p_start = part_offsets[p];
      const int w = part_offsets[p + 1] - p_start;
      const size_t p_byte = static_cast<size_t>(p_start) * num_rows;
      for (int local = 0; local < w; ++local) {
        const int s = p_start + local;
        dst_byte[s] = p_byte + static_cast<size_t>(local);
        dst_stride[s] = w;
        for (int r = 0; r < num_rows; ++r) {
          expected[p_byte + static_cast<size_t>(r) * w + local] = logical_cols[s][r];
        }
      }
    }

    Falcata::CUDAVector<const uint8_t*> d_ptrs;
    Falcata::CUDAVector<uint8_t> d_bts;
    Falcata::CUDAVector<size_t> d_dst_byte;
    Falcata::CUDAVector<int> d_dst_stride;
    Falcata::CUDAVector<int> d_part_offsets;
    Falcata::CUDAVector<uint8_t> d_out;
    d_ptrs.InitFromHostVector(col_ptrs);
    d_bts.InitFromHostVector(bit_types);
    d_dst_byte.InitFromHostVector(dst_byte);
    d_dst_stride.InitFromHostVector(dst_stride);
    d_part_offsets.InitFromHostVector(part_offsets);
    d_out.Resize(expected.size());
    d_out.SetValue(0xA5);

    Falcata::LaunchFillCompactDataFromColsKernel(
        nullptr, d_ptrs.RawData(), d_bts.RawData(), d_out.RawData(),
        d_dst_byte.RawData(), d_dst_stride.RawData(), d_part_offsets.RawData(),
        num_parts, max_w, total_cols, num_rows);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<uint8_t> actual(expected.size(), 0);
    Falcata::CopyFromCUDADeviceToHost<uint8_t>(actual.data(), d_out.RawData(), actual.size(), __FILE__, __LINE__);
    EXPECT_EQ(actual, expected);
  };

  // Run kernel: odd rows (523), 4 partitions including empty partition and odd widths (misaligned starts).
  verify_layout(523, {0, 37, 37, 108, 139});
  // Run kernel tail-only: rows < 64.
  verify_layout(29, {0, 13, 30});
  // Generic 32x8 fallback: single partition with width 141 > 128 and odd rows.
  verify_layout(317, {0, 141});
}

// Small odd row count (< 64, tail-only tile) + bagging + sub-tile misaligned writes.
TEST(CUDACompactFillFromCols, SmallOddRowsAndBaggingBitExact) {
  const int num_rows = 37;
  const int num_cols = 95;
  std::vector<float> x, y;
  MakeMixedDataset(num_rows, num_cols, /*wide_stride=*/5, &x, &y);
  const std::string base =
      "objective=regression device_type=cuda deterministic=true quant_mode=fixedpoint "
      "num_leaves=7 max_depth=3 learning_rate=0.1 feature_fraction=0.33 "
      "bagging_fraction=0.75 bagging_freq=1 min_data_in_leaf=2 max_bin=255 verbosity=-1 seed=31";
  const TrainResult off = TrainAndPredict(x, y, num_rows, num_cols, base, "colmajor_fill:off", 8);
  const TrainResult on = TrainAndPredict(x, y, num_rows, num_cols, base, "colmajor_fill:on", 8);
  EXPECT_EQ(on.model_stripped, off.model_stripped);
  EXPECT_EQ(on.preds, off.preds);
}
