/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>
#include <Falcata/c_api.h>
#include <Falcata/dataset.h>
#include <Falcata/train_share_states.h>

#include <memory>
#include <vector>

#include <Falcata/cuda/cuda_row_data.hpp>

// CUDARowData::DivideCUDAFeatureGroups gives a column with more bins than a shared-memory partition holds a partition
// of its own. It used to push only that partition's end, so the columns already open before it were folded into the
// large column's partition, whose local histogram base is 0: their bins landed on top of the large column's first
// bins. Every column's partition base plus its local offset must be its global histogram offset, and the large column
// must be alone in its partition.
TEST(CUDARowData, LargeBinColumnClosesTheOpenPartition) {
  // columns: small, small, large (more distinct values than a partition's bins), small
  const int num_rows = 14000;  // column 2 gets more bins than a single-precision partition (6144)
  const int num_cols = 4;
  std::vector<double> x(static_cast<size_t>(num_rows) * num_cols);
  for (int r = 0; r < num_rows; ++r) {
    x[static_cast<size_t>(r) * num_cols + 0] = r % 10;
    x[static_cast<size_t>(r) * num_cols + 1] = (r * 7) % 12;
    x[static_cast<size_t>(r) * num_cols + 2] = r;
    x[static_cast<size_t>(r) * num_cols + 3] = (r * 3) % 9;
  }
  DatasetHandle handle = nullptr;
  ASSERT_EQ(FLC_DatasetCreateFromMat(x.data(), C_API_DTYPE_FLOAT64, num_rows, num_cols, 1,
                                     "verbosity=-1 max_bin=16000 min_data_in_bin=1 enable_bundle=false", nullptr,
                                     &handle),
            0);
  const auto* dataset = reinterpret_cast<const Falcata::Dataset*>(handle);
  ASSERT_EQ(dataset->num_features(), num_cols);

  const std::vector<int8_t> is_feature_used(num_cols, 1);
  std::unique_ptr<Falcata::TrainingShareStates> share_states(dataset->GetShareStates<false, 0>(
    nullptr, nullptr, is_feature_used, false, /*force_col_wise=*/false, /*force_row_wise=*/true, 0,
    /*is_cuda_tree_learner=*/true));
  const std::vector<uint32_t>& global_offsets = share_states->column_hist_offsets();
  ASSERT_EQ(global_offsets.size(), static_cast<size_t>(num_cols) + 1);

  Falcata::CUDARowData row_data(dataset, share_states.get(), 0, /*gpu_use_dp=*/false);
  row_data.Init(dataset, share_states.get());
  const uint32_t max_bins = static_cast<uint32_t>(row_data.shared_hist_size()) / 2;
  ASSERT_GT(global_offsets[3] - global_offsets[2], max_bins) << "column 2 must be a large-bin column";

  const std::vector<int>& columns = row_data.host_feature_partition_column_index_offsets();
  const std::vector<uint32_t>& bases = row_data.host_partition_hist_offsets();
  const std::vector<uint32_t>& local = row_data.host_column_hist_offsets();
  EXPECT_EQ(columns, (std::vector<int>{0, 2, 3, 4}));
  EXPECT_EQ(row_data.num_feature_partitions(), 3);
  EXPECT_EQ(row_data.NumLargeBinPartition(), 1);
  ASSERT_EQ(bases.size(), columns.size());
  for (size_t p = 0; p + 1 < columns.size(); ++p) {
    const bool large = columns[p + 1] - columns[p] == 1 &&
                       global_offsets[columns[p] + 1] - global_offsets[columns[p]] > max_bins;
    if (!large) {
      EXPECT_LE(bases[p + 1] - bases[p], max_bins) << "partition " << p;
    }
    for (int c = columns[p]; c < columns[p + 1]; ++c) {
      EXPECT_EQ(bases[p] + local[c], global_offsets[c]) << "partition " << p << " column " << c;
    }
  }
  EXPECT_EQ(FLC_DatasetFree(handle), 0);
}

// Verify on-device GPU transpose in CUDARowData (8-bit, 16-bit, and 4-bit packed)
// matches per-column FeatureIterator values across odd row counts, odd partition
// widths, mixed column bit widths (4/8/16-bit), and multiple 32-col tiles.
TEST(CUDARowData, OnDeviceTransposeMatchesHostAcrossBitWidths) {
  auto run_case = [](int num_rows, int num_cols, const char* params, bool expect_4bit, int expect_bit_type) {
    std::vector<float> x(static_cast<size_t>(num_rows) * num_cols);
    for (int r = 0; r < num_rows; ++r) {
      for (int c = 0; c < num_cols; ++c) {
        if (c % 3 == 0) {
          x[static_cast<size_t>(r) * num_cols + c] = static_cast<float>(r % 7);  // 4-bit column
        } else if (c % 3 == 1) {
          x[static_cast<size_t>(r) * num_cols + c] = static_cast<float>((r * 5 + c) % 41);
        } else {
          x[static_cast<size_t>(r) * num_cols + c] = static_cast<float>((r * 13 + c * 7) % 400);
        }
      }
    }
    DatasetHandle handle = nullptr;
    ASSERT_EQ(FLC_DatasetCreateFromMat(x.data(), C_API_DTYPE_FLOAT32, num_rows, num_cols, 1, params, nullptr, &handle),
              0);
    const auto* dataset = reinterpret_cast<const Falcata::Dataset*>(handle);
    ASSERT_EQ(dataset->num_features(), num_cols);
    const std::vector<int8_t> is_feature_used(num_cols, 1);
    std::unique_ptr<Falcata::TrainingShareStates> share_states(dataset->GetShareStates<false, 0>(
      nullptr, nullptr, is_feature_used, false, /*force_col_wise=*/false, /*force_row_wise=*/true, 0,
      /*is_cuda_tree_learner=*/true));
    Falcata::CUDARowData row_data(dataset, share_states.get(), 0, /*gpu_use_dp=*/false);
    row_data.Init(dataset, share_states.get());
    ASSERT_EQ(row_data.is_4bit_packed(), expect_4bit);
    ASSERT_EQ(row_data.bit_type(), expect_bit_type);

    const auto& part_cols = row_data.host_feature_partition_column_index_offsets();
    std::vector<std::unique_ptr<Falcata::BinIterator>> iters;
    for (int c = 0; c < num_cols; ++c) {
      iters.emplace_back(dataset->FeatureIterator(c));
    }
    if (expect_4bit) {
      const size_t total = row_data.dense_4bit_bytes();
      std::vector<uint8_t> host_buf(total);
      Falcata::CopyFromCUDADeviceToHost<uint8_t>(host_buf.data(), row_data.GetBin<uint8_t>(), total, __FILE__,
                                                 __LINE__);
      int byte_off = 0;
      for (size_t p = 0; p + 1 < part_cols.size(); ++p) {
        const int c0 = part_cols[p];
        const int w = part_cols[p + 1] - c0;
        const int pw = (w + 1) >> 1;
        const uint8_t* part = host_buf.data() + static_cast<size_t>(num_rows) * static_cast<size_t>(byte_off);
        for (int r = 0; r < num_rows; ++r) {
          for (int lc = 0; lc < w; ++lc) {
            const uint8_t got = (part[static_cast<size_t>(r) * pw + (lc >> 1)] >> ((lc & 1) << 2)) & 0xf;
            ASSERT_EQ(got, iters[c0 + lc]->RawGet(r)) << "4bit p=" << p << " r=" << r << " c=" << (c0 + lc);
          }
          if ((w & 1) != 0) {
            const uint8_t pad = (part[static_cast<size_t>(r) * pw + (pw - 1)] >> 4) & 0xf;
            ASSERT_EQ(pad, 0u) << "4bit odd-width high nibble not zero";
          }
        }
        byte_off += pw;
      }
    } else if (expect_bit_type == 8) {
      const size_t total = static_cast<size_t>(num_rows) * static_cast<size_t>(num_cols);
      std::vector<uint8_t> host_buf(total);
      Falcata::CopyFromCUDADeviceToHost<uint8_t>(host_buf.data(), row_data.GetBin<uint8_t>(), total, __FILE__,
                                                 __LINE__);
      for (size_t p = 0; p + 1 < part_cols.size(); ++p) {
        const int c0 = part_cols[p];
        const int w = part_cols[p + 1] - c0;
        const uint8_t* part = host_buf.data() + static_cast<size_t>(num_rows) * static_cast<size_t>(c0);
        for (int r = 0; r < num_rows; ++r) {
          for (int lc = 0; lc < w; ++lc) {
            ASSERT_EQ(part[static_cast<size_t>(r) * w + lc], iters[c0 + lc]->RawGet(r))
                << "8bit p=" << p << " r=" << r << " c=" << (c0 + lc);
          }
        }
      }
    } else {
      const size_t total = static_cast<size_t>(num_rows) * static_cast<size_t>(num_cols);
      std::vector<uint16_t> host_buf(total);
      Falcata::CopyFromCUDADeviceToHost<uint16_t>(host_buf.data(), row_data.GetBin<uint16_t>(), total, __FILE__,
                                                  __LINE__);
      for (size_t p = 0; p + 1 < part_cols.size(); ++p) {
        const int c0 = part_cols[p];
        const int w = part_cols[p + 1] - c0;
        const uint16_t* part = host_buf.data() + static_cast<size_t>(num_rows) * static_cast<size_t>(c0);
        for (int r = 0; r < num_rows; ++r) {
          for (int lc = 0; lc < w; ++lc) {
            ASSERT_EQ(part[static_cast<size_t>(r) * w + lc], iters[c0 + lc]->RawGet(r))
                << "16bit p=" << p << " r=" << r << " c=" << (c0 + lc);
          }
        }
      }
    }
    EXPECT_EQ(FLC_DatasetFree(handle), 0);
  };

  run_case(107, 67, "verbosity=-1 device=cuda max_bin=15 min_data_in_bin=1 enable_bundle=false", true, 8);
  run_case(107, 67, "verbosity=-1 device=cuda max_bin=63 min_data_in_bin=1 enable_bundle=false", false, 8);
  run_case(503, 15, "verbosity=-1 device=cuda max_bin=511 min_data_in_bin=1 enable_bundle=false", false, 16);
}
