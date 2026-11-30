/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>
#include <Falcata/c_api.h>
#include <Falcata/dataset.h>
#include <Falcata/falcata_plan.h>
#include <Falcata/train_share_states.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include <Falcata/cuda/cuda_column_data.hpp>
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

// Verify on-device GPU transpose in CUDARowData (4-bit packed, 8-bit, 16-bit,
// and 32-bit) matches per-column FeatureIterator values across odd row counts,
// odd non-final partition widths, mixed column bit widths, direct-pinned
// uploads, and fallback gates (CPU dataset / compact view active).
TEST(CUDARowData, OnDeviceTransposeMatchesHostAcrossBitWidths) {
  auto run_case = [](int num_rows, int num_cols, const char* params, bool expect_4bit, int expect_bit_type,
                     bool expect_device_transpose, bool require_odd_nonfinal_part = false,
                     bool uniform_186_bins = false) {
    std::vector<float> x(static_cast<size_t>(num_rows) * num_cols);
    for (int r = 0; r < num_rows; ++r) {
      for (int c = 0; c < num_cols; ++c) {
        if (uniform_186_bins) {
          x[static_cast<size_t>(r) * num_cols + c] = static_cast<float>((r + c * 3) % 186);
        } else if (expect_bit_type == 32 && c == 0) {
          x[static_cast<size_t>(r) * num_cols + c] = static_cast<float>(r);
        } else if (c % 3 == 0) {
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
    EXPECT_EQ(row_data.used_device_transpose(), expect_device_transpose);
    if (!expect_device_transpose) {
      EXPECT_FALSE(dataset->has_cuda_column_data());
    }

    const auto& part_cols = row_data.host_feature_partition_column_index_offsets();
    if (require_odd_nonfinal_part) {
      ASSERT_GE(part_cols.size(), 3u);
      EXPECT_EQ((part_cols[1] - part_cols[0]) % 2, 1) << "first partition width must be odd";
    }
    std::vector<std::unique_ptr<Falcata::BinIterator>> iters;
    for (int c = 0; c < num_cols; ++c) {
      iters.emplace_back(dataset->FeatureIterator(c));
    }
    const int row_step = num_rows > 10000 ? 97 : 1;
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
        for (int r = 0; r < num_rows; r += row_step) {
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
        for (int r = 0; r < num_rows; r += row_step) {
          for (int lc = 0; lc < w; ++lc) {
            ASSERT_EQ(part[static_cast<size_t>(r) * w + lc], iters[c0 + lc]->RawGet(r))
                << "8bit p=" << p << " r=" << r << " c=" << (c0 + lc);
          }
        }
      }
    } else if (expect_bit_type == 16) {
      const size_t total = static_cast<size_t>(num_rows) * static_cast<size_t>(num_cols);
      std::vector<uint16_t> host_buf(total);
      Falcata::CopyFromCUDADeviceToHost<uint16_t>(host_buf.data(), row_data.GetBin<uint16_t>(), total, __FILE__,
                                                  __LINE__);
      for (size_t p = 0; p + 1 < part_cols.size(); ++p) {
        const int c0 = part_cols[p];
        const int w = part_cols[p + 1] - c0;
        const uint16_t* part = host_buf.data() + static_cast<size_t>(num_rows) * static_cast<size_t>(c0);
        for (int r = 0; r < num_rows; r += row_step) {
          for (int lc = 0; lc < w; ++lc) {
            ASSERT_EQ(part[static_cast<size_t>(r) * w + lc], iters[c0 + lc]->RawGet(r))
                << "16bit p=" << p << " r=" << r << " c=" << (c0 + lc);
          }
        }
      }
    } else {
      const size_t total = static_cast<size_t>(num_rows) * static_cast<size_t>(num_cols);
      std::vector<uint32_t> host_buf(total);
      Falcata::CopyFromCUDADeviceToHost<uint32_t>(host_buf.data(), row_data.GetBin<uint32_t>(), total, __FILE__,
                                                  __LINE__);
      for (size_t p = 0; p + 1 < part_cols.size(); ++p) {
        const int c0 = part_cols[p];
        const int w = part_cols[p + 1] - c0;
        const uint32_t* part = host_buf.data() + static_cast<size_t>(num_rows) * static_cast<size_t>(c0);
        for (int r = 0; r < num_rows; r += row_step) {
          for (int lc = 0; lc < w; ++lc) {
            ASSERT_EQ(part[static_cast<size_t>(r) * w + lc], iters[c0 + lc]->RawGet(r))
                << "32bit p=" << p << " r=" << r << " c=" << (c0 + lc);
          }
        }
      }
    }
    EXPECT_EQ(FLC_DatasetFree(handle), 0);
  };

  run_case(107, 67, "verbosity=-1 device=cuda max_bin=15 min_data_in_bin=1 enable_bundle=false", true, 8, true);
  run_case(107, 67, "verbosity=-1 device=cuda max_bin=63 min_data_in_bin=1 enable_bundle=false", false, 8, true);
  run_case(503, 15, "verbosity=-1 device=cuda max_bin=511 min_data_in_bin=1 enable_bundle=false", false, 16, true);
  // 32-bit bins + direct-pinned columns (>= 64 KiB each).
  run_case(70003, 4, "verbosity=-1 device=cuda max_bin=70005 min_data_in_bin=1 enable_bundle=false", false, 32, true);
  // Odd-width non-final partition: 186 bins/col -> floor(6144/186) = 33 cols in partition 0, 7 in partition 1.
  run_case(300, 40, "verbosity=-1 device=cuda max_bin=185 min_data_in_bin=1 enable_bundle=false", false, 8, true,
           /*require_odd_nonfinal_part=*/true, /*uniform_186_bins=*/true);
  // Fallback: CPU dataset must not use GPU transpose or trigger lazy CUDA column upload.
  run_case(107, 17, "verbosity=-1 device=cpu max_bin=63 min_data_in_bin=1 enable_bundle=false", false, 8, false);
}

// cuda_plan key dense_vec_narrow: the on-device column-to-row transpose writes the padded row matrix (16-byte rows
// for 13 columns, zero padding) byte for byte as the host build does.
TEST(CUDARowData, OnDeviceTransposeWritesDenseVecNarrowPaddedRows) {
  Falcata::FalcataPlan& plan = Falcata::FalcataPlan::Mutable();
  const Falcata::FalcataPlan saved_plan = plan;
  ASSERT_EQ(setenv("FALCATA_TEST_FORCE_DENSE_VEC_NARROW", "1", 1), 0);
  const int num_rows = 1003;
  const int num_cols = 13;
  std::vector<float> x(static_cast<size_t>(num_rows) * num_cols);
  for (int r = 0; r < num_rows; ++r) {
    for (int c = 0; c < num_cols; ++c) {
      x[static_cast<size_t>(r) * num_cols + c] = static_cast<float>((r * 5 + c * 7) % 41);
    }
  }
  auto build = [&](const char* params, bool expect_device_transpose, std::vector<uint8_t>* out) {
    DatasetHandle handle = nullptr;
    ASSERT_EQ(FLC_DatasetCreateFromMat(x.data(), C_API_DTYPE_FLOAT32, num_rows, num_cols, 1, params, nullptr,
                                       &handle), 0);
    const auto* dataset = reinterpret_cast<const Falcata::Dataset*>(handle);
    // (after the Dataset: constructing it resolves the plan from its parameters)
    plan.quant_training = true;
    plan.dense_vec_narrow = true;
    const std::vector<int8_t> is_feature_used(num_cols, 1);
    std::unique_ptr<Falcata::TrainingShareStates> share_states(dataset->GetShareStates<false, 0>(
      nullptr, nullptr, is_feature_used, false, /*force_col_wise=*/false, /*force_row_wise=*/true, 0,
      /*is_cuda_tree_learner=*/true));
    Falcata::CUDARowData row_data(dataset, share_states.get(), 0, /*gpu_use_dp=*/false);
    row_data.Init(dataset, share_states.get());
    ASSERT_FALSE(row_data.is_4bit_packed());
    ASSERT_EQ(row_data.bit_type(), 8);
    ASSERT_EQ(row_data.host_feature_partition_column_index_offsets().size(), 2u);
    ASSERT_EQ(row_data.dense_row_stride(), 16);
    EXPECT_EQ(row_data.used_device_transpose(), expect_device_transpose);
    out->resize(static_cast<size_t>(num_rows) * 16);
    Falcata::CopyFromCUDADeviceToHost<uint8_t>(out->data(), row_data.GetBin<uint8_t>(), out->size(), __FILE__,
                                               __LINE__);
    for (int c = 0; c < num_cols; ++c) {
      std::unique_ptr<Falcata::BinIterator> it(dataset->FeatureIterator(c));
      for (int r = 0; r < num_rows; ++r) {
        ASSERT_EQ((*out)[static_cast<size_t>(r) * 16 + c], it->RawGet(r)) << "r=" << r << " c=" << c;
      }
    }
    for (int r = 0; r < num_rows; ++r) {
      for (int c = num_cols; c < 16; ++c) {
        ASSERT_EQ((*out)[static_cast<size_t>(r) * 16 + c], 0u) << "padding r=" << r << " c=" << c;
      }
    }
    EXPECT_EQ(FLC_DatasetFree(handle), 0);
  };
  std::vector<uint8_t> device_rows;
  std::vector<uint8_t> host_rows;
  build("verbosity=-1 device=cuda max_bin=63 min_data_in_bin=1 enable_bundle=false", true, &device_rows);
  build("verbosity=-1 device=cpu max_bin=63 min_data_in_bin=1 enable_bundle=false", false, &host_rows);
  EXPECT_EQ(device_rows, host_rows);
  unsetenv("FALCATA_TEST_FORCE_DENSE_VEC_NARROW");
  plan = saved_plan;
}

// Verify CUDARowData falls back to host transpose when a per-tree compact view
// is active on CUDAColumnData, and resumes GPU transpose after restoring.
TEST(CUDARowData, CompactViewActiveFallsBackToHostTranspose) {
  const int num_rows = 128;
  const int num_cols = 8;
  std::vector<float> x(static_cast<size_t>(num_rows) * num_cols);
  for (int r = 0; r < num_rows; ++r) {
    for (int c = 0; c < num_cols; ++c) {
      x[static_cast<size_t>(r) * num_cols + c] = static_cast<float>((r * 3 + c) % 31);
    }
  }
  DatasetHandle handle = nullptr;
  ASSERT_EQ(FLC_DatasetCreateFromMat(
      x.data(), C_API_DTYPE_FLOAT32, num_rows, num_cols, 1,
      "verbosity=-1 device=cuda max_bin=63 min_data_in_bin=1 enable_bundle=false", nullptr, &handle), 0);
  const auto* dataset = reinterpret_cast<const Falcata::Dataset*>(handle);
  auto* col_data = const_cast<Falcata::CUDAColumnData*>(dataset->cuda_column_data());
  ASSERT_NE(col_data, nullptr);

  Falcata::CUDAVector<uint8_t> compact_buf(static_cast<size_t>(num_rows) * 2);
  std::vector<int> col_to_slot(num_cols, -1);
  col_to_slot[0] = 0;
  col_to_slot[1] = 1;
  col_data->SetCompactColumnView(col_to_slot, compact_buf.RawData(), static_cast<size_t>(num_rows));
  ASSERT_FALSE(col_data->original_column_view_active());

  const std::vector<int8_t> is_feature_used(num_cols, 1);
  std::unique_ptr<Falcata::TrainingShareStates> share_states(dataset->GetShareStates<false, 0>(
      nullptr, nullptr, is_feature_used, false, /*force_col_wise=*/false, /*force_row_wise=*/true, 0,
      /*is_cuda_tree_learner=*/true));
  Falcata::CUDARowData row_data_fallback(dataset, share_states.get(), 0, /*gpu_use_dp=*/false);
  row_data_fallback.Init(dataset, share_states.get());
  EXPECT_FALSE(row_data_fallback.used_device_transpose());

  col_data->RestoreOriginalColumnView();
  ASSERT_TRUE(col_data->original_column_view_active());
  Falcata::CUDARowData row_data_gpu(dataset, share_states.get(), 0, /*gpu_use_dp=*/false);
  row_data_gpu.Init(dataset, share_states.get());
  EXPECT_TRUE(row_data_gpu.used_device_transpose());
  EXPECT_EQ(FLC_DatasetFree(handle), 0);
}

// Exercise every branch of CUDAColumnData::TryInitDenseColumnBatches:
// (1) multi-column direct-pinned async DMA (>= 64 KiB pinned columns),
// (2) single-column pageable direct upload (> 32 MiB column),
// (3) pinned 2-buffer staging ring with wrap-around event wait (>= 3 packed batches).
TEST(CUDAColumnData, BatchedUploadPathsMatchHost) {
  auto make_init_meta = [](int ncols,
                           std::vector<uint32_t>* max_bin,
                           std::vector<uint32_t>* min_bin,
                           std::vector<uint32_t>* offset,
                           std::vector<uint32_t>* mfb,
                           std::vector<uint32_t>* def_bin,
                           std::vector<uint8_t>* mz,
                           std::vector<uint8_t>* mna,
                           std::vector<uint8_t>* mfbz,
                           std::vector<uint8_t>* mfbna,
                           std::vector<int>* f2c) {
    max_bin->assign(ncols, 15);
    min_bin->assign(ncols, 0);
    offset->assign(ncols, 0);
    mfb->assign(ncols, 0);
    def_bin->assign(ncols, 0);
    mz->assign(ncols, 0);
    mna->assign(ncols, 0);
    mfbz->assign(ncols, 0);
    mfbna->assign(ncols, 0);
    f2c->resize(ncols);
    for (int c = 0; c < ncols; ++c) (*f2c)[c] = c;
  };

  // Case 1: direct-pinned multi-column async DMA (6 pinned columns, 100 KiB each).
  {
    const Falcata::data_size_t nrows = 100000;
    const int ncols = 6;
    std::vector<uint8_t*> pinned_cols(ncols, nullptr);
    std::vector<const void*> col_ptrs(ncols, nullptr);
    std::vector<Falcata::BinIterator*> iters(ncols, nullptr);
    std::vector<uint8_t> bit_types(ncols, 8);
    for (int c = 0; c < ncols; ++c) {
      void* p = nullptr;
      ASSERT_EQ(cudaHostAlloc(&p, static_cast<size_t>(nrows), cudaHostAllocDefault), cudaSuccess);
      pinned_cols[c] = static_cast<uint8_t*>(p);
      for (Falcata::data_size_t r = 0; r < nrows; ++r) {
        pinned_cols[c][r] = static_cast<uint8_t>((r * 7 + c * 13) & 0xff);
      }
      col_ptrs[c] = pinned_cols[c];
    }
    std::vector<uint32_t> max_bin, min_bin, offset, mfb, def_bin;
    std::vector<uint8_t> mz, mna, mfbz, mfbna;
    std::vector<int> f2c;
    make_init_meta(ncols, &max_bin, &min_bin, &offset, &mfb, &def_bin, &mz, &mna, &mfbz, &mfbna, &f2c);
    Falcata::CUDAColumnData cuda_cols(nrows, 0);
    cuda_cols.Init(ncols, col_ptrs, iters, bit_types, max_bin, min_bin, offset, mfb, def_bin, mz, mna, mfbz, mfbna,
                   f2c);
    std::vector<uint8_t> got(static_cast<size_t>(nrows));
    for (int c = 0; c < ncols; ++c) {
      Falcata::CopyFromCUDADeviceToHost<uint8_t>(got.data(), cuda_cols.GetColumnData(c), static_cast<size_t>(nrows),
                                                 __FILE__, __LINE__);
      EXPECT_EQ(std::memcmp(got.data(), pinned_cols[c], static_cast<size_t>(nrows)), 0) << "pinned col " << c;
      cudaFreeHost(pinned_cols[c]);
    }
  }

  // Case 2: single-column pageable direct + 3 packed batches across 2-buffer pinned staging ring.
  // nrows = 10,000,000: bit types [32, 32, 16, 16, 16, 16, 16, 4] -> sizes [40, 40, 20, 20, 20, 20, 20, 5] MiB:
  //   Batch 0: [col 0] (40 MiB, single-column direct pageable)
  //   Batch 1: [col 1, col 2] (60 MiB, packed #0, ring buf 0)
  //   Batch 2: [col 3, col 4, col 5] (60 MiB, packed #1, ring buf 1)
  //   Batch 3: [col 6, col 7] (25 MiB, packed #2, ring buf 0 -> event wait!)
  {
    const Falcata::data_size_t nrows = 10000000;
    const std::vector<uint8_t> bit_types = {32, 32, 16, 16, 16, 16, 16, 4};
    const int ncols = static_cast<int>(bit_types.size());
    std::vector<std::vector<uint8_t>> host_cols(ncols);
    std::vector<const void*> col_ptrs(ncols, nullptr);
    std::vector<Falcata::BinIterator*> iters(ncols, nullptr);
    for (int c = 0; c < ncols; ++c) {
      const size_t bytes = (static_cast<size_t>(nrows) * bit_types[c] + 7) / 8;
      host_cols[c].resize(bytes);
      // Stamp start, middle, and tail sentinels to verify every batch transfer cheaply.
      for (size_t off : {size_t{0}, bytes / 4, bytes / 2, bytes - 64}) {
        for (size_t k = 0; k < 64 && off + k < bytes; ++k) {
          host_cols[c][off + k] = static_cast<uint8_t>((c * 37 + off + k * 11) & 0xff);
        }
      }
      col_ptrs[c] = host_cols[c].data();
    }
    std::vector<uint32_t> max_bin, min_bin, offset, mfb, def_bin;
    std::vector<uint8_t> mz, mna, mfbz, mfbna;
    std::vector<int> f2c;
    make_init_meta(ncols, &max_bin, &min_bin, &offset, &mfb, &def_bin, &mz, &mna, &mfbz, &mfbna, &f2c);
    Falcata::CUDAColumnData cuda_cols(nrows, 0);
    cuda_cols.Init(ncols, col_ptrs, iters, bit_types, max_bin, min_bin, offset, mfb, def_bin, mz, mna, mfbz, mfbna,
                   f2c);
    EXPECT_EQ(cuda_cols.column_bit_type(7), Falcata::kNibbleColumnBitType);
    std::vector<uint8_t> got(64);
    for (int c = 0; c < ncols; ++c) {
      const size_t bytes = host_cols[c].size();
      const uint8_t* d_col = cuda_cols.GetColumnData(c);
      ASSERT_NE(d_col, nullptr) << "col " << c;
      for (size_t off : {size_t{0}, bytes / 4, bytes / 2, bytes - 64}) {
        const size_t len = std::min(size_t{64}, bytes - off);
        Falcata::CopyFromCUDADeviceToHost<uint8_t>(got.data(), d_col + off, len, __FILE__, __LINE__);
        EXPECT_EQ(std::memcmp(got.data(), host_cols[c].data() + off, len), 0)
            << "multi-batch col " << c << " off " << off;
      }
    }
  }
}
