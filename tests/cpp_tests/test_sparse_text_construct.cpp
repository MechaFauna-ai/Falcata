/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>
#include <Falcata/c_api.h>
#include <Falcata/dataset.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>  // NOLINT(build/c++17) -- test uses std::filesystem::temp_directory_path.
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

struct ScopedDatasetHandle {
  DatasetHandle h = nullptr;
  ~ScopedDatasetHandle() {
    if (h != nullptr) {
      FLC_DatasetFree(h);
    }
  }
};

struct TempFileGuard {
  std::string path;
  explicit TempFileGuard(std::string p) : path(std::move(p)) {}
  ~TempFileGuard() {
    if (!path.empty()) {
      std::remove(path.c_str());
    }
  }
};

std::string MakeTempPath(const std::string& name) {
  auto dir = std::filesystem::temp_directory_path();
  return (dir / ("falcata_test_" + name)).string();
}

std::vector<char> SaveBinaryBytes(DatasetHandle handle, const std::string& tag) {
  TempFileGuard f(MakeTempPath(tag + ".bin"));
  EXPECT_EQ(FLC_DatasetSaveBinary(handle, f.path.c_str()), 0);
  std::ifstream in(f.path, std::ios::binary | std::ios::ate);
  EXPECT_TRUE(in.is_open());
  const std::streamsize sz = in.tellg();
  in.seekg(0, std::ios::beg);
  std::vector<char> bytes(static_cast<size_t>(sz));
  if (sz > 0) {
    in.read(bytes.data(), sz);
  }
  return bytes;
}

void ExpectDatasetsEqual(const Falcata::Dataset* da, const Falcata::Dataset* db, bool same_groups = true) {
  ASSERT_EQ(da->num_data(), db->num_data());
  ASSERT_EQ(da->num_features(), db->num_features());
  if (same_groups) {
    ASSERT_EQ(da->num_feature_groups(), db->num_feature_groups());
  }
  for (int f = 0; f < da->num_features(); ++f) {
    std::unique_ptr<Falcata::BinIterator> ia(da->FeatureIterator(f));
    std::unique_ptr<Falcata::BinIterator> ib(db->FeatureIterator(f));
    for (Falcata::data_size_t r = 0; r < da->num_data(); ++r) {
      if (same_groups) {
        ASSERT_EQ(ia->RawGet(r), ib->RawGet(r)) << "f=" << f << " r=" << r;
      } else {
        ASSERT_EQ(ia->Get(r), ib->Get(r)) << "f=" << f << " r=" << r;
      }
    }
  }
  ASSERT_EQ(da->has_raw(), db->has_raw());
  if (da->has_raw()) {
    for (int f = 0; f < da->num_features(); ++f) {
      if (da->FeatureBinMapper(f)->bin_type() == Falcata::BinType::CategoricalBin) {
        continue;
      }
      const float* ra = da->raw_index(f);
      const float* rb = db->raw_index(f);
      ASSERT_NE(ra, nullptr);
      ASSERT_NE(rb, nullptr);
      for (Falcata::data_size_t r = 0; r < da->num_data(); ++r) {
        if (std::isnan(ra[r])) {
          ASSERT_TRUE(std::isnan(rb[r])) << "raw f=" << f << " r=" << r;
        } else {
          ASSERT_EQ(ra[r], rb[r]) << "raw f=" << f << " r=" << r;
        }
      }
    }
  }
}

struct SparseMatrixData {
  int32_t nrow = 0;
  int32_t ncol = 0;
  std::vector<int32_t> csr_indptr32;
  std::vector<int64_t> csr_indptr64;
  std::vector<int32_t> csr_indices;
  std::vector<float> csr_data32;
  std::vector<double> csr_data64;

  std::vector<int32_t> csc_indptr32;
  std::vector<int64_t> csc_indptr64;
  std::vector<int32_t> csc_indices;
  std::vector<float> csc_data32;
  std::vector<double> csc_data64;
};

SparseMatrixData BuildMixedSparseMatrix(int32_t nrow, int32_t ncol) {
  SparseMatrixData m;
  m.nrow = nrow;
  m.ncol = ncol;
  std::vector<std::vector<std::pair<int32_t, double>>> cols(static_cast<size_t>(ncol));
  m.csr_indptr32.reserve(static_cast<size_t>(nrow) + 1);
  m.csr_indptr64.reserve(static_cast<size_t>(nrow) + 1);
  m.csr_indptr32.push_back(0);
  m.csr_indptr64.push_back(0);

  for (int32_t r = 0; r < nrow; ++r) {
    // Every 23rd row is completely empty.
    if (r % 23 != 0) {
      for (int32_t c = 0; c < ncol; ++c) {
        if (c == 0) {
          continue;  // completely empty column
        }
        bool store = false;
        double val = 0.0;
        if (c == 1) {
          // Dense-ish column where non-zero dominates -> GetDefaultBin() != GetMostFreqBin()
          if (r % 5 != 0) {
            store = true;
            val = 1.0 + static_cast<double>(r % 4);
          }
        } else if (c == 2) {
          // Categorical column with NaNs
          if (r % 3 != 0) {
            store = true;
            val = (r % 17 == 0) ? std::numeric_limits<double>::quiet_NaN()
                                : static_cast<double>(r % 7);
          }
        } else if (c == 3) {
          // Explicit stored zeros mixed with nonzeros
          if (r % 4 == 0) {
            store = true;
            val = (r % 8 == 0) ? 0.0 : static_cast<double>((r % 13) - 6);
          }
        } else if (c >= 4 && c < 14) {
          // 10 mutually exclusive sparse columns -> exercises EFB bundling
          if ((r % 10) == (c - 4) && (r % 2 == 0)) {
            store = true;
            val = 1.0 + static_cast<double>(r % 5);
          }
        } else {
          // Sparse numerical columns with occasional NaNs
          if (((r * 31 + c * 17) % 19) == 0) {
            store = true;
            val = ((r + c) % 29 == 0)
                      ? std::numeric_limits<double>::quiet_NaN()
                      : static_cast<double>(((r * 13 + c * 7) % 101) - 50) * 0.25;
          }
        }
        if (store) {
          m.csr_indices.push_back(c);
          m.csr_data32.push_back(static_cast<float>(val));
          m.csr_data64.push_back(val);
          cols[static_cast<size_t>(c)].emplace_back(r, val);
        }
      }
    }
    m.csr_indptr32.push_back(static_cast<int32_t>(m.csr_indices.size()));
    m.csr_indptr64.push_back(static_cast<int64_t>(m.csr_indices.size()));
  }

  m.csc_indptr32.reserve(static_cast<size_t>(ncol) + 1);
  m.csc_indptr64.reserve(static_cast<size_t>(ncol) + 1);
  m.csc_indptr32.push_back(0);
  m.csc_indptr64.push_back(0);
  for (int32_t c = 0; c < ncol; ++c) {
    for (const auto& kv : cols[static_cast<size_t>(c)]) {
      m.csc_indices.push_back(kv.first);
      m.csc_data32.push_back(static_cast<float>(kv.second));
      m.csc_data64.push_back(kv.second);
    }
    m.csc_indptr32.push_back(static_cast<int32_t>(m.csc_indices.size()));
    m.csc_indptr64.push_back(static_cast<int64_t>(m.csc_indices.size()));
  }
  return m;
}

}  // namespace

TEST(SparseTextConstruct, RowPushScratchGenerationAndWraparound) {
  Falcata::Dataset::RowPushScratch scratch;
  scratch.Prepare(16);
  EXPECT_FALSE(scratch.IsMarked(3));
  scratch.Mark(3);
  EXPECT_TRUE(scratch.IsMarked(3));
  EXPECT_FALSE(scratch.IsMarked(4));

  scratch.Prepare(16);
  EXPECT_FALSE(scratch.IsMarked(3));
  scratch.Mark(15);
  EXPECT_TRUE(scratch.IsMarked(15));

  // Force uint32 wraparound: gen == UINT32_MAX -> Prepare clears seen_gen and resets gen = 1
  scratch.gen = std::numeric_limits<uint32_t>::max();
  scratch.seen_gen[7] = 1u;
  scratch.Prepare(16);
  EXPECT_EQ(scratch.gen, 1u);
  EXPECT_FALSE(scratch.IsMarked(7));
  EXPECT_FALSE(scratch.IsMarked(15));
  scratch.Mark(7);
  EXPECT_TRUE(scratch.IsMarked(7));
}

TEST(SparseTextConstruct, CSRAndCSCTypedBitIdenticalParity) {
  const auto m = BuildMixedSparseMatrix(1200, 32);

  const std::vector<std::string> base_params = {
      "verbosity=-1 categorical_feature=2 max_bin=63 min_data_in_bin=1 bin_construct_sample_cnt=600",
      "verbosity=-1 categorical_feature=2 max_bin=63 min_data_in_bin=1 bin_construct_sample_cnt=600 zero_as_missing=true",
      "verbosity=-1 categorical_feature=2 max_bin=63 min_data_in_bin=1 bin_construct_sample_cnt=600 enable_bundle=false",
      "verbosity=-1 categorical_feature=2 max_bin=63 min_data_in_bin=1 bin_construct_sample_cnt=2000 linear_tree=true",
  };

  for (size_t pi = 0; pi < base_params.size(); ++pi) {
    const std::string p1 = base_params[pi] + " num_threads=1";
    const std::string p4 = base_params[pi] + " num_threads=4";

    // CSR float32 int32 (1 thread vs 4 threads) and int64 indptr
    ScopedDatasetHandle csr_f32_t1, csr_f32_t4, csr_f32_i64, csr_f32_valid;
    ASSERT_EQ(FLC_DatasetCreateFromCSR(m.csr_indptr32.data(), C_API_DTYPE_INT32, m.csr_indices.data(),
                                       m.csr_data32.data(), C_API_DTYPE_FLOAT32,
                                       static_cast<int64_t>(m.csr_indptr32.size()),
                                       static_cast<int64_t>(m.csr_data32.size()), m.ncol,
                                       p1.c_str(), nullptr, &csr_f32_t1.h), 0);
    ASSERT_EQ(FLC_DatasetCreateFromCSR(m.csr_indptr32.data(), C_API_DTYPE_INT32, m.csr_indices.data(),
                                       m.csr_data32.data(), C_API_DTYPE_FLOAT32,
                                       static_cast<int64_t>(m.csr_indptr32.size()),
                                       static_cast<int64_t>(m.csr_data32.size()), m.ncol,
                                       p4.c_str(), nullptr, &csr_f32_t4.h), 0);
    ASSERT_EQ(FLC_DatasetCreateFromCSR(m.csr_indptr64.data(), C_API_DTYPE_INT64, m.csr_indices.data(),
                                       m.csr_data32.data(), C_API_DTYPE_FLOAT32,
                                       static_cast<int64_t>(m.csr_indptr64.size()),
                                       static_cast<int64_t>(m.csr_data32.size()), m.ncol,
                                       p4.c_str(), nullptr, &csr_f32_i64.h), 0);
    ASSERT_EQ(FLC_DatasetCreateFromCSR(m.csr_indptr32.data(), C_API_DTYPE_INT32, m.csr_indices.data(),
                                       m.csr_data32.data(), C_API_DTYPE_FLOAT32,
                                       static_cast<int64_t>(m.csr_indptr32.size()),
                                       static_cast<int64_t>(m.csr_data32.size()), m.ncol,
                                       p4.c_str(), csr_f32_t1.h, &csr_f32_valid.h), 0);

    const auto* ds_t1 = reinterpret_cast<const Falcata::Dataset*>(csr_f32_t1.h);
    ExpectDatasetsEqual(ds_t1, reinterpret_cast<const Falcata::Dataset*>(csr_f32_t4.h));
    ExpectDatasetsEqual(ds_t1, reinterpret_cast<const Falcata::Dataset*>(csr_f32_i64.h));
    ExpectDatasetsEqual(ds_t1, reinterpret_cast<const Falcata::Dataset*>(csr_f32_valid.h), /*same_groups=*/false);

    const auto bytes_t1 = SaveBinaryBytes(csr_f32_t1.h, "csr_t1_" + std::to_string(pi));
    const auto bytes_t4 = SaveBinaryBytes(csr_f32_t4.h, "csr_t4_" + std::to_string(pi));
    const auto bytes_i64 = SaveBinaryBytes(csr_f32_i64.h, "csr_i64_" + std::to_string(pi));
    EXPECT_EQ(bytes_t1, bytes_t4);
    EXPECT_EQ(bytes_t1, bytes_i64);

    // CSRFunc parity against CSR
    ScopedDatasetHandle csr_func;
    std::function<void(int, std::vector<std::pair<int, double>>&)> get_row_fun =
        [&](int idx, std::vector<std::pair<int, double>>& out) {
          out.clear();
          for (int32_t k = m.csr_indptr32[idx]; k < m.csr_indptr32[idx + 1]; ++k) {
            out.emplace_back(m.csr_indices[k], static_cast<double>(m.csr_data32[k]));
          }
        };
    ASSERT_EQ(FLC_DatasetCreateFromCSRFunc(&get_row_fun, m.nrow, m.ncol, p4.c_str(), nullptr, &csr_func.h), 0);
    ExpectDatasetsEqual(ds_t1, reinterpret_cast<const Falcata::Dataset*>(csr_func.h));

    // Chunked FLC_DatasetPushRowsByCSR parity
    ScopedDatasetHandle csr_pushed;
    ASSERT_EQ(FLC_DatasetCreateByReference(csr_f32_t1.h, m.nrow, &csr_pushed.h), 0);
    const int32_t split = 513;
    std::vector<int32_t> part2_indptr(static_cast<size_t>(m.nrow - split) + 1);
    const int32_t base_off = m.csr_indptr32[split];
    for (int32_t r = split; r <= m.nrow; ++r) {
      part2_indptr[static_cast<size_t>(r - split)] = m.csr_indptr32[r] - base_off;
    }
    ASSERT_EQ(FLC_DatasetPushRowsByCSR(csr_pushed.h, m.csr_indptr32.data(), C_API_DTYPE_INT32,
                                       m.csr_indices.data(), m.csr_data32.data(), C_API_DTYPE_FLOAT32,
                                       static_cast<int64_t>(split) + 1, base_off, m.ncol, 0), 0);
    ASSERT_EQ(FLC_DatasetPushRowsByCSR(csr_pushed.h, part2_indptr.data(), C_API_DTYPE_INT32,
                                       m.csr_indices.data() + base_off, m.csr_data32.data() + base_off,
                                       C_API_DTYPE_FLOAT32, static_cast<int64_t>(part2_indptr.size()),
                                       static_cast<int64_t>(m.csr_data32.size()) - base_off, m.ncol, split), 0);
    ExpectDatasetsEqual(ds_t1, reinterpret_cast<const Falcata::Dataset*>(csr_pushed.h), /*same_groups=*/false);
    ExpectDatasetsEqual(reinterpret_cast<const Falcata::Dataset*>(csr_f32_valid.h),
                        reinterpret_cast<const Falcata::Dataset*>(csr_pushed.h), /*same_groups=*/true);

    // CSC float32 (int32 & int64 col_ptr, 1 vs 4 threads, reference valid) parity vs CSR
    ScopedDatasetHandle csc_f32_t1, csc_f32_t4, csc_f32_i64, csc_f32_valid;
    ASSERT_EQ(FLC_DatasetCreateFromCSC(m.csc_indptr32.data(), C_API_DTYPE_INT32, m.csc_indices.data(),
                                       m.csc_data32.data(), C_API_DTYPE_FLOAT32,
                                       static_cast<int64_t>(m.csc_indptr32.size()),
                                       static_cast<int64_t>(m.csc_data32.size()), m.nrow,
                                       p1.c_str(), nullptr, &csc_f32_t1.h), 0);
    ASSERT_EQ(FLC_DatasetCreateFromCSC(m.csc_indptr32.data(), C_API_DTYPE_INT32, m.csc_indices.data(),
                                       m.csc_data32.data(), C_API_DTYPE_FLOAT32,
                                       static_cast<int64_t>(m.csc_indptr32.size()),
                                       static_cast<int64_t>(m.csc_data32.size()), m.nrow,
                                       p4.c_str(), nullptr, &csc_f32_t4.h), 0);
    ASSERT_EQ(FLC_DatasetCreateFromCSC(m.csc_indptr64.data(), C_API_DTYPE_INT64, m.csc_indices.data(),
                                       m.csc_data32.data(), C_API_DTYPE_FLOAT32,
                                       static_cast<int64_t>(m.csc_indptr64.size()),
                                       static_cast<int64_t>(m.csc_data32.size()), m.nrow,
                                       p4.c_str(), nullptr, &csc_f32_i64.h), 0);
    ASSERT_EQ(FLC_DatasetCreateFromCSC(m.csc_indptr32.data(), C_API_DTYPE_INT32, m.csc_indices.data(),
                                       m.csc_data32.data(), C_API_DTYPE_FLOAT32,
                                       static_cast<int64_t>(m.csc_indptr32.size()),
                                       static_cast<int64_t>(m.csc_data32.size()), m.nrow,
                                       p4.c_str(), csc_f32_t1.h, &csc_f32_valid.h), 0);
    ExpectDatasetsEqual(ds_t1, reinterpret_cast<const Falcata::Dataset*>(csc_f32_t1.h));
    ExpectDatasetsEqual(ds_t1, reinterpret_cast<const Falcata::Dataset*>(csc_f32_t4.h));
    ExpectDatasetsEqual(ds_t1, reinterpret_cast<const Falcata::Dataset*>(csc_f32_i64.h));
    ExpectDatasetsEqual(ds_t1, reinterpret_cast<const Falcata::Dataset*>(csc_f32_valid.h), /*same_groups=*/false);
    ExpectDatasetsEqual(reinterpret_cast<const Falcata::Dataset*>(csr_f32_valid.h),
                        reinterpret_cast<const Falcata::Dataset*>(csc_f32_valid.h), /*same_groups=*/true);
    EXPECT_EQ(bytes_t1, SaveBinaryBytes(csc_f32_t4.h, "csc_t4_" + std::to_string(pi)));

    // Float64 CSR vs CSC parity
    ScopedDatasetHandle csr_f64, csc_f64;
    ASSERT_EQ(FLC_DatasetCreateFromCSR(m.csr_indptr64.data(), C_API_DTYPE_INT64, m.csr_indices.data(),
                                       m.csr_data64.data(), C_API_DTYPE_FLOAT64,
                                       static_cast<int64_t>(m.csr_indptr64.size()),
                                       static_cast<int64_t>(m.csr_data64.size()), m.ncol,
                                       p4.c_str(), nullptr, &csr_f64.h), 0);
    ASSERT_EQ(FLC_DatasetCreateFromCSC(m.csc_indptr64.data(), C_API_DTYPE_INT64, m.csc_indices.data(),
                                       m.csc_data64.data(), C_API_DTYPE_FLOAT64,
                                       static_cast<int64_t>(m.csc_indptr64.size()),
                                       static_cast<int64_t>(m.csc_data64.size()), m.nrow,
                                       p4.c_str(), nullptr, &csc_f64.h), 0);
    ExpectDatasetsEqual(reinterpret_cast<const Falcata::Dataset*>(csr_f64.h),
                        reinterpret_cast<const Falcata::Dataset*>(csc_f64.h));
  }
}

TEST(SparseTextConstruct, ParallelCSCUnsortedCheckReportsFirstBadColumn) {
  // Exceeds the 65536-element parallel threshold in CheckCSCRowIndicesSorted.
  const int32_t nrow = 20000;
  const int32_t ncol = 8;
  const int32_t per_col = 10000;
  std::vector<int32_t> col_ptr(ncol + 1, 0);
  std::vector<int32_t> indices;
  std::vector<float> data;
  indices.reserve(static_cast<size_t>(ncol) * per_col);
  data.reserve(static_cast<size_t>(ncol) * per_col);
  for (int32_t c = 0; c < ncol; ++c) {
    for (int32_t k = 0; k < per_col; ++k) {
      indices.push_back(k * 2);
      data.push_back(1.0f);
    }
    col_ptr[c + 1] = static_cast<int32_t>(indices.size());
  }
  // Corrupt columns 3 and 6; must deterministically report column 3.
  std::swap(indices[col_ptr[3] + 500], indices[col_ptr[3] + 501]);
  std::swap(indices[col_ptr[6] + 100], indices[col_ptr[6] + 101]);

  DatasetHandle h = nullptr;
  EXPECT_EQ(FLC_DatasetCreateFromCSC(col_ptr.data(), C_API_DTYPE_INT32, indices.data(),
                                     data.data(), C_API_DTYPE_FLOAT32,
                                     static_cast<int64_t>(col_ptr.size()),
                                     static_cast<int64_t>(data.size()), nrow,
                                     "verbosity=-1 num_threads=4", nullptr, &h), -1);
  EXPECT_EQ(h, nullptr);
  const std::string err = FLC_GetLastError();
  EXPECT_NE(err.find("column 3"), std::string::npos) << err;
}

TEST(SparseTextConstruct, TextLibSVMAndCSVDeterministicMultiThreadParity) {
  const int32_t nrow = 1200;
  TempFileGuard libsvm_file(MakeTempPath("parity.libsvm"));
  TempFileGuard csv_file(MakeTempPath("parity.csv"));

  {
    std::ofstream f_svm(libsvm_file.path);
    std::ofstream f_csv(csv_file.path);
    f_csv << "label,f0,f1,f2,f3,f4,f5\n";
    for (int32_t r = 0; r < nrow; ++r) {
      const double y = static_cast<double>(r % 2);
      f_svm << y;
      f_csv << y;
      for (int c = 0; c < 6; ++c) {
        if (c == 0) {
          // Dense-ish feature -> triggers feature_need_push_zeros_
          const double v = (r % 5 == 0) ? 0.0 : static_cast<double>(1 + (r % 7));
          f_csv << "," << v;
          if (v != 0.0) {
            f_svm << " " << c << ":" << v;
          }
        } else if (c == 1) {
          // Categorical with missing values
          if (r % 11 == 0) {
            f_csv << ",nan";
            f_svm << " " << c << ":nan";
          } else {
            const int cat = r % 5;
            f_csv << "," << cat;
            if (cat != 0) {
              f_svm << " " << c << ":" << cat;
            }
          }
        } else {
          if ((r + c) % 4 == 0) {
            const double v = static_cast<double>(((r * 17 + c * 11) % 53) - 26) * 0.5;
            f_csv << "," << v;
            f_svm << " " << c << ":" << v;
          } else {
            f_csv << ",0";
          }
        }
      }
      f_svm << "\n";
      f_csv << "\n";
    }
  }

  for (const char* two_round : {"false", "true"}) {
    const std::string common = std::string("verbosity=-1 categorical_feature=1 max_bin=31 min_data_in_bin=1 "
                                           "bin_construct_sample_cnt=700 two_round=") + two_round;
    // LibSVM: 1 thread vs 4 threads
    ScopedDatasetHandle svm_t1, svm_t4;
    ASSERT_EQ(FLC_DatasetCreateFromFile(libsvm_file.path.c_str(), (common + " num_threads=1").c_str(),
                                        nullptr, &svm_t1.h), 0);
    ASSERT_EQ(FLC_DatasetCreateFromFile(libsvm_file.path.c_str(), (common + " num_threads=4").c_str(),
                                        nullptr, &svm_t4.h), 0);
    ExpectDatasetsEqual(reinterpret_cast<const Falcata::Dataset*>(svm_t1.h),
                        reinterpret_cast<const Falcata::Dataset*>(svm_t4.h));
    EXPECT_EQ(SaveBinaryBytes(svm_t1.h, std::string("svm_t1_") + two_round),
              SaveBinaryBytes(svm_t4.h, std::string("svm_t4_") + two_round));

    // CSV with header: 1 thread vs 4 threads (+ linear_tree raw_data)
    ScopedDatasetHandle csv_t1, csv_t4;
    const std::string csv_p = common + " header=true linear_tree=true";
    ASSERT_EQ(FLC_DatasetCreateFromFile(csv_file.path.c_str(), (csv_p + " num_threads=1").c_str(),
                                        nullptr, &csv_t1.h), 0);
    ASSERT_EQ(FLC_DatasetCreateFromFile(csv_file.path.c_str(), (csv_p + " num_threads=4").c_str(),
                                        nullptr, &csv_t4.h), 0);
    ExpectDatasetsEqual(reinterpret_cast<const Falcata::Dataset*>(csv_t1.h),
                        reinterpret_cast<const Falcata::Dataset*>(csv_t4.h));
    EXPECT_EQ(SaveBinaryBytes(csv_t1.h, std::string("csv_t1_") + two_round),
              SaveBinaryBytes(csv_t4.h, std::string("csv_t4_") + two_round));
  }

  // Exercise text sampling under a reduced OpenMP team (nested parallel region)
  // to verify every sample chunk is still processed deterministically.
  {
    const std::string p = "verbosity=-1 categorical_feature=1 max_bin=31 min_data_in_bin=1 "
                          "bin_construct_sample_cnt=700 num_threads=4";
    ScopedDatasetHandle top_level, nested;
    ASSERT_EQ(FLC_DatasetCreateFromFile(libsvm_file.path.c_str(), p.c_str(), nullptr, &top_level.h), 0);
    int nested_rc = -1;
    #pragma omp parallel num_threads(1)
    {
      nested_rc = FLC_DatasetCreateFromFile(libsvm_file.path.c_str(), p.c_str(), nullptr, &nested.h);
    }
    ASSERT_EQ(nested_rc, 0);
    EXPECT_EQ(SaveBinaryBytes(top_level.h, "svm_top_level"),
              SaveBinaryBytes(nested.h, "svm_nested"));
  }
}

TEST(SparseTextConstruct, PushOneRowRawPointerOverloadAndNestedCSRSampling) {
  const auto m = BuildMixedSparseMatrix(1200, 32);
  const std::string p = "verbosity=-1 categorical_feature=2 max_bin=63 min_data_in_bin=1 "
                        "bin_construct_sample_cnt=600 zero_as_missing=true num_threads=4";
  ScopedDatasetHandle top_level, nested;
  ASSERT_EQ(FLC_DatasetCreateFromCSR(m.csr_indptr32.data(), C_API_DTYPE_INT32, m.csr_indices.data(),
                                     m.csr_data32.data(), C_API_DTYPE_FLOAT32,
                                     static_cast<int64_t>(m.csr_indptr32.size()),
                                     static_cast<int64_t>(m.csr_data32.size()), m.ncol,
                                     p.c_str(), nullptr, &top_level.h), 0);
  int nested_rc = -1;
  #pragma omp parallel num_threads(1)
  {
    nested_rc = FLC_DatasetCreateFromCSR(m.csr_indptr32.data(), C_API_DTYPE_INT32, m.csr_indices.data(),
                                         m.csr_data32.data(), C_API_DTYPE_FLOAT32,
                                         static_cast<int64_t>(m.csr_indptr32.size()),
                                         static_cast<int64_t>(m.csr_data32.size()), m.ncol,
                                         p.c_str(), nullptr, &nested.h);
  }
  ASSERT_EQ(nested_rc, 0);
  EXPECT_EQ(SaveBinaryBytes(top_level.h, "csr_top_level"),
            SaveBinaryBytes(nested.h, "csr_nested"));

  // Verify raw-pointer PushOneRow(tid, row_idx, indices, values, len, &scratch) matches CreateValid+PushCSRRows.
  const auto* ref = reinterpret_cast<const Falcata::Dataset*>(top_level.h);
  std::unique_ptr<Falcata::Dataset> manual(new Falcata::Dataset(m.nrow));
  manual->CreateValid(ref);
  Falcata::Dataset::RowPushScratch scratch;
  for (int32_t r = 0; r < m.nrow; ++r) {
    const int32_t start = m.csr_indptr32[static_cast<size_t>(r)];
    const int32_t end = m.csr_indptr32[static_cast<size_t>(r) + 1];
    manual->PushOneRow(0, r, m.csr_indices.data() + start, m.csr_data32.data() + start,
                       static_cast<int64_t>(end - start), &scratch);
  }
  manual->FinishLoad();
  ExpectDatasetsEqual(ref, manual.get(), /*same_groups=*/false);
}

TEST(SparseTextConstruct, LargeRowCSCSamplingMergeAndLowerBoundParity) {
  // nrow > kMaxRowLut (2 << 20) forces SampleCSCDirect into its lower_bound (very sparse col)
  // and linear two-pointer merge (denser col) paths.
  const int32_t nrow = (2 << 20) + 128;
  const int32_t ncol = 3;
  std::vector<int32_t> csc_col_ptr = {0};
  std::vector<int32_t> csc_indices;
  std::vector<float> csc_data;

  // Col 0: 300 nonzeros (300 * 16 < 10000 -> lower_bound path)
  for (int32_t k = 0; k < 300; ++k) {
    csc_indices.push_back(k * 7000 + 13);
    csc_data.push_back(static_cast<float>((k % 19) - 9) + 0.5f);
  }
  csc_col_ptr.push_back(static_cast<int32_t>(csc_indices.size()));

  // Col 1: 4000 nonzeros (4000 * 16 >= 10000 -> two-pointer merge path)
  for (int32_t k = 0; k < 4000; ++k) {
    csc_indices.push_back(k * 520 + 7);
    csc_data.push_back(static_cast<float>((k % 31) - 15) + 0.25f);
  }
  csc_col_ptr.push_back(static_cast<int32_t>(csc_indices.size()));

  // Col 2: empty
  csc_col_ptr.push_back(static_cast<int32_t>(csc_indices.size()));

  // Build identical CSR representation for exact cross-format parity.
  std::vector<int32_t> csr_indptr(static_cast<size_t>(nrow) + 1, 0);
  for (int32_t r : csc_indices) {
    ++csr_indptr[static_cast<size_t>(r) + 1];
  }
  for (int32_t r = 0; r < nrow; ++r) {
    csr_indptr[static_cast<size_t>(r) + 1] += csr_indptr[static_cast<size_t>(r)];
  }
  std::vector<int32_t> csr_indices(csc_indices.size());
  std::vector<float> csr_data(csc_data.size());
  std::vector<int32_t> write_pos = csr_indptr;
  for (int32_t c = 0; c < ncol; ++c) {
    for (int32_t k = csc_col_ptr[static_cast<size_t>(c)]; k < csc_col_ptr[static_cast<size_t>(c) + 1]; ++k) {
      const int32_t pos = write_pos[static_cast<size_t>(csc_indices[static_cast<size_t>(k)])]++;
      csr_indices[static_cast<size_t>(pos)] = c;
      csr_data[static_cast<size_t>(pos)] = csc_data[static_cast<size_t>(k)];
    }
  }

  const char* params = "verbosity=-1 max_bin=31 min_data_in_bin=1 bin_construct_sample_cnt=10000 num_threads=4";
  ScopedDatasetHandle h_csc, h_csr;
  ASSERT_EQ(FLC_DatasetCreateFromCSC(csc_col_ptr.data(), C_API_DTYPE_INT32, csc_indices.data(),
                                     csc_data.data(), C_API_DTYPE_FLOAT32,
                                     static_cast<int64_t>(csc_col_ptr.size()),
                                     static_cast<int64_t>(csc_data.size()), nrow,
                                     params, nullptr, &h_csc.h), 0);
  ASSERT_EQ(FLC_DatasetCreateFromCSR(csr_indptr.data(), C_API_DTYPE_INT32, csr_indices.data(),
                                     csr_data.data(), C_API_DTYPE_FLOAT32,
                                     static_cast<int64_t>(csr_indptr.size()),
                                     static_cast<int64_t>(csr_data.size()), ncol,
                                     params, nullptr, &h_csr.h), 0);
  EXPECT_EQ(SaveBinaryBytes(h_csc.h, "large_csc"), SaveBinaryBytes(h_csr.h, "large_csr"));
}
