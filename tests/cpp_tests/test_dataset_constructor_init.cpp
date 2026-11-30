/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>
#include <Falcata/c_api.h>
#include <Falcata/dataset.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <string>
#include <vector>

namespace {

// Builds a Dataset in storage filled with a non-zero pattern, so a scalar member that a constructor leaves
// uninitialised reads back as the pattern instead of whatever the stack or heap happened to hold.
template <typename... Args>
void ExpectEmptyCounts(Args... args) {
  alignas(Falcata::Dataset) unsigned char storage[sizeof(Falcata::Dataset)];
  // volatile: a plain memset before the constructor is a dead store to GCC (-flifetime-dse) and may be dropped
  volatile unsigned char* fill = storage;
  for (size_t i = 0; i < sizeof(storage); ++i) {
    fill[i] = 0xAB;
  }
  auto* dataset = new (storage) Falcata::Dataset(args...);
  EXPECT_EQ(dataset->num_features(), 0);
  EXPECT_EQ(dataset->num_total_features(), 0);
  EXPECT_EQ(dataset->num_feature_groups(), 0);
  dataset->~Dataset();
}

}  // namespace

// Dataset() and Dataset(num_data) left num_features_, num_total_features_, num_groups_ and other scalar members
// uninitialised. A Dataset built that way and handed to code that sizes vectors by num_features() (HistogramPool's
// SetFeatureInfo) read garbage: on MSVC, "vector too long" in HistogramPool.MoveOntoCachedDestinationSurvivesEviction.
TEST(Dataset, ConstructorsStartWithNoFeatures) {
  ExpectEmptyCounts();
  ExpectEmptyCounts(Falcata::data_size_t{1});
}

// Verify PushDenseFloatRows (float32/float64, C-order/F-order, NaNs, ignored
// constant column, categorical column, linear_tree raw_data) and multi-mat
// FLC_DatasetCreateFromMats (odd chunk sizes + zero-row chunk + mixed layout)
// match single-mat construction bin-for-bin.
TEST(Dataset, PushDenseFloatRowsAndMultiMatParity) {
  const int32_t nrow = 313;  // odd, > tile_rows
  const int32_t ncol = 70;   // > kColTile (64)
  std::vector<float> f32_c(static_cast<size_t>(nrow) * ncol);
  std::vector<double> f64_c(static_cast<size_t>(nrow) * ncol);
  for (int32_t r = 0; r < nrow; ++r) {
    for (int32_t c = 0; c < ncol; ++c) {
      double v = 0.0;
      if (c == 1) {
        v = 3.0;  // constant -> filtered/ignored
      } else if (c == 2) {
        v = (r % 11 == 0) ? std::numeric_limits<double>::quiet_NaN()
                          : static_cast<double>(r % 7);  // categorical
      } else if (c == 3) {
        v = static_cast<double>(r % 5);  // <= 16 bins (4-bit dense bin)
      } else {
        v = (r % 19 == 0 && c % 5 == 0)
                ? std::numeric_limits<double>::quiet_NaN()
                : static_cast<double>(((r * 37 + c * 13) % 997) - 500) * 0.1;
      }
      f32_c[static_cast<size_t>(r) * ncol + c] = static_cast<float>(v);
      f64_c[static_cast<size_t>(r) * ncol + c] = v;
    }
  }

  auto make_f_order = [&](const auto& src, int32_t r0, int32_t rows) {
    using Elem = typename std::decay<decltype(src)>::type::value_type;
    std::vector<Elem> out(static_cast<size_t>(rows) * ncol);
    for (int32_t r = 0; r < rows; ++r) {
      for (int32_t c = 0; c < ncol; ++c) {
        out[static_cast<size_t>(c) * rows + r] =
            src[static_cast<size_t>(r0 + r) * ncol + c];
      }
    }
    return out;
  };

  auto check_equal_bins = [](DatasetHandle a, DatasetHandle b) {
    const auto* da = reinterpret_cast<const Falcata::Dataset*>(a);
    const auto* db = reinterpret_cast<const Falcata::Dataset*>(b);
    ASSERT_EQ(da->num_data(), db->num_data());
    ASSERT_EQ(da->num_features(), db->num_features());
    ASSERT_EQ(da->num_feature_groups(), db->num_feature_groups());
    for (int f = 0; f < da->num_features(); ++f) {
      std::unique_ptr<Falcata::BinIterator> ia(da->FeatureIterator(f));
      std::unique_ptr<Falcata::BinIterator> ib(db->FeatureIterator(f));
      for (Falcata::data_size_t r = 0; r < da->num_data(); ++r) {
        ASSERT_EQ(ia->RawGet(r), ib->RawGet(r)) << "f=" << f << " r=" << r;
      }
    }
  };

  const std::vector<std::string> param_sets = {
      "verbosity=-1 num_threads=4 categorical_feature=2 max_bin=63 min_data_in_bin=1",
      "verbosity=-1 num_threads=4 categorical_feature=2 max_bin=63 min_data_in_bin=1 linear_tree=true",
#ifdef USE_CUDA
      "verbosity=-1 num_threads=4 device=cuda categorical_feature=2 max_bin=63 min_data_in_bin=1",
#endif
  };

  for (const auto& params : param_sets) {
    // Float32: single C-order vs 4-chunk mixed C/F + zero-row chunk
    DatasetHandle h_single = nullptr;
    ASSERT_EQ(FLC_DatasetCreateFromMat(f32_c.data(), C_API_DTYPE_FLOAT32, nrow,
                                       ncol, 1, params.c_str(), nullptr, &h_single),
              0);
    const int32_t n0 = 71;   // odd
    const int32_t n1 = 0;    // zero-row chunk
    const int32_t n2 = 123;  // odd, F-order
    const int32_t n3 = nrow - n0 - n2;
    auto f32_f2 = make_f_order(f32_c, n0, n2);
    const void* mats[4] = {
        f32_c.data(),
        f32_c.data(),
        f32_f2.data(),
        f32_c.data() + static_cast<size_t>(n0 + n2) * ncol,
    };
    int32_t nrows[4] = {n0, n1, n2, n3};
    int layouts[4] = {1, 1, 0, 1};
    DatasetHandle h_multi = nullptr;
    ASSERT_EQ(FLC_DatasetCreateFromMats(4, mats, C_API_DTYPE_FLOAT32, nrows,
                                        ncol, layouts, params.c_str(), nullptr, &h_multi),
              0);
    check_equal_bins(h_single, h_multi);
    FLC_DatasetFree(h_single);
    FLC_DatasetFree(h_multi);

    // Float64: single C-order vs single F-order
    auto f64_f = make_f_order(f64_c, 0, nrow);
    DatasetHandle h64_c = nullptr;
    DatasetHandle h64_f = nullptr;
    ASSERT_EQ(FLC_DatasetCreateFromMat(f64_c.data(), C_API_DTYPE_FLOAT64, nrow,
                                       ncol, 1, params.c_str(), nullptr, &h64_c),
              0);
    ASSERT_EQ(FLC_DatasetCreateFromMat(f64_f.data(), C_API_DTYPE_FLOAT64, nrow,
                                       ncol, 0, params.c_str(), nullptr, &h64_f),
              0);
    check_equal_bins(h64_c, h64_f);
    FLC_DatasetFree(h64_c);
    FLC_DatasetFree(h64_f);
  }
}
