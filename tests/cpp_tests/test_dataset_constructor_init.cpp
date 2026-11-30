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
#include <memory>
#include <new>
#include <string>
#include <type_traits>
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
// constant column, categorical column, sparse + mutually exclusive EFB bundled
// columns, linear_tree raw_data, reference/CreateValid) and multi-mat
// FLC_DatasetCreateFromMats (odd chunk sizes + zero-row chunk + mixed layout)
// match an independent PushOneRow reference bin-for-bin and raw-for-raw.
TEST(Dataset, PushDenseFloatRowsAndMultiMatParity) {
  struct ScopedHandle {
    DatasetHandle h = nullptr;
    ~ScopedHandle() {
      if (h != nullptr) FLC_DatasetFree(h);
    }
  };

  // 1025 rows with num_threads=2 reaches the 128 / 64 / 512 tile-size caps
  const int32_t nrow = 1025;
  const int32_t ncol = 72;  // > kColTile (64)
  std::vector<float> f32_c(static_cast<size_t>(nrow) * ncol, 0.0f);
  std::vector<double> f64_c(static_cast<size_t>(nrow) * ncol, 0.0);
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
      } else if (c >= 4 && c < 14) {
        // 10 mutually-exclusive sparse one-hot columns -> exercise EFB bundles + sparse bins
        v = ((r % 10) == (c - 4)) ? static_cast<double>(1 + (r % 3)) : 0.0;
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

  // Independent reference built through PushOneRow. Uses CopyFeatureMapperFrom
  // (preserving EFB bundles and bin_offsets_) when !has_raw(), and CreateValid
  // (which initializes numeric_feature_map_) when has_raw().
  auto build_push_one_row_ref = [&](const Falcata::Dataset* tmpl, const auto& src) {
    std::unique_ptr<Falcata::Dataset> ref(new Falcata::Dataset(nrow));
    if (tmpl->has_raw()) {
      ref->CreateValid(tmpl);
      ref->ResizeRaw(nrow);
    } else {
      ref->CopyFeatureMapperFrom(tmpl);
    }
    std::vector<double> row(ncol);
    for (int32_t r = 0; r < nrow; ++r) {
      for (int32_t c = 0; c < ncol; ++c) {
        row[c] = static_cast<double>(src[static_cast<size_t>(r) * ncol + c]);
      }
      ref->PushOneRow(0, r, row);
    }
    ref->FinishLoad();
    return ref;
  };

  auto check_equal = [](const Falcata::Dataset* da, const Falcata::Dataset* db, bool same_groups) {
    EXPECT_EQ(da->num_data(), db->num_data());
    EXPECT_EQ(da->num_features(), db->num_features());
    if (same_groups) {
      EXPECT_EQ(da->num_feature_groups(), db->num_feature_groups());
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
    EXPECT_EQ(da->has_raw(), db->has_raw());
    if (da->has_raw() && db->has_raw()) {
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
  };

  const std::vector<std::string> param_sets = {
      "verbosity=-1 num_threads=2 categorical_feature=2 max_bin=63 min_data_in_bin=1",
      "verbosity=-1 num_threads=2 categorical_feature=2 max_bin=63 min_data_in_bin=1 linear_tree=true",
#ifdef USE_CUDA
      "verbosity=-1 num_threads=2 device=cuda categorical_feature=2 max_bin=63 min_data_in_bin=1",
#endif
  };

  for (const auto& params : param_sets) {
    // Float32: single C-order, single F-order, 4-chunk mixed C/F + zero-row,
    // reference/CreateValid, and independent PushOneRow reference.
    ScopedHandle h_single, h_f, h_multi, h_valid;
    ASSERT_EQ(FLC_DatasetCreateFromMat(f32_c.data(), C_API_DTYPE_FLOAT32, nrow,
                                       ncol, 1, params.c_str(), nullptr, &h_single.h),
              0);
    const auto* ds_single = reinterpret_cast<const Falcata::Dataset*>(h_single.h);
    auto ref32 = build_push_one_row_ref(ds_single, f32_c);
    check_equal(ds_single, ref32.get(), !ds_single->has_raw());

    auto f32_f = make_f_order(f32_c, 0, nrow);
    ASSERT_EQ(FLC_DatasetCreateFromMat(f32_f.data(), C_API_DTYPE_FLOAT32, nrow,
                                       ncol, 0, params.c_str(), nullptr, &h_f.h),
              0);
    check_equal(ds_single, reinterpret_cast<const Falcata::Dataset*>(h_f.h), true);

    const int32_t n0 = 211;  // odd
    const int32_t n1 = 0;    // zero-row chunk
    const int32_t n2 = 403;  // odd, F-order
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
    ASSERT_EQ(FLC_DatasetCreateFromMats(4, mats, C_API_DTYPE_FLOAT32, nrows,
                                        ncol, layouts, params.c_str(), nullptr, &h_multi.h),
              0);
    check_equal(ds_single, reinterpret_cast<const Falcata::Dataset*>(h_multi.h), true);

    ASSERT_EQ(FLC_DatasetCreateFromMats(4, mats, C_API_DTYPE_FLOAT32, nrows,
                                        ncol, layouts, params.c_str(), h_single.h, &h_valid.h),
              0);
    check_equal(ref32.get(), reinterpret_cast<const Falcata::Dataset*>(h_valid.h), false);

    // Float64: single C-order, single F-order, multi-mat, and independent PushOneRow reference
    ScopedHandle h64_c, h64_f, h64_multi;
    auto f64_f = make_f_order(f64_c, 0, nrow);
    ASSERT_EQ(FLC_DatasetCreateFromMat(f64_c.data(), C_API_DTYPE_FLOAT64, nrow,
                                       ncol, 1, params.c_str(), nullptr, &h64_c.h),
              0);
    const auto* ds64_c = reinterpret_cast<const Falcata::Dataset*>(h64_c.h);
    auto ref64 = build_push_one_row_ref(ds64_c, f64_c);
    check_equal(ds64_c, ref64.get(), !ds64_c->has_raw());

    ASSERT_EQ(FLC_DatasetCreateFromMat(f64_f.data(), C_API_DTYPE_FLOAT64, nrow,
                                       ncol, 0, params.c_str(), nullptr, &h64_f.h),
              0);
    check_equal(ds64_c, reinterpret_cast<const Falcata::Dataset*>(h64_f.h), true);

    auto f64_f2 = make_f_order(f64_c, n0, n2);
    const void* mats64[4] = {
        f64_c.data(),
        f64_c.data(),
        f64_f2.data(),
        f64_c.data() + static_cast<size_t>(n0 + n2) * ncol,
    };
    ASSERT_EQ(FLC_DatasetCreateFromMats(4, mats64, C_API_DTYPE_FLOAT64, nrows,
                                        ncol, layouts, params.c_str(), nullptr, &h64_multi.h),
              0);
    check_equal(ds64_c, reinterpret_cast<const Falcata::Dataset*>(h64_multi.h), true);
  }
}
