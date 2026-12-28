/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>

#include <Falcata/c_api.h>
#include <Falcata/dataset.h>

#include <cmath>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "../../src/treelearner/vector_leaf_histogram.hpp"

namespace Falcata {

namespace {

/*! \brief Row-major data whose columns get dense bins of 1 to 16 bits, sparse bins and a feature bundle */
std::vector<double> MakeData(int num_rows, int num_cols, std::mt19937* rng) {
  std::vector<double> data(static_cast<size_t>(num_rows) * num_cols, 0.0);
  std::normal_distribution<double> normal;
  for (int i = 0; i < num_rows; ++i) {
    double* row = data.data() + static_cast<size_t>(i) * num_cols;
    for (int j = 0; j < num_cols; ++j) {
      const uint32_t r = (*rng)();
      switch (j % 6) {
        case 0: row[j] = normal(*rng); break;
        case 1: row[j] = r % 2; break;
        case 2: row[j] = r % 4; break;
        case 3: row[j] = r % 14; break;
        case 4: row[j] = r % 50 == 0 ? normal(*rng) : 0.0; break;
        default: row[j] = i % num_cols == j ? 1.0 + r % 3 : 0.0; break;
      }
    }
  }
  return data;
}

/*! \brief The definition: one row and feature at a time through the bin iterator */
std::vector<double> ReferenceHistogram(const Dataset* dataset, const std::vector<int>& features,
                                       const std::vector<size_t>& offsets, const std::vector<data_size_t>& rows,
                                       const std::vector<score_t>& hess, const std::vector<score_t>& grad,
                                       size_t stride, int num_planes) {
  const size_t width = static_cast<size_t>(num_planes) + 1;
  std::vector<double> hist(offsets.back() * width, 0.0);
  for (size_t f = 0; f < features.size(); ++f) {
    std::unique_ptr<BinIterator> iterator(dataset->FeatureIterator(features[f]));
    iterator->Reset(0);
    for (const data_size_t row : rows) {
      double* entry = hist.data() + (offsets[f] + iterator->Get(row)) * width;
      entry[0] += static_cast<double>(hess[row]);
      for (int k = 0; k < num_planes; ++k) {
        entry[k + 1] += static_cast<double>(grad[static_cast<size_t>(k) * stride + row]);
      }
    }
  }
  return hist;
}

}  // namespace

TEST(VectorLeafHistogram, EqualsTheRowByRowDefinitionBitForBit) {
  const int num_rows = 20000;  // more than two blocks
  const int num_cols = 12;
  std::mt19937 rng(7);
  const std::vector<double> data = MakeData(num_rows, num_cols, &rng);
  for (const std::string max_bin : {"15", "255", "1000"}) {
    const std::string params = "device_type=cpu verbosity=-1 min_data_in_bin=1 max_bin=" + max_bin;
    DatasetHandle handle = nullptr;
    ASSERT_EQ(0, FLC_DatasetCreateFromMat(data.data(), C_API_DTYPE_FLOAT64, num_rows, num_cols, 1, params.c_str(),
                                          nullptr, &handle)) << FLC_GetLastError();
    const Dataset* dataset = reinterpret_cast<const Dataset*>(handle);
    std::vector<int> features;
    std::vector<size_t> offsets(1, 0);
    for (int f = 0; f < dataset->num_features(); ++f) {
      features.push_back(f);
      offsets.push_back(offsets.back() + static_cast<size_t>(dataset->FeatureNumBin(f)));
    }
    ASSERT_GT(features.size(), 6u);
    for (const int num_planes : {2, 3, 4, 7, 12, 16}) {
      const size_t stride = static_cast<size_t>(num_rows) + 3;
      std::normal_distribution<float> normal;
      std::vector<score_t> hess(num_rows);
      std::vector<score_t> grad(stride * num_planes);
      for (auto& value : hess) {
        value = static_cast<score_t>(std::abs(normal(rng)));
      }
      for (auto& value : grad) {
        value = static_cast<score_t>(normal(rng));
      }
      vector_leaf_cpu::VectorHistogramBuilder builder;
      std::vector<double> hist;
      for (const int num_threads : {1, 3}) {
        builder.Init(dataset, features, offsets, num_planes, num_threads);
        for (const int keep_one_in : {1, 3, 5000, 0}) {
          std::vector<data_size_t> rows;
          for (int i = 0; i < num_rows && keep_one_in > 0; ++i) {
            if (rng() % keep_one_in == 0) {
              rows.push_back(i);
            }
          }
          builder.Release(&hist);
          hist = builder.Acquire(offsets.back() * (num_planes + 1));  // holds the previous histogram: must be cleared
          builder.Build(rows.data(), static_cast<data_size_t>(rows.size()), hess.data(), grad.data(), stride,
                        hist.data());
          EXPECT_EQ(hist, ReferenceHistogram(dataset, features, offsets, rows, hess, grad, stride, num_planes))
              << "max_bin=" << max_bin << " planes=" << num_planes << " threads=" << num_threads
              << " rows=" << rows.size();
        }
      }
    }
    ASSERT_EQ(0, FLC_DatasetFree(handle));
  }
}

}  // namespace Falcata
