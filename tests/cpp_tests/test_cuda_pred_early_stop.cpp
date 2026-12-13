/*!
 * Copyright (c) 2026 Falcata contributors. Licensed under the MIT License.
 * See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include "../../src/boosting/cuda/cuda_predictor.hpp"

namespace {

using Falcata::CUDAVector;
using Falcata::DeviceForestView;
using Falcata::DeviceRows;
using Falcata::EarlyStopConfig;
using Falcata::kNodeDefaultLeft;
using Falcata::kNodeMissingShift;
using Falcata::LaunchPredictVectorKernel;
using Falcata::PackedNode;

uint64_t DoubleBits(double x) {
  uint64_t bits = 0;
  std::memcpy(&bits, &x, sizeof(bits));
  return bits;
}

bool MulticlassEarlyStopCheck(const double* pred, int k, double margin_threshold) {
  double largest = pred[0];
  double second = pred[1];
  if (second > largest) {
    const double tmp = largest;
    largest = second;
    second = tmp;
  }
  for (int i = 2; i < k; ++i) {
    if (pred[i] > largest) {
      second = largest;
      largest = pred[i];
    } else if (pred[i] > second) {
      second = pred[i];
    }
  }
  return (largest - second) > margin_threshold;
}

template <typename T>
void RunVectorLeafEarlyStopParityTest(int num_output, int num_tree, int num_row, int num_col,
                                      int tree_begin, int num_iter, int round_period, double margin_threshold,
                                      bool expect_triggered) {
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
    cudaGetLastError();
    GTEST_SKIP() << "No CUDA device available";
  }

  std::mt19937 rng(12345 + num_output * 17 + round_period * 31);
  std::uniform_real_distribution<double> val_dist(-2.0, 2.0);
  std::uniform_real_distribution<double> leaf_dist(-0.35, 0.35);

  // Build synthetic depth-2 vector-leaf trees (3 internal nodes, 4 leaves each)
  const int total_trees = tree_begin + num_tree;
  std::vector<PackedNode<T>> h_nodes;
  std::vector<int32_t> h_tree_root(total_trees);
  std::vector<double> h_leaf_values;
  h_nodes.reserve(static_cast<size_t>(total_trees) * 3);
  h_leaf_values.reserve(static_cast<size_t>(total_trees) * 4 * num_output);

  for (int t = 0; t < total_trees; ++t) {
    const int32_t node_base = static_cast<int32_t>(h_nodes.size());
    const int32_t leaf_base = t * 4;
    h_tree_root[t] = node_base;

    auto make_node = [&](int feat, double thr, int32_t left, int32_t right, bool def_left) {
      PackedNode<T> n;
      n.threshold = static_cast<T>(thr);
      n.feature_flags = static_cast<uint32_t>(feat) | (2u << kNodeMissingShift) | (def_left ? kNodeDefaultLeft : 0u);
      n.left = left;
      n.right = right;
      return n;
    };

    h_nodes.push_back(make_node(t % num_col, val_dist(rng) * 0.5, node_base + 1, node_base + 2, (t & 1) == 0));
    h_nodes.push_back(make_node((t + 1) % num_col, val_dist(rng) * 0.5, ~(leaf_base + 0), ~(leaf_base + 1), true));
    h_nodes.push_back(make_node((t + 2) % num_col, val_dist(rng) * 0.5, ~(leaf_base + 2), ~(leaf_base + 3), false));

    for (int l = 0; l < 4; ++l) {
      const int favored = (l * 7) % num_output;
      for (int k = 0; k < num_output; ++k) {
        double v = leaf_dist(rng);
        // Bias one class per leaf consistently across trees so margins grow steadily and early stop triggers
        if (k == favored) {
          v += 0.45;
        }
        h_leaf_values.push_back(v);
      }
    }
  }

  // Generate input rows (including NaNs and zeros)
  std::vector<T> h_rows(static_cast<size_t>(num_row) * num_col);
  for (int r = 0; r < num_row; ++r) {
    for (int c = 0; c < num_col; ++c) {
      const double u = val_dist(rng);
      if (std::fabs(u) < 0.08) {
        h_rows[static_cast<size_t>(r) * num_col + c] = static_cast<T>(0.0);
      } else if (u > 1.85) {
        h_rows[static_cast<size_t>(r) * num_col + c] = std::numeric_limits<T>::quiet_NaN();
      } else {
        h_rows[static_cast<size_t>(r) * num_col + c] = static_cast<T>(u);
      }
    }
  }

  // CPU exact reference (with and without early stop)
  auto eval_cpu = [&](bool use_es) {
    std::vector<double> out(static_cast<size_t>(num_row) * num_output, 0.0);
    for (int r = 0; r < num_row; ++r) {
      const T* x = h_rows.data() + static_cast<size_t>(r) * num_col;
      double* acc = out.data() + static_cast<size_t>(r) * num_output;
      int counter = 0;
      for (int it = 0; it < num_iter; ++it) {
        int node = h_tree_root[tree_begin + it];
        while (node >= 0) {
          const PackedNode<T>& n = h_nodes[node];
          const int feat = static_cast<int>(n.feature_flags & Falcata::kNodeFeatureMask);
          const T xv = x[feat];
          bool go_left;
          if (std::isnan(xv)) {
            go_left = (n.feature_flags & kNodeDefaultLeft) != 0;
          } else {
            go_left = xv <= n.threshold;
          }
          node = go_left ? n.left : n.right;
        }
        const int leaf = ~node;
        const double* lv = h_leaf_values.data() + static_cast<size_t>(leaf) * num_output;
        for (int k = 0; k < num_output; ++k) {
          acc[k] += lv[k];
        }
        ++counter;
        if (use_es && round_period > 0 && round_period <= num_iter && counter == round_period) {
          if (MulticlassEarlyStopCheck(acc, num_output, margin_threshold)) {
            break;
          }
          counter = 0;
        }
      }
    }
    return out;
  };

  const std::vector<double> cpu_es = eval_cpu(true);
  if (expect_triggered) {
    const std::vector<double> cpu_full = eval_cpu(false);
    EXPECT_NE(cpu_es, cpu_full) << "Expected early stopping to trigger on at least one row";
  }

  // Upload to device and run LaunchPredictVectorKernel
  CUDAVector<PackedNode<T>> d_nodes;
  CUDAVector<int32_t> d_tree_root;
  CUDAVector<double> d_leaf_values;
  CUDAVector<T> d_rows;
  CUDAVector<double> d_out;
  d_nodes.InitFromHostVector(h_nodes);
  d_tree_root.InitFromHostVector(h_tree_root);
  d_leaf_values.InitFromHostVector(h_leaf_values);
  d_rows.InitFromHostVector(h_rows);
  d_out.Resize(static_cast<size_t>(num_row) * num_output);

  DeviceForestView<T> fv;
  fv.nodes = d_nodes.RawData();
  fv.tree_root = d_tree_root.RawData();
  fv.leaf_values = d_leaf_values.RawData();
  fv.leaf_dim = num_output;
  fv.max_depth = 2;
  fv.num_split_features = num_col;
  fv.has_categorical = false;
  fv.has_linear = false;
  fv.fast_nan_missing = true;

  DeviceRows<T> rows;
  rows.data = d_rows.RawData();
  rows.num_row = num_row;
  rows.num_col = num_col;
  rows.row_stride = num_col;
  rows.col_stride = 1;

  EarlyStopConfig es;
  es.mode = EarlyStopConfig::kMulticlass;
  es.round_period = round_period;
  es.margin_threshold = margin_threshold;

  int sms = 0;
  int max_shared = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&max_shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0), cudaSuccess);

  LaunchPredictVectorKernel<T, T>(fv, rows, tree_begin, num_iter, num_output, sms, static_cast<size_t>(max_shared), es,
                                  d_out.RawData(), nullptr);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  std::vector<double> gpu_es(static_cast<size_t>(num_row) * num_output, 0.0);
  ASSERT_EQ(cudaMemcpy(gpu_es.data(), d_out.RawData(), gpu_es.size() * sizeof(double), cudaMemcpyDeviceToHost),
            cudaSuccess);

  for (size_t i = 0; i < cpu_es.size(); ++i) {
    ASSERT_EQ(DoubleBits(gpu_es[i]), DoubleBits(cpu_es[i]))
        << "Bit mismatch at index " << i << " (num_output=" << num_output << ", period=" << round_period
        << ", margin=" << margin_threshold << "): gpu=" << gpu_es[i] << " cpu=" << cpu_es[i];
  }
}

}  // namespace

TEST(CUDAPredEarlyStopVectorLeaf, SmallKFloatAndDoubleBitParity) {
  // K=4 -> PER_LANE=1
  RunVectorLeafEarlyStopParityTest<float>(4, 30, 67, 8, 0, 30, 1, 0.0, true);
  RunVectorLeafEarlyStopParityTest<float>(4, 30, 67, 8, 0, 30, 4, 1.2, true);
  RunVectorLeafEarlyStopParityTest<float>(4, 30, 67, 8, 5, 22, 3, 0.8, true);
  RunVectorLeafEarlyStopParityTest<float>(4, 30, 1, 8, 0, 30, 5, 1.0, false);
  RunVectorLeafEarlyStopParityTest<float>(4, 30, 33, 8, 0, 30, 50, 0.5, false);
  RunVectorLeafEarlyStopParityTest<double>(4, 80, 35, 8, 0, 80, 70, 1.0, true);  // period > 64 exercises sub-waves
}

TEST(CUDAPredEarlyStopVectorLeaf, MediumAndLargeKBitParity) {
  // K=40 -> PER_LANE=2; K=70 -> PER_LANE=4; K=300 -> PER_LANE=0 (streaming via global out)
  RunVectorLeafEarlyStopParityTest<float>(40, 25, 45, 8, 0, 25, 3, 1.0, true);
  RunVectorLeafEarlyStopParityTest<double>(70, 25, 29, 8, 2, 20, 4, 1.0, true);
  RunVectorLeafEarlyStopParityTest<float>(300, 20, 19, 8, 0, 20, 4, 1.0, true);
  RunVectorLeafEarlyStopParityTest<double>(300, 20, 19, 8, 0, 20, 5, 1e9, false);
}

TEST(CUDAPredEarlyStopVectorLeaf, NaNParityMatchesCPU) {
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
    cudaGetLastError();
    GTEST_SKIP() << "No CUDA device available";
  }

  // 4 rows routed to 4 distinct leaves of tree 0, exercising every CPU NaN branch in CreateMulticlass:
  // row 0: pred[0]=NaN -> never stops
  // row 1: pred[0]=1.0, pred[1]=NaN, max(pred[2..])=0.5 <= pred[0] -> never stops
  // row 2: pred[0]=1.0, pred[1]=NaN, pred[2]=10.0 > pred[0] -> stops (largest=10, second=1, margin=9 > 2)
  // row 3: pred[0]=1.0, pred[1]=10.0, pred[2]=NaN -> stops (NaN at k>=2 ignored, margin=9 > 2)
  for (int num_output : {4, 300}) {
    const int num_tree = 2;
    const int num_row = 4;
    const int num_col = 1;
    std::vector<PackedNode<float>> h_nodes(3);
    // Split on feature 0 at 1.5 -> left splits at 0.5 (leaves 0, 1), right splits at 2.5 (leaves 2, 3)
    auto make_node = [](float thr, int32_t left, int32_t right) {
      PackedNode<float> n;
      n.threshold = thr;
      n.feature_flags = 0u | (2u << kNodeMissingShift);
      n.left = left;
      n.right = right;
      return n;
    };
    h_nodes[0] = make_node(1.5f, 1, 2);
    h_nodes[1] = make_node(0.5f, ~0, ~1);
    h_nodes[2] = make_node(2.5f, ~2, ~3);

    // Tree 0 uses nodes 0..2 -> leaves 0..3; Tree 1 is a single leaf (leaf 4) adding +100.0 to every class
    std::vector<int32_t> h_tree_root = {0, ~4};
    std::vector<double> h_leaf_values(static_cast<size_t>(5) * num_output, 0.0);
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    // Leaf 0 (row 0): pred[0]=NaN, pred[1]=10.0
    h_leaf_values[0 * num_output + 0] = qnan;
    h_leaf_values[0 * num_output + 1] = 10.0;
    // Leaf 1 (row 1): pred[0]=1.0, pred[1]=NaN, pred[2]=0.5
    h_leaf_values[1 * num_output + 0] = 1.0;
    h_leaf_values[1 * num_output + 1] = qnan;
    h_leaf_values[1 * num_output + 2] = 0.5;
    // Leaf 2 (row 2): pred[0]=1.0, pred[1]=NaN, pred[2]=10.0
    h_leaf_values[2 * num_output + 0] = 1.0;
    h_leaf_values[2 * num_output + 1] = qnan;
    h_leaf_values[2 * num_output + 2] = 10.0;
    // Leaf 3 (row 3): pred[0]=1.0, pred[1]=10.0, pred[2]=NaN
    h_leaf_values[3 * num_output + 0] = 1.0;
    h_leaf_values[3 * num_output + 1] = 10.0;
    h_leaf_values[3 * num_output + 2] = qnan;
    // Leaf 4 (tree 1): +100.0 to every class so non-stopped rows are clearly distinguishable
    for (int k = 0; k < num_output; ++k) {
      h_leaf_values[4 * num_output + k] = 100.0;
    }

    std::vector<float> h_rows = {0.0f, 1.0f, 2.0f, 3.0f};
    std::vector<double> cpu_out(static_cast<size_t>(num_row) * num_output, 0.0);
    for (int r = 0; r < num_row; ++r) {
      for (int k = 0; k < num_output; ++k) {
        cpu_out[static_cast<size_t>(r) * num_output + k] = h_leaf_values[static_cast<size_t>(r) * num_output + k];
      }
      if (!MulticlassEarlyStopCheck(cpu_out.data() + static_cast<size_t>(r) * num_output, num_output, 2.0)) {
        for (int k = 0; k < num_output; ++k) {
          cpu_out[static_cast<size_t>(r) * num_output + k] += 100.0;
        }
      }
    }
    // Verify expected stopping decisions on CPU reference: rows 0,1 continued (+100), rows 2,3 stopped
    ASSERT_DOUBLE_EQ(cpu_out[0 * num_output + 1], 110.0);
    ASSERT_DOUBLE_EQ(cpu_out[1 * num_output + 0], 101.0);
    ASSERT_DOUBLE_EQ(cpu_out[2 * num_output + 2], 10.0);
    ASSERT_DOUBLE_EQ(cpu_out[3 * num_output + 1], 10.0);

    CUDAVector<PackedNode<float>> d_nodes;
    CUDAVector<int32_t> d_tree_root;
    CUDAVector<double> d_leaf_values;
    CUDAVector<float> d_rows;
    CUDAVector<double> d_out;
    d_nodes.InitFromHostVector(h_nodes);
    d_tree_root.InitFromHostVector(h_tree_root);
    d_leaf_values.InitFromHostVector(h_leaf_values);
    d_rows.InitFromHostVector(h_rows);
    d_out.Resize(static_cast<size_t>(num_row) * num_output);

    DeviceForestView<float> fv;
    fv.nodes = d_nodes.RawData();
    fv.tree_root = d_tree_root.RawData();
    fv.leaf_values = d_leaf_values.RawData();
    fv.leaf_dim = num_output;
    fv.max_depth = 2;
    fv.num_split_features = 1;
    fv.fast_nan_missing = true;

    DeviceRows<float> rows{d_rows.RawData(), num_row, num_col, 1, 1};
    EarlyStopConfig es;
    es.mode = EarlyStopConfig::kMulticlass;
    es.round_period = 1;
    es.margin_threshold = 2.0;

    int sms = 0;
    int max_shared = 0;
    ASSERT_EQ(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0), cudaSuccess);
    ASSERT_EQ(cudaDeviceGetAttribute(&max_shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0), cudaSuccess);

    LaunchPredictVectorKernel<float, float>(fv, rows, 0, num_tree, num_output, sms, static_cast<size_t>(max_shared), es,
                                            d_out.RawData(), nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<double> gpu_out(static_cast<size_t>(num_row) * num_output, 0.0);
    ASSERT_EQ(cudaMemcpy(gpu_out.data(), d_out.RawData(), gpu_out.size() * sizeof(double), cudaMemcpyDeviceToHost),
              cudaSuccess);

    for (size_t i = 0; i < cpu_out.size(); ++i) {
      if (std::isnan(cpu_out[i])) {
        ASSERT_TRUE(std::isnan(gpu_out[i])) << "Expected NaN at index " << i << " (K=" << num_output << ")";
      } else {
        ASSERT_EQ(DoubleBits(gpu_out[i]), DoubleBits(cpu_out[i]))
            << "Mismatch at index " << i << " (K=" << num_output << "): gpu=" << gpu_out[i] << " cpu=" << cpu_out[i];
      }
    }
  }
}
