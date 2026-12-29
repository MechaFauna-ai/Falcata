/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>
#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/config.h>
#include <Falcata/dataset.h>
#include <Falcata/dataset_loader.h>
#include <Falcata/objective_function.h>
#ifdef USE_NCCL
#include <Falcata/cuda/cuda_nccl_topology.hpp>
#include <Falcata/cuda/nccl_shim.hpp>
#endif  // USE_NCCL

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../../src/boosting/cuda/nccl_row_split.hpp"
#include "../../src/boosting/dart.hpp"
#include "../../src/boosting/gbdt.h"
#include "../../src/boosting/rf.hpp"
#ifdef USE_NCCL
#include "../../src/boosting/cuda/nccl_gbdt.hpp"
#include "../../src/objective/cuda/cuda_nccl_quantile_renew.hpp"
#endif  // USE_NCCL
#include "../../src/metric/cuda/cuda_survival_metric.hpp"
#include "../../src/objective/cuda/cuda_survival_objective.hpp"
#include "../../src/treelearner/cuda/cuda_gradient_discretizer.hpp"
#include "../../src/treelearner/cuda/cuda_leaf_splits.hpp"
#include "../../src/treelearner/cuda/cuda_single_gpu_tree_learner.hpp"

namespace {

using Falcata::CopyFromCUDADeviceToHost;
using Falcata::CopyFromHostToCUDADevice;
using Falcata::CopyFromHostToCUDADeviceAsync;
using Falcata::CUDAHybridPairDescriptor;
using Falcata::CUDALeafSplits;
using Falcata::CUDALeafSplitsStruct;
using Falcata::CUDASingleGPUTreeLearner;
using Falcata::CUDAStreamCreateNonBlocking;
using Falcata::CUDAStreamDestroy;
using Falcata::CUDAVector;
using Falcata::data_size_t;
using Falcata::hist_t;
using Falcata::score_t;

inline int32_t PackQuant16(int16_t grad, uint16_t hess) {
  return static_cast<int32_t>((static_cast<uint32_t>(static_cast<uint16_t>(grad)) << 16) |
                              static_cast<uint32_t>(hess));
}

inline int64_t PackQuant32(int32_t grad, uint32_t hess) {
  return static_cast<int64_t>((static_cast<uint64_t>(static_cast<uint32_t>(grad)) << 32) |
                              static_cast<uint64_t>(hess));
}

TEST(CUDANCCLFoundations, NonBlockingStreamHasFlag) {
  cudaStream_t stream = CUDAStreamCreateNonBlocking();
  ASSERT_NE(stream, nullptr);
  unsigned int flags = 0;
  ASSERT_EQ(cudaStreamGetFlags(stream, &flags), cudaSuccess);
  EXPECT_NE(flags & cudaStreamNonBlocking, 0u);
  CUDAStreamDestroy(stream);
}

#ifdef USE_NCCL

TEST(NCCLTopologyWorkerPool, EarlyDestructionWithoutDispatch) {
  // Construct and destroy without calling InitNCCL or DispatchPerDevice.
  Falcata::NCCLTopology topology(0, 1, "", 128);
  EXPECT_EQ(topology.num_gpu(), 1);
  ASSERT_EQ(topology.gpu_list().size(), 1u);
}

TEST(NCCLTopologyWorkerPool, PersistentWorkerPoolRepeatedDispatches) {
  Falcata::NCCLTopology topology(0, 1, "", 128);
  struct Slot {
    int count = 0;
    int last_device = -1;
    std::thread::id thread_id;
  };
  std::vector<std::unique_ptr<Slot>> slots;
  slots.emplace_back(new Slot());

  const std::thread::id caller_tid = std::this_thread::get_id();
  std::thread::id first_worker_tid;

  constexpr int kDispatches = 32;
  for (int iter = 0; iter < kDispatches; ++iter) {
    topology.DispatchPerDevice<Slot>(&slots, [](Slot* s) {
      int dev = -1;
      ASSERT_EQ(cudaGetDevice(&dev), cudaSuccess);
      s->last_device = dev;
      s->thread_id = std::this_thread::get_id();
      ++s->count;
    });
    if (iter == 0) {
      first_worker_tid = slots[0]->thread_id;
      EXPECT_NE(first_worker_tid, caller_tid);
    } else {
      // Persistent worker: same OS thread handles every dispatch.
      EXPECT_EQ(slots[0]->thread_id, first_worker_tid);
    }
    EXPECT_EQ(slots[0]->last_device, topology.gpu_list()[0]);
  }
  EXPECT_EQ(slots[0]->count, kDispatches);
}

TEST(NCCLTopologyWorkerPool, ExceptionPropagationAndRecovery) {
  Falcata::NCCLTopology topology(0, 1, "", 128);
  struct Slot {
    int ok_runs = 0;
  };
  std::vector<std::unique_ptr<Slot>> slots;
  slots.emplace_back(new Slot());

  topology.DispatchPerDevice<Slot>(&slots, [](Slot* s) { ++s->ok_runs; });
  EXPECT_EQ(slots[0]->ok_runs, 1);

  EXPECT_THROW(
      {
        try {
          topology.DispatchPerDevice<Slot>(&slots, [](Slot*) {
            throw std::runtime_error("nccl-worker-test-failure");
          });
        } catch (const std::runtime_error& e) {
          EXPECT_STREQ(e.what(), "nccl-worker-test-failure");
          throw;
        }
      },
      std::runtime_error);

  // Non-NCCL worker pool (no communicators initialized) remains healthy after
  // an exception and joins cleanly on destruction.
  EXPECT_FALSE(topology.nccl_aborted());
  topology.DispatchPerDevice<Slot>(&slots, [](Slot* s) { ++s->ok_runs; });
  EXPECT_EQ(slots[0]->ok_runs, 2);
}

TEST(NCCLTopologyWorkerPool, ReentrantDispatchThrowsWithoutDeadlock) {
  Falcata::NCCLTopology topology(0, 1, "", 128);
  struct Slot {
    int ok_runs = 0;
  };
  std::vector<std::unique_ptr<Slot>> slots;
  slots.emplace_back(new Slot());

  EXPECT_THROW(
      topology.DispatchPerDevice<Slot>(&slots, [&topology, &slots](Slot*) {
        topology.DispatchPerDevice<Slot>(&slots, [](Slot*) {});
      }),
      std::runtime_error);
  EXPECT_FALSE(topology.nccl_aborted());
  topology.DispatchPerDevice<Slot>(&slots, [](Slot* s) { ++s->ok_runs; });
  EXPECT_EQ(slots[0]->ok_runs, 1);
}

TEST(NCCLTopologyWorkerPool, NCCLWorkerExceptionAbortsCommunicatorsAndRejectsReuse) {
  if (!Falcata::NcclShim::Available()) {
    GTEST_SKIP() << "libnccl.so.2 is not discoverable on this host";
  }
  Falcata::NCCLTopology topology(0, 1, "", 128);
  topology.InitNCCL();
  EXPECT_FALSE(topology.nccl_aborted());

  struct Slot {
    int runs = 0;
  };
  std::vector<std::unique_ptr<Slot>> slots;
  slots.emplace_back(new Slot());

  EXPECT_THROW(
      {
        try {
          topology.DispatchPerDevice<Slot>(&slots, [](Slot*) {
            throw std::runtime_error("nccl-rank-failure");
          });
        } catch (const std::runtime_error& e) {
          EXPECT_STREQ(e.what(), "nccl-rank-failure");
          throw;
        }
      },
      std::runtime_error);

  EXPECT_TRUE(topology.nccl_aborted());
  // Further dispatches must be rejected once NCCL communicators have been aborted.
  EXPECT_THROW(
      topology.DispatchPerDevice<Slot>(&slots, [](Slot* s) { ++s->runs; }),
      std::runtime_error);
  EXPECT_EQ(slots[0]->runs, 0);
}

#endif  // USE_NCCL

TEST(CUDANCCLFoundations, LevelGatherScatterFP64CompactedAndBinSubset) {
  constexpr int kNumPairs = 5;
  constexpr int kFullBins = 16;
  const std::vector<int> valid_pairs = {0, 2, 4};
  const std::vector<int> bin_idx = {1, 4, 7, 11, 15};
  const int num_valid = static_cast<int>(valid_pairs.size());
  const int sub_bins = static_cast<int>(bin_idx.size());

  // Allocate per-pair histograms (pair 3 intentionally uses nullptr smaller_struct to verify compaction never derefs it).
  CUDAVector<hist_t> hists_dev(static_cast<size_t>(kNumPairs) * kFullBins * 2);
  std::vector<double> hists_host(static_cast<size_t>(kNumPairs) * kFullBins * 2, 0.0);
  for (int p = 0; p < kNumPairs; ++p) {
    for (int b = 0; b < kFullBins; ++b) {
      const size_t off = static_cast<size_t>(p) * kFullBins * 2 + 2 * b;
      hists_host[off] = (p == 1 || p == 3) ? -999.0 : (10.0 * p + b + 0.25);
      hists_host[off + 1] = (p == 1 || p == 3) ? -888.0 : (100.0 * p + b + 0.5);
    }
  }
  CopyFromHostToCUDADevice<hist_t>(hists_dev.RawData(), hists_host.data(), hists_host.size(), __FILE__, __LINE__);

  std::vector<CUDALeafSplitsStruct> structs_host(kNumPairs);
  for (int p = 0; p < kNumPairs; ++p) {
    structs_host[p] = {};
    structs_host[p].leaf_index = p;
    structs_host[p].num_data_in_leaf = 10;
    structs_host[p].hist_in_leaf = hists_dev.RawData() + static_cast<size_t>(p) * kFullBins * 2;
  }
  CUDAVector<CUDALeafSplitsStruct> structs_dev(kNumPairs);
  CopyFromHostToCUDADevice<CUDALeafSplitsStruct>(structs_dev.RawData(), structs_host.data(), kNumPairs, __FILE__, __LINE__);

  std::vector<CUDAHybridPairDescriptor> descs_host(kNumPairs);
  for (int p = 0; p < kNumPairs; ++p) {
    descs_host[p] = {};
    descs_host[p].construct_valid = (p == 0 || p == 2 || p == 4) ? 1 : 0;
    descs_host[p].smaller_struct = (p == 3) ? nullptr : (structs_dev.RawDataReadOnly() + p);
  }
  CUDAVector<CUDAHybridPairDescriptor> descs_dev(kNumPairs);
  CopyFromHostToCUDADevice<CUDAHybridPairDescriptor>(descs_dev.RawData(), descs_host.data(), kNumPairs, __FILE__, __LINE__);

  CUDAVector<int> valid_dev(num_valid);
  CopyFromHostToCUDADevice<int>(valid_dev.RawData(), valid_pairs.data(), num_valid, __FILE__, __LINE__);
  CUDAVector<int> idx_dev(sub_bins);
  CopyFromHostToCUDADevice<int>(idx_dev.RawData(), bin_idx.data(), sub_bins, __FILE__, __LINE__);

  CUDAVector<double> stage_dev(static_cast<size_t>(num_valid) * sub_bins * 2);
  cudaStream_t stream = CUDAStreamCreateNonBlocking();

  CUDASingleGPUTreeLearner::LaunchNCCLGatherLevel(
      descs_dev.RawDataReadOnly(), valid_dev.RawDataReadOnly(), idx_dev.RawDataReadOnly(),
      stage_dev.RawData(), sub_bins, num_valid, stream);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

  std::vector<double> stage_host(stage_dev.Size(), 0.0);
  CopyFromCUDADeviceToHost<double>(stage_host.data(), stage_dev.RawDataReadOnly(), stage_host.size(), __FILE__, __LINE__);

  // Verify gather compacted only valid pairs and selected bins; simulate 2-rank sum (x2 + offset).
  for (int slot = 0; slot < num_valid; ++slot) {
    const int p = valid_pairs[slot];
    for (int i = 0; i < sub_bins; ++i) {
      const int b = bin_idx[i];
      const size_t s_off = static_cast<size_t>(slot) * sub_bins * 2 + 2 * i;
      EXPECT_DOUBLE_EQ(stage_host[s_off], 10.0 * p + b + 0.25);
      EXPECT_DOUBLE_EQ(stage_host[s_off + 1], 100.0 * p + b + 0.5);
      stage_host[s_off] = stage_host[s_off] * 2.0 + 1.0;
      stage_host[s_off + 1] = stage_host[s_off + 1] * 2.0 + 2.0;
    }
  }
  CopyFromHostToCUDADevice<double>(stage_dev.RawData(), stage_host.data(), stage_host.size(), __FILE__, __LINE__);

  CUDASingleGPUTreeLearner::LaunchNCCLScatterLevel(
      stage_dev.RawDataReadOnly(), valid_dev.RawDataReadOnly(), idx_dev.RawDataReadOnly(),
      descs_dev.RawDataReadOnly(), sub_bins, num_valid, stream);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

  std::vector<double> after_host(hists_host.size(), 0.0);
  CopyFromCUDADeviceToHost<double>(after_host.data(), hists_dev.RawDataReadOnly(), after_host.size(), __FILE__, __LINE__);

  for (int p = 0; p < kNumPairs; ++p) {
    const bool valid = (p == 0 || p == 2 || p == 4);
    for (int b = 0; b < kFullBins; ++b) {
      const size_t off = static_cast<size_t>(p) * kFullBins * 2 + 2 * b;
      const bool in_sub = std::find(bin_idx.begin(), bin_idx.end(), b) != bin_idx.end();
      if (valid && in_sub) {
        EXPECT_DOUBLE_EQ(after_host[off], (10.0 * p + b + 0.25) * 2.0 + 1.0);
        EXPECT_DOUBLE_EQ(after_host[off + 1], (100.0 * p + b + 0.5) * 2.0 + 2.0);
      } else {
        EXPECT_DOUBLE_EQ(after_host[off], hists_host[off]);
        EXPECT_DOUBLE_EQ(after_host[off + 1], hists_host[off + 1]);
      }
    }
  }
  CUDAStreamDestroy(stream);
}

TEST(CUDANCCLFoundations, LevelGatherScatterFP32CompactedAndBinSubset) {
  constexpr int kNumPairs = 4;
  constexpr int kFullBins = 12;
  const std::vector<int> valid_pairs = {1, 3};
  const std::vector<int> bin_idx = {0, 3, 6, 11};
  const int num_valid = static_cast<int>(valid_pairs.size());
  const int sub_bins = static_cast<int>(bin_idx.size());

  // hist_in_leaf slots are double-allocated (2*kFullBins doubles per pair); FP32 uses the first 2*kFullBins floats.
  CUDAVector<hist_t> hists_dev(static_cast<size_t>(kNumPairs) * kFullBins * 2);
  std::vector<float> init_f32(static_cast<size_t>(kNumPairs) * kFullBins * 4, -77.0f);
  for (int p = 0; p < kNumPairs; ++p) {
    for (int b = 0; b < kFullBins; ++b) {
      const size_t f_off = static_cast<size_t>(p) * kFullBins * 4 + 2 * b;
      init_f32[f_off] = static_cast<float>(p * 5 + b) - 3.5f;
      init_f32[f_off + 1] = static_cast<float>(p * 20 + b) + 0.25f;
    }
  }
  CopyFromHostToCUDADevice<float>(
      reinterpret_cast<float*>(hists_dev.RawData()), init_f32.data(), init_f32.size(), __FILE__, __LINE__);

  std::vector<CUDALeafSplitsStruct> structs_host(kNumPairs);
  for (int p = 0; p < kNumPairs; ++p) {
    structs_host[p] = {};
    structs_host[p].num_data_in_leaf = 10;
    structs_host[p].hist_in_leaf = hists_dev.RawData() + static_cast<size_t>(p) * kFullBins * 2;
  }
  CUDAVector<CUDALeafSplitsStruct> structs_dev(kNumPairs);
  CopyFromHostToCUDADevice<CUDALeafSplitsStruct>(structs_dev.RawData(), structs_host.data(), kNumPairs, __FILE__, __LINE__);

  std::vector<CUDAHybridPairDescriptor> descs_host(kNumPairs);
  for (int p = 0; p < kNumPairs; ++p) {
    descs_host[p] = {};
    descs_host[p].construct_valid = (p == 1 || p == 3) ? 1 : 0;
    descs_host[p].smaller_struct = (p == 0) ? nullptr : (structs_dev.RawDataReadOnly() + p);
  }
  CUDAVector<CUDAHybridPairDescriptor> descs_dev(kNumPairs);
  CopyFromHostToCUDADevice<CUDAHybridPairDescriptor>(descs_dev.RawData(), descs_host.data(), kNumPairs, __FILE__, __LINE__);

  CUDAVector<int> valid_dev(num_valid);
  CopyFromHostToCUDADevice<int>(valid_dev.RawData(), valid_pairs.data(), num_valid, __FILE__, __LINE__);
  CUDAVector<int> idx_dev(sub_bins);
  CopyFromHostToCUDADevice<int>(idx_dev.RawData(), bin_idx.data(), sub_bins, __FILE__, __LINE__);

  CUDAVector<float> stage_dev(static_cast<size_t>(num_valid) * sub_bins * 2);
  cudaStream_t stream = CUDAStreamCreateNonBlocking();

  CUDASingleGPUTreeLearner::LaunchNCCLGatherLevelFP32(
      descs_dev.RawDataReadOnly(), valid_dev.RawDataReadOnly(), idx_dev.RawDataReadOnly(),
      stage_dev.RawData(), sub_bins, num_valid, stream);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

  std::vector<float> stage_host(stage_dev.Size(), 0.0f);
  CopyFromCUDADeviceToHost<float>(stage_host.data(), stage_dev.RawDataReadOnly(), stage_host.size(), __FILE__, __LINE__);
  for (int slot = 0; slot < num_valid; ++slot) {
    const int p = valid_pairs[slot];
    for (int i = 0; i < sub_bins; ++i) {
      const int b = bin_idx[i];
      const size_t s_off = static_cast<size_t>(slot) * sub_bins * 2 + 2 * i;
      EXPECT_FLOAT_EQ(stage_host[s_off], static_cast<float>(p * 5 + b) - 3.5f);
      EXPECT_FLOAT_EQ(stage_host[s_off + 1], static_cast<float>(p * 20 + b) + 0.25f);
      stage_host[s_off] *= 3.0f;
      stage_host[s_off + 1] *= 3.0f;
    }
  }
  CopyFromHostToCUDADevice<float>(stage_dev.RawData(), stage_host.data(), stage_host.size(), __FILE__, __LINE__);

  CUDASingleGPUTreeLearner::LaunchNCCLScatterLevelFP32(
      stage_dev.RawDataReadOnly(), valid_dev.RawDataReadOnly(), idx_dev.RawDataReadOnly(),
      descs_dev.RawDataReadOnly(), sub_bins, num_valid, stream);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

  std::vector<float> after_f32(init_f32.size(), 0.0f);
  CopyFromCUDADeviceToHost<float>(
      after_f32.data(), reinterpret_cast<const float*>(hists_dev.RawDataReadOnly()), after_f32.size(), __FILE__, __LINE__);
  for (int p = 0; p < kNumPairs; ++p) {
    const bool valid = (p == 1 || p == 3);
    for (int b = 0; b < kFullBins; ++b) {
      const size_t f_off = static_cast<size_t>(p) * kFullBins * 4 + 2 * b;
      const bool in_sub = std::find(bin_idx.begin(), bin_idx.end(), b) != bin_idx.end();
      if (valid && in_sub) {
        EXPECT_FLOAT_EQ(after_f32[f_off], init_f32[f_off] * 3.0f);
        EXPECT_FLOAT_EQ(after_f32[f_off + 1], init_f32[f_off + 1] * 3.0f);
      } else {
        EXPECT_FLOAT_EQ(after_f32[f_off], init_f32[f_off]);
        EXPECT_FLOAT_EQ(after_f32[f_off + 1], init_f32[f_off + 1]);
      }
    }
  }
  CUDAStreamDestroy(stream);
}

TEST(CUDANCCLFoundations, LevelGatherScatterQuant16Int32MatchesInt64BitForBit) {
  constexpr int kNumPairs = 4;
  constexpr int kFullBins = 8;
  const std::vector<int> valid_pairs = {0, 2};
  const std::vector<int> bin_idx = {0, 2, 5, 7};
  const int num_valid = static_cast<int>(valid_pairs.size());
  const int sub_bins = static_cast<int>(bin_idx.size());

  // Construct two ranks of 16-bit packed histograms covering negative/positive grad cancellation,
  // negative + negative grad sums, and unsigned hessians summing right up to 65535 (bit 15 set, no carry).
  const std::vector<std::pair<int16_t, uint16_t>> rank0_vals = {
      {-5000, 12000}, {-10000, 32767}, {16000, 0}, {-32768, 1},
      {42, 40000}, {-1, 65535}, {32767, 100}, {-12345, 30000},
  };
  const std::vector<std::pair<int16_t, uint16_t>> rank1_vals = {
      {5000, 13000}, {-10000, 32768}, {-16000, 65535}, {32767, 65534},
      {-42, 25535}, {1, 0}, {-32767, 65435}, {12345, 35535},
  };

  auto run_rank = [&](const std::vector<std::pair<int16_t, uint16_t>>& vals,
                      std::vector<int32_t>* out32,
                      std::vector<int64_t>* out64) {
    CUDAVector<hist_t> hists_dev(static_cast<size_t>(kNumPairs) * kFullBins);
    std::vector<int32_t> hists_i32(static_cast<size_t>(kNumPairs) * kFullBins * 2, PackQuant16(77, 88));
    for (int p : valid_pairs) {
      for (int b = 0; b < kFullBins; ++b) {
        const size_t idx = static_cast<size_t>(p) * kFullBins * 2 + b;
        hists_i32[idx] = PackQuant16(vals[b].first, vals[b].second);
      }
    }
    CopyFromHostToCUDADevice<int32_t>(
        reinterpret_cast<int32_t*>(hists_dev.RawData()), hists_i32.data(), hists_i32.size(), __FILE__, __LINE__);

    std::vector<CUDALeafSplitsStruct> structs_host(kNumPairs);
    for (int p = 0; p < kNumPairs; ++p) {
      structs_host[p] = {};
      structs_host[p].num_data_in_leaf = 10;
      structs_host[p].hist_in_leaf = hists_dev.RawData() + static_cast<size_t>(p) * kFullBins;
    }
    CUDAVector<CUDALeafSplitsStruct> structs_dev(kNumPairs);
    CopyFromHostToCUDADevice<CUDALeafSplitsStruct>(structs_dev.RawData(), structs_host.data(), kNumPairs, __FILE__, __LINE__);

    std::vector<CUDAHybridPairDescriptor> descs_host(kNumPairs);
    for (int p = 0; p < kNumPairs; ++p) {
      descs_host[p] = {};
      descs_host[p].construct_valid = (p == 0 || p == 2) ? 1 : 0;
      descs_host[p].smaller_num_bits = 16;
      descs_host[p].smaller_struct = (p == 1) ? nullptr : (structs_dev.RawDataReadOnly() + p);
    }
    CUDAVector<CUDAHybridPairDescriptor> descs_dev(kNumPairs);
    CopyFromHostToCUDADevice<CUDAHybridPairDescriptor>(descs_dev.RawData(), descs_host.data(), kNumPairs, __FILE__, __LINE__);

    CUDAVector<int> valid_dev(num_valid);
    CopyFromHostToCUDADevice<int>(valid_dev.RawData(), valid_pairs.data(), num_valid, __FILE__, __LINE__);
    CUDAVector<int> idx_dev(sub_bins);
    CopyFromHostToCUDADevice<int>(idx_dev.RawData(), bin_idx.data(), sub_bins, __FILE__, __LINE__);

    CUDAVector<int32_t> stage32(static_cast<size_t>(num_valid) * sub_bins);
    CUDAVector<int64_t> stage64(static_cast<size_t>(num_valid) * sub_bins);
    cudaStream_t stream = CUDAStreamCreateNonBlocking();
    CUDASingleGPUTreeLearner::LaunchNCCLGatherLevelQuant16(
        descs_dev.RawDataReadOnly(), valid_dev.RawDataReadOnly(), idx_dev.RawDataReadOnly(),
        stage32.RawData(), sub_bins, num_valid, stream);
    CUDASingleGPUTreeLearner::LaunchNCCLGatherLevelQuant(
        descs_dev.RawDataReadOnly(), valid_dev.RawDataReadOnly(), idx_dev.RawDataReadOnly(),
        stage64.RawData(), sub_bins, num_valid, stream);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    out32->resize(stage32.Size());
    out64->resize(stage64.Size());
    CopyFromCUDADeviceToHost<int32_t>(out32->data(), stage32.RawDataReadOnly(), stage32.Size(), __FILE__, __LINE__);
    CopyFromCUDADeviceToHost<int64_t>(out64->data(), stage64.RawDataReadOnly(), stage64.Size(), __FILE__, __LINE__);
    CUDAStreamDestroy(stream);
  };

  std::vector<int32_t> r0_32, r1_32;
  std::vector<int64_t> r0_64, r1_64;
  run_rank(rank0_vals, &r0_32, &r0_64);
  run_rank(rank1_vals, &r1_32, &r1_64);

  // Sum in two's-complement int32 (simulating ncclInt32 ncclSum) and in int64 (simulating ncclInt64 ncclSum).
  std::vector<int32_t> sum32(r0_32.size());
  std::vector<int64_t> sum64(r0_64.size());
  for (size_t i = 0; i < r0_32.size(); ++i) {
    sum32[i] = static_cast<int32_t>(static_cast<uint32_t>(r0_32[i]) + static_cast<uint32_t>(r1_32[i]));
    sum64[i] = r0_64[i] + r1_64[i];
  }

  // Scatter both back to separate device histograms and assert bit-for-bit identity!
  auto scatter_and_read = [&](bool use16) {
    CUDAVector<hist_t> hists_dev(static_cast<size_t>(kNumPairs) * kFullBins);
    const std::vector<int32_t> sentinel(static_cast<size_t>(kNumPairs) * kFullBins * 2, PackQuant16(-11, 22));
    CopyFromHostToCUDADevice<int32_t>(
        reinterpret_cast<int32_t*>(hists_dev.RawData()), sentinel.data(), sentinel.size(), __FILE__, __LINE__);

    std::vector<CUDALeafSplitsStruct> structs_host(kNumPairs);
    for (int p = 0; p < kNumPairs; ++p) {
      structs_host[p] = {};
      structs_host[p].num_data_in_leaf = 10;
      structs_host[p].hist_in_leaf = hists_dev.RawData() + static_cast<size_t>(p) * kFullBins;
    }
    CUDAVector<CUDALeafSplitsStruct> structs_dev(kNumPairs);
    CopyFromHostToCUDADevice<CUDALeafSplitsStruct>(structs_dev.RawData(), structs_host.data(), kNumPairs, __FILE__, __LINE__);

    std::vector<CUDAHybridPairDescriptor> descs_host(kNumPairs);
    for (int p = 0; p < kNumPairs; ++p) {
      descs_host[p] = {};
      descs_host[p].construct_valid = (p == 0 || p == 2) ? 1 : 0;
      descs_host[p].smaller_num_bits = 16;
      descs_host[p].smaller_struct = (p == 3) ? nullptr : (structs_dev.RawDataReadOnly() + p);
    }
    CUDAVector<CUDAHybridPairDescriptor> descs_dev(kNumPairs);
    CopyFromHostToCUDADevice<CUDAHybridPairDescriptor>(descs_dev.RawData(), descs_host.data(), kNumPairs, __FILE__, __LINE__);

    CUDAVector<int> valid_dev(num_valid);
    CopyFromHostToCUDADevice<int>(valid_dev.RawData(), valid_pairs.data(), num_valid, __FILE__, __LINE__);
    CUDAVector<int> idx_dev(sub_bins);
    CopyFromHostToCUDADevice<int>(idx_dev.RawData(), bin_idx.data(), sub_bins, __FILE__, __LINE__);

    cudaStream_t stream = CUDAStreamCreateNonBlocking();
    if (use16) {
      CUDAVector<int32_t> stage_dev(sum32.size());
      CopyFromHostToCUDADevice<int32_t>(stage_dev.RawData(), sum32.data(), sum32.size(), __FILE__, __LINE__);
      CUDASingleGPUTreeLearner::LaunchNCCLScatterLevelQuant16(
          stage_dev.RawDataReadOnly(), valid_dev.RawDataReadOnly(), idx_dev.RawDataReadOnly(),
          descs_dev.RawDataReadOnly(), sub_bins, num_valid, stream);
    } else {
      CUDAVector<int64_t> stage_dev(sum64.size());
      CopyFromHostToCUDADevice<int64_t>(stage_dev.RawData(), sum64.data(), sum64.size(), __FILE__, __LINE__);
      CUDASingleGPUTreeLearner::LaunchNCCLScatterLevelQuant(
          stage_dev.RawDataReadOnly(), valid_dev.RawDataReadOnly(), idx_dev.RawDataReadOnly(),
          descs_dev.RawDataReadOnly(), sub_bins, num_valid, stream);
    }
    EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    CUDAStreamDestroy(stream);

    std::vector<int32_t> out(sentinel.size(), 0);
    CopyFromCUDADeviceToHost<int32_t>(
        out.data(), reinterpret_cast<const int32_t*>(hists_dev.RawDataReadOnly()), out.size(), __FILE__, __LINE__);
    return out;
  };

  const std::vector<int32_t> via_int32 = scatter_and_read(true);
  const std::vector<int32_t> via_int64 = scatter_and_read(false);
  EXPECT_EQ(via_int32, via_int64);

  // Also check decoded (grad, hess) sums directly.
  for (int p : valid_pairs) {
    for (int b : bin_idx) {
      const size_t off = static_cast<size_t>(p) * kFullBins * 2 + b;
      const int32_t packed = via_int32[off];
      const int16_t got_g = static_cast<int16_t>(packed >> 16);
      const uint16_t got_h = static_cast<uint16_t>(packed & 0x0000ffff);
      const int exp_g = static_cast<int>(rank0_vals[b].first) + static_cast<int>(rank1_vals[b].first);
      const int exp_h = static_cast<int>(rank0_vals[b].second) + static_cast<int>(rank1_vals[b].second);
      EXPECT_EQ(static_cast<int>(got_g), exp_g);
      EXPECT_EQ(static_cast<int>(got_h), exp_h);
    }
  }
}

TEST(CUDANCCLFoundations, LevelGatherScatterQuantMixed16And32BitCompacted) {
  constexpr int kNumPairs = 4;
  constexpr int kFullBins = 6;
  const std::vector<int> valid_pairs = {0, 2};  // pair 0 is 16-bit, pair 2 is 32-bit
  const int num_valid = static_cast<int>(valid_pairs.size());

  CUDAVector<hist_t> hists_dev(static_cast<size_t>(kNumPairs) * kFullBins);
  std::vector<int64_t> hists_i64(static_cast<size_t>(kNumPairs) * kFullBins, 0);
  // Pair 0 (16-bit packed int32s in first half of slot)
  int32_t* p0 = reinterpret_cast<int32_t*>(hists_i64.data());
  for (int b = 0; b < kFullBins; ++b) {
    p0[b] = PackQuant16(static_cast<int16_t>(-100 * (b + 1)), static_cast<uint16_t>(200 * (b + 1)));
  }
  // Pair 2 (32-bit packed int64s)
  for (int b = 0; b < kFullBins; ++b) {
    hists_i64[2 * kFullBins + b] = PackQuant32(-100000 * (b + 1), 200000u * static_cast<uint32_t>(b + 1));
  }
  CopyFromHostToCUDADevice<int64_t>(
      reinterpret_cast<int64_t*>(hists_dev.RawData()), hists_i64.data(), hists_i64.size(), __FILE__, __LINE__);

  std::vector<CUDALeafSplitsStruct> structs_host(kNumPairs);
  for (int p = 0; p < kNumPairs; ++p) {
    structs_host[p] = {};
    structs_host[p].num_data_in_leaf = 10;
    structs_host[p].hist_in_leaf = hists_dev.RawData() + static_cast<size_t>(p) * kFullBins;
  }
  CUDAVector<CUDALeafSplitsStruct> structs_dev(kNumPairs);
  CopyFromHostToCUDADevice<CUDALeafSplitsStruct>(structs_dev.RawData(), structs_host.data(), kNumPairs, __FILE__, __LINE__);

  std::vector<CUDAHybridPairDescriptor> descs_host(kNumPairs);
  for (int p = 0; p < kNumPairs; ++p) {
    descs_host[p] = {};
    descs_host[p].construct_valid = (p == 0 || p == 2) ? 1 : 0;
    descs_host[p].smaller_num_bits = (p == 2) ? 32 : 16;
    descs_host[p].smaller_struct = (p == 1 || p == 3) ? nullptr : (structs_dev.RawDataReadOnly() + p);
  }
  CUDAVector<CUDAHybridPairDescriptor> descs_dev(kNumPairs);
  CopyFromHostToCUDADevice<CUDAHybridPairDescriptor>(descs_dev.RawData(), descs_host.data(), kNumPairs, __FILE__, __LINE__);

  CUDAVector<int> valid_dev(num_valid);
  CopyFromHostToCUDADevice<int>(valid_dev.RawData(), valid_pairs.data(), num_valid, __FILE__, __LINE__);

  CUDAVector<int64_t> stage_dev(static_cast<size_t>(num_valid) * kFullBins);
  cudaStream_t stream = CUDAStreamCreateNonBlocking();

  CUDASingleGPUTreeLearner::LaunchNCCLGatherLevelQuant(
      descs_dev.RawDataReadOnly(), valid_dev.RawDataReadOnly(), nullptr,
      stage_dev.RawData(), kFullBins, num_valid, stream);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

  std::vector<int64_t> stage_host(stage_dev.Size(), 0);
  CopyFromCUDADeviceToHost<int64_t>(stage_host.data(), stage_dev.RawDataReadOnly(), stage_host.size(), __FILE__, __LINE__);
  for (int64_t& v : stage_host) {
    v = v + v;  // simulate 2 identical ranks
  }
  CopyFromHostToCUDADevice<int64_t>(stage_dev.RawData(), stage_host.data(), stage_host.size(), __FILE__, __LINE__);

  CUDASingleGPUTreeLearner::LaunchNCCLScatterLevelQuant(
      stage_dev.RawDataReadOnly(), valid_dev.RawDataReadOnly(), nullptr,
      descs_dev.RawDataReadOnly(), kFullBins, num_valid, stream);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  CUDAStreamDestroy(stream);

  std::vector<int64_t> after_i64(hists_i64.size(), 0);
  CopyFromCUDADeviceToHost<int64_t>(
      after_i64.data(), reinterpret_cast<const int64_t*>(hists_dev.RawDataReadOnly()), after_i64.size(), __FILE__, __LINE__);

  const int32_t* p0_after = reinterpret_cast<const int32_t*>(after_i64.data());
  for (int b = 0; b < kFullBins; ++b) {
    EXPECT_EQ(static_cast<int16_t>(p0_after[b] >> 16), static_cast<int16_t>(-200 * (b + 1)));
    EXPECT_EQ(static_cast<uint16_t>(p0_after[b] & 0x0000ffff), static_cast<uint16_t>(400 * (b + 1)));
    const int64_t v32 = after_i64[2 * kFullBins + b];
    EXPECT_EQ(static_cast<int32_t>(v32 >> 32), -200000 * (b + 1));
    EXPECT_EQ(static_cast<uint32_t>(v32 & 0xffffffffLL), 400000u * static_cast<uint32_t>(b + 1));
  }
}

TEST(CUDANCCLFoundations, ZeroLocalRowsPairGatherEmitsZero) {
  // Under multi-GPU (especially 4-8 GPUs), a globally valid leaf (construct_valid == 1)
  // can have 0 local rows on one rank. Gather kernels must emit 0 instead of reading
  // stale histogram memory into peer ranks.
  constexpr int kNumPairs = 2;
  constexpr int kNumBins = 8;

  CUDAVector<hist_t> hists_dev(static_cast<size_t>(kNumPairs) * kNumBins * 2);
  std::vector<double> hists_host(static_cast<size_t>(kNumPairs) * kNumBins * 2, 0.0);
  for (int b = 0; b < kNumBins; ++b) {
    // Pair 0 has local rows -> real data; pair 1 has 0 local rows -> stale garbage.
    hists_host[2 * b] = 1.0 + b;
    hists_host[2 * b + 1] = 2.0 + b;
    hists_host[kNumBins * 2 + 2 * b] = 99999.0;
    hists_host[kNumBins * 2 + 2 * b + 1] = -88888.0;
  }
  CopyFromHostToCUDADevice<hist_t>(hists_dev.RawData(), hists_host.data(), hists_host.size(), __FILE__, __LINE__);

  std::vector<CUDALeafSplitsStruct> structs_host(kNumPairs);
  for (int p = 0; p < kNumPairs; ++p) {
    structs_host[p] = {};
    structs_host[p].leaf_index = p;
    structs_host[p].num_data_in_leaf = (p == 0) ? 15 : 0;
    structs_host[p].hist_in_leaf = hists_dev.RawData() + static_cast<size_t>(p) * kNumBins * 2;
  }
  CUDAVector<CUDALeafSplitsStruct> structs_dev(kNumPairs);
  CopyFromHostToCUDADevice<CUDALeafSplitsStruct>(structs_dev.RawData(), structs_host.data(), kNumPairs, __FILE__, __LINE__);

  std::vector<CUDAHybridPairDescriptor> descs_host(kNumPairs);
  for (int p = 0; p < kNumPairs; ++p) {
    descs_host[p] = {};
    descs_host[p].construct_valid = 1;
    descs_host[p].smaller_num_bits = 16;
    descs_host[p].smaller_struct = structs_dev.RawDataReadOnly() + p;
  }
  CUDAVector<CUDAHybridPairDescriptor> descs_dev(kNumPairs);
  CopyFromHostToCUDADevice<CUDAHybridPairDescriptor>(descs_dev.RawData(), descs_host.data(), kNumPairs, __FILE__, __LINE__);

  cudaStream_t stream = CUDAStreamCreateNonBlocking();
  CUDAVector<double> stage_f64(static_cast<size_t>(kNumPairs) * kNumBins * 2);
  CUDASingleGPUTreeLearner::LaunchNCCLGatherLevel(
      descs_dev.RawDataReadOnly(), nullptr, nullptr, stage_f64.RawData(), kNumBins, kNumPairs, stream);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  std::vector<double> out_f64(stage_f64.Size(), -1.0);
  CopyFromCUDADeviceToHost<double>(out_f64.data(), stage_f64.RawDataReadOnly(), out_f64.size(), __FILE__, __LINE__);
  for (int b = 0; b < kNumBins; ++b) {
    EXPECT_DOUBLE_EQ(out_f64[2 * b], 1.0 + b);
    EXPECT_DOUBLE_EQ(out_f64[2 * b + 1], 2.0 + b);
    EXPECT_DOUBLE_EQ(out_f64[kNumBins * 2 + 2 * b], 0.0);
    EXPECT_DOUBLE_EQ(out_f64[kNumBins * 2 + 2 * b + 1], 0.0);
  }
  CUDAStreamDestroy(stream);
}

TEST(CUDANCCLFoundations, ReduceScatterGatherScatterRoundtrip) {
  // Simulate P=4 ranks running LaunchNCCLGatherLevelRS* -> cross-rank ReduceScatter sum ->
  // LaunchNCCLScatterLevelRS* with -1 slice padding, dls->live_pairs < max_splits,
  // and one rank holding 0 local rows for pair 1.
  constexpr int kNumRanks = 4;
  constexpr int kMaxSplits = 4;
  constexpr int kLivePairs = 2;
  constexpr int kFullBins = 11;
  constexpr int kSliceBins = 3;  // 4 * 3 = 12 >= 11, so rank 3 has one -1 pad bin.

  std::vector<int> gather_idx(kNumRanks * kSliceBins, -1);
  for (int b = 0; b < kFullBins; ++b) {
    gather_idx[b] = b;  // r0: [0,1,2], r1: [3,4,5], r2: [6,7,8], r3: [9,10,-1]
  }
  const int rank_my_bins[kNumRanks] = {3, 3, 3, 2};
  CUDAVector<int> gather_idx_dev(gather_idx.size());
  CopyFromHostToCUDADevice<int>(gather_idx_dev.RawData(), gather_idx.data(), gather_idx.size(), __FILE__, __LINE__);

  Falcata::CUDADeviceLevelState dls_host{};
  dls_host.live_pairs = kLivePairs;
  CUDAVector<Falcata::CUDADeviceLevelState> dls_dev(1);
  CopyFromHostToCUDADevice<Falcata::CUDADeviceLevelState>(dls_dev.RawData(), &dls_host, 1, __FILE__, __LINE__);

  cudaStream_t stream = CUDAStreamCreateNonBlocking();

  // 1. Quantized mixed 16/32-bit ReduceScatter roundtrip.
  {
    std::vector<std::vector<int64_t>> rank_send(kNumRanks);
    std::vector<std::vector<int64_t>> rank_hists_init(kNumRanks);
    for (int r = 0; r < kNumRanks; ++r) {
      CUDAVector<hist_t> hists_dev(static_cast<size_t>(kMaxSplits) * kFullBins);
      rank_hists_init[r].assign(static_cast<size_t>(kMaxSplits) * kFullBins, 0);
      // Pair 0: 16-bit packed int32s; Pair 1: 32-bit packed int64s (rank 2 has 0 local rows + garbage).
      int32_t* p0 = reinterpret_cast<int32_t*>(rank_hists_init[r].data());
      for (int b = 0; b < kFullBins; ++b) {
        p0[b] = PackQuant16(static_cast<int16_t>((r + 1) * 10 - b), static_cast<uint16_t>((r + 1) * 5 + b));
        rank_hists_init[r][kFullBins + b] = (r == 2)
            ? PackQuant32(-777777, 888888u)  // must be zeroed by gather because local rows == 0
            : PackQuant32((r + 1) * 1000 - b * 3, static_cast<uint32_t>((r + 1) * 500 + b));
      }
      CopyFromHostToCUDADevice<int64_t>(reinterpret_cast<int64_t*>(hists_dev.RawData()),
                                        rank_hists_init[r].data(), rank_hists_init[r].size(), __FILE__, __LINE__);

      std::vector<CUDALeafSplitsStruct> structs_host(kMaxSplits);
      for (int p = 0; p < kMaxSplits; ++p) {
        structs_host[p] = {};
        structs_host[p].num_data_in_leaf = (p == 1 && r == 2) ? 0 : 25;
        structs_host[p].hist_in_leaf = hists_dev.RawData() + static_cast<size_t>(p) * kFullBins;
      }
      CUDAVector<CUDALeafSplitsStruct> structs_dev(kMaxSplits);
      CopyFromHostToCUDADevice<CUDALeafSplitsStruct>(structs_dev.RawData(), structs_host.data(), kMaxSplits, __FILE__, __LINE__);

      std::vector<CUDAHybridPairDescriptor> descs_host(kMaxSplits);
      for (int p = 0; p < kMaxSplits; ++p) {
        descs_host[p] = {};
        descs_host[p].construct_valid = (p < kLivePairs) ? 1 : 0;
        descs_host[p].smaller_num_bits = (p == 1) ? 32 : 16;
        descs_host[p].smaller_struct = (p >= kLivePairs) ? nullptr : (structs_dev.RawDataReadOnly() + p);
      }
      CUDAVector<CUDAHybridPairDescriptor> descs_dev(kMaxSplits);
      CopyFromHostToCUDADevice<CUDAHybridPairDescriptor>(descs_dev.RawData(), descs_host.data(), kMaxSplits, __FILE__, __LINE__);

      CUDAVector<int64_t> send_dev(static_cast<size_t>(kNumRanks) * kMaxSplits * kSliceBins);
      CUDASingleGPUTreeLearner::LaunchNCCLGatherLevelRSQuant(
          descs_dev.RawDataReadOnly(), nullptr, gather_idx_dev.RawDataReadOnly(),
          send_dev.RawData(), kSliceBins, kMaxSplits, kNumRanks, stream, dls_dev.RawDataReadOnly());
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      rank_send[r].resize(send_dev.Size());
      CopyFromCUDADeviceToHost<int64_t>(rank_send[r].data(), send_dev.RawDataReadOnly(), send_dev.Size(), __FILE__, __LINE__);
    }

    // ReduceScatter: rank dst receives sum over src=0..3 of chunk dst.
    const size_t chunk_len = static_cast<size_t>(kMaxSplits) * kSliceBins;
    for (int dst = 0; dst < kNumRanks; ++dst) {
      std::vector<int64_t> recv_host(chunk_len, 0);
      for (int src = 0; src < kNumRanks; ++src) {
        for (size_t i = 0; i < chunk_len; ++i) {
          recv_host[i] += rank_send[src][static_cast<size_t>(dst) * chunk_len + i];
        }
      }
      CUDAVector<hist_t> hists_dev(static_cast<size_t>(kMaxSplits) * kFullBins);
      std::vector<int64_t> sentinel(static_cast<size_t>(kMaxSplits) * kFullBins, -1);
      CopyFromHostToCUDADevice<int64_t>(reinterpret_cast<int64_t*>(hists_dev.RawData()),
                                        sentinel.data(), sentinel.size(), __FILE__, __LINE__);

      std::vector<CUDALeafSplitsStruct> structs_host(kMaxSplits);
      for (int p = 0; p < kMaxSplits; ++p) {
        structs_host[p] = {};
        structs_host[p].num_data_in_leaf = 25;
        structs_host[p].hist_in_leaf = hists_dev.RawData() + static_cast<size_t>(p) * kFullBins;
      }
      CUDAVector<CUDALeafSplitsStruct> structs_dev(kMaxSplits);
      CopyFromHostToCUDADevice<CUDALeafSplitsStruct>(structs_dev.RawData(), structs_host.data(), kMaxSplits, __FILE__, __LINE__);

      std::vector<CUDAHybridPairDescriptor> descs_host(kMaxSplits);
      for (int p = 0; p < kMaxSplits; ++p) {
        descs_host[p] = {};
        descs_host[p].construct_valid = (p < kLivePairs) ? 1 : 0;
        descs_host[p].smaller_num_bits = (p == 1) ? 32 : 16;
        descs_host[p].smaller_struct = (p >= kLivePairs) ? nullptr : (structs_dev.RawDataReadOnly() + p);
      }
      CUDAVector<CUDAHybridPairDescriptor> descs_dev(kMaxSplits);
      CopyFromHostToCUDADevice<CUDAHybridPairDescriptor>(descs_dev.RawData(), descs_host.data(), kMaxSplits, __FILE__, __LINE__);

      CUDAVector<int64_t> recv_dev(chunk_len);
      CopyFromHostToCUDADeviceAsync<int64_t>(recv_dev.RawData(), recv_host.data(), chunk_len, stream, __FILE__, __LINE__);
      CUDASingleGPUTreeLearner::LaunchNCCLScatterLevelRSQuant(
          recv_dev.RawDataReadOnly(), nullptr,
          gather_idx_dev.RawDataReadOnly() + static_cast<size_t>(dst) * kSliceBins,
          descs_dev.RawDataReadOnly(), kSliceBins, rank_my_bins[dst], kMaxSplits, stream, dls_dev.RawDataReadOnly());
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

      std::vector<int64_t> after(sentinel.size(), 0);
      CopyFromCUDADeviceToHost<int64_t>(after.data(), reinterpret_cast<const int64_t*>(hists_dev.RawDataReadOnly()),
                                        after.size(), __FILE__, __LINE__);
      const int32_t* p0_after = reinterpret_cast<const int32_t*>(after.data());
      for (int i = 0; i < rank_my_bins[dst]; ++i) {
        const int b = gather_idx[static_cast<size_t>(dst) * kSliceBins + i];
        // Pair 0 (16-bit): all 4 ranks contributed: sum(r+1) = 10
        EXPECT_EQ(static_cast<int16_t>(p0_after[b] >> 16), static_cast<int16_t>(100 - 4 * b));
        EXPECT_EQ(static_cast<uint16_t>(p0_after[b] & 0x0000ffff), static_cast<uint16_t>(50 + 4 * b));
        // Pair 1 (32-bit): ranks 0, 1, 3 contributed (rank 2 had 0 local rows): sum(r+1) = 1+2+4 = 7
        const int64_t v1 = after[kFullBins + b];
        EXPECT_EQ(static_cast<int32_t>(v1 >> 32), 7000 - 9 * b);
        EXPECT_EQ(static_cast<uint32_t>(v1 & 0xffffffffLL), static_cast<uint32_t>(3500 + 3 * b));
      }
    }
  }
  CUDAStreamDestroy(stream);
}

TEST(CUDANCCLFoundations, CompactSplitInfoPackReduceParity) {
  // Verify exact single-GPU-matching tie-breaking (higher gain > smaller real_feature_index >
  // smaller threshold), invalid leaves, larger_leaf_index == -1, and dls->live_pairs guard.
  constexpr int kNumRanks = 4;
  constexpr int kMaxPairs = 3;
  constexpr int kLivePairs = 2;
  constexpr int kNumLeaves = 8;

  cudaStream_t stream = CUDAStreamCreateNonBlocking();
  Falcata::CUDADeviceLevelState dls_host{};
  dls_host.live_pairs = kLivePairs;
  CUDAVector<Falcata::CUDADeviceLevelState> dls_dev(1);
  CopyFromHostToCUDADeviceAsync<Falcata::CUDADeviceLevelState>(dls_dev.RawData(), &dls_host, 1, stream, __FILE__, __LINE__);

  std::vector<CUDAHybridPairDescriptor> descs_host(kMaxPairs);
  for (int p = 0; p < kMaxPairs; ++p) descs_host[p] = {};
  descs_host[0].smaller_leaf_index = 0;
  descs_host[0].larger_leaf_index = 1;
  descs_host[1].smaller_leaf_index = 2;
  descs_host[1].larger_leaf_index = -1;  // root-like single leaf
  descs_host[2].smaller_leaf_index = 4;  // past live_pairs -> must not be touched
  descs_host[2].larger_leaf_index = 5;
  CUDAVector<CUDAHybridPairDescriptor> descs_dev(kMaxPairs);
  CopyFromHostToCUDADeviceAsync<CUDAHybridPairDescriptor>(descs_dev.RawData(), descs_host.data(), kMaxPairs, stream, __FILE__, __LINE__);

  // Permuted inner -> real feature map: inner=7 maps to real=1, while inner=2 maps to real=5.
  // So on an equal-gain tie between inner=7 (real=1) and inner=2 (real=5), inner=7 MUST win!
  std::vector<int> inner_to_real(10, 0);
  for (int i = 0; i < 10; ++i) inner_to_real[i] = i;
  inner_to_real[7] = 1;
  inner_to_real[2] = 5;
  CUDAVector<int> inner_to_real_dev(inner_to_real.size());
  CopyFromHostToCUDADeviceAsync<int>(inner_to_real_dev.RawData(), inner_to_real.data(), inner_to_real.size(), stream, __FILE__, __LINE__);

  auto make_split = [](int leaf, bool valid, double gain, int feat, uint32_t thr, int lc, int rc) {
    Falcata::CUDASplitInfo s;
    s.is_valid = valid;
    s.leaf_index = leaf;
    s.gain = gain;
    s.inner_feature_index = feat;
    s.threshold = thr;
    s.default_left = (thr & 1u) != 0;
    s.left_sum_gradients = -1.5 * feat;
    s.left_sum_hessians = 10.0 + lc;
    s.left_sum_of_gradients_hessians = static_cast<int64_t>(lc) * 100;
    s.left_count = lc;
    s.left_gain = gain * 0.4;
    s.left_value = 0.25 * feat;
    s.right_sum_gradients = 1.5 * feat;
    s.right_sum_hessians = 20.0 + rc;
    s.right_sum_of_gradients_hessians = static_cast<int64_t>(rc) * 100;
    s.right_count = rc;
    s.right_gain = gain * 0.6;
    s.right_value = -0.25 * feat;
    return s;
  };

  const int slots = 2 * kMaxPairs;
  std::vector<CUDASingleGPUTreeLearner::NCCLCompactSplitInfo> gathered_host(static_cast<size_t>(kNumRanks) * slots);

  // Build per-rank leaf caches and pack each rank on GPU.
  for (int r = 0; r < kNumRanks; ++r) {
    std::vector<Falcata::CUDASplitInfo> host_leaves(kNumLeaves);
    for (int l = 0; l < kNumLeaves; ++l) {
      host_leaves[l] = make_split(l, false, Falcata::kMinScore, -1, 0, 0, 0);
    }
    // Leaf 0: exact gain tie (12.5) between rank 1 (inner=7 -> real=1, thr=3) and rank 3 (inner=2 -> real=5, thr=9)
    // -> rank 1 wins (smaller real_feature_index, matching CUDABestSplitFinder).
    if (r == 0) host_leaves[0] = make_split(0, true, 10.0, 1, 1, 10, 20);
    if (r == 1) host_leaves[0] = make_split(0, true, 12.5, 7, 3, 11, 19);
    if (r == 2) host_leaves[0] = make_split(0, false, 99.0, 0, 0, 0, 0);  // invalid -> ignored
    if (r == 3) host_leaves[0] = make_split(0, true, 12.5, 2, 9, 12, 18);

    // Leaf 1: exact (gain=5.0, feat=4) tie between rank 0 (thr=8) and rank 2 (thr=3) -> rank 2 wins (smaller thr).
    if (r == 0) host_leaves[1] = make_split(1, true, 5.0, 4, 8, 5, 15);
    if (r == 2) host_leaves[1] = make_split(1, true, 5.0, 4, 3, 6, 14);

    // Leaf 2: all ranks invalid -> stays invalid.

    CUDAVector<Falcata::CUDASplitInfo> leaves_dev(kNumLeaves);
    CopyFromHostToCUDADeviceAsync<Falcata::CUDASplitInfo>(leaves_dev.RawData(), host_leaves.data(), kNumLeaves, stream, __FILE__, __LINE__);
    CUDAVector<CUDASingleGPUTreeLearner::NCCLCompactSplitInfo> send_dev(slots);
    CUDASingleGPUTreeLearner::LaunchNCCLPackLevelBestSplits(
        descs_dev.RawDataReadOnly(), dls_dev.RawDataReadOnly(),
        leaves_dev.RawDataReadOnly(), inner_to_real_dev.RawDataReadOnly(),
        send_dev.RawData(), kMaxPairs, stream);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    CopyFromCUDADeviceToHost<CUDASingleGPUTreeLearner::NCCLCompactSplitInfo>(
        gathered_host.data() + static_cast<size_t>(r) * slots, send_dev.RawDataReadOnly(), slots, __FILE__, __LINE__);
  }

  // Reduce on GPU into fresh output buffer (with sentinel on leaf 4 to ensure live_pairs guard works).
  std::vector<Falcata::CUDASplitInfo> out_leaves(kNumLeaves);
  for (int l = 0; l < kNumLeaves; ++l) {
    out_leaves[l] = make_split(l, true, 777.0, 99, 99, 1, 1);
  }
  CUDAVector<Falcata::CUDASplitInfo> out_dev(kNumLeaves);
  CopyFromHostToCUDADeviceAsync<Falcata::CUDASplitInfo>(out_dev.RawData(), out_leaves.data(), kNumLeaves, stream, __FILE__, __LINE__);
  CUDAVector<CUDASingleGPUTreeLearner::NCCLCompactSplitInfo> gathered_dev(gathered_host.size());
  CopyFromHostToCUDADeviceAsync<CUDASingleGPUTreeLearner::NCCLCompactSplitInfo>(
      gathered_dev.RawData(), gathered_host.data(), gathered_host.size(), stream, __FILE__, __LINE__);

  CUDASingleGPUTreeLearner::LaunchNCCLReduceLevelBestSplits(
      descs_dev.RawDataReadOnly(), dls_dev.RawDataReadOnly(),
      gathered_dev.RawDataReadOnly(), kNumRanks, kMaxPairs, out_dev.RawData(), stream);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  CopyFromCUDADeviceToHost<Falcata::CUDASplitInfo>(out_leaves.data(), out_dev.RawDataReadOnly(), kNumLeaves, __FILE__, __LINE__);
  for (auto& s : out_leaves) s.ScrubDevicePointers();

  // Leaf 0 -> rank 1 (gain=12.5, inner=7 / real=1, thr=3, lc=11, rc=19)
  EXPECT_TRUE(out_leaves[0].is_valid);
  EXPECT_DOUBLE_EQ(out_leaves[0].gain, 12.5);
  EXPECT_EQ(out_leaves[0].inner_feature_index, 7);
  EXPECT_EQ(out_leaves[0].threshold, 3u);
  EXPECT_EQ(out_leaves[0].left_count, 11);
  EXPECT_EQ(out_leaves[0].right_count, 19);

  // Leaf 1 -> rank 2 (gain=5.0, feat=4, thr=3, lc=6, rc=14)
  EXPECT_TRUE(out_leaves[1].is_valid);
  EXPECT_DOUBLE_EQ(out_leaves[1].gain, 5.0);
  EXPECT_EQ(out_leaves[1].inner_feature_index, 4);
  EXPECT_EQ(out_leaves[1].threshold, 3u);
  EXPECT_EQ(out_leaves[1].left_count, 6);
  EXPECT_EQ(out_leaves[1].right_count, 14);

  // Leaf 2 -> all ranks invalid
  EXPECT_FALSE(out_leaves[2].is_valid);

  // Leaf 4 -> beyond dls->live_pairs, sentinel untouched
  EXPECT_TRUE(out_leaves[4].is_valid);
  EXPECT_DOUBLE_EQ(out_leaves[4].gain, 777.0);
  EXPECT_EQ(out_leaves[4].inner_feature_index, 99);

  CUDAStreamDestroy(stream);
}

TEST(CUDANCCLFoundations, DeviceLevelChildCountsGather) {
  constexpr int kMaxSplits = 4;
  constexpr int kLiveSplits = 2;
  std::vector<Falcata::CUDAHybridApplyDescriptor> apply_host(kMaxSplits);
  for (int k = 0; k < kMaxSplits; ++k) {
    apply_host[k] = {};
    apply_host[k].left_leaf_index = k;
    apply_host[k].right_leaf_index = k + 4;
  }
  const std::vector<data_size_t> leaf_counts = {10, 20, 30, 40, 15, 25, 35, 45};
  Falcata::CUDADeviceLevelState dls_host{};
  dls_host.live_splits = kLiveSplits;
  dls_host.done = 0;

  CUDAVector<Falcata::CUDAHybridApplyDescriptor> apply_dev(kMaxSplits);
  CUDAVector<data_size_t> counts_dev(leaf_counts.size());
  CUDAVector<Falcata::CUDADeviceLevelState> dls_dev(1);
  CUDAVector<data_size_t> out_dev(2 * kMaxSplits);
  cudaStream_t stream = CUDAStreamCreateNonBlocking();
  CopyFromHostToCUDADeviceAsync<Falcata::CUDAHybridApplyDescriptor>(apply_dev.RawData(), apply_host.data(), kMaxSplits, stream, __FILE__, __LINE__);
  CopyFromHostToCUDADeviceAsync<data_size_t>(counts_dev.RawData(), leaf_counts.data(), leaf_counts.size(), stream, __FILE__, __LINE__);
  CopyFromHostToCUDADeviceAsync<Falcata::CUDADeviceLevelState>(dls_dev.RawData(), &dls_host, 1, stream, __FILE__, __LINE__);
  CUDASingleGPUTreeLearner::LaunchNCCLGatherLevelChildCounts(
      apply_dev.RawDataReadOnly(), counts_dev.RawDataReadOnly(), dls_dev.RawDataReadOnly(),
      out_dev.RawData(), kMaxSplits, stream);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  std::vector<data_size_t> out_host(2 * kMaxSplits, -1);
  CopyFromCUDADeviceToHost<data_size_t>(out_host.data(), out_dev.RawDataReadOnly(), out_host.size(), __FILE__, __LINE__);
  EXPECT_EQ(out_host, (std::vector<data_size_t>{10, 15, 20, 25, 0, 0, 0, 0}));

  // When dls->done == 1, all child counts must gather as 0.
  dls_host.done = 1;
  CopyFromHostToCUDADeviceAsync<Falcata::CUDADeviceLevelState>(dls_dev.RawData(), &dls_host, 1, stream, __FILE__, __LINE__);
  CUDASingleGPUTreeLearner::LaunchNCCLGatherLevelChildCounts(
      apply_dev.RawDataReadOnly(), counts_dev.RawDataReadOnly(), dls_dev.RawDataReadOnly(),
      out_dev.RawData(), kMaxSplits, stream);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  CopyFromCUDADeviceToHost<data_size_t>(out_host.data(), out_dev.RawDataReadOnly(), out_host.size(), __FILE__, __LINE__);
  EXPECT_EQ(out_host, std::vector<data_size_t>(2 * kMaxSplits, 0));
  CUDAStreamDestroy(stream);
}

#ifdef USE_NCCL

TEST(CUDANCCLFoundations, SingleRankNCCLReduceScatterAndAllGatherSmoke) {
  if (!Falcata::NcclShim::Available()) {
    GTEST_SKIP() << "libnccl.so.2 is not discoverable on this host";
  }
  Falcata::NCCLTopology topology(0, 1, "", 128);
  topology.InitNCCL();
  ncclComm_t comm = topology.nccl_communicator(0);
  ASSERT_NE(comm, nullptr);
  EXPECT_EQ(Falcata::NCCLCommCount(comm), 1);

  cudaStream_t nb = CUDAStreamCreateNonBlocking();
  CUDAVector<int64_t> buf(4);
  const std::vector<int64_t> in = {101, -202, 303, -404};
  CopyFromHostToCUDADeviceAsync<int64_t>(buf.RawData(), in.data(), in.size(), nb, __FILE__, __LINE__);
  Falcata::NCCLReduceScatter<int64_t>(buf.RawDataReadOnly(), buf.RawData(), in.size(),
                                      ncclInt64, ncclSum, comm, nb);
  ASSERT_EQ(cudaStreamSynchronize(nb), cudaSuccess);
  std::vector<int64_t> out(4, 0);
  CopyFromCUDADeviceToHost<int64_t>(out.data(), buf.RawDataReadOnly(), out.size(), __FILE__, __LINE__);
  EXPECT_EQ(out, in);

  CUDAVector<uint8_t> send_bytes(16);
  CUDAVector<uint8_t> recv_bytes(16);
  std::vector<uint8_t> in_bytes(16);
  for (size_t i = 0; i < 16; ++i) in_bytes[i] = static_cast<uint8_t>(i * 7 + 3);
  CopyFromHostToCUDADeviceAsync<uint8_t>(send_bytes.RawData(), in_bytes.data(), in_bytes.size(), nb, __FILE__, __LINE__);
  Falcata::NCCLAllGather<uint8_t>(send_bytes.RawDataReadOnly(), recv_bytes.RawData(),
                                  in_bytes.size(), ncclUint8, comm, nb);
  ASSERT_EQ(cudaStreamSynchronize(nb), cudaSuccess);
  std::vector<uint8_t> out_bytes(16, 0);
  CopyFromCUDADeviceToHost<uint8_t>(out_bytes.data(), recv_bytes.RawDataReadOnly(), out_bytes.size(), __FILE__, __LINE__);
  EXPECT_EQ(out_bytes, in_bytes);
  CUDAStreamDestroy(nb);
}

TEST(CUDANCCLFoundations, SingleRankNCCLSmokeLeafSplitsAndDiscretizerParity) {
  if (!Falcata::NcclShim::Available()) {
    GTEST_SKIP() << "libnccl.so.2 is not discoverable on this host";
  }
  constexpr data_size_t kNumData = 4096;
  Falcata::NCCLTopology topology(0, 1, "", kNumData);
  topology.InitNCCL();
  ncclComm_t comm = topology.nccl_communicator(0);
  ASSERT_NE(comm, nullptr);

  // 1. Direct non-blocking stream NCCLAllReduce smoke across FP64, FP32, Int64, Int32.
  {
    cudaStream_t nb = CUDAStreamCreateNonBlocking();
    CUDAVector<double> d64(4);
    const std::vector<double> in64 = {1.5, -2.25, 3.75, 4.0};
    CopyFromHostToCUDADevice<double>(d64.RawData(), in64.data(), in64.size(), __FILE__, __LINE__);
    Falcata::NCCLAllReduce<double>(d64.RawDataReadOnly(), d64.RawData(), in64.size(), ncclFloat64, ncclSum, comm, nb);
    ASSERT_EQ(cudaStreamSynchronize(nb), cudaSuccess);
    std::vector<double> out64(4, 0.0);
    CopyFromCUDADeviceToHost<double>(out64.data(), d64.RawDataReadOnly(), out64.size(), __FILE__, __LINE__);
    EXPECT_EQ(out64, in64);

    CUDAVector<int32_t> d32(2);
    const std::vector<int32_t> in32 = {PackQuant16(-1234, 54321), PackQuant16(789, 100)};
    CopyFromHostToCUDADevice<int32_t>(d32.RawData(), in32.data(), in32.size(), __FILE__, __LINE__);
    Falcata::NCCLAllReduce<int32_t>(d32.RawDataReadOnly(), d32.RawData(), in32.size(), ncclInt32, ncclSum, comm, nb);
    ASSERT_EQ(cudaStreamSynchronize(nb), cudaSuccess);
    std::vector<int32_t> out32(2, 0);
    CopyFromCUDADeviceToHost<int32_t>(out32.data(), d32.RawDataReadOnly(), out32.size(), __FILE__, __LINE__);
    EXPECT_EQ(out32, in32);
    CUDAStreamDestroy(nb);

    // Streamless scalar and pointer NCCLAllReduce overloads (ordered with stream 0 / non-blocking stream).
    const int32_t scalar_out = Falcata::NCCLAllReduce<int32_t>(42, ncclInt32, ncclSum, comm);
    EXPECT_EQ(scalar_out, 42);
    const double scalar_f64 = Falcata::NCCLAllReduce<double>(-3.5, ncclFloat64, ncclSum, comm);
    EXPECT_DOUBLE_EQ(scalar_f64, -3.5);
    CUDAVector<double> d_def(2);
    const std::vector<double> in_def = {7.25, -1.5};
    CopyFromHostToCUDADevice<double>(d_def.RawData(), in_def.data(), in_def.size(), __FILE__, __LINE__);
    Falcata::NCCLAllReduce<double>(d_def.RawDataReadOnly(), d_def.RawData(), in_def.size(), ncclFloat64, ncclSum, comm);
    std::vector<double> out_def(2, 0.0);
    CopyFromCUDADeviceToHost<double>(out_def.data(), d_def.RawDataReadOnly(), out_def.size(), __FILE__, __LINE__);
    EXPECT_EQ(out_def, in_def);
  }

  std::vector<score_t> grads_host(kNumData);
  std::vector<score_t> hess_host(kNumData);
  for (data_size_t i = 0; i < kNumData; ++i) {
    grads_host[i] = static_cast<score_t>(std::sin(static_cast<double>(i) * 0.01) * 5.0);
    hess_host[i] = static_cast<score_t>(0.25 + (i % 17) * 0.1);
  }
  CUDAVector<score_t> grads_dev(kNumData);
  CUDAVector<score_t> hess_dev(kNumData);
  CopyFromHostToCUDADevice<score_t>(grads_dev.RawData(), grads_host.data(), kNumData, __FILE__, __LINE__);
  CopyFromHostToCUDADevice<score_t>(hess_dev.RawData(), hess_host.data(), kNumData, __FILE__, __LINE__);

  // 2. Non-quantized CUDALeafSplits parity (single-GPU vs 1-rank NCCL, on both default and non-blocking streams).
  for (bool use_nb_stream : {false, true}) {
    cudaStream_t custom_stream = use_nb_stream ? CUDAStreamCreateNonBlocking() : nullptr;

    CUDALeafSplits ref_splits(kNumData);
    ref_splits.Init(false);
    ref_splits.SetStream(custom_stream);
    double ref_g = 0.0, ref_h = 0.0;
    ref_splits.InitValues(0.1, 1.0, 0.0, grads_dev.RawDataReadOnly(), hess_dev.RawDataReadOnly(),
                          nullptr, nullptr, kNumData, nullptr, &ref_g, &ref_h, false);

    CUDALeafSplits nccl_splits(kNumData);
    nccl_splits.SetNCCLInfo(comm, 0, 0, topology.gpu_list()[0], kNumData);
    nccl_splits.Init(false);
    nccl_splits.SetStream(custom_stream);
    double nccl_g = 0.0, nccl_h = 0.0;
    nccl_splits.InitValues(0.1, 1.0, 0.0, grads_dev.RawDataReadOnly(), hess_dev.RawDataReadOnly(),
                           nullptr, nullptr, kNumData, nullptr, &nccl_g, &nccl_h, false);

    EXPECT_DOUBLE_EQ(nccl_g, ref_g);
    EXPECT_DOUBLE_EQ(nccl_h, ref_h);

    CUDALeafSplitsStruct ref_s{}, nccl_s{};
    CopyFromCUDADeviceToHost<CUDALeafSplitsStruct>(&ref_s, ref_splits.GetCUDAStruct(), 1, __FILE__, __LINE__);
    CopyFromCUDADeviceToHost<CUDALeafSplitsStruct>(&nccl_s, nccl_splits.GetCUDAStruct(), 1, __FILE__, __LINE__);
    EXPECT_DOUBLE_EQ(nccl_s.sum_of_gradients, ref_s.sum_of_gradients);
    EXPECT_DOUBLE_EQ(nccl_s.sum_of_hessians, ref_s.sum_of_hessians);
    EXPECT_DOUBLE_EQ(nccl_s.gain, ref_s.gain);
    EXPECT_DOUBLE_EQ(nccl_s.leaf_value, ref_s.leaf_value);

    if (custom_stream != nullptr) {
      CUDAStreamDestroy(custom_stream);
    }
  }

  // 3. Quantized CUDAGradientDiscretizer + CUDALeafSplits parity (single-GPU vs 1-rank NCCL),
  //    including genuine outlier-gap robust scaling, empty-bag handling, and global-row-index Philox parity.
  {
    // 99% bulk (~0.01) + 1% outliers (~1.0) guarantees > 1 octave magnitude gap and < 5% outlier fraction.
    std::vector<score_t> rob_grads(kNumData, 0.0f);
    std::vector<score_t> rob_hess(kNumData, 0.25f);
    for (int i = 0; i < kNumData; ++i) {
      const float sign = (i % 2 == 0) ? 1.0f : -1.0f;
      if (i % 100 == 0) {
        rob_grads[i] = sign * 1.0f;
      } else {
        rob_grads[i] = sign * (0.005f + 0.005f * static_cast<float>(i % 7) / 6.0f);
      }
      rob_hess[i] = 0.2f + 0.05f * static_cast<float>(i % 5);
    }
    CUDAVector<score_t> rob_grads_dev(kNumData);
    CUDAVector<score_t> rob_hess_dev(kNumData);
    CopyFromHostToCUDADevice<score_t>(rob_grads_dev.RawData(), rob_grads.data(), kNumData, __FILE__, __LINE__);
    CopyFromHostToCUDADevice<score_t>(rob_hess_dev.RawData(), rob_hess.data(), kNumData, __FILE__, __LINE__);

    Falcata::CUDAGradientDiscretizer plain_disc(64, 1, 42, false, false);
    plain_disc.SetRobustScale(false);
    plain_disc.Init(kNumData, 8, 0, nullptr);
    plain_disc.DiscretizeGradients(kNumData, rob_grads_dev.RawDataReadOnly(), rob_hess_dev.RawDataReadOnly());

    Falcata::CUDAGradientDiscretizer ref_disc(64, 1, 42, false, false);
    ref_disc.SetRobustScale(true);
    ref_disc.Init(kNumData, 8, 0, nullptr);
    ref_disc.DiscretizeGradients(kNumData, rob_grads_dev.RawDataReadOnly(), rob_hess_dev.RawDataReadOnly());

    Falcata::CUDAGradientDiscretizer nccl_disc(64, 1, 42, false, false);
    nccl_disc.SetNCCLInfo(comm, 0, 0, topology.gpu_list()[0], kNumData);
    nccl_disc.SetRobustScale(true);
    nccl_disc.Init(kNumData, 8, 0, nullptr);
    nccl_disc.DiscretizeGradients(kNumData, rob_grads_dev.RawDataReadOnly(), rob_hess_dev.RawDataReadOnly());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    score_t plain_gs = 0.0f, ref_gs = 0.0f, nccl_gs = 0.0f, ref_hs = 0.0f, nccl_hs = 0.0f;
    CopyFromCUDADeviceToHost<score_t>(&plain_gs, plain_disc.grad_scale_ptr(), 1, __FILE__, __LINE__);
    CopyFromCUDADeviceToHost<score_t>(&ref_gs, ref_disc.grad_scale_ptr(), 1, __FILE__, __LINE__);
    CopyFromCUDADeviceToHost<score_t>(&nccl_gs, nccl_disc.grad_scale_ptr(), 1, __FILE__, __LINE__);
    CopyFromCUDADeviceToHost<score_t>(&ref_hs, ref_disc.hess_scale_ptr(), 1, __FILE__, __LINE__);
    CopyFromCUDADeviceToHost<score_t>(&nccl_hs, nccl_disc.hess_scale_ptr(), 1, __FILE__, __LINE__);
    // Confirm the fixture genuinely engaged robust re-anchoring (smaller dequant scale than global-max).
    EXPECT_LT(ref_gs, plain_gs * 0.1f);
    EXPECT_EQ(nccl_gs, ref_gs);
    EXPECT_EQ(nccl_hs, ref_hs);

    std::vector<int8_t> ref_q(static_cast<size_t>(kNumData) * 4, 0);
    std::vector<int8_t> nccl_q(static_cast<size_t>(kNumData) * 4, 0);
    CopyFromCUDADeviceToHost<int8_t>(ref_q.data(), ref_disc.discretized_gradients_and_hessians(), ref_q.size(), __FILE__, __LINE__);
    CopyFromCUDADeviceToHost<int8_t>(nccl_q.data(), nccl_disc.discretized_gradients_and_hessians(), nccl_q.size(), __FILE__, __LINE__);
    EXPECT_EQ(nccl_q, ref_q);

    CUDALeafSplits ref_splits(kNumData);
    ref_splits.Init(true);
    double ref_g = 0.0, ref_h = 0.0;
    ref_splits.InitValues(0.0, 1.0, 0.0,
                          reinterpret_cast<const int16_t*>(ref_disc.discretized_gradients_and_hessians()),
                          nullptr, nullptr, kNumData, nullptr, &ref_g, &ref_h,
                          ref_disc.grad_scale_ptr(), ref_disc.hess_scale_ptr(), false, false);

    CUDALeafSplits nccl_splits(kNumData);
    nccl_splits.SetNCCLInfo(comm, 0, 0, topology.gpu_list()[0], kNumData);
    nccl_splits.Init(true);
    double nccl_g = 0.0, nccl_h = 0.0;
    nccl_splits.InitValues(0.0, 1.0, 0.0,
                           reinterpret_cast<const int16_t*>(nccl_disc.discretized_gradients_and_hessians()),
                           nullptr, nullptr, kNumData, nullptr, &nccl_g, &nccl_h,
                           nccl_disc.grad_scale_ptr(), nccl_disc.hess_scale_ptr(), false, false);

    EXPECT_DOUBLE_EQ(nccl_g, ref_g);
    EXPECT_DOUBLE_EQ(nccl_h, ref_h);
    CUDALeafSplitsStruct ref_s{}, nccl_s{};
    CopyFromCUDADeviceToHost<CUDALeafSplitsStruct>(&ref_s, ref_splits.GetCUDAStruct(), 1, __FILE__, __LINE__);
    CopyFromCUDADeviceToHost<CUDALeafSplitsStruct>(&nccl_s, nccl_splits.GetCUDAStruct(), 1, __FILE__, __LINE__);
    EXPECT_EQ(nccl_s.sum_of_gradients_hessians, ref_s.sum_of_gradients_hessians);
    EXPECT_DOUBLE_EQ(nccl_s.gain, ref_s.gain);
    EXPECT_DOUBLE_EQ(nccl_s.leaf_value, ref_s.leaf_value);

    // Empty local bag (inbag_indices != nullptr, inbag_count == 0) must NOT histogram out-of-bag rows;
    // with no active rows in the magnitude histogram, robust re-anchoring does not trigger and plain_gs is kept.
    CUDAVector<data_size_t> dummy_bag(1);
    nccl_disc.SetBagForThisTree(dummy_bag.RawDataReadOnly(), 0);
    nccl_disc.DiscretizeGradients(kNumData, rob_grads_dev.RawDataReadOnly(), rob_hess_dev.RawDataReadOnly());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    score_t empty_bag_gs = 0.0f;
    CopyFromCUDADeviceToHost<score_t>(&empty_bag_gs, nccl_disc.grad_scale_ptr(), 1, __FILE__, __LINE__);
    EXPECT_EQ(empty_bag_gs, plain_gs);
    nccl_disc.SetBagForThisTree(nullptr, 0);

    // Global-row-index Philox parity: 2 sharded discretizers with data_start_index 0 and kHalf must
    // match a single full-dataset discretizer bit-for-bit across both fixedpoint EF dithering and stochastic rounding.
    const data_size_t kHalf = kNumData / 2;
    for (const bool stochastic : {false, true}) {
      Falcata::CUDAGradientDiscretizer full_d(64, 1, 77, false, stochastic);
      Falcata::CUDAGradientDiscretizer shard0_d(64, 1, 77, false, stochastic);
      Falcata::CUDAGradientDiscretizer shard1_d(64, 1, 77, false, stochastic);
      if (!stochastic) {
        full_d.SetErrorFeedback(true, 1);
        shard0_d.SetErrorFeedback(true, 1);
        shard1_d.SetErrorFeedback(true, 1);
      }
      shard0_d.SetGlobalDataStartIndex(0);
      shard1_d.SetGlobalDataStartIndex(kHalf);
      full_d.Init(kNumData, 8, 0, nullptr);
      shard0_d.Init(kHalf, 8, 0, nullptr);
      shard1_d.Init(kNumData - kHalf, 8, 0, nullptr);
      for (int r = 0; r < 3; ++r) {
        full_d.DiscretizeGradients(kNumData, rob_grads_dev.RawDataReadOnly(), rob_hess_dev.RawDataReadOnly());
        shard0_d.DiscretizeGradients(kHalf, rob_grads_dev.RawDataReadOnly(), rob_hess_dev.RawDataReadOnly());
        shard1_d.DiscretizeGradients(kNumData - kHalf, rob_grads_dev.RawDataReadOnly() + kHalf,
                                     rob_hess_dev.RawDataReadOnly() + kHalf);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<int8_t> full_out(static_cast<size_t>(kNumData) * 4, 0);
        std::vector<int8_t> sharded_out(static_cast<size_t>(kNumData) * 4, 0);
        CopyFromCUDADeviceToHost<int8_t>(full_out.data(), full_d.discretized_gradients_and_hessians(),
                                         full_out.size(), __FILE__, __LINE__);
        CopyFromCUDADeviceToHost<int8_t>(sharded_out.data(), shard0_d.discretized_gradients_and_hessians(),
                                         static_cast<size_t>(kHalf) * 4, __FILE__, __LINE__);
        CopyFromCUDADeviceToHost<int8_t>(sharded_out.data() + static_cast<size_t>(kHalf) * 4,
                                         shard1_d.discretized_gradients_and_hessians(),
                                         static_cast<size_t>(kNumData - kHalf) * 4, __FILE__, __LINE__);
        EXPECT_EQ(sharded_out, full_out) << "stochastic=" << stochastic << " round=" << r;
      }
    }
  }

  // 4. Reentrant DispatchPerDevice fails loudly instead of deadlocking, and aborted comms are rejected by shim.
  {
    std::vector<std::unique_ptr<int>> items;
    items.emplace_back(new int(0));
    EXPECT_THROW(
        topology.DispatchPerDevice<int>(&items, [&topology, &items](int*) {
          topology.DispatchPerDevice<int>(&items, [](int*) {});
        }),
        std::runtime_error);
    EXPECT_TRUE(topology.nccl_aborted());
    // Subsequent shim AllReduce on the aborted communicator must fail without dereferencing it.
    CUDAVector<int32_t> dummy(1);
    EXPECT_EQ(Falcata::NcclShim::AllReduce(dummy.RawDataReadOnly(), dummy.RawData(), 1,
                                           ncclInt32, ncclSum, comm, nullptr),
              ncclInternalError);
  }
}

TEST(CUDANCCLFoundations, GlobalCoxRiskSetsFourRankParity) {
  // Simulate 4 row-partitioned ranks running CUDASurvivalCoxLoss::InitGlobalTimeGrid +
  // ComputeLocalMaxAndNonFinite + ComputeLocalBucketW + FinalizeGradientsFromGlobalW,
  // verifying exact gradient/Hessian parity against full-dataset CPU SurvivalCoxLoss
  // under heavy time ties, censoring, zero weights, extreme per-rank score offsets, and NaN propagation.
  constexpr data_size_t kNumData = 2048;
  constexpr int kNumRanks = 4;

  std::vector<Falcata::label_t> labels(static_cast<size_t>(kNumData));
  std::vector<Falcata::label_t> weights(static_cast<size_t>(kNumData));
  std::vector<double> scores(static_cast<size_t>(kNumData));
  uint64_t rng = 0x51a7c0de99ULL;
  auto next_u32 = [&rng]() -> uint32_t {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<uint32_t>(rng >> 32);
  };
  for (data_size_t i = 0; i < kNumData; ++i) {
    // 40 distinct time buckets -> heavy Breslow ties across all 4 ranks.
    const float t = static_cast<float>(1 + (next_u32() % 40));
    const bool is_event = (next_u32() % 10) < 6;
    labels[static_cast<size_t>(i)] = is_event ? t : -t;
    weights[static_cast<size_t>(i)] =
        (i % 19 == 0) ? 0.0f : (0.25f + static_cast<float>(next_u32() % 200) * 0.01f);
    // Extreme per-rank offsets (+500 / -500) stress global s_max shift invariance.
    const int rank_band = static_cast<int>((i * kNumRanks) / kNumData);
    const double base_shift = (rank_band == 2) ? 500.0 : ((rank_band == 0) ? -500.0 : 0.0);
    scores[static_cast<size_t>(i)] =
        base_shift + (static_cast<double>(next_u32() % 1000) * 0.004 - 2.0);
  }

  Falcata::Metadata full_meta;
  full_meta.Init(kNumData, -1, -1);
  full_meta.SetLabel(labels.data(), kNumData);
  full_meta.SetWeights(weights.data(), kNumData);

  Falcata::Config cfg;
  cfg.objective = "survival_cox";
  Falcata::SurvivalCoxLoss cpu_obj(cfg);
  cpu_obj.Init(full_meta, kNumData);
  std::vector<score_t> cpu_g(static_cast<size_t>(kNumData), 0.0f);
  std::vector<score_t> cpu_h(static_cast<size_t>(kNumData), 0.0f);
  cpu_obj.GetGradients(scores.data(), cpu_g.data(), cpu_h.data());

  // Build 4 shard objectives initialized with global time grid.
  std::vector<Falcata::NCCLRowRange> ranges;
  std::vector<std::unique_ptr<Falcata::Metadata>> shard_metas;
  std::vector<std::unique_ptr<Falcata::CUDASurvivalCoxLoss>> shard_objs;
  for (int r = 0; r < kNumRanks; ++r) {
    const auto rr = Falcata::NCCLRankRowRange(kNumData, kNumRanks, r);
    ranges.push_back(rr);
    auto sm = std::unique_ptr<Falcata::Metadata>(new Falcata::Metadata());
    sm->Init(rr.num_data(), -1, -1);
    sm->SetLabel(labels.data() + rr.start, rr.num_data());
    sm->SetWeights(weights.data() + rr.start, rr.num_data());
    sm->CreateCUDAMetadata(0);
    auto obj = std::unique_ptr<Falcata::CUDASurvivalCoxLoss>(new Falcata::CUDASurvivalCoxLoss(cfg));
    obj->Init(*sm, rr.num_data());
    obj->InitGlobalTimeGrid(full_meta, kNumData, rr.start, rr.num_data());
    shard_metas.push_back(std::move(sm));
    shard_objs.push_back(std::move(obj));
  }

  const data_size_t num_times = shard_objs[0]->num_global_times();
  ASSERT_GT(num_times, 0);
  ASSERT_LE(num_times, 40);

  auto run_four_rank = [&](const std::vector<double>& sc,
                           std::vector<score_t>* out_g,
                           std::vector<score_t>* out_h) {
    out_g->assign(static_cast<size_t>(kNumData), 0.0f);
    out_h->assign(static_cast<size_t>(kNumData), 0.0f);
    double global_max = -std::numeric_limits<double>::max();
    double global_nf = 0.0;
    std::vector<CUDAVector<double>> d_scores(kNumRanks);
    for (int r = 0; r < kNumRanks; ++r) {
      const auto rr = ranges[static_cast<size_t>(r)];
      d_scores[static_cast<size_t>(r)].Resize(static_cast<size_t>(rr.num_data()));
      CopyFromHostToCUDADevice<double>(d_scores[static_cast<size_t>(r)].RawData(),
                                       sc.data() + rr.start,
                                       static_cast<size_t>(rr.num_data()), __FILE__, __LINE__);
      double loc_max = 0.0;
      double loc_nf = 0.0;
      shard_objs[static_cast<size_t>(r)]->ComputeLocalMaxAndNonFinite(
          d_scores[static_cast<size_t>(r)].RawDataReadOnly(), &loc_max, &loc_nf);
      global_max = std::max(global_max, loc_max);
      global_nf = std::max(global_nf, loc_nf);
    }
    std::vector<double> global_W(static_cast<size_t>(num_times), 0.0);
    std::vector<double> local_W(static_cast<size_t>(num_times), 0.0);
    for (int r = 0; r < kNumRanks; ++r) {
      shard_objs[static_cast<size_t>(r)]->ComputeLocalBucketW(
          d_scores[static_cast<size_t>(r)].RawDataReadOnly(), global_max, global_nf, &local_W);
      for (data_size_t u = 0; u < num_times; ++u) {
        global_W[static_cast<size_t>(u)] += local_W[static_cast<size_t>(u)];
      }
    }
    for (int r = 0; r < kNumRanks; ++r) {
      const auto rr = ranges[static_cast<size_t>(r)];
      CUDAVector<score_t> d_g(static_cast<size_t>(rr.num_data()));
      CUDAVector<score_t> d_h(static_cast<size_t>(rr.num_data()));
      shard_objs[static_cast<size_t>(r)]->FinalizeGradientsFromGlobalW(
          d_scores[static_cast<size_t>(r)].RawDataReadOnly(),
          global_max, global_nf, global_W, d_g.RawData(), d_h.RawData());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      CopyFromCUDADeviceToHost<score_t>(out_g->data() + rr.start, d_g.RawDataReadOnly(),
                                        static_cast<size_t>(rr.num_data()), __FILE__, __LINE__);
      CopyFromCUDADeviceToHost<score_t>(out_h->data() + rr.start, d_h.RawDataReadOnly(),
                                        static_cast<size_t>(rr.num_data()), __FILE__, __LINE__);
    }
  };

  std::vector<score_t> gpu_g, gpu_h;
  run_four_rank(scores, &gpu_g, &gpu_h);
  for (data_size_t i = 0; i < kNumData; ++i) {
    EXPECT_NEAR(gpu_g[static_cast<size_t>(i)], cpu_g[static_cast<size_t>(i)],
                1e-5f * (1.0f + std::fabs(cpu_g[static_cast<size_t>(i)])))
        << "grad mismatch at row " << i;
    EXPECT_NEAR(gpu_h[static_cast<size_t>(i)], cpu_h[static_cast<size_t>(i)],
                1e-5f * (1.0f + std::fabs(cpu_h[static_cast<size_t>(i)])))
        << "hess mismatch at row " << i;
  }

  // Non-finite propagation: a single NaN on rank 2 must poison all positive-weight rows across all 4 ranks
  // while keeping zero-weight rows at 0.0f (matching CPU SurvivalCoxLoss).
  std::vector<double> nan_scores = scores;
  nan_scores[static_cast<size_t>(ranges[2].start + 7)] = std::numeric_limits<double>::quiet_NaN();
  run_four_rank(nan_scores, &gpu_g, &gpu_h);
  for (data_size_t i = 0; i < kNumData; ++i) {
    if (weights[static_cast<size_t>(i)] == 0.0f) {
      EXPECT_EQ(gpu_g[static_cast<size_t>(i)], 0.0f) << "expected 0 grad for zero-weight row " << i;
      EXPECT_EQ(gpu_h[static_cast<size_t>(i)], 0.0f) << "expected 0 hess for zero-weight row " << i;
    } else {
      EXPECT_TRUE(std::isnan(gpu_g[static_cast<size_t>(i)])) << "expected NaN grad at row " << i;
      EXPECT_TRUE(std::isnan(gpu_h[static_cast<size_t>(i)])) << "expected NaN hess at row " << i;
    }
  }
}

TEST(CUDANCCLFoundations, CUDASurvivalMetricsDirectDeviceEdgeCases) {
  // Directly evaluate GPU CUDAAFTNLLMetric, CUDACoxNLLMetric, and CUDACIndexMetric on device score buffers
  // covering NaN, +Inf, -Inf, -0.0/+0.0 risk ties, and zero-weight extreme-score stabilization.
  Falcata::Config cfg;
  cfg.device_type = "cuda";
  cfg.gpu_device_id = 0;
  cfg.objective = "survival_cox";

  // 1. Zero-weight extreme score (score=1000, w=0) must NOT distort Cox NLL or gradients.
  {
    const std::vector<Falcata::label_t> lab_base = {1.0f, 2.0f};
    const std::vector<Falcata::label_t> w_base = {1.0f, 1.0f};
    const std::vector<double> sc_base = {0.0, 0.0};
    Falcata::Metadata m_base;
    m_base.Init(2, -1, -1);
    m_base.SetLabel(lab_base.data(), 2);
    m_base.SetWeights(w_base.data(), 2);
    m_base.CreateCUDAMetadata(0);
    Falcata::CUDACoxNLLMetric met_base(cfg);
    met_base.Init(m_base, 2);
    CUDAVector<double> d_sc_base(2);
    CopyFromHostToCUDADevice<double>(d_sc_base.RawData(), sc_base.data(), 2, __FILE__, __LINE__);
    const double nll_base = met_base.Eval(d_sc_base.RawDataReadOnly(), nullptr)[0];

    const std::vector<Falcata::label_t> lab_ext = {1.0f, 2.0f, 3.0f};
    const std::vector<Falcata::label_t> w_ext = {1.0f, 1.0f, 0.0f};
    const std::vector<double> sc_ext = {0.0, 0.0, 1000.0};
    Falcata::Metadata m_ext;
    m_ext.Init(3, -1, -1);
    m_ext.SetLabel(lab_ext.data(), 3);
    m_ext.SetWeights(w_ext.data(), 3);
    m_ext.CreateCUDAMetadata(0);
    Falcata::CUDACoxNLLMetric met_ext(cfg);
    met_ext.Init(m_ext, 3);
    CUDAVector<double> d_sc_ext(3);
    CopyFromHostToCUDADevice<double>(d_sc_ext.RawData(), sc_ext.data(), 3, __FILE__, __LINE__);
    const double nll_ext = met_ext.Eval(d_sc_ext.RawDataReadOnly(), nullptr)[0];
    EXPECT_NEAR(nll_ext, nll_base, 1e-12);
  }

  // 2. Direct device NaN, +Inf, -Inf, and -0.0 / +0.0 ties on CUDAAFTNLLMetric, CUDACoxNLLMetric, CUDACIndexMetric.
  {
    const std::vector<Falcata::label_t> lab = {1.0f, 2.0f, -2.5f, 3.0f};
    const std::vector<Falcata::label_t> w = {1.0f, 1.0f, 1.0f, 1.0f};
    Falcata::Metadata meta;
    meta.Init(4, -1, -1);
    meta.SetLabel(lab.data(), 4);
    meta.SetWeights(w.data(), 4);
    meta.CreateCUDAMetadata(0);

    Falcata::CUDAAFTNLLMetric aft_gpu(cfg);
    aft_gpu.Init(meta, 4);
    Falcata::CUDACoxNLLMetric cox_gpu(cfg);
    cox_gpu.Init(meta, 4);
    Falcata::CUDACIndexMetric ci_gpu(cfg);
    ci_gpu.Init(meta, 4);

    // -0.0 and +0.0 must be treated as exact risk ties (C-index == 0.5).
    const std::vector<double> signed_zeros = {-0.0, +0.0, -0.0, +0.0};
    CUDAVector<double> d_sc(4);
    CopyFromHostToCUDADevice<double>(d_sc.RawData(), signed_zeros.data(), 4, __FILE__, __LINE__);
    EXPECT_DOUBLE_EQ(ci_gpu.Eval(d_sc.RawDataReadOnly(), nullptr)[0], 0.5);

    for (const double bad : {std::numeric_limits<double>::quiet_NaN(),
                             std::numeric_limits<double>::infinity(),
                             -std::numeric_limits<double>::infinity()}) {
      std::vector<double> sc = {0.2, bad, -0.1, 0.5};
      CopyFromHostToCUDADevice<double>(d_sc.RawData(), sc.data(), 4, __FILE__, __LINE__);
      EXPECT_TRUE(std::isnan(aft_gpu.Eval(d_sc.RawDataReadOnly(), nullptr)[0]));
      EXPECT_TRUE(std::isnan(cox_gpu.Eval(d_sc.RawDataReadOnly(), nullptr)[0]));
      EXPECT_TRUE(std::isnan(ci_gpu.Eval(d_sc.RawDataReadOnly(), nullptr)[0]));
    }
  }
}

#endif  // USE_NCCL

TEST(CUDANCCLFoundations, FeatureParallelMergeRealFeatureTieBreakAndCategorical) {
  constexpr int kRanks = 4;
  constexpr int kLeaves = 3;
  Falcata::FeatureParallelMergeState state(kRanks);
  // Permuted inner -> real feature mapping: inner=5 -> real=1, inner=2 -> real=6.
  std::vector<int> inner_to_real = {0, 4, 6, 3, 2, 1, 5};

  auto init_split = [](bool valid, double gain, int feat, uint32_t thr, int ncat) {
    Falcata::CUDASplitInfo s;
    std::memset(static_cast<void*>(&s), 0, sizeof(s));
    s.is_valid = valid;
    s.gain = gain;
    s.inner_feature_index = feat;
    s.threshold = thr;
    s.num_cat_threshold = ncat;
    return s;
  };
  const Falcata::CUDASplitInfo empty_split = init_split(false, Falcata::kMinScore, -1, 0, 0);
  std::vector<std::vector<Falcata::CUDASplitInfo>> rank_splits(
      kRanks, std::vector<Falcata::CUDASplitInfo>(kLeaves, empty_split));
  std::vector<std::vector<std::vector<uint32_t>>> rank_cat_inner(kRanks, std::vector<std::vector<uint32_t>>(kLeaves));
  std::vector<std::vector<std::vector<int>>> rank_cat_real(kRanks, std::vector<std::vector<int>>(kLeaves));

  // Leaf 0: exact gain tie (10.0) between rank 1 (inner=5 -> real=1) and rank 3 (inner=2 -> real=6) -> rank 1 wins!
  rank_splits[1][0] = init_split(true, 10.0, 5, 7, 0);
  rank_splits[3][0] = init_split(true, 10.0, 2, 1, 0);
  // Leaf 1: categorical winner on rank 2 with payload {3, 7} / {103, 107}
  rank_splits[0][1] = init_split(true, 4.0, 0, 2, 0);
  rank_splits[2][1] = init_split(true, 9.5, 4, 0, 2);
  rank_cat_inner[2][1] = {3u, 7u};
  rank_cat_real[2][1] = {103, 107};

  std::vector<int> winner_feat_l0(kRanks, -1);
  std::vector<std::vector<uint32_t>> winner_cat_inner_l1(kRanks);
  std::vector<std::vector<int>> winner_cat_real_l1(kRanks);

  std::vector<std::thread> workers;
  for (int r = 0; r < kRanks; ++r) {
    workers.emplace_back([&, r]() {
      state.Publish(r, &rank_splits[r], &rank_cat_inner[r], &rank_cat_real[r]);
      state.Arrive(/*phase=*/1, kLeaves, 0);
      for (int leaf = 0; leaf < kLeaves; ++leaf) {
        int best_r = 0;
        const Falcata::CUDASplitInfo* best = &(*state.rank_buf(0))[leaf];
        for (int k = 1; k < kRanks; ++k) {
          const Falcata::CUDASplitInfo* cand = &(*state.rank_buf(k))[leaf];
          if (Falcata::FeatureParallelMergeState::FirstBeatsSecond(*cand, *best, &inner_to_real)) {
            best = cand;
            best_r = k;
          }
        }
        if (leaf == 0) {
          winner_feat_l0[r] = best->inner_feature_index;
        } else if (leaf == 1) {
          winner_cat_inner_l1[r] = (*state.rank_cat_inner(best_r))[leaf];
          winner_cat_real_l1[r] = (*state.rank_cat_real(best_r))[leaf];
        }
      }
      state.Arrive(/*phase=*/2, kLeaves, 0);
    });
  }
  for (auto& t : workers) t.join();
  for (int r = 0; r < kRanks; ++r) {
    EXPECT_EQ(winner_feat_l0[r], 5);
    EXPECT_EQ(winner_cat_inner_l1[r], (std::vector<uint32_t>{3u, 7u}));
    EXPECT_EQ(winner_cat_real_l1[r], (std::vector<int>{103, 107}));
  }
}

TEST(CUDANCCLFoundations, FeatureParallelMergeAbortAndProtocolMismatchNoHang) {
  {
    constexpr int kRanks = 4;
    Falcata::FeatureParallelMergeState state(kRanks);
    std::vector<int> caught(kRanks - 1, 0);
    std::vector<std::thread> waiters;
    for (int r = 0; r < kRanks - 1; ++r) {
      waiters.emplace_back([&, r]() {
        try {
          state.Arrive(/*phase=*/1, 2, 0);
        } catch (const std::runtime_error&) {
          caught[r] = 1;
        }
      });
    }
    // Wait until all kRanks - 1 workers are actually parked inside Arrive() before aborting.
    while (state.arrived_count_for_test() < kRanks - 1) {
      std::this_thread::yield();
    }
    state.Abort();
    for (auto& t : waiters) t.join();
    for (int r = 0; r < kRanks - 1; ++r) {
      EXPECT_EQ(caught[r], 1);
    }
  }
  {
    // Protocol mismatch (one rank in level phase 1, sibling in pair phase 3) must abort cleanly without hang.
    Falcata::FeatureParallelMergeState state(2);
    int caught0 = 0, caught1 = 0;
    std::thread t0([&]() {
      try {
        state.Arrive(/*phase=*/1, 2, 0);
      } catch (const std::runtime_error&) {
        caught0 = 1;
      }
    });
    while (state.arrived_count_for_test() < 1) {
      std::this_thread::yield();
    }
    std::thread t1([&]() {
      try {
        state.Arrive(/*phase=*/3, 0, -1);
      } catch (const std::runtime_error&) {
        caught1 = 1;
      }
    });
    t0.join();
    t1.join();
    EXPECT_EQ(caught0, 1);
    EXPECT_EQ(caught1, 1);
  }
}

TEST(CUDANCCLFoundations, ConfigDeterministicMultiGPUAutoQuantGate) {
  auto parse = [](const std::unordered_map<std::string, std::string>& kv) {
    Falcata::Config cfg;
    cfg.Set(kv);
    return cfg;
  };
  // Multi-GPU data-parallel now supports quantized gradients in both hybrid level flow and classic per-split flow,
  // so deterministic=true auto-promotes to fixedpoint across all tree shapes, bynode, CEGB, and hybrid:off.
  for (const auto& extra : std::vector<std::unordered_map<std::string, std::string>>{
           {{"max_depth", "6"}, {"num_leaves", "31"}},
           {{"max_depth", "-1"}, {"num_leaves", "31"}},
           {{"max_depth", "6"}, {"num_leaves", "63"}, {"feature_fraction_bynode", "0.7"}},
           {{"max_depth", "6"}, {"num_leaves", "63"}, {"cegb_penalty_split", "1.0"}},
           {{"max_depth", "6"}, {"num_leaves", "63"}, {"cegb_penalty_feature_lazy", "0.1,0.2"}},
           {{"max_depth", "6"}, {"num_leaves", "63"}, {"cuda_plan", "auto,hybrid:off"}},
           {{"max_depth", "6"}, {"num_leaves", "63"}},
           {{"max_depth", "-1"}, {"num_leaves", "2"}},
           {{"max_depth", "1"}},
       }) {
    auto kv = extra;
    kv["device_type"] = "cuda";
    kv["num_gpu"] = "2";
    kv["tree_learner"] = "data";
    kv["deterministic"] = "true";
    const auto cfg = parse(kv);
    EXPECT_TRUE(cfg.use_quantized_grad);
    EXPECT_EQ(cfg.quant_mode, "fixedpoint");
  }
  // Core lifted multi-GPU features parse cleanly without throwing.
  EXPECT_NO_THROW(parse({{"device_type", "cuda"}, {"num_gpu", "2"}, {"objective", "mape"}}));
  EXPECT_NO_THROW(parse({{"device_type", "cuda"}, {"num_gpu", "2"}, {"langevin", "true"}}));
  EXPECT_NO_THROW(parse({{"device_type", "cuda"}, {"num_gpu", "2"}, {"model_shrink_rate", "0.05"}}));
  EXPECT_NO_THROW(parse({{"device_type", "cuda"}, {"num_gpu", "2"}, {"nesterov", "true"}}));
  EXPECT_NO_THROW(parse({{"device_type", "cuda"}, {"num_gpu", "2"}, {"trees_per_gradient", "2"}}));
  EXPECT_NO_THROW(parse({{"device_type", "cuda"}, {"num_gpu", "2"}, {"cegb_penalty_feature_lazy", "0.1,0.2"}}));
  // Explicit quant_mode=none stays authoritative even on depth-limited multi-GPU.
  {
    const auto cfg = parse({{"device_type", "cuda"}, {"num_gpu", "2"}, {"tree_learner", "data"},
                            {"max_depth", "6"}, {"num_leaves", "63"}, {"deterministic", "true"},
                            {"quant_mode", "none"}});
    EXPECT_FALSE(cfg.use_quantized_grad);
    EXPECT_EQ(cfg.quant_mode, "none");
  }
  // Feature-parallel multi-GPU (tree_learner=feature) keeps normal auto-quant promotion.
  {
    const auto cfg = parse({{"device_type", "cuda"}, {"num_gpu", "2"}, {"tree_learner", "feature"},
                            {"max_depth", "-1"}, {"num_leaves", "31"}, {"deterministic", "true"}});
    EXPECT_TRUE(cfg.use_quantized_grad);
    EXPECT_EQ(cfg.quant_mode, "fixedpoint");
  }
  // Final lifted multi-GPU modes parse cleanly with num_gpu > 1.
  EXPECT_NO_THROW(parse({{"device_type", "cuda"}, {"num_gpu", "2"}, {"linear_tree", "true"}}));
  EXPECT_NO_THROW(parse({{"device_type", "cuda"}, {"num_gpu", "2"}, {"linear_tree", "true"},
                         {"tree_learner", "feature"}}));
  EXPECT_NO_THROW(parse({{"device_type", "cuda"}, {"num_gpu", "2"}, {"linear_tree", "true"},
                         {"linear_split_gain", "true"}}));
  EXPECT_NO_THROW(parse({{"device_type", "cuda"}, {"num_gpu", "2"}, {"split_axis", "sparse_oblique"},
                         {"quant_mode", "none"}}));
  EXPECT_NO_THROW(parse({{"device_type", "cuda"}, {"num_gpu", "2"}, {"tree_mode", "vector_leaf"},
                         {"objective", "multi_regression"}, {"num_class", "3"}}));
}

TEST(CUDANCCLFoundations, FeatureParallelBroadcastForcedSplit) {
  constexpr int kRanks = 4;
  Falcata::FeatureParallelMergeState state(kRanks);
  std::vector<Falcata::CUDASplitInfo> results(kRanks);
  std::vector<std::thread> threads;
  for (int r = 0; r < kRanks; ++r) {
    threads.emplace_back([&, r]() {
      Falcata::CUDASplitInfo info;
      info.is_valid = false;
      info.leaf_index = 0;
      info.gain = -1e30;
      info.inner_feature_index = -1;
      info.threshold = 0u;
      info.default_left = true;
      info.left_sum_gradients = 0.0;
      info.left_sum_hessians = 0.0;
      info.left_sum_of_gradients_hessians = 0;
      info.left_count = 0;
      info.left_gain = 0.0;
      info.left_value = 0.0;
      info.right_sum_gradients = 0.0;
      info.right_sum_hessians = 0.0;
      info.right_sum_of_gradients_hessians = 0;
      info.right_count = 0;
      info.right_gain = 0.0;
      info.right_value = 0.0;
      const bool is_owner = (r == 2);
      if (is_owner) {
        info.is_valid = true;
        info.inner_feature_index = 6;
        info.threshold = 17u;
        info.gain = 42.5;
        info.left_value = -1.25;
        info.right_value = 2.75;
        info.left_count = 100;
        info.right_count = 200;
      }
      state.BroadcastForcedSplit(r, /*leaf_index=*/0, is_owner, &info);
      results[static_cast<size_t>(r)] = info;
    });
  }
  for (auto& t : threads) {
    t.join();
  }
  for (int r = 0; r < kRanks; ++r) {
    EXPECT_TRUE(results[static_cast<size_t>(r)].is_valid);
    EXPECT_EQ(results[static_cast<size_t>(r)].inner_feature_index, 6);
    EXPECT_EQ(results[static_cast<size_t>(r)].threshold, 17u);
    EXPECT_DOUBLE_EQ(results[static_cast<size_t>(r)].gain, 42.5);
    EXPECT_DOUBLE_EQ(results[static_cast<size_t>(r)].left_value, -1.25);
    EXPECT_DOUBLE_EQ(results[static_cast<size_t>(r)].right_value, 2.75);
  }
}

#ifdef USE_NCCL
TEST(CUDANCCLFoundations, SingleRankNCCLRadixQuantileRenewParity) {
  if (!Falcata::NcclShim::Available()) {
    GTEST_SKIP() << "libnccl.so.2 not available on this host";
  }
  Falcata::NCCLTopology topo(0, 1, "", 16);
  topo.InitNCCL();
  ncclComm_t comm = topo.nccl_communicator(0);
  ASSERT_NE(comm, nullptr);

  // 5 leaves:
  //   leaf 0: empty (0 rows) -> unchanged or 0 if zero_if_empty
  //   leaf 1: 1 row
  //   leaf 2: 7 mixed negative/zero/positive residuals
  //   leaf 3: 6 rows with duplicates + zero-weight extreme outlier
  //   leaf 4: 8 rows with fractional (<1) and >1 weights
  const std::vector<Falcata::label_t> labels = {
      3.5f,                                              // leaf 1
      -10.25f, 0.0f, 4.5f, -2.0f, 7.75f, 1.25f, -0.5f,  // leaf 2
      -1e5f, 2.0f, 2.0f, 5.0f, 5.0f, 8.0f,               // leaf 3
      -3.0f, -1.0f, 0.5f, 1.5f, 2.5f, 4.0f, 6.0f, 9.0f   // leaf 4
  };
  const data_size_t n_total = static_cast<data_size_t>(labels.size());
  std::vector<double> scores(static_cast<size_t>(n_total), 0.25);
  const std::vector<Falcata::label_t> weights = {
      2.0f,
      1.0f, 2.5f, 0.5f, 3.0f, 1.5f, 0.25f, 4.0f,
      0.0f, 2.0f, 2.0f, 1.5f, 1.5f, 3.0f,
      0.3f, 0.4f, 0.2f, 2.0f, 0.5f, 3.0f, 1.5f, 0.8f
  };
  std::vector<data_size_t> indices(static_cast<size_t>(n_total));
  for (data_size_t i = 0; i < n_total; ++i) {
    indices[static_cast<size_t>(i)] = i;
  }
  const std::vector<data_size_t> starts = {0, 0, 1, 8, 14};
  const std::vector<data_size_t> counts = {0, 1, 7, 6, 8};
  const int num_leaves = static_cast<int>(counts.size());

  CUDAVector<double> d_score(scores.size());
  CUDAVector<Falcata::label_t> d_label(labels.size());
  CUDAVector<Falcata::label_t> d_weight(weights.size());
  CUDAVector<data_size_t> d_indices(indices.size());
  CUDAVector<data_size_t> d_starts(starts.size());
  CUDAVector<data_size_t> d_counts(counts.size());
  CopyFromHostToCUDADevice<double>(d_score.RawData(), scores.data(), scores.size(), __FILE__, __LINE__);
  CopyFromHostToCUDADevice<Falcata::label_t>(d_label.RawData(), labels.data(), labels.size(), __FILE__, __LINE__);
  CopyFromHostToCUDADevice<Falcata::label_t>(d_weight.RawData(), weights.data(), weights.size(), __FILE__, __LINE__);
  CopyFromHostToCUDADevice<data_size_t>(d_indices.RawData(), indices.data(), indices.size(), __FILE__, __LINE__);
  CopyFromHostToCUDADevice<data_size_t>(d_starts.RawData(), starts.data(), starts.size(), __FILE__, __LINE__);
  CopyFromHostToCUDADevice<data_size_t>(d_counts.RawData(), counts.data(), counts.size(), __FILE__, __LINE__);

  auto ref_unweighted = [&](int leaf, double alpha) -> double {
    std::vector<double> vals;
    for (data_size_t i = 0; i < counts[leaf]; ++i) {
      const data_size_t r = indices[static_cast<size_t>(starts[leaf] + i)];
      vals.push_back(static_cast<double>(labels[r]) - scores[r]);
    }
    std::sort(vals.begin(), vals.end(), std::greater<double>());  // ASCENDING=false
    const size_t len = vals.size();
    if (len == 1) return vals[0];
    const double float_pos = (1.0 - alpha) * static_cast<double>(len - 1);
    const size_t pos = static_cast<size_t>(float_pos) + 1;
    if (pos < 1) return vals[0];
    if (pos >= len) return vals[len - 1];
    const double bias = float_pos - static_cast<double>(pos - 1);
    return vals[pos - 1] - (vals[pos - 1] - vals[pos]) * bias;
  };

  auto ref_weighted = [&](int leaf, double alpha, bool skip_nonpos) -> double {
    std::vector<std::pair<double, double>> vw;
    for (data_size_t i = 0; i < counts[leaf]; ++i) {
      const data_size_t r = indices[static_cast<size_t>(starts[leaf] + i)];
      const double w = static_cast<double>(weights[r]);
      if (skip_nonpos && !(w > 0.0)) continue;
      vw.push_back({static_cast<double>(labels[r]) - scores[r], w});
    }
    std::sort(vw.begin(), vw.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    const size_t len = vw.size();
    if (len == 0) return 0.0;
    if (len == 1) return vw[0].first;
    std::vector<double> pref(len);
    double acc = 0.0;
    for (size_t i = 0; i < len; ++i) {
      acc += vw[i].second;
      pref[i] = acc;
    }
    const double thr = pref.back() * alpha;
    size_t pos = len - 1;
    for (size_t i = 0; i < len; ++i) {
      if (pref[i] > thr && (i == 0 || pref[i - 1] <= thr)) {
        pos = i;
        break;
      }
    }
    if (pos == 0 || pos == len - 1) return vw[pos].first;
    const double gap = pref[pos] - pref[pos - 1];
    if (gap >= 1.0) {
      return (thr - pref[pos - 1]) / gap * (vw[pos].first - vw[pos - 1].first) + vw[pos - 1].first;
    }
    return vw[pos - 1].first;
  };

  CUDAVector<double> d_out(static_cast<size_t>(num_leaves));
  std::vector<double> h_out(static_cast<size_t>(num_leaves));
  for (const double alpha : {0.1, 0.25, 0.5, 0.75, 0.9}) {
    // Unweighted
    std::vector<double> init_out(static_cast<size_t>(num_leaves), -999.0);
    CopyFromHostToCUDADevice<double>(d_out.RawData(), init_out.data(), init_out.size(), __FILE__, __LINE__);
    Falcata::NCCLRenewTreeOutputQuantileCUDA(
        comm, d_score.RawDataReadOnly(), d_label.RawDataReadOnly(), nullptr,
        /*skip_nonpositive_weights=*/false, /*zero_if_empty=*/false,
        d_indices.RawDataReadOnly(), d_counts.RawDataReadOnly(), d_starts.RawDataReadOnly(),
        num_leaves, alpha, d_out.RawData());
    CopyFromCUDADeviceToHost<double>(h_out.data(), d_out.RawDataReadOnly(), h_out.size(), __FILE__, __LINE__);
    EXPECT_DOUBLE_EQ(h_out[0], -999.0);
    for (int l = 1; l < num_leaves; ++l) {
      EXPECT_NEAR(h_out[l], ref_unweighted(l, alpha), 1e-12) << "unweighted alpha=" << alpha << " leaf=" << l;
    }

    // Weighted with zero-weight outlier skipped (MultiQuantile semantics)
    CopyFromHostToCUDADevice<double>(d_out.RawData(), init_out.data(), init_out.size(), __FILE__, __LINE__);
    Falcata::NCCLRenewTreeOutputQuantileCUDA(
        comm, d_score.RawDataReadOnly(), d_label.RawDataReadOnly(), d_weight.RawDataReadOnly(),
        /*skip_nonpositive_weights=*/true, /*zero_if_empty=*/true,
        d_indices.RawDataReadOnly(), d_counts.RawDataReadOnly(), d_starts.RawDataReadOnly(),
        num_leaves, alpha, d_out.RawData());
    CopyFromCUDADeviceToHost<double>(h_out.data(), d_out.RawDataReadOnly(), h_out.size(), __FILE__, __LINE__);
    EXPECT_DOUBLE_EQ(h_out[0], 0.0);
    for (int l = 1; l < num_leaves; ++l) {
      EXPECT_NEAR(h_out[l], ref_weighted(l, alpha, true), 1e-12)
          << "weighted(skip0) alpha=" << alpha << " leaf=" << l;
    }

    // Deterministic weighted path matches the same reference
    CopyFromHostToCUDADevice<double>(d_out.RawData(), init_out.data(), init_out.size(), __FILE__, __LINE__);
    Falcata::NCCLRenewTreeOutputQuantileCUDA(
        comm, d_score.RawDataReadOnly(), d_label.RawDataReadOnly(), d_weight.RawDataReadOnly(),
        /*skip_nonpositive_weights=*/true, /*zero_if_empty=*/true,
        d_indices.RawDataReadOnly(), d_counts.RawDataReadOnly(), d_starts.RawDataReadOnly(),
        num_leaves, alpha, d_out.RawData(), 1, 0, nullptr, /*deterministic=*/true);
    CopyFromCUDADeviceToHost<double>(h_out.data(), d_out.RawDataReadOnly(), h_out.size(), __FILE__, __LINE__);
    EXPECT_DOUBLE_EQ(h_out[0], 0.0);
    for (int l = 1; l < num_leaves; ++l) {
      EXPECT_NEAR(h_out[l], ref_weighted(l, alpha, true), 1e-12)
          << "weighted_det(skip0) alpha=" << alpha << " leaf=" << l;
    }
  }

  // Tied residuals with unequal weights and non-monotonic leaf window order [0, 1, 4, 2, 3]:
  // residuals [1, 1, 2, 2, 2], weights [2, 2, 1, 2, 3], alpha=0.5 -> total=10, threshold=5.
  // In leaf window order, the first tied row at v2=2 is row 4 (weight 3), so crossing occurs at
  // (5 - 4) / 3 * (2 - 1) + 1 = 4/3 (distinct from both average weight 2 -> 1.5 and row-ID order
  // row 2 weight 1 -> 2.0), matching CPU std::stable_sort and single-GPU PercentileDevice.
  {
    const std::vector<double> t_score(5, 0.0);
    const std::vector<Falcata::label_t> t_label = {1.0f, 1.0f, 2.0f, 2.0f, 2.0f};
    const std::vector<Falcata::label_t> t_weight = {2.0f, 2.0f, 1.0f, 2.0f, 3.0f};
    const std::vector<data_size_t> t_indices = {0, 1, 4, 2, 3};
    const std::vector<data_size_t> t_starts = {0};
    const std::vector<data_size_t> t_counts = {5};
    CUDAVector<double> dt_score(5), dt_out(1);
    CUDAVector<Falcata::label_t> dt_label(5), dt_weight(5);
    CUDAVector<data_size_t> dt_indices(5), dt_starts(1), dt_counts(1);
    CopyFromHostToCUDADevice<double>(dt_score.RawData(), t_score.data(), 5, __FILE__, __LINE__);
    CopyFromHostToCUDADevice<Falcata::label_t>(dt_label.RawData(), t_label.data(), 5, __FILE__, __LINE__);
    CopyFromHostToCUDADevice<Falcata::label_t>(dt_weight.RawData(), t_weight.data(), 5, __FILE__, __LINE__);
    CopyFromHostToCUDADevice<data_size_t>(dt_indices.RawData(), t_indices.data(), 5, __FILE__, __LINE__);
    CopyFromHostToCUDADevice<data_size_t>(dt_starts.RawData(), t_starts.data(), 1, __FILE__, __LINE__);
    CopyFromHostToCUDADevice<data_size_t>(dt_counts.RawData(), t_counts.data(), 1, __FILE__, __LINE__);
    Falcata::NCCLRenewTreeOutputQuantileCUDA(
        comm, dt_score.RawDataReadOnly(), dt_label.RawDataReadOnly(), dt_weight.RawDataReadOnly(),
        /*skip_nonpositive_weights=*/true, /*zero_if_empty=*/true,
        dt_indices.RawDataReadOnly(), dt_counts.RawDataReadOnly(), dt_starts.RawDataReadOnly(),
        1, 0.5, dt_out.RawData(), 1, 0, nullptr, /*deterministic=*/true,
        /*preserve_zero_row_leaves=*/true, /*nccl_rank=*/0);
    double tied_val = 0.0;
    CopyFromCUDADeviceToHost<double>(&tied_val, dt_out.RawDataReadOnly(), 1, __FILE__, __LINE__);
    EXPECT_NEAR(tied_val, 4.0 / 3.0, 1e-12);
  }
}

TEST(CUDANCCLFoundations, WeightedQuantileRenewDeterministicIdenticalAcrossRuns) {
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count < 1) {
    GTEST_SKIP() << "Requires at least 1 CUDA GPU";
  }
  if (!Falcata::NcclShim::Available()) {
    GTEST_SKIP() << "libnccl.so.2 not loadable";
  }

  Falcata::NCCLTopology topo(0, 1, "", 16);
  topo.InitNCCL();
  ncclComm_t comm = topo.nccl_communicator(0);
  ASSERT_NE(comm, nullptr);

  constexpr int kNumLeaves = 64;
  constexpr int kRowsPerLeaf = 16384;
  constexpr data_size_t kTotal = kNumLeaves * kRowsPerLeaf;
  std::mt19937 rng(42);
  std::normal_distribution<double> norm_dist(0.0, 2.0);
  std::uniform_real_distribution<double> ud(std::log(1e-3), std::log(1e5));

  std::vector<double> scores(static_cast<size_t>(kTotal), 0.0);
  std::vector<Falcata::label_t> labels(static_cast<size_t>(kTotal));
  std::vector<Falcata::label_t> weights(static_cast<size_t>(kTotal));
  std::vector<data_size_t> indices(static_cast<size_t>(kTotal));
  std::vector<data_size_t> starts(kNumLeaves);
  std::vector<data_size_t> counts(kNumLeaves);
  for (int l = 0; l < kNumLeaves; ++l) {
    starts[l] = l * kRowsPerLeaf;
    counts[l] = kRowsPerLeaf;
    for (int i = 0; i < kRowsPerLeaf; ++i) {
      const size_t idx = static_cast<size_t>(l * kRowsPerLeaf + i);
      indices[idx] = static_cast<data_size_t>(idx);
      labels[idx] = static_cast<Falcata::label_t>(norm_dist(rng));
      weights[idx] = static_cast<Falcata::label_t>(std::exp(ud(rng)));
    }
    std::shuffle(indices.begin() + starts[l], indices.begin() + starts[l] + counts[l], rng);
  }

  CUDAVector<double> d_score(scores.size());
  CUDAVector<Falcata::label_t> d_label(labels.size());
  CUDAVector<Falcata::label_t> d_weight(weights.size());
  CUDAVector<data_size_t> d_indices(indices.size());
  CUDAVector<data_size_t> d_starts(starts.size());
  CUDAVector<data_size_t> d_counts(counts.size());
  CUDAVector<double> d_out(kNumLeaves);
  CopyFromHostToCUDADevice<double>(d_score.RawData(), scores.data(), scores.size(), __FILE__, __LINE__);
  CopyFromHostToCUDADevice<Falcata::label_t>(d_label.RawData(), labels.data(), labels.size(), __FILE__, __LINE__);
  CopyFromHostToCUDADevice<Falcata::label_t>(d_weight.RawData(), weights.data(), weights.size(), __FILE__, __LINE__);
  CopyFromHostToCUDADevice<data_size_t>(d_indices.RawData(), indices.data(), indices.size(), __FILE__, __LINE__);
  CopyFromHostToCUDADevice<data_size_t>(d_starts.RawData(), starts.data(), starts.size(), __FILE__, __LINE__);
  CopyFromHostToCUDADevice<data_size_t>(d_counts.RawData(), counts.data(), counts.size(), __FILE__, __LINE__);

  const std::vector<double> alphas = {0.1, 0.25, 0.5, 0.75, 0.9};
  std::vector<double> h_out(kNumLeaves);
  std::vector<uint64_t> ref_bits;
  for (int r = 0; r < 10; ++r) {
    if (r >= 5) {
      // Re-shuffle row order inside every leaf to verify total-weight and radix-hist order invariance
      // (as happens with oblivious trees where ScatterRowsPerLeafFromMapKernel scatters atomically).
      for (int l = 0; l < kNumLeaves; ++l) {
        std::shuffle(indices.begin() + starts[l], indices.begin() + starts[l] + counts[l], rng);
      }
      CopyFromHostToCUDADevice<data_size_t>(
          d_indices.RawData(), indices.data(), indices.size(), __FILE__, __LINE__);
    }
    std::vector<uint64_t> cur_bits;
    cur_bits.reserve(alphas.size() * kNumLeaves);
    for (const double alpha : alphas) {
      Falcata::NCCLRenewTreeOutputQuantileCUDA(
          comm, d_score.RawDataReadOnly(), d_label.RawDataReadOnly(), d_weight.RawDataReadOnly(),
          /*skip_nonpositive_weights=*/false, /*zero_if_empty=*/false,
          d_indices.RawDataReadOnly(), d_counts.RawDataReadOnly(), d_starts.RawDataReadOnly(),
          kNumLeaves, alpha, d_out.RawData(), 1, 0, nullptr, /*deterministic=*/true);
      CopyFromCUDADeviceToHost<double>(h_out.data(), d_out.RawDataReadOnly(), h_out.size(), __FILE__, __LINE__);
      for (const double v : h_out) {
        uint64_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        cur_bits.push_back(bits);
      }
    }
    if (r == 0) {
      ref_bits = std::move(cur_bits);
    } else {
      EXPECT_EQ(cur_bits, ref_bits) << "run " << r << " differed under deterministic=true";
    }
  }

  // Boundary rounding & row-permutation invariance checks:
  // 1) Weights [2^-54, 2^-53, 1, 1] with residuals [0, 0, 0, 2] at alpha=0.5:
  //    exact bucket-0 weight is 1 + 3*2^-54 -> rounds once to 1 + 2^-52 > threshold (1 + 2^-53),
  //    selecting 0.0 (double-rounding across limbs would give 1.0 and return 2.0).
  // 2) Weights [1, 2^-55, 2^-52, 1] with residuals [0, 0, 0, 2] at alpha=0.5:
  //    the total rounds once to 2 + 2^-51, so the threshold is 1 + 2^-52, which bucket 0's weight (1 + 2^-52 once
  //    rounded) equals but does not exceed: 2.0, in every row order.
  auto run_boundary = [&](const std::vector<Falcata::label_t>& b_lbl,
                          const std::vector<Falcata::label_t>& b_w,
                          const std::vector<data_size_t>& b_idx) -> double {
    const size_t n = b_lbl.size();
    std::vector<double> b_sc(n, 0.0);
    std::vector<data_size_t> b_st = {0};
    std::vector<data_size_t> b_cnt = {static_cast<data_size_t>(n)};
    CUDAVector<double> db_sc(n), db_out(1);
    CUDAVector<Falcata::label_t> db_lbl(n), db_w(n);
    CUDAVector<data_size_t> db_idx(n), db_st(1), db_cnt(1);
    CopyFromHostToCUDADevice<double>(db_sc.RawData(), b_sc.data(), n, __FILE__, __LINE__);
    CopyFromHostToCUDADevice<Falcata::label_t>(db_lbl.RawData(), b_lbl.data(), n, __FILE__, __LINE__);
    CopyFromHostToCUDADevice<Falcata::label_t>(db_w.RawData(), b_w.data(), n, __FILE__, __LINE__);
    CopyFromHostToCUDADevice<data_size_t>(db_idx.RawData(), b_idx.data(), n, __FILE__, __LINE__);
    CopyFromHostToCUDADevice<data_size_t>(db_st.RawData(), b_st.data(), 1, __FILE__, __LINE__);
    CopyFromHostToCUDADevice<data_size_t>(db_cnt.RawData(), b_cnt.data(), 1, __FILE__, __LINE__);
    Falcata::NCCLRenewTreeOutputQuantileCUDA(
        comm, db_sc.RawDataReadOnly(), db_lbl.RawDataReadOnly(), db_w.RawDataReadOnly(),
        /*skip_nonpositive_weights=*/false, /*zero_if_empty=*/false,
        db_idx.RawDataReadOnly(), db_cnt.RawDataReadOnly(), db_st.RawDataReadOnly(),
        1, 0.5, db_out.RawData(), 1, 0, nullptr, /*deterministic=*/true);
    double res = -1.0;
    CopyFromCUDADeviceToHost<double>(&res, db_out.RawDataReadOnly(), 1, __FILE__, __LINE__);
    return res;
  };
  const std::vector<Falcata::label_t> b_lbl = {0.0f, 0.0f, 0.0f, 2.0f};
  const std::vector<Falcata::label_t> b_w1 = {
      static_cast<Falcata::label_t>(std::ldexp(1.0f, -54)),
      static_cast<Falcata::label_t>(std::ldexp(1.0f, -53)),
      1.0f,
      1.0f};
  EXPECT_DOUBLE_EQ(run_boundary(b_lbl, b_w1, {0, 1, 2, 3}), 0.0);
  EXPECT_DOUBLE_EQ(run_boundary(b_lbl, b_w1, {3, 2, 1, 0}), 0.0);

  const std::vector<Falcata::label_t> b_w2 = {
      1.0f,
      static_cast<Falcata::label_t>(std::ldexp(1.0f, -55)),
      static_cast<Falcata::label_t>(std::ldexp(1.0f, -52)),
      1.0f};
  EXPECT_DOUBLE_EQ(run_boundary(b_lbl, b_w2, {0, 1, 2, 3}), 2.0);
  EXPECT_DOUBLE_EQ(run_boundary(b_lbl, b_w2, {0, 1, 3, 2}), 2.0);
  EXPECT_DOUBLE_EQ(run_boundary(b_lbl, b_w2, {3, 2, 1, 0}), 2.0);
}

TEST(CUDANCCLFoundations, SingleRankNCCLGBDTCoreRegressions) {
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count < 1) {
    GTEST_SKIP() << "Requires at least 1 CUDA GPU";
  }
  if (!Falcata::NcclShim::Available()) {
    GTEST_SKIP() << "libnccl.so.2 not loadable";
  }

  constexpr int kN = 512;
  constexpr int kP = 12;
  std::mt19937 rng(2026);
  std::normal_distribution<double> norm_dist(0.0, 1.0);
  std::vector<std::vector<double>> cols(kP, std::vector<double>(kN));
  for (int f = 0; f < kP; ++f) {
    for (int i = 0; i < kN; ++i) {
      cols[f][i] = norm_dist(rng);
    }
  }
  std::vector<Falcata::label_t> y(kN);
  std::vector<Falcata::label_t> w_asym(kN);
  for (int i = 0; i < kN; ++i) {
    y[i] = static_cast<Falcata::label_t>(
        1.7 * cols[0][i] - 1.1 * cols[1][i] + 0.6 * cols[2][i] * cols[3][i] + 0.2 * norm_dist(rng));
    w_asym[i] = (cols[0][i] > -0.8) ? 100.0f : 0.01f;
  }

  auto build_ds = [&](const std::vector<Falcata::label_t>* weights) {
    Falcata::Config cfg;
    auto pm = Falcata::Config::Str2Map("device_type=cuda max_bin=63 min_data_in_bin=2 verbose=-1");
    cfg.Set(pm);
    Falcata::DatasetLoader loader(cfg, nullptr, 1, nullptr);
    std::vector<std::vector<double>> sample_vals(kP);
    std::vector<std::vector<int>> sample_idxs(kP);
    std::vector<double*> sample_ptrs(kP);
    std::vector<int*> sample_idx_ptrs(kP);
    std::vector<int> sample_cnts(kP, kN);
    for (int f = 0; f < kP; ++f) {
      sample_vals[f] = cols[f];
      sample_idxs[f].resize(kN);
      for (int i = 0; i < kN; ++i) sample_idxs[f][i] = i;
      sample_ptrs[f] = sample_vals[f].data();
      sample_idx_ptrs[f] = sample_idxs[f].data();
    }
    std::unique_ptr<Falcata::Dataset> ds(loader.ConstructFromSampleData(
        sample_ptrs.data(), sample_idx_ptrs.data(), kP,
        sample_cnts.data(), static_cast<size_t>(kN), kN, kN, false));
    for (int i = 0; i < kN; ++i) {
      for (int f = 0; f < kP; ++f) {
        ds->PushOneValue(0, i, f, cols[f][i]);
      }
    }
    ds->FinishLoad();
    ds->SetFloatField("label", y.data(), kN);
    if (weights != nullptr) {
      ds->SetFloatField("weight", weights->data(), kN);
    }
    return ds;
  };

  auto pred_all = [&](Falcata::Boosting* b, int n_out) {
    b->InitPredict(0, -1, false);
    std::vector<double> out(static_cast<size_t>(kN) * static_cast<size_t>(n_out), 0.0);
    std::vector<double> row(kP);
    Falcata::PredictionEarlyStopInstance es = Falcata::CreatePredictionEarlyStopInstance("none", {});
    for (int i = 0; i < kN; ++i) {
      for (int f = 0; f < kP; ++f) row[f] = cols[f][i];
      b->PredictRaw(row.data(), out.data() + static_cast<size_t>(i) * static_cast<size_t>(n_out), &es);
    }
    return out;
  };

  auto compare_gbdt_vs_nccl = [&](const std::string& params_str, int iters,
                                  const std::vector<Falcata::label_t>* weights,
                                  double tol, int n_out = 1) {
    auto ds1 = build_ds(weights);
    auto ds2 = build_ds(weights);
    Falcata::Config cfg;
    const std::string full_str = "device_type=cuda num_gpu=1 verbose=-1 seed=17 " + params_str;
    auto pm = Falcata::Config::Str2Map(full_str.c_str());
    cfg.Set(pm);
    std::unique_ptr<Falcata::ObjectiveFunction> obj1(
        Falcata::ObjectiveFunction::CreateObjectiveFunctionCUDA(cfg.objective, cfg));
    std::unique_ptr<Falcata::ObjectiveFunction> obj2(
        Falcata::ObjectiveFunction::CreateObjectiveFunctionCUDA(cfg.objective, cfg));
    if (obj1 != nullptr) obj1->Init(ds1->metadata(), kN);
    if (obj2 != nullptr) obj2->Init(ds2->metadata(), kN);

    Falcata::GBDT ref;
    ref.Init(&cfg, ds1.get(), obj1.get(), {});
    Falcata::NCCLGBDT<Falcata::GBDT> nccl;
    nccl.Init(&cfg, ds2.get(), obj2.get(), {});
    for (int t = 0; t < iters; ++t) {
      ref.TrainOneIter(nullptr, nullptr);
      nccl.TrainOneIter(nullptr, nullptr);
    }
    auto p1 = pred_all(&ref, n_out);
    auto p2 = pred_all(&nccl, n_out);
    for (size_t i = 0; i < p1.size(); ++i) {
      ASSERT_TRUE(std::isfinite(p2[i])) << params_str << " idx=" << i;
      EXPECT_NEAR(p2[i], p1[i], tol) << params_str << " idx=" << i;
    }
  };

  // Bug 3: feature_fraction_bynode under data-parallel NCCL (DeviceBynodeMasksUsable guard).
  compare_gbdt_vs_nccl(
      "objective=regression max_depth=4 num_leaves=15 feature_fraction_bynode=0.6 "
      "quant_mode=fixedpoint quant_bins=64 min_data_in_leaf=10",
      8, nullptr, 1e-4);

  // Bug 7: asymmetric weighted quantized host-level flow (larger_bits >= smaller_bits clamp).
  compare_gbdt_vs_nccl(
      "objective=regression max_depth=5 num_leaves=31 quant_mode=fixedpoint quant_bins=64 "
      "cuda_plan=auto,device_tree:off min_data_in_leaf=5",
      8, &w_asym, 1e-3);

  // Bug 9: unsplit multi_quantile stump must be AsConstantTree(0.0), not raw leaf_value_[0].
  compare_gbdt_vs_nccl(
      "objective=multi_quantile quantile_alpha=0.1,0.5,0.9 num_leaves=15 min_data_in_leaf=5000",
      3, nullptr, 1e-6, /*n_out=*/3);

  // Bugs 4 & 5: forced splits with num_leaves=2 cap, rejected root forced split, and feature_fraction<1.
  const std::string tag = std::to_string(reinterpret_cast<uintptr_t>(&cols));
  const std::string deep_json = "/tmp/falcata_test_deep_forced_" + tag + ".json";
  const std::string rej_json = "/tmp/falcata_test_rej_forced_" + tag + ".json";
  {
    std::ofstream f1(deep_json);
    f1 << R"({"feature":0,"threshold":0.0,"left":{"feature":1,"threshold":0.0},"right":{"feature":2,"threshold":0.0}})";
    std::ofstream f2(rej_json);
    f2 << R"({"feature":0,"threshold":1e9})";
  }
  compare_gbdt_vs_nccl(
      "objective=regression num_leaves=2 quant_mode=fixedpoint quant_bins=64 min_data_in_leaf=10 "
      "forcedsplits_filename=" + deep_json,
      4, nullptr, 1e-4);
  compare_gbdt_vs_nccl(
      "objective=regression num_leaves=15 quant_mode=fixedpoint quant_bins=64 min_data_in_leaf=10 "
      "forcedsplits_filename=" + rej_json,
      4, nullptr, 1e-4);
  compare_gbdt_vs_nccl(
      "objective=regression num_leaves=15 feature_fraction=0.25 quant_mode=fixedpoint quant_bins=64 "
      "min_data_in_leaf=10 forcedsplits_filename=" + deep_json,
      4, nullptr, 1e-4);
  std::remove(deep_json.c_str());
  std::remove(rej_json.c_str());

  // Bug 1: row_mult (static + bagging_fraction<1 + clear) on NCCLGBDT<GBDT> without SIGSEGV.
  {
    std::vector<uint8_t> rm(kN);
    for (int i = 0; i < kN; ++i) rm[i] = static_cast<uint8_t>((i * 7 + 1) % 4);
    auto ds1 = build_ds(nullptr);
    auto ds2 = build_ds(nullptr);
    Falcata::Config cfg;
    auto pm = Falcata::Config::Str2Map(
        "device_type=cuda num_gpu=1 verbose=-1 seed=17 bagging_seed=23 "
        "objective=regression max_depth=4 num_leaves=15 min_data_in_leaf=10 "
        "quant_mode=fixedpoint quant_bins=64 bagging_fraction=0.7 bagging_freq=1");
    cfg.Set(pm);
    std::unique_ptr<Falcata::ObjectiveFunction> obj1(
        Falcata::ObjectiveFunction::CreateObjectiveFunctionCUDA(cfg.objective, cfg));
    std::unique_ptr<Falcata::ObjectiveFunction> obj2(
        Falcata::ObjectiveFunction::CreateObjectiveFunctionCUDA(cfg.objective, cfg));
    obj1->Init(ds1->metadata(), kN);
    obj2->Init(ds2->metadata(), kN);
    Falcata::GBDT ref;
    ref.Init(&cfg, ds1.get(), obj1.get(), {});
    Falcata::NCCLGBDT<Falcata::GBDT> nccl;
    nccl.Init(&cfg, ds2.get(), obj2.get(), {});
    ref.SetRowMult(rm.data(), kN);
    nccl.SetRowMult(rm.data(), kN);
    for (int t = 0; t < 4; ++t) {
      ref.TrainOneIter(nullptr, nullptr);
      nccl.TrainOneIter(nullptr, nullptr);
    }
    ref.SetRowMult(nullptr, 0);
    nccl.SetRowMult(nullptr, 0);
    for (int t = 0; t < 4; ++t) {
      ref.TrainOneIter(nullptr, nullptr);
      nccl.TrainOneIter(nullptr, nullptr);
    }
    auto p1 = pred_all(&ref, 1);
    auto p2 = pred_all(&nccl, 1);
    for (size_t i = 0; i < p1.size(); ++i) {
      EXPECT_NEAR(p2[i], p1[i], 1e-4) << "row_mult idx=" << i;
    }
  }

  // Bugs 2 & 8: ResetTrainingData/ResetConfig to objective=none + DART GetTrainingScore custom fobj parity.
  {
    auto ds1 = build_ds(nullptr);
    auto ds2 = build_ds(nullptr);
    Falcata::Config cfg;
    auto pm = Falcata::Config::Str2Map(
        "device_type=cuda num_gpu=1 verbose=-1 seed=31 drop_seed=37 drop_rate=0.5 "
        "boosting=dart objective=regression max_depth=4 num_leaves=15 min_data_in_leaf=10 "
        "quant_mode=fixedpoint quant_bins=64");
    cfg.Set(pm);
    std::unique_ptr<Falcata::ObjectiveFunction> obj1(
        Falcata::ObjectiveFunction::CreateObjectiveFunctionCUDA(cfg.objective, cfg));
    std::unique_ptr<Falcata::ObjectiveFunction> obj2(
        Falcata::ObjectiveFunction::CreateObjectiveFunctionCUDA(cfg.objective, cfg));
    obj1->Init(ds1->metadata(), kN);
    obj2->Init(ds2->metadata(), kN);
    Falcata::DART ref;
    ref.Init(&cfg, ds1.get(), obj1.get(), {});
    Falcata::NCCLGBDT<Falcata::DART> nccl;
    nccl.Init(&cfg, ds2.get(), obj2.get(), {});

    // Switch objective to none (mirrors Booster.update(fobj=...)).
    Falcata::Config none_cfg = cfg;
    none_cfg.objective = "none";
    ref.ResetTrainingData(ds1.get(), nullptr, {});
    ref.ResetConfig(&none_cfg);
    nccl.ResetTrainingData(ds2.get(), nullptr, {});
    nccl.ResetConfig(&none_cfg);

    std::vector<score_t> g1(kN), h1(kN, 1.0f), g2(kN), h2(kN, 1.0f);
    for (int t = 0; t < 6; ++t) {
      int64_t len1 = 0, len2 = 0;
      const double* s1 = ref.GetTrainingScore(&len1);
      const double* s2 = nccl.GetTrainingScore(&len2);
      ASSERT_EQ(len1, kN);
      ASSERT_EQ(len2, kN);
      for (int i = 0; i < kN; ++i) {
        EXPECT_NEAR(s2[i], s1[i], 1e-5) << "dart fobj score iter=" << t << " i=" << i;
        g1[i] = static_cast<score_t>(s1[i] - y[i]);
        g2[i] = static_cast<score_t>(s2[i] - y[i]);
      }
      ref.TrainOneIter(g1.data(), h1.data());
      nccl.TrainOneIter(g2.data(), h2.data());
    }
    auto p1 = pred_all(&ref, 1);
    auto p2 = pred_all(&nccl, 1);
    for (size_t i = 0; i < p1.size(); ++i) {
      EXPECT_NEAR(p2[i], p1[i], 1e-4) << "dart fobj pred idx=" << i;
    }
  }

  // Claude Opus Findings 1-7 + Codex ResetConfig findings:
  // (a) row_mult > 1 WITHOUT bagging over 6 iters (catches m^k Hessian compounding) + clear (catches unreleased bag)
  // (b) GetPredictAt(0) on NCCLGBDT with built-in CUDA objective (no host-pointer D2H memcpy UB)
  // (c) Repeated ResetConfig with growing num_leaves (15 -> 31 -> 45) & bagging (no UAF, resizes global_num_data_in_leaf_)
  {
    std::vector<uint8_t> rm(kN);
    for (int i = 0; i < kN; ++i) rm[i] = static_cast<uint8_t>((i % 5 == 0) ? 0 : ((i % 3) + 1));
    auto ds1 = build_ds(nullptr);
    auto ds2 = build_ds(nullptr);
    Falcata::Config cfg;
    auto pm = Falcata::Config::Str2Map(
        "device_type=cuda num_gpu=1 verbose=-1 seed=19 bagging_seed=29 "
        "objective=regression max_depth=4 num_leaves=15 min_data_in_leaf=10 "
        "quant_mode=fixedpoint quant_bins=64");
    cfg.Set(pm);
    std::unique_ptr<Falcata::ObjectiveFunction> obj1(
        Falcata::ObjectiveFunction::CreateObjectiveFunctionCUDA(cfg.objective, cfg));
    std::unique_ptr<Falcata::ObjectiveFunction> obj2(
        Falcata::ObjectiveFunction::CreateObjectiveFunctionCUDA(cfg.objective, cfg));
    obj1->Init(ds1->metadata(), kN);
    obj2->Init(ds2->metadata(), kN);
    Falcata::GBDT ref;
    ref.Init(&cfg, ds1.get(), obj1.get(), {});
    Falcata::NCCLGBDT<Falcata::GBDT> nccl;
    nccl.Init(&cfg, ds2.get(), obj2.get(), {});

    ref.SetRowMult(rm.data(), kN);
    nccl.SetRowMult(rm.data(), kN);
    for (int t = 0; t < 6; ++t) {
      ref.TrainOneIter(nullptr, nullptr);
      nccl.TrainOneIter(nullptr, nullptr);
    }
    // Clear row_mult with no bagging -> must release old bag and train on all rows.
    ref.SetRowMult(nullptr, 0);
    nccl.SetRowMult(nullptr, 0);
    for (int t = 0; t < 4; ++t) {
      ref.TrainOneIter(nullptr, nullptr);
      nccl.TrainOneIter(nullptr, nullptr);
    }
    // Repeated ResetConfig growing num_leaves + turning bagging on then off.
    Falcata::Config cfg2 = cfg;
    cfg2.num_leaves = 31;
    cfg2.learning_rate = 0.05;
    cfg2.bagging_fraction = 0.8;
    cfg2.bagging_freq = 1;
    ref.ResetConfig(&cfg2);
    nccl.ResetConfig(&cfg2);
    for (int t = 0; t < 3; ++t) {
      ref.TrainOneIter(nullptr, nullptr);
      nccl.TrainOneIter(nullptr, nullptr);
    }
    Falcata::Config cfg3 = cfg2;
    cfg3.num_leaves = 45;
    cfg3.bagging_fraction = 1.0;
    cfg3.bagging_freq = 0;
    ref.ResetConfig(&cfg3);
    nccl.ResetConfig(&cfg3);
    for (int t = 0; t < 3; ++t) {
      ref.TrainOneIter(nullptr, nullptr);
      nccl.TrainOneIter(nullptr, nullptr);
    }
    std::vector<double> out1(kN, 0.0), out2(kN, 0.0);
    int64_t len1 = 0, len2 = 0;
    ref.GetPredictAt(0, out1.data(), &len1);
    nccl.GetPredictAt(0, out2.data(), &len2);
    ASSERT_EQ(len1, kN);
    ASSERT_EQ(len2, kN);
    for (int i = 0; i < kN; ++i) {
      EXPECT_NEAR(out2[i], out1[i], 1e-4) << "GetPredictAt(0) / row_mult / ResetConfig idx=" << i;
    }
  }

  // Finding 5: RF SetRowMult recomputes gradients and rejects changes after trees are trained.
  {
    std::vector<uint8_t> rm(kN);
    for (int i = 0; i < kN; ++i) rm[i] = static_cast<uint8_t>((i % 4 == 0) ? 0 : ((i % 3) + 1));
    auto ds1 = build_ds(nullptr);
    auto ds2 = build_ds(nullptr);
    Falcata::Config cfg;
    auto pm = Falcata::Config::Str2Map(
        "device_type=cuda num_gpu=1 verbose=-1 seed=41 bagging_seed=43 "
        "boosting=rf objective=regression max_depth=4 num_leaves=15 min_data_in_leaf=10 "
        "feature_fraction=0.7 quant_mode=fixedpoint quant_bins=64");
    cfg.Set(pm);
    std::unique_ptr<Falcata::ObjectiveFunction> obj1(
        Falcata::ObjectiveFunction::CreateObjectiveFunctionCUDA(cfg.objective, cfg));
    std::unique_ptr<Falcata::ObjectiveFunction> obj2(
        Falcata::ObjectiveFunction::CreateObjectiveFunctionCUDA(cfg.objective, cfg));
    obj1->Init(ds1->metadata(), kN);
    obj2->Init(ds2->metadata(), kN);
    Falcata::RF ref;
    ref.Init(&cfg, ds1.get(), obj1.get(), {});
    Falcata::NCCLGBDT<Falcata::RF> nccl;
    nccl.Init(&cfg, ds2.get(), obj2.get(), {});
    ref.SetRowMult(rm.data(), kN);
    nccl.SetRowMult(rm.data(), kN);
    for (int t = 0; t < 4; ++t) {
      ref.TrainOneIter(nullptr, nullptr);
      nccl.TrainOneIter(nullptr, nullptr);
    }
    EXPECT_THROW(nccl.SetRowMult(nullptr, 0), std::runtime_error);
    auto p1 = pred_all(&ref, 1);
    auto p2 = pred_all(&nccl, 1);
    for (size_t i = 0; i < p1.size(); ++i) {
      EXPECT_NEAR(p2[i], p1[i], 1e-4) << "RF row_mult idx=" << i;
    }
  }

  // Finding 6: Custom objective rejects nesterov=true and negative quantized hessians.
  {
    auto ds = build_ds(nullptr);
    Falcata::Config cfg;
    auto pm = Falcata::Config::Str2Map(
        "device_type=cuda num_gpu=1 verbose=-1 seed=51 objective=none "
        "nesterov=true quant_mode=fixedpoint quant_bins=64 num_leaves=15");
    cfg.Set(pm);
    Falcata::NCCLGBDT<Falcata::GBDT> nccl;
    nccl.Init(&cfg, ds.get(), nullptr, {});
    std::vector<score_t> g(kN, 0.1f), h_pos(kN, 1.0f), h_neg(kN, 1.0f);
    h_neg[7] = -0.5f;
    EXPECT_THROW(nccl.TrainOneIter(g.data(), h_pos.data()), std::runtime_error);
    Falcata::Config cfg_no_nest = cfg;
    cfg_no_nest.nesterov = false;
    nccl.ResetConfig(&cfg_no_nest);
    EXPECT_THROW(nccl.TrainOneIter(g.data(), h_neg.data()), std::runtime_error);
  }
}

TEST(CUDANCCLFoundations, QueryAlignedRowSplitAndSingleRankAdvancedP1Regressions) {
  // 1. CPU unit test of NCCLRankRowRangeQueryAligned: never splits a query across ranks.
  {
    // 5 queries with lengths [10, 30, 5, 25, 30] -> total 100 rows over 3 ranks.
    const std::vector<data_size_t> qb = {0, 10, 40, 45, 70, 100};
    data_size_t prev = 0;
    for (int r = 0; r < 3; ++r) {
      Falcata::NCCLRowRange rng{};
      ASSERT_TRUE(Falcata::NCCLRankRowRangeQueryAligned(100, qb.data(), 5, 3, r, &rng));
      EXPECT_EQ(rng.start, prev);
      EXPECT_GT(rng.num_data(), 0);
      // Both start and end must lie on exact query boundaries.
      EXPECT_NE(std::find(qb.begin(), qb.end(), rng.start), qb.end());
      EXPECT_NE(std::find(qb.begin(), qb.end(), rng.end), qb.end());
      prev = rng.end;
    }
    EXPECT_EQ(prev, 100);
    // Fewer non-empty queries than ranks must return false cleanly.
    Falcata::NCCLRowRange bad{};
    EXPECT_FALSE(Falcata::NCCLRankRowRangeQueryAligned(100, qb.data(), 5, 6, 0, &bad));
  }

  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count < 1) {
    GTEST_SKIP() << "Requires at least 1 CUDA GPU";
  }
  if (!Falcata::NcclShim::Available()) {
    GTEST_SKIP() << "libnccl.so.2 not loadable";
  }

  constexpr int kN = 640;
  constexpr int kP = 10;
  std::mt19937 rng(3030);
  std::normal_distribution<double> norm_dist(0.0, 1.0);
  std::vector<std::vector<double>> cols(kP, std::vector<double>(kN));
  for (int f = 0; f < kP; ++f) {
    for (int i = 0; i < kN; ++i) {
      cols[f][i] = norm_dist(rng);
    }
  }
  std::vector<Falcata::label_t> y_reg(kN), y_bin(kN);
  for (int i = 0; i < kN; ++i) {
    y_reg[i] = static_cast<Falcata::label_t>(
        1.5 * cols[0][i] - 1.0 * cols[1][i] + 0.6 * cols[2][i] * cols[3][i] + 0.2 * norm_dist(rng));
    y_bin[i] = (y_reg[i] > 0.0f) ? 1.0f : 0.0f;
  }
  std::vector<data_size_t> group_sizes(kN / 20, 20);

  auto build_ds = [&](const std::vector<Falcata::label_t>& labels, bool with_groups) {
    Falcata::Config cfg;
    auto pm = Falcata::Config::Str2Map("device_type=cuda max_bin=63 min_data_in_bin=2 verbose=-1");
    cfg.Set(pm);
    Falcata::DatasetLoader loader(cfg, nullptr, 1, nullptr);
    std::vector<std::vector<double>> sample_vals(kP);
    std::vector<std::vector<int>> sample_idxs(kP);
    std::vector<double*> sample_ptrs(kP);
    std::vector<int*> sample_idx_ptrs(kP);
    std::vector<int> sample_cnts(kP, kN);
    for (int f = 0; f < kP; ++f) {
      sample_vals[f] = cols[f];
      sample_idxs[f].resize(kN);
      for (int i = 0; i < kN; ++i) sample_idxs[f][i] = i;
      sample_ptrs[f] = sample_vals[f].data();
      sample_idx_ptrs[f] = sample_idxs[f].data();
    }
    std::unique_ptr<Falcata::Dataset> ds(loader.ConstructFromSampleData(
        sample_ptrs.data(), sample_idx_ptrs.data(), kP,
        sample_cnts.data(), static_cast<size_t>(kN), kN, kN, false));
    for (int i = 0; i < kN; ++i) {
      for (int f = 0; f < kP; ++f) {
        ds->PushOneValue(0, i, f, cols[f][i]);
      }
    }
    ds->FinishLoad();
    ds->SetFloatField("label", labels.data(), kN);
    if (with_groups) {
      ds->SetIntField("group", group_sizes.data(), static_cast<int>(group_sizes.size()));
    }
    return ds;
  };

  auto pred_all = [&](Falcata::Boosting* b) {
    b->InitPredict(0, -1, false);
    std::vector<double> out(kN, 0.0);
    std::vector<double> row(kP);
    Falcata::PredictionEarlyStopInstance es = Falcata::CreatePredictionEarlyStopInstance("none", {});
    for (int i = 0; i < kN; ++i) {
      for (int f = 0; f < kP; ++f) row[f] = cols[f][i];
      b->PredictRaw(row.data(), &out[i], &es);
    }
    return out;
  };

  auto compare_gbdt = [&](const std::string& params_str, int iters,
                          const std::vector<Falcata::label_t>& labels, bool with_groups, double tol) {
    auto ds1 = build_ds(labels, with_groups);
    auto ds2 = build_ds(labels, with_groups);
    const std::string full = "device_type=cuda num_gpu=1 verbose=-1 seed=17 bagging_seed=23 " + params_str;
    Falcata::Config cfg;
    auto pm = Falcata::Config::Str2Map(full.c_str());
    cfg.Set(pm);
    std::unique_ptr<Falcata::ObjectiveFunction> obj1(
        Falcata::ObjectiveFunction::CreateObjectiveFunctionCUDA(cfg.objective, cfg));
    std::unique_ptr<Falcata::ObjectiveFunction> obj2(
        Falcata::ObjectiveFunction::CreateObjectiveFunctionCUDA(cfg.objective, cfg));
    obj1->Init(ds1->metadata(), kN);
    obj2->Init(ds2->metadata(), kN);
    Falcata::GBDT ref;
    ref.Init(&cfg, ds1.get(), obj1.get(), {});
    Falcata::NCCLGBDT<Falcata::GBDT> nccl;
    nccl.Init(&cfg, ds2.get(), obj2.get(), {});
    for (int t = 0; t < iters; ++t) {
      ref.TrainOneIter(nullptr, nullptr);
      nccl.TrainOneIter(nullptr, nullptr);
    }
    auto p1 = pred_all(&ref);
    auto p2 = pred_all(&nccl);
    double max_abs = 0.0;
    for (int i = 0; i < kN; ++i) {
      ASSERT_TRUE(std::isfinite(p2[i])) << params_str << " idx=" << i;
      max_abs = std::max(max_abs, std::fabs(p1[i]));
      EXPECT_NEAR(p2[i], p1[i], tol) << params_str << " idx=" << i;
    }
    EXPECT_GT(max_abs, 1e-4) << params_str << " predictions unexpectedly all zero";
  };

  // MVS (with Nesterov restart snapshot!)
  compare_gbdt("objective=regression data_sample_strategy=mvs bagging_fraction=0.6 mvs_reg=-1 "
               "nesterov=true nesterov_restart=true quant_mode=fixedpoint quant_bins=64 max_depth=4 num_leaves=15",
               8, y_reg, false, 1e-3);
  // GOSS
  compare_gbdt("objective=regression data_sample_strategy=goss top_rate=0.2 other_rate=0.1 learning_rate=0.5 "
               "quant_mode=fixedpoint quant_bins=64 max_depth=4 num_leaves=15",
               8, y_reg, false, 1e-3);
  // Honest trees (L2 + leaf-renewing L1!)
  compare_gbdt("objective=regression honest=true honest_ratio_leaf_examples=0.45 honest_seed=19 "
               "deterministic=true quant_mode=none cuda_plan=auto,nonquant_deterministic:on max_depth=4 num_leaves=15",
               6, y_reg, false, 1e-4);
  compare_gbdt("objective=regression_l1 honest=true honest_ratio_leaf_examples=0.45 honest_seed=19 "
               "deterministic=true quant_mode=none cuda_plan=auto,nonquant_deterministic:on max_depth=4 num_leaves=15",
               6, y_reg, false, 1e-4);
  // Oblivious trees (quantized with renew_leaf + non-quantized)
  compare_gbdt("objective=regression tree_growth=oblivious quant_mode=fixedpoint quant_bins=64 "
               "quant_train_renew_leaf=true deterministic=true max_depth=5 min_data_in_leaf=10",
               8, y_reg, false, 1e-4);
  compare_gbdt("objective=regression tree_growth=oblivious quant_mode=none max_depth=5 min_data_in_leaf=10",
               8, y_reg, false, 1e-3);
  // Oblivious trees with CEGB (split + lazy penalties + bagging)
  compare_gbdt("objective=regression tree_growth=oblivious quant_mode=fixedpoint quant_bins=64 "
               "deterministic=true max_depth=4 min_data_in_leaf=10 bagging_fraction=0.75 bagging_freq=1 "
               "cegb_tradeoff=1.0 cegb_penalty_split=0.05 "
               "cegb_penalty_feature_lazy=0.02,0.02,0.02,0.02,0.02,0.02,0.02,0.02,0.02,0.02",
               8, y_reg, false, 1e-4);
  // Query bagging
  compare_gbdt("objective=regression bagging_by_query=true bagging_fraction=0.75 bagging_freq=1 "
               "quant_mode=fixedpoint quant_bins=64 max_depth=4 num_leaves=15",
               6, y_reg, true, 1e-4);

  // RF Breiman leaves + CLI-style RF continuation (num_init_iteration_ > 0) parity!
  {
    auto ds1 = build_ds(y_bin, false);
    auto ds2 = build_ds(y_bin, false);
    Falcata::Config cfg;
    auto pm = Falcata::Config::Str2Map(
        "device_type=cuda num_gpu=1 verbose=-1 seed=31 bagging_seed=37 "
        "boosting=rf objective=binary rf_breiman_leaves=true rf_leaf_smoothing=5.0 "
        "bagging_fraction=0.8 bagging_freq=1 feature_fraction=0.8 max_depth=4 num_leaves=15 "
        "quant_mode=fixedpoint quant_bins=64");
    cfg.Set(pm);
    std::unique_ptr<Falcata::ObjectiveFunction> obj1(
        Falcata::ObjectiveFunction::CreateObjectiveFunctionCUDA(cfg.objective, cfg));
    std::unique_ptr<Falcata::ObjectiveFunction> obj2(
        Falcata::ObjectiveFunction::CreateObjectiveFunctionCUDA(cfg.objective, cfg));
    obj1->Init(ds1->metadata(), kN);
    obj2->Init(ds2->metadata(), kN);
    Falcata::RF ref;
    ref.Init(&cfg, ds1.get(), obj1.get(), {});
    Falcata::NCCLGBDT<Falcata::RF> nccl;
    nccl.Init(&cfg, ds2.get(), obj2.get(), {});
    for (int t = 0; t < 6; ++t) {
      ref.TrainOneIter(nullptr, nullptr);
      nccl.TrainOneIter(nullptr, nullptr);
    }
    auto p1 = pred_all(&ref);
    auto p2 = pred_all(&nccl);
    double max_abs = 0.0;
    for (int i = 0; i < kN; ++i) {
      max_abs = std::max(max_abs, std::fabs(p1[i]));
      EXPECT_NEAR(p2[i], p1[i], 1e-4) << "RF breiman idx=" << i;
    }
    EXPECT_GT(max_abs, 1e-4);

    // Continue from saved RF model (CLI input_model flow: LoadModelFromString + init_score = sum of loaded trees).
    const std::string saved = ref.SaveModelToString(0, -1, 0);
    std::vector<double> init_scores_sum(kN);
    for (int i = 0; i < kN; ++i) {
      // RF PredictRaw returns average over 6 trees; DatasetLoader sets init_score to unaveraged sum (6 * avg).
      init_scores_sum[i] = p1[i] * 6.0;
    }
    auto ds1_c = build_ds(y_bin, false);
    auto ds2_c = build_ds(y_bin, false);
    ds1_c->SetDoubleField("init_score", init_scores_sum.data(), kN);
    ds2_c->SetDoubleField("init_score", init_scores_sum.data(), kN);
    std::unique_ptr<Falcata::ObjectiveFunction> obj1_c(
        Falcata::ObjectiveFunction::CreateObjectiveFunctionCUDA(cfg.objective, cfg));
    std::unique_ptr<Falcata::ObjectiveFunction> obj2_c(
        Falcata::ObjectiveFunction::CreateObjectiveFunctionCUDA(cfg.objective, cfg));
    obj1_c->Init(ds1_c->metadata(), kN);
    obj2_c->Init(ds2_c->metadata(), kN);
    Falcata::RF ref_c;
    ASSERT_TRUE(ref_c.LoadModelFromString(saved.c_str(), saved.size()));
    ref_c.Init(&cfg, ds1_c.get(), obj1_c.get(), {});
    Falcata::NCCLGBDT<Falcata::RF> nccl_c;
    ASSERT_TRUE(nccl_c.LoadModelFromString(saved.c_str(), saved.size()));
    nccl_c.Init(&cfg, ds2_c.get(), obj2_c.get(), {});
    for (int t = 0; t < 4; ++t) {
      ref_c.TrainOneIter(nullptr, nullptr);
      nccl_c.TrainOneIter(nullptr, nullptr);
    }
    auto pc1 = pred_all(&ref_c);
    auto pc2 = pred_all(&nccl_c);
    for (int i = 0; i < kN; ++i) {
      EXPECT_NEAR(pc2[i], pc1[i], 1e-4) << "RF continuation idx=" << i;
    }
  }
}

TEST(CUDANCCLFoundations, SingleRankNCCLRemainingP1Regressions) {
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count < 1) {
    GTEST_SKIP() << "Requires at least 1 CUDA GPU";
  }
  if (!Falcata::NcclShim::Available()) {
    GTEST_SKIP() << "libnccl.so.2 not loadable";
  }

  constexpr int kN = 640;
  constexpr int kP = 10;
  std::mt19937 rng(4040);
  std::normal_distribution<double> norm_dist(0.0, 1.0);
  std::vector<std::vector<double>> cols(kP, std::vector<double>(kN));
  for (int f = 0; f < kP; ++f) {
    for (int i = 0; i < kN; ++i) {
      cols[f][i] = norm_dist(rng);
    }
  }
  std::vector<Falcata::label_t> y_reg(kN), y_bin(kN);
  std::vector<data_size_t> eras(kN), groups(kN);
  for (int i = 0; i < kN; ++i) {
    y_reg[i] = static_cast<Falcata::label_t>(
        1.6 * cols[0][i] - 1.1 * cols[1][i] + 0.7 * cols[2][i] * cols[3][i] + 0.25 * norm_dist(rng));
    y_bin[i] = (y_reg[i] > 0.0f) ? 1.0f : 0.0f;
    eras[i] = static_cast<data_size_t>(i / 40);  // 16 time-ordered eras
    groups[i] = (cols[0][i] > 0.0) ? 1 : 0;
  }

  auto build_ds = [&](const std::vector<Falcata::label_t>& labels, bool with_eras, bool with_groups, int n_rows = 640) {
    Falcata::Config cfg;
    auto pm = Falcata::Config::Str2Map("device_type=cuda max_bin=63 min_data_in_bin=2 verbose=-1");
    cfg.Set(pm);
    Falcata::DatasetLoader loader(cfg, nullptr, 1, nullptr);
    std::vector<std::vector<double>> sample_vals(kP);
    std::vector<std::vector<int>> sample_idxs(kP);
    std::vector<double*> sample_ptrs(kP);
    std::vector<int*> sample_idx_ptrs(kP);
    std::vector<int> sample_cnts(kP, n_rows);
    for (int f = 0; f < kP; ++f) {
      sample_vals[f].assign(cols[f].begin(), cols[f].begin() + n_rows);
      sample_idxs[f].resize(n_rows);
      for (int i = 0; i < n_rows; ++i) sample_idxs[f][i] = i;
      sample_ptrs[f] = sample_vals[f].data();
      sample_idx_ptrs[f] = sample_idxs[f].data();
    }
    std::unique_ptr<Falcata::Dataset> ds(loader.ConstructFromSampleData(
        sample_ptrs.data(), sample_idx_ptrs.data(), kP,
        sample_cnts.data(), static_cast<size_t>(n_rows), n_rows, n_rows, false));
    for (int i = 0; i < n_rows; ++i) {
      for (int f = 0; f < kP; ++f) {
        ds->PushOneValue(0, i, f, cols[f][i]);
      }
    }
    ds->FinishLoad();
    ds->SetFloatField("label", labels.data(), n_rows);
    if (with_eras) {
      ds->mutable_metadata()->SetEra(eras.data(), n_rows);
    }
    if (with_groups) {
      ds->mutable_metadata()->SetConstraintGroup(groups.data(), n_rows);
    }
    return ds;
  };

  auto pred_all = [&](Falcata::Boosting* b, int n_out = 1) {
    b->InitPredict(0, -1, false);
    std::vector<double> out(static_cast<size_t>(kN) * static_cast<size_t>(n_out), 0.0);
    std::vector<double> row(kP);
    Falcata::PredictionEarlyStopInstance es = Falcata::CreatePredictionEarlyStopInstance("none", {});
    for (int i = 0; i < kN; ++i) {
      for (int f = 0; f < kP; ++f) row[f] = cols[f][i];
      b->PredictRaw(row.data(), out.data() + static_cast<size_t>(i) * static_cast<size_t>(n_out), &es);
    }
    return out;
  };

  auto compare_gbdt = [&](const std::string& params_str, int iters,
                          const std::vector<Falcata::label_t>& labels,
                          bool with_eras, bool with_groups, double tol, int n_out = 1) {
    auto ds1 = build_ds(labels, with_eras, with_groups);
    auto ds2 = build_ds(labels, with_eras, with_groups);
    const std::string full = "device_type=cuda num_gpu=1 verbose=-1 seed=23 " + params_str;
    Falcata::Config cfg;
    auto pm = Falcata::Config::Str2Map(full.c_str());
    cfg.Set(pm);
    std::unique_ptr<Falcata::ObjectiveFunction> obj1(
        Falcata::ObjectiveFunction::CreateObjectiveFunctionCUDA(cfg.objective, cfg));
    std::unique_ptr<Falcata::ObjectiveFunction> obj2(
        Falcata::ObjectiveFunction::CreateObjectiveFunctionCUDA(cfg.objective, cfg));
    obj1->Init(ds1->metadata(), kN);
    obj2->Init(ds2->metadata(), kN);
    Falcata::GBDT ref;
    ref.Init(&cfg, ds1.get(), obj1.get(), {});
    Falcata::NCCLGBDT<Falcata::GBDT> nccl;
    nccl.Init(&cfg, ds2.get(), obj2.get(), {});
    for (int t = 0; t < iters; ++t) {
      ref.TrainOneIter(nullptr, nullptr);
      nccl.TrainOneIter(nullptr, nullptr);
    }
    auto p1 = pred_all(&ref, n_out);
    auto p2 = pred_all(&nccl, n_out);
    double max_abs = 0.0;
    for (size_t i = 0; i < p1.size(); ++i) {
      ASSERT_TRUE(std::isfinite(p2[i])) << params_str << " idx=" << i;
      max_abs = std::max(max_abs, std::fabs(p1[i]));
      EXPECT_NEAR(p2[i], p1[i], tol) << params_str << " idx=" << i;
    }
    EXPECT_GT(max_abs, 1e-4) << params_str << " predictions unexpectedly all zero";
  };

  // 1. Distributional (Normal NLL + Student-T NLL + Laplace CRPS)
  compare_gbdt("objective=distributional dist_family=normal dist_scoring_rule=nll "
               "quant_mode=fixedpoint quant_bins=64 max_depth=4 num_leaves=15",
               6, y_reg, false, false, 1e-4, 2);
  compare_gbdt("objective=distributional dist_family=student_t dist_scoring_rule=nll "
               "quant_mode=fixedpoint quant_bins=64 max_depth=4 num_leaves=15",
               6, y_reg, false, false, 1e-4, 3);
  compare_gbdt("objective=distributional dist_family=laplace dist_scoring_rule=crps "
               "quant_mode=fixedpoint quant_bins=64 max_depth=4 num_leaves=15",
               6, y_reg, false, false, 1e-4, 2);

  // 2. FairGBM (equalized_odds + demographic_parity)
  compare_gbdt("objective=fairgbm fairness_constraint=equalized_odds fairness_multiplier_lr=0.25 "
               "quant_mode=fixedpoint quant_bins=64 max_depth=4 num_leaves=15",
               8, y_bin, false, true, 1e-4);
  compare_gbdt("objective=fairgbm fairness_constraint=demographic_parity fairness_multiplier_lr=0.25 "
               "quant_mode=fixedpoint quant_bins=64 max_depth=4 num_leaves=15",
               8, y_bin, false, true, 1e-4);

  // 3. Era objectives (era_corr + era_sharpe)
  compare_gbdt("objective=era_corr quant_mode=fixedpoint quant_bins=64 max_depth=4 num_leaves=15",
               8, y_reg, true, false, 1e-4);
  compare_gbdt("objective=era_sharpe quant_mode=fixedpoint quant_bins=64 max_depth=4 num_leaves=15",
               8, y_reg, true, false, 1e-4);

  // 4. Feature-neutral regularizer (global + per-era)
  compare_gbdt("objective=regression feature_neutral_lambda=0.5 feature_neutral_per_era=false "
               "quant_mode=fixedpoint quant_bins=64 max_depth=4 num_leaves=15",
               8, y_reg, false, false, 1e-4);
  compare_gbdt("objective=regression feature_neutral_lambda=0.5 feature_neutral_per_era=true "
               "quant_mode=fixedpoint quant_bins=64 max_depth=4 num_leaves=15",
               8, y_reg, true, false, 1e-4);

  // 5. Era splitting (boltzmann + directional)
  compare_gbdt("objective=regression era_split_mode=boltzmann era_split_beta=2.0 max_depth=4 num_leaves=15",
               8, y_reg, true, false, 1e-4);
  compare_gbdt("objective=regression era_split_mode=directional max_depth=4 num_leaves=15",
               8, y_reg, true, false, 1e-4);

  // 6. PGBM leaf variance (check serialized model leaf_var parity!)
  {
    auto ds1 = build_ds(y_reg, false, false);
    auto ds2 = build_ds(y_reg, false, false);
    Falcata::Config cfg;
    auto pm = Falcata::Config::Str2Map(
        "device_type=cuda num_gpu=1 verbose=-1 seed=37 objective=regression "
        "pgbm_leaf_variance=true quant_mode=fixedpoint quant_bins=64 max_depth=4 num_leaves=15");
    cfg.Set(pm);
    std::unique_ptr<Falcata::ObjectiveFunction> obj1(
        Falcata::ObjectiveFunction::CreateObjectiveFunctionCUDA(cfg.objective, cfg));
    std::unique_ptr<Falcata::ObjectiveFunction> obj2(
        Falcata::ObjectiveFunction::CreateObjectiveFunctionCUDA(cfg.objective, cfg));
    obj1->Init(ds1->metadata(), kN);
    obj2->Init(ds2->metadata(), kN);
    Falcata::GBDT ref;
    ref.Init(&cfg, ds1.get(), obj1.get(), {});
    Falcata::NCCLGBDT<Falcata::GBDT> nccl;
    nccl.Init(&cfg, ds2.get(), obj2.get(), {});
    for (int t = 0; t < 6; ++t) {
      ref.TrainOneIter(nullptr, nullptr);
      nccl.TrainOneIter(nullptr, nullptr);
    }
    auto p1 = pred_all(&ref);
    auto p2 = pred_all(&nccl);
    for (int i = 0; i < kN; ++i) {
      EXPECT_NEAR(p2[i], p1[i], 1e-4) << "pgbm mean idx=" << i;
    }
    const std::string s1 = ref.SaveModelToString(0, -1, 0);
    const std::string s2 = nccl.SaveModelToString(0, -1, 0);
    EXPECT_NE(s2.find("leaf_var="), std::string::npos);
    EXPECT_EQ(s1.find("leaf_var=") != std::string::npos, s2.find("leaf_var=") != std::string::npos);
  }

  // 7. NCCLGBDT RollbackOneIter, ShuffleModels, MergeFrom, and ResetTrainingData(different Dataset)
  {
    auto ds1 = build_ds(y_reg, false, false, kN);
    auto ds2 = build_ds(y_reg, false, false, kN);
    // Build ds_small with shared bin mappers from ds2 (matching Dataset(reference=ds2)).
    std::unique_ptr<Falcata::Dataset> ds_small(new Falcata::Dataset(480));
    ds_small->ReSize(480);
    ds_small->CopyFeatureMapperFrom(ds2.get());
    std::vector<data_size_t> sub_idx(480);
    for (int i = 0; i < 480; ++i) sub_idx[static_cast<size_t>(i)] = i;
    ds_small->CopySubrowToDevice(ds2.get(), sub_idx.data(), 480, true, 0);
    Falcata::Config cfg;
    auto pm = Falcata::Config::Str2Map(
        "device_type=cuda num_gpu=1 verbose=-1 seed=43 objective=regression "
        "quant_mode=fixedpoint quant_bins=64 max_depth=4 num_leaves=15");
    cfg.Set(pm);
    std::unique_ptr<Falcata::ObjectiveFunction> obj1(
        Falcata::ObjectiveFunction::CreateObjectiveFunctionCUDA(cfg.objective, cfg));
    std::unique_ptr<Falcata::ObjectiveFunction> obj2(
        Falcata::ObjectiveFunction::CreateObjectiveFunctionCUDA(cfg.objective, cfg));
    std::unique_ptr<Falcata::ObjectiveFunction> obj_s(
        Falcata::ObjectiveFunction::CreateObjectiveFunctionCUDA(cfg.objective, cfg));
    obj1->Init(ds1->metadata(), kN);
    obj2->Init(ds2->metadata(), kN);
    obj_s->Init(ds_small->metadata(), 480);
    Falcata::GBDT ref;
    ref.Init(&cfg, ds1.get(), obj1.get(), {});
    Falcata::NCCLGBDT<Falcata::GBDT> nccl;
    nccl.Init(&cfg, ds2.get(), obj2.get(), {});
    for (int t = 0; t < 4; ++t) {
      ref.TrainOneIter(nullptr, nullptr);
      nccl.TrainOneIter(nullptr, nullptr);
    }
    auto before_rb = pred_all(&nccl);
    nccl.TrainOneIter(nullptr, nullptr);
    nccl.RollbackOneIter();
    auto after_rb = pred_all(&nccl);
    for (int i = 0; i < kN; ++i) {
      EXPECT_NEAR(after_rb[i], before_rb[i], 1e-5) << "rollback idx=" << i;
    }
    // 7a. RefitTree parity vs single-GPU GBDT (mirrors Booster.refit: fresh booster + MergeFrom + RefitTree)!
    {
      const size_t ncol = static_cast<size_t>(ref.GetCurrentIteration());
      std::vector<int> leaf_preds(static_cast<size_t>(kN) * ncol, 0);
      ref.InitPredict(0, -1, false);
      std::vector<double> row(kP);
      std::vector<double> tmp_leaf(ncol, 0.0);
      for (int i = 0; i < kN; ++i) {
        for (int f = 0; f < kP; ++f) row[f] = cols[f][i];
        ref.PredictLeafIndex(row.data(), tmp_leaf.data());
        for (size_t c = 0; c < ncol; ++c) {
          leaf_preds[static_cast<size_t>(i) * ncol + c] = static_cast<int>(tmp_leaf[c]);
        }
      }
      auto ds_rf1 = build_ds(y_reg, false, false, kN);
      auto ds_rf2 = build_ds(y_reg, false, false, kN);
      std::unique_ptr<Falcata::ObjectiveFunction> obj_rf1(
          Falcata::ObjectiveFunction::CreateObjectiveFunctionCUDA(cfg.objective, cfg));
      std::unique_ptr<Falcata::ObjectiveFunction> obj_rf2(
          Falcata::ObjectiveFunction::CreateObjectiveFunctionCUDA(cfg.objective, cfg));
      obj_rf1->Init(ds_rf1->metadata(), kN);
      obj_rf2->Init(ds_rf2->metadata(), kN);
      Falcata::GBDT ref_rf;
      ref_rf.Init(&cfg, ds_rf1.get(), obj_rf1.get(), {});
      ref_rf.MergeFrom(&ref);
      Falcata::NCCLGBDT<Falcata::GBDT> nccl_rf;
      nccl_rf.Init(&cfg, ds_rf2.get(), obj_rf2.get(), {});
      nccl_rf.MergeFrom(&nccl);
      ref_rf.RefitTree(leaf_preds.data(), static_cast<size_t>(kN), ncol);
      nccl_rf.RefitTree(leaf_preds.data(), static_cast<size_t>(kN), ncol);
      auto pr1 = pred_all(&ref_rf);
      auto pr2 = pred_all(&nccl_rf);
      for (int i = 0; i < kN; ++i) {
        EXPECT_NEAR(pr2[i], pr1[i], 1e-4) << "refit idx=" << i;
      }
    }

    // 7b. ResetTrainingData with a DIFFERENT Dataset (different row count!) + continue training
    nccl.ResetTrainingData(ds_small.get(), obj_s.get(), {});
    nccl.TrainOneIter(nullptr, nullptr);
    auto after_reset = pred_all(&nccl);
    for (int i = 0; i < kN; ++i) {
      ASSERT_TRUE(std::isfinite(after_reset[i]));
    }
    // 7c. ShuffleModels + MergeFrom
    nccl.ShuffleModels(0, nccl.GetCurrentIteration());
    nccl.MergeFrom(&ref);
    auto after_merge = pred_all(&nccl);
    for (int i = 0; i < kN; ++i) {
      ASSERT_TRUE(std::isfinite(after_merge[i]));
    }
  }

  // 8. Rollback with model_shrink_rate + Nesterov + FairGBM dual preservation on ResetConfig!
  {
    auto ds1 = build_ds(y_reg, false, false, kN);
    auto ds2 = build_ds(y_reg, false, false, kN);
    Falcata::Config cfg;
    auto pm = Falcata::Config::Str2Map(
        "device_type=cuda num_gpu=1 verbose=-1 seed=53 objective=regression "
        "model_shrink_rate=0.95 quant_mode=fixedpoint quant_bins=64 max_depth=4 num_leaves=15");
    cfg.Set(pm);
    std::unique_ptr<Falcata::ObjectiveFunction> obj1(
        Falcata::ObjectiveFunction::CreateObjectiveFunctionCUDA(cfg.objective, cfg));
    std::unique_ptr<Falcata::ObjectiveFunction> obj2(
        Falcata::ObjectiveFunction::CreateObjectiveFunctionCUDA(cfg.objective, cfg));
    obj1->Init(ds1->metadata(), kN);
    obj2->Init(ds2->metadata(), kN);
    Falcata::GBDT ref;
    ref.Init(&cfg, ds1.get(), obj1.get(), {});
    Falcata::NCCLGBDT<Falcata::GBDT> nccl;
    nccl.Init(&cfg, ds2.get(), obj2.get(), {});
    for (int t = 0; t < 4; ++t) {
      ref.TrainOneIter(nullptr, nullptr);
      nccl.TrainOneIter(nullptr, nullptr);
    }
    ref.TrainOneIter(nullptr, nullptr);
    nccl.TrainOneIter(nullptr, nullptr);
    ref.RollbackOneIter();
    nccl.RollbackOneIter();
    ref.TrainOneIter(nullptr, nullptr);
    nccl.TrainOneIter(nullptr, nullptr);
    auto p1 = pred_all(&ref);
    auto p2 = pred_all(&nccl);
    for (int i = 0; i < kN; ++i) {
      EXPECT_NEAR(p2[i], p1[i], 1e-4) << "shrink rollback idx=" << i;
    }
  }
  {
    auto ds1 = build_ds(y_reg, false, false, kN);
    auto ds2 = build_ds(y_reg, false, false, kN);
    Falcata::Config cfg;
    auto pm = Falcata::Config::Str2Map(
        "device_type=cuda num_gpu=1 verbose=-1 seed=59 objective=regression "
        "nesterov=true quant_mode=fixedpoint quant_bins=64 max_depth=4 num_leaves=15");
    cfg.Set(pm);
    std::unique_ptr<Falcata::ObjectiveFunction> obj1(
        Falcata::ObjectiveFunction::CreateObjectiveFunctionCUDA(cfg.objective, cfg));
    std::unique_ptr<Falcata::ObjectiveFunction> obj2(
        Falcata::ObjectiveFunction::CreateObjectiveFunctionCUDA(cfg.objective, cfg));
    obj1->Init(ds1->metadata(), kN);
    obj2->Init(ds2->metadata(), kN);
    Falcata::GBDT ref;
    ref.Init(&cfg, ds1.get(), obj1.get(), {});
    Falcata::NCCLGBDT<Falcata::GBDT> nccl;
    nccl.Init(&cfg, ds2.get(), obj2.get(), {});
    for (int t = 0; t < 4; ++t) {
      ref.TrainOneIter(nullptr, nullptr);
      nccl.TrainOneIter(nullptr, nullptr);
    }
    ref.TrainOneIter(nullptr, nullptr);
    nccl.TrainOneIter(nullptr, nullptr);
    ref.RollbackOneIter();
    nccl.RollbackOneIter();
    ref.TrainOneIter(nullptr, nullptr);
    nccl.TrainOneIter(nullptr, nullptr);
    auto p1 = pred_all(&ref);
    auto p2 = pred_all(&nccl);
    for (int i = 0; i < kN; ++i) {
      EXPECT_NEAR(p2[i], p1[i], 1e-4) << "nesterov rollback idx=" << i;
    }
  }
  {
    // FairGBM dual state preserved across ResetTrainingData(same ds) + ResetConfig(learning_rate change).
    auto ds1 = build_ds(y_bin, false, true, kN);
    auto ds2 = build_ds(y_bin, false, true, kN);
    Falcata::Config cfg;
    auto pm = Falcata::Config::Str2Map(
        "device_type=cuda num_gpu=1 verbose=-1 seed=61 objective=fairgbm "
        "fairness_constraint=equalized_odds fairness_multiplier_lr=0.3 "
        "quant_mode=fixedpoint quant_bins=64 max_depth=4 num_leaves=15");
    cfg.Set(pm);
    std::unique_ptr<Falcata::ObjectiveFunction> obj1(
        Falcata::ObjectiveFunction::CreateObjectiveFunctionCUDA(cfg.objective, cfg));
    std::unique_ptr<Falcata::ObjectiveFunction> obj2(
        Falcata::ObjectiveFunction::CreateObjectiveFunctionCUDA(cfg.objective, cfg));
    obj1->Init(ds1->metadata(), kN);
    obj2->Init(ds2->metadata(), kN);
    Falcata::GBDT ref;
    ref.Init(&cfg, ds1.get(), obj1.get(), {});
    Falcata::NCCLGBDT<Falcata::GBDT> nccl;
    nccl.Init(&cfg, ds2.get(), obj2.get(), {});
    for (int t = 0; t < 4; ++t) {
      ref.TrainOneIter(nullptr, nullptr);
      nccl.TrainOneIter(nullptr, nullptr);
    }
    Falcata::Config cfg2 = cfg;
    cfg2.learning_rate = 0.05;
    ref.ResetTrainingData(ds1.get(), obj1.get(), {});
    ref.ResetConfig(&cfg2);
    nccl.ResetTrainingData(ds2.get(), obj2.get(), {});
    nccl.ResetConfig(&cfg2);
    for (int t = 0; t < 4; ++t) {
      ref.TrainOneIter(nullptr, nullptr);
      nccl.TrainOneIter(nullptr, nullptr);
    }
    auto p1 = pred_all(&ref);
    auto p2 = pred_all(&nccl);
    for (int i = 0; i < kN; ++i) {
      EXPECT_NEAR(p2[i], p1[i], 1e-4) << "fairgbm reset_config idx=" << i;
    }
  }
}

TEST(CUDANCCLFoundations, FeatureParallelMergePLAndObliqueAndVecPayload) {
  // 1. MergePLSplit deterministic tie-break on inner_feature + cat_bins propagation.
  {
    constexpr int kRanks = 3;
    Falcata::FeatureParallelMergeState state(kRanks);
    std::vector<Falcata::PLSplitCandidate> out_cand(kRanks);
    std::vector<std::vector<uint32_t>> out_cats(kRanks);
    std::vector<std::thread> threads;
    for (int r = 0; r < kRanks; ++r) {
      threads.emplace_back([&, r]() {
        Falcata::PLSplitCandidate c;
        std::vector<uint32_t> cats;
        if (r == 0) {
          c.valid = 1u;
          c.gain = 10.0;
          c.inner_feature = 4;
        } else if (r == 1) {
          c.valid = 1u;
          c.gain = 12.5;
          c.inner_feature = 3;
          c.is_categorical = 1u;
          c.cat_num_left = 2;
          cats = {1u, 4u};
        } else {
          c.valid = 1u;
          c.gain = 12.5;
          c.inner_feature = 7;
        }
        state.MergePLSplit(r, /*leaf_idx=*/0, &c, &cats);
        out_cand[static_cast<size_t>(r)] = c;
        out_cats[static_cast<size_t>(r)] = cats;
      });
    }
    for (auto& t : threads) t.join();
    for (int r = 0; r < kRanks; ++r) {
      EXPECT_EQ(out_cand[static_cast<size_t>(r)].valid, 1u);
      EXPECT_EQ(out_cand[static_cast<size_t>(r)].inner_feature, 3);
      EXPECT_DOUBLE_EQ(out_cand[static_cast<size_t>(r)].gain, 12.5);
      EXPECT_EQ(out_cats[static_cast<size_t>(r)], (std::vector<uint32_t>{1u, 4u}));
    }
  }
  // 2. MergeObliqueBatch deterministic tie-break on best_proj across 2 leaves.
  {
    constexpr int kRanks = 3;
    Falcata::FeatureParallelMergeState state(kRanks);
    std::vector<std::vector<Falcata::FeatureParallelMergeState::ObliqueLeafWinner>> outs(kRanks);
    std::vector<std::thread> threads;
    for (int r = 0; r < kRanks; ++r) {
      threads.emplace_back([&, r]() {
        std::vector<Falcata::FeatureParallelMergeState::ObliqueLeafWinner> w(2);
        if (r == 0) {
          w[0] = {5, 8.0, 0.5};
          w[1] = {10, 4.0, -0.2};
        } else if (r == 1) {
          w[0] = {2, 8.0, 0.25};
          w[1] = {11, 9.5, 1.25};
        } else {
          w[0] = {-1, -1e30, 0.0};
          w[1] = {9, 9.5, 0.75};
        }
        state.MergeObliqueBatch(r, /*batch_tag=*/0, &w);
        outs[static_cast<size_t>(r)] = w;
      });
    }
    for (auto& t : threads) t.join();
    for (int r = 0; r < kRanks; ++r) {
      EXPECT_EQ(outs[static_cast<size_t>(r)][0].best_proj, 2);
      EXPECT_DOUBLE_EQ(outs[static_cast<size_t>(r)][0].threshold, 0.25);
      EXPECT_EQ(outs[static_cast<size_t>(r)][1].best_proj, 9);
      EXPECT_DOUBLE_EQ(outs[static_cast<size_t>(r)][1].threshold, 0.75);
    }
  }
}

TEST(CUDANCCLFoundations, SingleRankNCCLFinalModesRegressions) {
  if (!Falcata::NcclShim::Available()) {
    GTEST_SKIP() << "libnccl.so.2 not available on this host";
  }
  constexpr int kN = 160;
  constexpr int kF = 6;
  std::mt19937 rng(2026);
  std::normal_distribution<double> norm_dist(0.0, 1.0);
  std::vector<double> X(static_cast<size_t>(kN) * kF);
  std::vector<double> X_view2(static_cast<size_t>(kN) * kF);
  std::vector<Falcata::label_t> y_reg(kN);
  std::vector<Falcata::label_t> y_multi(static_cast<size_t>(kN) * 3);
  std::vector<Falcata::label_t> y_mc(kN);
  for (int i = 0; i < kN; ++i) {
    for (int f = 0; f < kF; ++f) {
      const double v = norm_dist(rng);
      X[static_cast<size_t>(i) * kF + f] = v;
      X_view2[static_cast<size_t>(i) * kF + f] = v * 0.9 + 0.1 * norm_dist(rng);
    }
    const double x0 = X[static_cast<size_t>(i) * kF + 0];
    const double x1 = X[static_cast<size_t>(i) * kF + 1];
    const double x2 = X[static_cast<size_t>(i) * kF + 2];
    y_reg[i] = static_cast<Falcata::label_t>(2.0 * x0 - 1.5 * x1 + 0.5 * x2 + 0.2 * norm_dist(rng));
    y_multi[static_cast<size_t>(i) * 3 + 0] = static_cast<Falcata::label_t>(1.5 * x0 - 0.5 * x1);
    y_multi[static_cast<size_t>(i) * 3 + 1] = static_cast<Falcata::label_t>(-1.0 * x1 + 0.8 * x2);
    y_multi[static_cast<size_t>(i) * 3 + 2] = static_cast<Falcata::label_t>(0.5 * x0 + 1.2 * x2);
    const double s0 = x0;
    const double s1 = -x1;
    const double s2 = 0.7 * x2;
    y_mc[i] = (s0 >= s1 && s0 >= s2) ? 0.0f : ((s1 >= s2) ? 1.0f : 2.0f);
  }
  // Inject a NaN into X to exercise linear_contains_nan_ NCCL AllReduce too.
  X[0 * kF + 3] = std::numeric_limits<double>::quiet_NaN();

  auto build_ds = [&](const std::vector<double>& mat, const std::vector<Falcata::label_t>& y,
                      const std::string& ds_params, const Falcata::Dataset* ref_ds = nullptr) {
    std::unique_ptr<Falcata::Dataset> ds;
    if (ref_ds != nullptr) {
      ds.reset(new Falcata::Dataset(kN));
      ds->CreateValid(ref_ds);
    } else {
      Falcata::Config dcfg;
      auto dm = Falcata::Config::Str2Map(ds_params.c_str());
      dcfg.Set(dm);
      Falcata::DatasetLoader loader(dcfg, nullptr, 1, nullptr);
      std::vector<std::vector<double>> samples(kF);
      std::vector<std::vector<int>> sidxs(kF);
      for (int f = 0; f < kF; ++f) {
        samples[f].resize(kN);
        sidxs[f].resize(kN);
        for (int i = 0; i < kN; ++i) {
          samples[f][i] = mat[static_cast<size_t>(i) * kF + f];
          sidxs[f][i] = i;
        }
      }
      std::vector<double*> sptrs(kF);
      std::vector<int*> siptrs(kF);
      std::vector<int> ssize(kF, kN);
      for (int f = 0; f < kF; ++f) {
        sptrs[f] = samples[f].data();
        siptrs[f] = sidxs[f].data();
      }
      ds.reset(loader.ConstructFromSampleData(
          sptrs.data(), siptrs.data(), kF, ssize.data(),
          static_cast<size_t>(kN), kN, kN, false));
    }
    for (int i = 0; i < kN; ++i) {
      for (int f = 0; f < kF; ++f) {
        ds->PushOneValue(0, i, f, mat[static_cast<size_t>(i) * kF + f]);
      }
    }
    ds->FinishLoad();
    ds->SetFloatField("label", y.data(), static_cast<data_size_t>(y.size()));
    return ds;
  };

  auto pred_all = [&](Falcata::GBDT* b, int out_dim) {
    b->InitPredict(0, -1, false);
    std::vector<double> out(static_cast<size_t>(kN) * static_cast<size_t>(out_dim), 0.0);
    for (int i = 0; i < kN; ++i) {
      b->PredictRaw(X.data() + static_cast<size_t>(i) * kF,
                    out.data() + static_cast<size_t>(i) * static_cast<size_t>(out_dim), nullptr);
    }
    return out;
  };

  auto check_parity = [&](const std::string& label, const std::string& ds_params,
                          const std::string& cfg_params, const std::vector<Falcata::label_t>& y,
                          int out_dim, int n_iters, double tol) {
    auto ds1 = build_ds(X, y, ds_params);
    auto ds2 = build_ds(X, y, ds_params);
    Falcata::Config cfg;
    auto pm = Falcata::Config::Str2Map(cfg_params.c_str());
    cfg.Set(pm);
    std::unique_ptr<Falcata::ObjectiveFunction> obj1(
        Falcata::ObjectiveFunction::CreateObjectiveFunctionCUDA(cfg.objective, cfg));
    std::unique_ptr<Falcata::ObjectiveFunction> obj2(
        Falcata::ObjectiveFunction::CreateObjectiveFunctionCUDA(cfg.objective, cfg));
    obj1->Init(ds1->metadata(), kN);
    obj2->Init(ds2->metadata(), kN);
    Falcata::GBDT ref;
    ref.Init(&cfg, ds1.get(), obj1.get(), {});
    Falcata::NCCLGBDT<Falcata::GBDT> nccl;
    nccl.Init(&cfg, ds2.get(), obj2.get(), {});
    for (int t = 0; t < n_iters; ++t) {
      ref.TrainOneIter(nullptr, nullptr);
      nccl.TrainOneIter(nullptr, nullptr);
    }
    auto p1 = pred_all(&ref, out_dim);
    auto p2 = pred_all(&nccl, out_dim);
    double max_abs = 0.0;
    for (size_t i = 0; i < p1.size(); ++i) {
      ASSERT_TRUE(std::isfinite(p2[i])) << label << " non-finite at " << i;
      max_abs = std::max(max_abs, std::fabs(p1[i]));
      EXPECT_NEAR(p2[i], p1[i], tol) << label << " idx=" << i;
    }
    EXPECT_GT(max_abs, 1e-3) << label << " degenerate zero predictions";
  };

  // 1. linear_tree=true (standard)
  check_parity("linear_tree",
               "device_type=cuda linear_tree=true verbose=-1",
               "device_type=cuda num_gpu=1 verbose=-1 seed=11 objective=regression "
               "linear_tree=true linear_lambda=0.1 quant_mode=none max_depth=4 num_leaves=15",
               y_reg, 1, 5, 1e-4);

  // 2. linear_tree=true + linear_split_gain=true
  check_parity("linear_split_gain",
               "device_type=cuda linear_tree=true verbose=-1",
               "device_type=cuda num_gpu=1 verbose=-1 seed=13 objective=regression "
               "linear_tree=true linear_split_gain=true linear_lambda=0.1 quant_mode=none "
               "max_depth=4 num_leaves=15 min_data_in_leaf=8",
               y_reg, 1, 4, 1e-4);

  // 3. split_axis=sparse_oblique (histogram, adaptive, exact, mhld)
  check_parity("sparse_oblique_hist",
               "device_type=cuda split_axis=sparse_oblique verbose=-1",
               "device_type=cuda num_gpu=1 verbose=-1 seed=17 objective=regression "
               "split_axis=sparse_oblique sparse_oblique_split_mode=histogram "
               "sparse_oblique_normalization=standard_deviation quant_mode=none "
               "max_depth=4 num_leaves=15 min_data_in_leaf=8",
               y_reg, 1, 4, 1e-4);

  check_parity("sparse_oblique_exact_mhld",
               "device_type=cuda split_axis=sparse_oblique verbose=-1",
               "device_type=cuda num_gpu=1 verbose=-1 seed=19 objective=regression "
               "split_axis=sparse_oblique sparse_oblique_split_mode=exact "
               "sparse_oblique_weights=mhld sparse_oblique_mhld=true quant_mode=none "
               "max_depth=3 num_leaves=8 min_data_in_leaf=8",
               y_reg, 1, 3, 1e-4);

  // 4. tree_mode=vector_leaf (multi_regression nonquant + quantized, and multiclass with refit + top_k sketch)
  check_parity("vector_leaf_multireg_fp64",
               "device_type=cuda verbose=-1",
               "device_type=cuda num_gpu=1 verbose=-1 seed=23 objective=multi_regression num_class=3 "
               "tree_mode=vector_leaf quant_mode=none max_depth=4 num_leaves=15 min_data_in_leaf=8",
               y_multi, 3, 5, 1e-4);

  check_parity("vector_leaf_multireg_quant",
               "device_type=cuda verbose=-1",
               "device_type=cuda num_gpu=1 verbose=-1 seed=29 objective=multi_regression num_class=3 "
               "tree_mode=vector_leaf quant_mode=fixedpoint quant_bins=64 max_depth=4 num_leaves=15 min_data_in_leaf=8",
               y_multi, 3, 5, 1e-4);

  check_parity("vector_leaf_multiclass_topk",
               "device_type=cuda verbose=-1",
               "device_type=cuda num_gpu=1 verbose=-1 seed=31 objective=multiclass num_class=3 "
               "tree_mode=vector_leaf sketch_method=top_k sketch_outputs=2 quant_mode=none "
               "max_depth=4 num_leaves=15 min_data_in_leaf=8",
               y_mc, 3, 4, 1e-4);

  // 5. feature_views rotating across 2 CUDA Datasets + RollbackOneIter parity!
  {
    auto v0_ref = build_ds(X, y_reg, "device_type=cuda verbose=-1");
    auto v1_ref = build_ds(X_view2, y_reg, "device_type=cuda verbose=-1", v0_ref.get());
    auto v0_nccl = build_ds(X, y_reg, "device_type=cuda verbose=-1");
    auto v1_nccl = build_ds(X_view2, y_reg, "device_type=cuda verbose=-1", v0_nccl.get());
    Falcata::Config cfg;
    auto pm = Falcata::Config::Str2Map(
        "device_type=cuda num_gpu=1 verbose=-1 seed=37 objective=regression "
        "quant_mode=fixedpoint quant_bins=64 max_depth=4 num_leaves=15 min_data_in_leaf=8");
    cfg.Set(pm);
    std::unique_ptr<Falcata::ObjectiveFunction> obj1(
        Falcata::ObjectiveFunction::CreateObjectiveFunctionCUDA(cfg.objective, cfg));
    std::unique_ptr<Falcata::ObjectiveFunction> obj2(
        Falcata::ObjectiveFunction::CreateObjectiveFunctionCUDA(cfg.objective, cfg));
    obj1->Init(v0_ref->metadata(), kN);
    obj2->Init(v0_nccl->metadata(), kN);
    Falcata::GBDT ref;
    ref.Init(&cfg, v0_ref.get(), obj1.get(), {});
    std::vector<const Falcata::Dataset*> ref_views = {v0_ref.get(), v1_ref.get()};
    ref.SetFeatureViews(ref_views);
    Falcata::NCCLGBDT<Falcata::GBDT> nccl;
    nccl.Init(&cfg, v0_nccl.get(), obj2.get(), {});
    std::vector<const Falcata::Dataset*> nccl_views = {v0_nccl.get(), v1_nccl.get()};
    nccl.SetFeatureViews(nccl_views);
    for (int t = 0; t < 6; ++t) {
      ref.TrainOneIter(nullptr, nullptr);
      nccl.TrainOneIter(nullptr, nullptr);
    }
    ref.RollbackOneIter();
    nccl.RollbackOneIter();
    ref.TrainOneIter(nullptr, nullptr);
    nccl.TrainOneIter(nullptr, nullptr);
    auto p1 = pred_all(&ref, 1);
    auto p2 = pred_all(&nccl, 1);
    double max_abs = 0.0;
    for (int i = 0; i < kN; ++i) {
      max_abs = std::max(max_abs, std::fabs(p1[i]));
      EXPECT_NEAR(p2[i], p1[i], 1e-4) << "feature_views idx=" << i;
    }
    EXPECT_GT(max_abs, 1e-3);

    // Detach feature_views, train 2 more iters (with bagging), rollback 1 iter -> must match single-GPU!
    std::vector<const Falcata::Dataset*> empty_views;
    ref.SetFeatureViews(empty_views);
    nccl.SetFeatureViews(empty_views);
    ref.TrainOneIter(nullptr, nullptr);
    nccl.TrainOneIter(nullptr, nullptr);
    ref.RollbackOneIter();
    nccl.RollbackOneIter();
    ref.TrainOneIter(nullptr, nullptr);
    nccl.TrainOneIter(nullptr, nullptr);
    auto p1_det = pred_all(&ref, 1);
    auto p2_det = pred_all(&nccl, 1);
    for (int i = 0; i < kN; ++i) {
      EXPECT_NEAR(p2_det[i], p1_det[i], 1e-4) << "feature_views detach+rollback idx=" << i;
    }
  }

  // 6. vector_leaf + model_shrink_rate parity (verifies multi-output bias correction on shrink).
  check_parity("vector_leaf_model_shrink",
               "device_type=cuda verbose=-1",
               "device_type=cuda num_gpu=1 verbose=-1 seed=41 objective=multiclass num_class=3 "
               "tree_mode=vector_leaf quant_mode=none model_shrink_rate=0.05 "
               "max_depth=4 num_leaves=15 min_data_in_leaf=8",
               y_mc, 3, 5, 1e-4);

  // 7. DART + feature_views parity (verifies dropped trees score on their birth view).
  {
    auto v0_ref = build_ds(X, y_reg, "device_type=cuda verbose=-1");
    auto v1_ref = build_ds(X_view2, y_reg, "device_type=cuda verbose=-1", v0_ref.get());
    auto v0_nccl = build_ds(X, y_reg, "device_type=cuda verbose=-1");
    auto v1_nccl = build_ds(X_view2, y_reg, "device_type=cuda verbose=-1", v0_nccl.get());
    Falcata::Config cfg;
    auto pm = Falcata::Config::Str2Map(
        "device_type=cuda num_gpu=1 verbose=-1 seed=43 boosting=dart drop_rate=0.5 drop_seed=9 "
        "objective=regression quant_mode=fixedpoint quant_bins=64 max_depth=4 num_leaves=15 min_data_in_leaf=8");
    cfg.Set(pm);
    std::unique_ptr<Falcata::ObjectiveFunction> obj1(
        Falcata::ObjectiveFunction::CreateObjectiveFunctionCUDA(cfg.objective, cfg));
    std::unique_ptr<Falcata::ObjectiveFunction> obj2(
        Falcata::ObjectiveFunction::CreateObjectiveFunctionCUDA(cfg.objective, cfg));
    obj1->Init(v0_ref->metadata(), kN);
    obj2->Init(v0_nccl->metadata(), kN);
    Falcata::DART ref;
    ref.Init(&cfg, v0_ref.get(), obj1.get(), {});
    std::vector<const Falcata::Dataset*> ref_views = {v0_ref.get(), v1_ref.get()};
    ref.SetFeatureViews(ref_views);
    Falcata::NCCLGBDT<Falcata::DART> nccl;
    nccl.Init(&cfg, v0_nccl.get(), obj2.get(), {});
    std::vector<const Falcata::Dataset*> nccl_views = {v0_nccl.get(), v1_nccl.get()};
    nccl.SetFeatureViews(nccl_views);
    for (int t = 0; t < 6; ++t) {
      ref.TrainOneIter(nullptr, nullptr);
      nccl.TrainOneIter(nullptr, nullptr);
    }
    auto p1 = pred_all(&ref, 1);
    auto p2 = pred_all(&nccl, 1);
    for (int i = 0; i < kN; ++i) {
      EXPECT_NEAR(p2[i], p1[i], 1e-4) << "dart_feature_views idx=" << i;
    }
  }

  // 8. CEGB + feature_views parity (verifies coupled feature penalties sync across views).
  {
    auto v0_ref = build_ds(X, y_reg, "device_type=cuda verbose=-1");
    auto v1_ref = build_ds(X_view2, y_reg, "device_type=cuda verbose=-1", v0_ref.get());
    auto v0_nccl = build_ds(X, y_reg, "device_type=cuda verbose=-1");
    auto v1_nccl = build_ds(X_view2, y_reg, "device_type=cuda verbose=-1", v0_nccl.get());
    Falcata::Config cfg;
    auto pm = Falcata::Config::Str2Map(
        "device_type=cuda num_gpu=1 verbose=-1 seed=47 objective=regression "
        "quant_mode=fixedpoint quant_bins=64 cegb_tradeoff=1.0 "
        "cegb_penalty_feature_coupled=5,5,5,5,5,5 "
        "max_depth=4 num_leaves=15 min_data_in_leaf=8");
    cfg.Set(pm);
    std::unique_ptr<Falcata::ObjectiveFunction> obj1(
        Falcata::ObjectiveFunction::CreateObjectiveFunctionCUDA(cfg.objective, cfg));
    std::unique_ptr<Falcata::ObjectiveFunction> obj2(
        Falcata::ObjectiveFunction::CreateObjectiveFunctionCUDA(cfg.objective, cfg));
    obj1->Init(v0_ref->metadata(), kN);
    obj2->Init(v0_nccl->metadata(), kN);
    Falcata::GBDT ref;
    ref.Init(&cfg, v0_ref.get(), obj1.get(), {});
    std::vector<const Falcata::Dataset*> ref_views = {v0_ref.get(), v1_ref.get()};
    ref.SetFeatureViews(ref_views);
    Falcata::NCCLGBDT<Falcata::GBDT> nccl;
    nccl.Init(&cfg, v0_nccl.get(), obj2.get(), {});
    std::vector<const Falcata::Dataset*> nccl_views = {v0_nccl.get(), v1_nccl.get()};
    nccl.SetFeatureViews(nccl_views);
    for (int t = 0; t < 6; ++t) {
      ref.TrainOneIter(nullptr, nullptr);
      nccl.TrainOneIter(nullptr, nullptr);
    }
    auto p1 = pred_all(&ref, 1);
    auto p2 = pred_all(&nccl, 1);
    for (int i = 0; i < kN; ++i) {
      EXPECT_NEAR(p2[i], p1[i], 1e-4) << "cegb_feature_views idx=" << i;
    }
  }
}
#endif  // USE_NCCL

}  // namespace
