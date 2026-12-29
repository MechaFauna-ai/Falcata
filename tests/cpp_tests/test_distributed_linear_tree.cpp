/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <gtest/gtest.h>

#include <Falcata/c_api.h>
#include <Falcata/config.h>
#include <Falcata/network.h>
#include <Falcata/tree_learner.h>

#include <atomic>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

std::atomic<int> g_collective_calls{0};

void DummyReduceScatter(char* input, Falcata::comm_size_t, int, const Falcata::comm_size_t* block_start,
                        const Falcata::comm_size_t* block_len, int, char* output, Falcata::comm_size_t,
                        const Falcata::ReduceFunction&) {
  g_collective_calls.fetch_add(1, std::memory_order_relaxed);
  if (block_len[0] > 0) {
    std::memcpy(output, input + block_start[0], static_cast<size_t>(block_len[0]));
  }
}

void DummyAllgather(char* input, Falcata::comm_size_t send_size, const Falcata::comm_size_t* block_start,
                    const Falcata::comm_size_t*, int, char* output, Falcata::comm_size_t) {
  g_collective_calls.fetch_add(1, std::memory_order_relaxed);
  if (send_size > 0) {
    std::memcpy(output + block_start[0], input, static_cast<size_t>(send_size));
  }
}

struct NetworkGuard {
  ~NetworkGuard() { Falcata::Network::Dispose(); }
};

struct DatasetGuard {
  DatasetHandle handle = nullptr;
  ~DatasetGuard() {
    if (handle != nullptr) {
      FLC_DatasetFree(handle);
    }
  }
};

struct BoosterGuard {
  BoosterHandle handle = nullptr;
  ~BoosterGuard() {
    if (handle != nullptr) {
      FLC_BoosterFree(handle);
    }
  }
};

Falcata::Config ParseConfig(const std::unordered_map<std::string, std::string>& kv) {
  Falcata::Config cfg;
  cfg.Set(kv);
  return cfg;
}

template <typename Fn>
void ExpectThrowsMatching(Fn&& fn, const char* substr1, const char* substr2) {
  try {
    fn();
    FAIL() << "Expected exception containing '" << substr1 << "' and '" << substr2 << "'";
  } catch (const std::runtime_error& err) {
    const std::string msg(err.what());
    EXPECT_NE(msg.find(substr1), std::string::npos) << msg;
    EXPECT_NE(msg.find(substr2), std::string::npos) << msg;
  }
}

DatasetHandle MakeLinearDataset(bool binary_label) {
  constexpr int kRows = 64;
  constexpr int kCols = 3;
  std::vector<double> x(static_cast<size_t>(kRows * kCols));
  std::vector<float> y(static_cast<size_t>(kRows));
  for (int i = 0; i < kRows; ++i) {
    x[static_cast<size_t>(i * kCols + 0)] = static_cast<double>(i) * 0.1;
    x[static_cast<size_t>(i * kCols + 1)] = static_cast<double>(i % 7) * 0.2;
    x[static_cast<size_t>(i * kCols + 2)] = static_cast<double>(i % 5) * 0.3;
    y[static_cast<size_t>(i)] = binary_label ? static_cast<float>(i % 2)
                                             : static_cast<float>(x[static_cast<size_t>(i * kCols + 0)] * 2.0 + 1.0);
  }
  DatasetHandle ds = nullptr;
  EXPECT_EQ(FLC_DatasetCreateFromMat(x.data(), C_API_DTYPE_FLOAT64, kRows, kCols, 1,
                                     "device_type=cpu linear_tree=true verbosity=-1", nullptr, &ds),
            0)
      << FLC_GetLastError();
  EXPECT_EQ(FLC_DatasetSetField(ds, "label", y.data(), kRows, C_API_DTYPE_FLOAT32), 0) << FLC_GetLastError();
  return ds;
}

}  // namespace

TEST(DistributedLinearTree, ConfigRejectsMultiMachineLinearTree) {
  for (const char* learner : {"serial", "data", "voting", "feature"}) {
    ExpectThrowsMatching(
        [&]() {
          (void)ParseConfig({{"device_type", "cpu"},
                             {"linear_tree", "true"},
                             {"num_machines", "2"},
                             {"tree_learner", learner}});
        },
        "linear_tree=true", "distributed training");
  }

  // Aliases linear_trees + num_machine must also be rejected when parsed through Str2Map.
  ExpectThrowsMatching(
      []() {
        (void)ParseConfig(Falcata::Config::Str2Map(
            "device_type=cpu linear_trees=true num_machine=3 tree_learner=data"));
      },
      "linear_tree=true", "distributed training");

  // Even CUDA multi-GPU feature-parallel is single-machine only; multi-machine must be rejected.
  ExpectThrowsMatching(
      []() {
        (void)ParseConfig({{"device_type", "cuda"},
                           {"num_gpu", "2"},
                           {"tree_learner", "feature"},
                           {"linear_tree", "true"},
                           {"num_machines", "2"}});
      },
      "linear_tree=true", "distributed training");
}

TEST(DistributedLinearTree, ConfigAllowsSingleMachineLinearTree) {
  const auto cfg = ParseConfig(
      {{"device_type", "cpu"}, {"linear_tree", "true"}, {"num_machines", "1"}, {"tree_learner", "data"}});
  EXPECT_TRUE(cfg.linear_tree);
  EXPECT_EQ(cfg.tree_learner, "serial");
  EXPECT_EQ(cfg.num_machines, 1);

  const auto cuda_mgpu = ParseConfig({{"device_type", "cuda"},
                                      {"num_gpu", "2"},
                                      {"tree_learner", "feature"},
                                      {"linear_tree", "true"},
                                      {"num_machines", "1"}});
  EXPECT_TRUE(cuda_mgpu.linear_tree);
  EXPECT_EQ(cuda_mgpu.tree_learner, "feature");
  EXPECT_EQ(cuda_mgpu.num_machines, 1);
}

TEST(DistributedLinearTree, CreateTreeLearnerRejectsDistributedAndParallelLearners) {
  Falcata::Config cfg;
  cfg.device_type = "cpu";
  cfg.linear_tree = true;
  cfg.num_machines = 2;
  ExpectThrowsMatching(
      [&]() {
        (void)std::unique_ptr<Falcata::TreeLearner>(
            Falcata::TreeLearner::CreateTreeLearner("serial", "cpu", &cfg, false));
      },
      "linear_tree=true", "distributed training");

  cfg.num_machines = 1;
  for (const char* learner : {"data", "voting", "feature"}) {
    ExpectThrowsMatching(
        [&]() {
          (void)std::unique_ptr<Falcata::TreeLearner>(
              Falcata::TreeLearner::CreateTreeLearner(learner, "cpu", &cfg, false));
        },
        "linear_tree=true", "tree_learner=serial");
  }

  // Active multi-machine Network must be rejected even if config.num_machines == 1.
  NetworkGuard guard;
  Falcata::Network::Init(2, 0, &DummyReduceScatter, &DummyAllgather);
  ASSERT_EQ(Falcata::Network::num_machines(), 2);
  ExpectThrowsMatching(
      [&]() {
        (void)std::unique_ptr<Falcata::TreeLearner>(
            Falcata::TreeLearner::CreateTreeLearner("serial", "cpu", &cfg, false));
      },
      "linear_tree=true", "distributed training");
}

TEST(DistributedLinearTree, CApiBoosterCreateRejectsActiveNetworkBeforeObjectiveCollectives) {
  DatasetGuard ds{MakeLinearDataset(/*binary_label=*/true)};
  ASSERT_NE(ds.handle, nullptr);

  NetworkGuard guard;
  g_collective_calls.store(0, std::memory_order_relaxed);
  ASSERT_EQ(FLC_NetworkInitWithFunctions(2, 0, reinterpret_cast<void*>(&DummyReduceScatter),
                                         reinterpret_cast<void*>(&DummyAllgather)),
            0)
      << FLC_GetLastError();

  // BinaryLogloss::Init runs blocking collectives if reached; the guard must reject before that.
  BoosterHandle booster = nullptr;
  const int rc = FLC_BoosterCreate(ds.handle, "objective=binary device_type=cpu linear_tree=true verbosity=-1",
                                   &booster);
  EXPECT_NE(rc, 0);
  EXPECT_EQ(booster, nullptr);
  EXPECT_EQ(g_collective_calls.load(std::memory_order_relaxed), 0);
  const std::string err(FLC_GetLastError());
  EXPECT_NE(err.find("linear_tree=true"), std::string::npos) << err;
  EXPECT_NE(err.find("distributed training"), std::string::npos) << err;
}

TEST(DistributedLinearTree, NetworkInitializedAfterBoosterCreateIsRejectedAtTrain) {
  DatasetGuard ds{MakeLinearDataset(/*binary_label=*/false)};
  ASSERT_NE(ds.handle, nullptr);

  BoosterGuard booster;
  ASSERT_EQ(FLC_BoosterCreate(ds.handle, "objective=regression device_type=cpu linear_tree=true verbosity=-1",
                              &booster.handle),
            0)
      << FLC_GetLastError();

  // Resetting num_machines=2 on a linear booster must fail without mutating the booster.
  EXPECT_NE(FLC_BoosterResetParameter(booster.handle, "num_machines=2 tree_learner=data"), 0);
  EXPECT_NE(std::string(FLC_GetLastError()).find("distributed training"), std::string::npos);

  // Activating a 2-machine network AFTER Booster creation must fail before any collective runs.
  NetworkGuard guard;
  g_collective_calls.store(0, std::memory_order_relaxed);
  ASSERT_EQ(FLC_NetworkInitWithFunctions(2, 0, reinterpret_cast<void*>(&DummyReduceScatter),
                                         reinterpret_cast<void*>(&DummyAllgather)),
            0)
      << FLC_GetLastError();

  int is_finished = 0;
  EXPECT_NE(FLC_BoosterUpdateOneIter(booster.handle, &is_finished), 0);
  EXPECT_NE(std::string(FLC_GetLastError()).find("distributed training"), std::string::npos);
  EXPECT_EQ(g_collective_calls.load(std::memory_order_relaxed), 0);

  std::vector<float> grad(64, 0.1f);
  std::vector<float> hess(64, 1.0f);
  EXPECT_NE(FLC_BoosterUpdateOneIterCustom(booster.handle, grad.data(), hess.data(), &is_finished), 0);
  EXPECT_NE(std::string(FLC_GetLastError()).find("distributed training"), std::string::npos);
  EXPECT_EQ(g_collective_calls.load(std::memory_order_relaxed), 0);

  int completed = -1;
  int produced_empty = -1;
  EXPECT_NE(FLC_BoosterUpdateManyIters(booster.handle, 2, 0, &completed, &produced_empty), 0);
  EXPECT_NE(std::string(FLC_GetLastError()).find("distributed training"), std::string::npos);
  EXPECT_EQ(completed, 0);
  EXPECT_EQ(g_collective_calls.load(std::memory_order_relaxed), 0);
}
