/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <gtest/gtest.h>

#include <Falcata/c_api.h>
#include <Falcata/config.h>
#include <Falcata/dataset.h>
#include <Falcata/tree.h>
#include <Falcata/tree_learner.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace Falcata {
namespace {

// Init rejects an invalid host config before reading the Dataset, including
// for parallel and linear wrappers. These tests need no network or GPU device.
#ifdef USE_CUDA
// deterministic=true on CUDA maps to quant_mode=fixedpoint and resets a
// num_grad_quant_bins of 4 to the auto sentinel 0 -- meant for the 4 that
// "auto" resolved to, but it also discarded an explicit quant_bins=4 and left
// quant_bins_from_auto (false) disagreeing with the value. Config only: no
// device is touched.
TEST(HostQuantization, DeterministicKeepsExplicitQuantBins) {
  // Config::Set takes canonical names (aliases such as quant_bins are
  // resolved earlier, by Config::Str2Map / KeyAliasTransform).
  Config explicit_four;
  explicit_four.Set({{"device_type", "cuda"}, {"deterministic", "true"}, {"num_grad_quant_bins", "4"}});
  EXPECT_EQ(explicit_four.ResolvedQuantMode(), QuantMode::kFixedPoint);
  EXPECT_EQ(explicit_four.num_grad_quant_bins, 4);
  EXPECT_FALSE(explicit_four.quant_bins_from_auto);

  Config automatic;
  automatic.Set({{"device_type", "cuda"}, {"deterministic", "true"}});
  EXPECT_EQ(automatic.ResolvedQuantMode(), QuantMode::kFixedPoint);
  EXPECT_EQ(automatic.num_grad_quant_bins, 0);
  EXPECT_TRUE(automatic.quant_bins_from_auto);
}
#endif  // USE_CUDA

TEST(HostQuantization, FactoryCreatesQuantizedLearnerForEveryCpuFamily) {
  for (const std::string family : {"serial", "feature", "data", "voting"}) {
    for (bool linear : {false, true}) {
      for (const std::string qmode : {"stochastic", "fixedpoint"}) {
        SCOPED_TRACE(family + (linear ? "/linear/" : "/plain/") + qmode);
        Config config({{"device_type", "cpu"}, {"quant_mode", qmode}, {"verbosity", "-1"}});
        config.linear_tree = linear;
        std::unique_ptr<TreeLearner> learner(
            TreeLearner::CreateTreeLearner(family, "cpu", &config, false));
        ASSERT_NE(nullptr, learner);
      }
    }
  }
}

std::vector<std::string>& CapturedLog() {
  static std::vector<std::string> lines;
  return lines;
}
void CaptureLog(const char* line) { CapturedLog().emplace_back(line); }

// Parse a parameter string as the bindings do (Str2Map resolves aliases); returns the resulting Config's text form,
// or the error it raised, and appends every warning logged during the parse to *warnings.
std::string ParseOutcome(const std::string& parameters, std::vector<std::string>* warnings) {
  const Log::Callback previous = Log::CurrentCallBack();
  CapturedLog().clear();
  Log::ResetCallBack(CaptureLog);
  std::string outcome;
  try {
    Config config(Config::Str2Map(parameters.c_str()));
    outcome = "ok:" + config.ToString();
  } catch (const std::runtime_error& e) {
    outcome = std::string("error:") + e.what();
  }
  Log::ResetCallBack(previous);
  // the callback receives each message in pieces (prefix, text, newline): join them back into lines
  std::string joined;
  for (const std::string& piece : CapturedLog()) joined += piece;
  size_t start = 0;
  for (size_t end; (end = joined.find('\n', start)) != std::string::npos; start = end + 1) {
    const std::string line = joined.substr(start, end - start);
    if (line.find("[Warning]") != std::string::npos) warnings->push_back(line);
  }
  return outcome;
}

// device_type=gpu selected the OpenCL backend, which was removed: it now warns once per parse and then behaves
// exactly as device_type=cuda (the same Config on a CUDA build, the same error wherever cuda itself is refused),
// under either spelling of the parameter.
TEST(RemovedOpenCLBackend, DeviceTypeGpuWarnsAndRoutesToCuda) {
  std::vector<std::string> cuda_warnings;
  const std::string cuda = ParseOutcome("device_type=cuda verbosity=0", &cuda_warnings);
  for (const std::string key : {"device_type", "device"}) {
    for (const std::string value : {"gpu", "GPU"}) {
      SCOPED_TRACE(key + "=" + value);
      std::vector<std::string> warnings;
      const std::string gpu = ParseOutcome(key + "=" + value + " verbosity=0", &warnings);
      EXPECT_EQ(cuda, gpu);
      ASSERT_EQ(cuda_warnings.size() + 1, warnings.size());
      int routed = 0;
      for (const std::string& line : warnings) {
        if (line.find("device_type=gpu (the OpenCL backend) has been removed; routing to device_type=cuda") !=
            std::string::npos) {
          ++routed;
        }
      }
      EXPECT_EQ(1, routed);
    }
  }
}

// The OpenCL-only parameter names still parse, so LightGBM parameter files and models that carry them keep loading.
TEST(RemovedOpenCLBackend, LegacyParameterNamesStillParse) {
  Config config({{"gpu_platform_id", "1"}, {"gpu_use_dp", "true"}, {"verbosity", "-1"}});
  EXPECT_EQ(1, config.gpu_platform_id);
  EXPECT_TRUE(config.gpu_use_dp);
}

TEST(HostQuantization, CpuQuantizedConfigParsesBothModes) {
  Config stoch({{"device_type", "cpu"}, {"quant_mode", "stochastic"}, {"verbosity", "-1"}});
  EXPECT_TRUE(stoch.use_quantized_grad);
  EXPECT_EQ(stoch.ResolvedQuantMode(), QuantMode::kStochastic);
  EXPECT_EQ(stoch.num_grad_quant_bins, 4);

  Config fp({{"device_type", "cpu"}, {"quant_mode", "fixedpoint"}, {"verbosity", "-1"}});
  EXPECT_TRUE(fp.use_quantized_grad);
  EXPECT_EQ(fp.ResolvedQuantMode(), QuantMode::kFixedPoint);
  EXPECT_EQ(fp.num_grad_quant_bins, 64);
  EXPECT_TRUE(fp.quant_bins_from_auto);
}

TEST(HostQuantization, ResetPreservesQuantBinsFromAuto) {
  Config cfg;
  cfg.Set({{"device_type", "cpu"}, {"deterministic", "true"}, {"quant_mode", "fixedpoint"}, {"verbosity", "-1"}});
  EXPECT_TRUE(cfg.quant_bins_from_auto);
  EXPECT_EQ(cfg.num_grad_quant_bins, 64);

  // An unrelated partial reset must preserve quant_bins_from_auto so deterministic auto-raise still applies.
  cfg.Set({{"device_type", "cpu"}, {"learning_rate", "0.2"}});
  EXPECT_TRUE(cfg.quant_bins_from_auto);
  EXPECT_EQ(cfg.num_grad_quant_bins, 64);

  // An empty value is ignored by GetInt and must not clear quant_bins_from_auto.
  cfg.Set({{"device_type", "cpu"}, {"num_grad_quant_bins", ""}});
  EXPECT_TRUE(cfg.quant_bins_from_auto);
  EXPECT_EQ(cfg.num_grad_quant_bins, 64);

  // Explicitly setting num_grad_quant_bins (even to 64) turns off auto.
  cfg.Set({{"device_type", "cpu"}, {"num_grad_quant_bins", "64"}});
  EXPECT_FALSE(cfg.quant_bins_from_auto);
  EXPECT_EQ(cfg.num_grad_quant_bins, 64);

  // A subsequent unrelated reset keeps explicit mode.
  cfg.Set({{"device_type", "cpu"}, {"learning_rate", "0.1"}});
  EXPECT_FALSE(cfg.quant_bins_from_auto);
  EXPECT_EQ(cfg.num_grad_quant_bins, 64);

  // Explicitly passing 0 restores auto.
  cfg.Set({{"device_type", "cpu"}, {"num_grad_quant_bins", "0"}});
  EXPECT_TRUE(cfg.quant_bins_from_auto);
  EXPECT_EQ(cfg.num_grad_quant_bins, 64);

  // Switching quant_mode while auto updates the mode default.
  cfg.Set({{"device_type", "cpu"}, {"quant_mode", "stochastic"}});
  EXPECT_TRUE(cfg.quant_bins_from_auto);
  EXPECT_EQ(cfg.num_grad_quant_bins, 4);

#ifdef USE_CUDA
  // CUDA deterministic=true with unset quant_mode promotes to fixedpoint with num_grad_quant_bins=0;
  // a partial reset carrying quant_mode=fixedpoint resolves 0 -> 64 while keeping quant_bins_from_auto true.
  Config cuda_auto;
  cuda_auto.Set({{"device_type", "cuda"}, {"deterministic", "true"}, {"verbosity", "-1"}});
  EXPECT_TRUE(cuda_auto.quant_bins_from_auto);
  EXPECT_EQ(cuda_auto.num_grad_quant_bins, 0);
  cuda_auto.Set({{"device_type", "cuda"}, {"quant_mode", "fixedpoint"}, {"learning_rate", "0.2"}});
  EXPECT_TRUE(cuda_auto.quant_bins_from_auto);
  EXPECT_EQ(cuda_auto.num_grad_quant_bins, 64);
#endif  // USE_CUDA
}

class HostQuantizationLifecycle : public ::testing::Test {
 protected:
  void SetUp() override {
    constexpr int rows = 128;
    std::vector<double> values(rows);
    for (int row = 0; row < rows; ++row) {
      values[row] = row % 17;
    }
    ASSERT_EQ(0, FLC_DatasetCreateFromMat(values.data(), C_API_DTYPE_FLOAT64, rows, 1, 1,
        "device_type=cpu quant_mode=none linear_tree=true min_data_in_leaf=2 min_data_in_bin=1 num_threads=2",
        nullptr, &dataset_));
  }

  void TearDown() override {
    if (dataset_ != nullptr) {
      EXPECT_EQ(0, FLC_DatasetFree(dataset_));
    }
  }

  Config FloatConfig(const std::string& family, bool linear) {
    Config config({{"device_type", "cpu"}, {"quant_mode", "none"}, {"num_threads", "2"},
                   {"min_data_in_leaf", "2"}, {"num_leaves", "4"}, {"force_col_wise", "true"}});
    config.tree_learner = family;
    config.linear_tree = linear;
    return config;
  }

  DatasetHandle dataset_ = nullptr;
};

TEST_F(HostQuantizationLifecycle, TrainsStochasticAndFixedpointAndResetsConfigCleanly) {
  std::vector<score_t> gradients(128), hessians(128, 1.0f);
  for (int row = 0; row < 128; ++row) {
    gradients[row] = static_cast<score_t>((row % 17) - 8);
  }
  for (const std::string qmode : {"stochastic", "fixedpoint"}) {
    SCOPED_TRACE(qmode);
    Config config({{"device_type", "cpu"}, {"quant_mode", qmode}, {"num_threads", "2"},
                   {"min_data_in_leaf", "2"}, {"num_leaves", "4"}, {"force_col_wise", "true"},
                   {"verbosity", "-1"}});
    std::unique_ptr<TreeLearner> learner(TreeLearner::CreateTreeLearner("serial", "cpu", &config, false));
    learner->Init(static_cast<Dataset*>(dataset_), true);
    std::unique_ptr<Tree> tree(learner->Train(gradients.data(), hessians.data(), true));
    ASSERT_NE(nullptr, tree);
    EXPECT_GT(tree->num_leaves(), 1);

    // Toggling back to full precision via ResetConfig must keep the learner usable.
    Config fp_cfg = FloatConfig("serial", false);
    learner->ResetConfig(&fp_cfg);
    std::unique_ptr<Tree> fp_tree(learner->Train(gradients.data(), hessians.data(), false));
    ASSERT_NE(nullptr, fp_tree);
    EXPECT_GT(fp_tree->num_leaves(), 1);
  }
}

}  // namespace
}  // namespace Falcata
