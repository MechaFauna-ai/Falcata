/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <gtest/gtest.h>
#include <Falcata/application.h>

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void WriteMulticlassCsv(const std::string& path) {
  std::ofstream out(path);
  for (int i = 0; i < 150; ++i) {
    out << (i % 3) << "," << ((i * 7 * 31) % 97) / 97.0 << "," << ((i * 11 * 31) % 97) / 97.0 << "\n";
  }
}

void RunCli(std::vector<std::string> args) {
  args.insert(args.begin(), "falcata");
  std::vector<char*> argv;
  for (auto& arg : args) {
    argv.push_back(&arg[0]);
  }
  Falcata::Application app(static_cast<int>(argv.size()), argv.data());
  app.Run();
}

void ExpectIncompatibleError(const std::vector<std::string>& args) {
  try {
    RunCli(args);
    FAIL() << "Expected CLI to reject incompatible input_model / objective continuation";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string(e.what()).find("incompatible leaf output representation"), std::string::npos) << e.what();
  }
}

}  // namespace

// Continuing a legacy softmax-scale multiclass model under class_share RF (or continuing a class_share
// RF model under softmax GBDT) must fail loudly instead of silently mixing incompatible leaf scales (#779).
TEST(CliRFMulticlass, RejectsIncompatibleInputModelContinuation) {
  const std::string dir = ::testing::TempDir();
  const std::string data = dir + "cli_rf_mc_cont.csv";
  const std::string rf_model = dir + "cli_rf_mc_class_share.txt";
  const std::string rf_cont = dir + "cli_rf_mc_class_share_cont.txt";
  const std::string legacy_rf_model = dir + "cli_rf_mc_legacy.txt";
  WriteMulticlassCsv(data);

  // 1. Train a class_share RF model and continue it with compatible boosting=rf: succeeds.
  RunCli({"task=train", "data=" + data, "boosting=rf", "objective=multiclass", "num_class=3",
          "bagging_fraction=0.7", "bagging_freq=1", "num_iterations=2", "min_data_in_leaf=2",
          "verbose=-1", "output_model=" + rf_model});
  RunCli({"task=train", "data=" + data, "input_model=" + rf_model, "boosting=rf", "objective=multiclass",
          "num_class=3", "bagging_fraction=0.7", "bagging_freq=1", "num_iterations=2", "min_data_in_leaf=2",
          "verbose=-1", "output_model=" + rf_cont});

  // 2. Continuing a class_share RF model under softmax GBDT must fail cleanly.
  ExpectIncompatibleError({"task=train", "data=" + data, "input_model=" + rf_model, "boosting=gbdt",
                           "objective=multiclass", "num_class=3", "num_iterations=2", "min_data_in_leaf=2",
                           "verbose=-1", "output_model=" + dir + "bad_gbdt.txt"});

  // 3. Continuing a legacy softmax RF model (no class_share token) under new boosting=rf must fail cleanly.
  {
    std::ifstream in(rf_model);
    std::stringstream ss;
    ss << in.rdbuf();
    std::string text = ss.str();
    const std::string needle = "objective=multiclass_class_share num_class:3 class_share";
    const size_t pos = text.find(needle);
    ASSERT_NE(pos, std::string::npos);
    text.replace(pos, needle.size(), "objective=multiclass num_class:3");
    std::ofstream out(legacy_rf_model);
    out << text;
  }
  ExpectIncompatibleError({"task=train", "data=" + data, "input_model=" + legacy_rf_model, "boosting=rf",
                           "objective=multiclass", "num_class=3", "bagging_fraction=0.7", "bagging_freq=1",
                           "num_iterations=2", "min_data_in_leaf=2", "verbose=-1",
                           "output_model=" + dir + "bad_rf.txt"});
}
