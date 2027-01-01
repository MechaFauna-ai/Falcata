/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <gtest/gtest.h>
#include <Falcata/application.h>

#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

void RunCli(std::vector<std::string> args) {
  args.insert(args.begin(), "falcata");
  std::vector<char*> argv;
  for (auto& arg : args) {
    argv.push_back(&arg[0]);
  }
  Falcata::Application app(static_cast<int>(argv.size()), argv.data());
  app.Run();
}

std::string ReadFile(const std::string& path) {
  std::ifstream in(path);
  std::stringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

}  // namespace

// A linear quantile model saved by an earlier release still predicts when the CLI is given its training settings,
// which training refuses (#1555).
TEST(CliLinearTree, PredictsWithSettingsThatTrainingRefuses) {
  const std::string dir = ::testing::TempDir();
  const std::string data = dir + "cli_linear_predict.csv";
  const std::string model = dir + "cli_linear_predict.txt";
  const std::string clean = dir + "cli_linear_predict_clean.tsv";
  const std::string reused = dir + "cli_linear_predict_reused.tsv";
  {
    std::ofstream out(data);
    for (int i = 0; i < 200; ++i) {
      const double x = ((i * 37) % 101) / 101.0;
      out << 3.0 * x << "," << x << "\n";
    }
  }
  RunCli({"task=train", "data=" + data, "objective=regression", "linear_tree=true", "num_iterations=3", "verbose=-1",
          "output_model=" + model});
  std::string text = ReadFile(model);
  const std::string needle = "objective=regression";
  const size_t pos = text.find(needle);
  ASSERT_NE(pos, std::string::npos);
  text.replace(pos, needle.size(), "objective=quantile alpha:0.8");
  std::ofstream(model) << text;

  RunCli({"task=predict", "data=" + data, "input_model=" + model, "verbose=-1", "output_result=" + clean});
  RunCli({"task=predict", "data=" + data, "input_model=" + model, "objective=quantile", "linear_tree=true",
          "verbose=-1", "output_result=" + reused});
  EXPECT_FALSE(ReadFile(clean).empty());
  EXPECT_EQ(ReadFile(clean), ReadFile(reused));

  EXPECT_ANY_THROW(RunCli({"task=refit", "data=" + data, "input_model=" + model, "objective=quantile", "verbose=-1",
                           "output_model=" + dir + "cli_linear_refit.txt",
                           "output_result=" + dir + "cli_linear_refit_leaves.tsv"}));
}
