/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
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

void WriteCsv(const std::string& path, double scale) {
  std::ofstream out(path);
  for (int i = 0; i < 300; ++i) {
    out << scale * ((i * 7) % 5 - 2) << "," << ((i * 7) % 5) / 5.0 << "," << ((i * 341) % 97) / 97.0 << "\n";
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

void ExpectError(const std::vector<std::string>& args, const std::string& reason) {
  try {
    RunCli(args);
    FAIL() << "Expected an error with: " << reason;
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string(e.what()).find(reason), std::string::npos) << e.what();
  }
}

std::string ReadFile(const std::string& path) {
  std::ifstream in(path);
  std::stringstream text;
  text << in.rdbuf();
  return text.str();
}

std::string Thresholds(const std::string& model) {
  const std::string key = "thresholds:";
  const size_t begin = model.find(key);
  return begin == std::string::npos ? "" : model.substr(begin, model.find(' ', begin) - begin);
}

}  // namespace

TEST(CliOrdinalCDF, ContinuationKeepsTheThresholdsOfTheModel) {
  const std::string dir = ::testing::TempDir();
  const std::string data = dir + "cli_ordinal.csv";
  const std::string other_data = dir + "cli_ordinal_other.csv";
  const std::string out = "output_model=" + dir + "cli_ordinal_out.txt";
  WriteCsv(data, 0.5);
  WriteCsv(other_data, 0.75);  // on its own it would get other thresholds
  for (const std::string mode : {"scalar", "vector_leaf"}) {
    const std::string model = dir + "cli_ordinal_" + mode + ".txt";
    const std::vector<std::string> common = {"objective=ordinal_cdf", "device_type=cpu", "num_iterations=2",
                                             "min_data_in_leaf=2", "verbose=-1"};
    const auto with = [&common](std::vector<std::string> args) {
      args.insert(args.begin(), common.begin(), common.end());
      return args;
    };
    RunCli(with({"task=train", "data=" + data, "tree_mode=" + mode, "output_model=" + model}));
    const std::string thresholds = Thresholds(ReadFile(model));
    ASSERT_EQ(thresholds, "thresholds:-0.75,-0.25,0.25,0.75");
    RunCli(with({"task=train", "data=" + other_data, "tree_mode=" + mode, "input_model=" + model, out}));
    EXPECT_EQ(Thresholds(ReadFile(dir + "cli_ordinal_out.txt")), thresholds);

    if (mode == std::string("scalar")) {  // vector-leaf models cannot be refitted
      const auto bin_means = [](const std::string& text) {
        const size_t begin = text.find("bin_means:");
        return begin == std::string::npos ? "" : text.substr(begin, text.find('\n', begin) - begin);
      };
      for (const std::string decay : {"1", "0"}) {
        RunCli(with({"task=refit", "data=" + other_data, "input_model=" + model, out, "refit_decay_rate=" + decay,
                     "output_result=" + dir + "cli_ordinal_leaves.txt"}));
        const std::string refitted = ReadFile(dir + "cli_ordinal_out.txt");
        EXPECT_EQ(Thresholds(refitted), thresholds);
        ASSERT_NE(bin_means(refitted), "");
        EXPECT_EQ(bin_means(refitted) == bin_means(ReadFile(model)), decay == "1");
      }
    }

    ExpectError(with({"task=train", "data=" + data, "input_model=" + model, out,
                      std::string("tree_mode=") + (mode == "scalar" ? "vector_leaf" : "scalar")}), "tree_mode");
    ExpectError(with({"task=train", "data=" + data, "tree_mode=" + mode, "input_model=" + model, out,
                      "ordinal_thresholds=-1,1"}), "ordinal_thresholds");
    ExpectError({"task=train", "data=" + data, "input_model=" + model, out, "objective=regression",
                 "device_type=cpu", "verbose=-1"}, "objective");

    // the same trees without a stored objective, as a custom objective leaves them
    std::string text = ReadFile(model);
    const size_t begin = text.find("objective=ordinal_cdf");
    ASSERT_NE(begin, std::string::npos);
    text.erase(begin, text.find('\n', begin) + 1 - begin);
    const std::string raw_model = dir + "cli_ordinal_raw.txt";
    std::ofstream(raw_model) << text;
    ExpectError(with({"task=train", "data=" + data, "tree_mode=" + mode, "input_model=" + raw_model, out}),
                "without a stored objective");
  }
}
