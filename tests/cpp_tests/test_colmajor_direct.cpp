/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 *
 * colmajor_direct keeps one device copy of the 4-bit bin matrix, built from the Dataset's columns, and never changes
 * the model.
 *
 * cuda_plan key colmajor_direct (with colmajor_fill) builds no row-major matrix at Init. The training regime picks the
 * one copy the device holds:
 *   - compact (feature_fraction below view_mask_ff, or above it where the pair-joint construct serves the compact view,
 *     cuda_plan key view_pair_rule): the column-major store (the Dataset's 4-bit columns end to end), from which every
 *     tree fills its compact view of the sampled columns;
 *   - mask (feature_fraction at or above view_mask_ff where the pair-joint construct cannot serve the view, or every
 *     column sampled): the full view (the row-major layout, filled once from the columns a chunk at a time), read by
 *     every tree under its column masks; no store.
 * cuda_plan view_mode:compact|mask forces a regime. A compact-regime reader that needs every column (a tree that
 * samples every column, the split view of a pack-codec tree) gets the full view, filled from the store and kept while
 * trees use it. colmajor_direct:off builds the row-major matrix at Init, as before. Every model must be byte-identical
 * across all of these, and after ResetTrainingData and ResetParameter(feature_fraction), which decide the regime again.
 *
 * FALCATA_VERIFY=1 compares the store and the full view with host references and FALCATA_DEBUG=diag logs every
 * decision.
 */

#include <gtest/gtest.h>

#include <Falcata/c_api.h>

#include <filesystem>  // NOLINT(build/c++17)
#include <map>
#include <memory>
#include <regex>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "train_harness.hpp"

namespace {

#ifdef USE_CUDA

using train_harness::Booster;
using train_harness::Data;
using train_harness::Dataset;
using Params = std::map<std::string, std::string>;

struct Shape {
  int32_t rows;
  int32_t cols;
  int values;  // distinct values per column; every shape is 4-bit (at most 16 bins per column)
  Params params;
};

const Shape& ShapeOf(const std::string& name) {
  static const std::map<std::string, Shape> shapes = {
      // sampled columns over several feature partitions, odd row count (pad nibble)
      {"sampled", {30003, 700, 6, {{"feature_fraction", "0.2"}}}},
      {"ff1", {20001, 60, 9, {{"feature_fraction", "1.0"}}}},
      // columns over 1 MiB: copied to the device one by one instead of through host gather runs
      {"tall", {2100001, 8, 7, {{"feature_fraction", "0.5"}}}},
      // 600 KB columns: the mask regime's 256 MiB staging takes 447 of a partition's 500 columns per chunk
      {"chunked", {1200001, 500, 6, {{"feature_fraction", "0.9"}}}},
      // shallow trees over enough rows that the split view is large next to the other memory figures
      {"probe", {2000001, 400, 6, {{"feature_fraction", "0.1"}, {"num_leaves", "15"}, {"max_depth", "4"}}}},
      // 15 bins per column: a pair-joint table holds 225 cells per byte, so 400 columns at feature_fraction 0.9 (about
      // 180 bytes per partition) are far past its 48 KB, where 6-bin "chunked" at 0.9 (225 bytes of 37 cells) fits
      {"wide15", {100001, 400, 15, {{"feature_fraction", "0.9"}}}},
  };
  return shapes.at(name);
}

// one matrix at a time is kept: the large ones are hundreds of MiB
const Data& DataOf(const std::string& name, uint32_t seed = 0) {
  static std::pair<std::string, uint32_t> key;
  static std::unique_ptr<Data> data;
  if (data == nullptr || key != std::make_pair(name, seed)) {
    const Shape& shape = ShapeOf(name);
    data.reset();
    const bool int8 = static_cast<int64_t>(shape.rows) * shape.cols > 100000000;
    data = std::make_unique<Data>(train_harness::RandomData(shape.rows, shape.cols, shape.values, seed, int8));
    key = {name, seed};
  }
  return *data;
}

struct Setting {
  std::string shape = "sampled";
  std::string plan = "auto";
  std::string quant = "stochastic";
  Params extra = {};
};

std::string ParamString(const Setting& setting, int verbosity) {
  Params p = {{"objective", "regression"}, {"device_type", "cuda"}, {"num_leaves", "63"}, {"max_depth", "8"},
              {"min_data_in_leaf", "20"}, {"learning_rate", "0.1"}, {"max_bin", "15"}, {"seed", "3"}};
  for (const auto& kv : ShapeOf(setting.shape).params) {
    p[kv.first] = kv.second;
  }
  for (const auto& kv : setting.extra) {
    p[kv.first] = kv.second;
  }
  std::string plan = setting.plan;
  p["quant_mode"] = setting.quant;
  if (setting.quant == "none") {
    // the deterministic non-quantized kernels make the float histograms run-to-run identical; the batched level
    // flow keeps the atomic kernel for compact views, so the classic loop
    p["deterministic"] = "true";
    plan += ",hybrid:off";
  }
  p["cuda_plan"] = plan;
  p["verbosity"] = std::to_string(verbosity);
  std::string out;
  for (const auto& kv : p) {
    out += kv.first + "=" + kv.second + " ";
  }
  return out;
}

const char* const kOff = "auto,colmajor_direct:off";
// view_pair_rule:off, the threshold alone: mask at feature_fraction >= view_mask_ff (0.85)
const char* const kThresholdOnly = "auto,view_pair_rule:off";

const char* const kStore = "colmajor_direct: compact regime";
const char* const kMask = "colmajor_direct: mask regime";
const char* const kFullView = "colmajor_direct: full view filled from the ";
const char* const kReleased = "colmajor_direct: full view released";

int Count(const std::string& text, const std::string& what) {
  int count = 0;
  for (size_t at = text.find(what); at != std::string::npos; at = text.find(what, at + what.size())) {
    ++count;
  }
  return count;
}

bool Has(const std::string& text, const std::string& what) { return text.find(what) != std::string::npos; }

std::string Tail(const std::string& log) { return log.size() > 3000 ? log.substr(log.size() - 3000) : log; }

/*! \brief The pair-joint construct's diag line, from a host level or a device level. */
bool PairJoint(const std::string& log) {
  static const std::regex line("quantized construct: pair_hist(?: \\(device levels\\))? kernel");
  return std::regex_search(log, line);
}

std::string TrainPlain(const Setting& setting, int rounds = 8) {
  return train_harness::Train(DataOf(setting.shape), ParamString(setting, -1), rounds);
}

struct Logged {
  std::string log;
  std::string model;
};

/*!
 * \brief Trains under FALCATA_DEBUG=`debug` and returns the log with the model. `steps` are run one after the other:
 * "" trains `rounds` iterations, "reset" moves to a second Dataset (other rows, same bin mappers) and trains one
 * iteration, a number resets feature_fraction to it and trains `rounds` iterations.
 */
Logged TrainLogged(const Setting& setting, const std::vector<std::string>& steps = {""}, int rounds = 3,
                   const char* debug = "diag", bool verify = false) {
  const train_harness::ScopedSwitch debug_switch("FALCATA_DEBUG", debug);
  const train_harness::ScopedSwitch verify_switch("FALCATA_VERIFY", verify ? "1" : "0");
  train_harness::LogCapture capture;
  const std::string params = ParamString(setting, 1);
  Logged out;
  const Dataset train(DataOf(setting.shape), params);
  std::unique_ptr<Dataset> other;
  {
    Booster booster(train, params);
    for (const std::string& step : steps) {
      if (step == "reset") {
        other = std::make_unique<Dataset>(DataOf(setting.shape, 1), params, &train);
        capture.Mark("STEP reset");
        booster.ResetTrainingData(*other);
        booster.Update(1);
        continue;
      }
      if (!step.empty()) {
        capture.Mark("STEP " + step);
        booster.ResetParameter("feature_fraction=" + step);
      }
      booster.Update(rounds);
    }
    out.model = booster.Model();
  }
  out.log = capture.text();
  return out;
}

std::string ModelOff(Setting setting, const std::vector<std::string>& steps = {""}) {
  setting.plan = kOff;
  return TrainLogged(setting, steps).model;
}

class ColmajorDirectBitIdentical : public testing::TestWithParam<std::tuple<std::string, std::string>> {};

TEST_P(ColmajorDirectBitIdentical, ToTheRowMajorMatrix) {
  const auto& [shape, quant] = GetParam();
  const std::string model = TrainPlain({shape, "auto", quant});
  ASSERT_FALSE(model.empty());
  EXPECT_EQ(model, TrainPlain({shape, kOff, quant}));
}

INSTANTIATE_TEST_SUITE_P(
    Shapes, ColmajorDirectBitIdentical,
    testing::Values(std::make_tuple("sampled", "stochastic"), std::make_tuple("sampled", "fixedpoint"),
                    std::make_tuple("sampled", "none"), std::make_tuple("ff1", "stochastic"),
                    std::make_tuple("ff1", "none"), std::make_tuple("tall", "stochastic"),
                    std::make_tuple("chunked", "stochastic")));

class ColmajorViewRegimes : public testing::TestWithParam<std::tuple<const char*, const char*>> {};

// Quantized: compact and mask train the same model at every feature_fraction, and the same as the row-major matrix.
// Non-quantized: auto (compact unless every tree samples every column) trains the row-major matrix's model; forced
// mask is only the same where every column is sampled (float sums follow the kernels' row grouping).
TEST_P(ColmajorViewRegimes, AreBitIdentical) {
  const std::string fraction = std::get<0>(GetParam());
  const std::string quant = std::get<1>(GetParam());
  std::vector<std::string> plans = {"auto", kOff};
  if (quant != "none" || fraction == "1.0") {
    plans.push_back("auto,view_mode:compact");
    plans.push_back("auto,view_mode:mask");
  }
  std::string first;
  for (const std::string& plan : plans) {
    const std::string model = TrainPlain({"sampled", plan, quant, {{"feature_fraction", fraction}}});
    ASSERT_FALSE(model.empty()) << plan;
    if (first.empty()) {
      first = model;
    }
    EXPECT_EQ(model, first) << plan;
  }
}

INSTANTIATE_TEST_SUITE_P(Fractions, ColmajorViewRegimes,
                         testing::Combine(testing::Values("0.1", "0.5", "0.99", "1.0"),
                                          testing::Values("stochastic", "none")));

// The pack-codec fill reads the store (base c * pad, stride 1); the split readers cannot read codec words and take
// the full view instead.
TEST(ColmajorDirect, PackCodecIsBitIdentical) {
  const std::string model = TrainPlain({"sampled", "auto,pack_bit3:on"});
  ASSERT_FALSE(model.empty());
  EXPECT_EQ(model, TrainPlain({"sampled", "auto,pack_bit3:on,colmajor_direct:off"}));
}

// Each booster decides its own regime on the same Dataset: compact, then mask at feature_fraction 0.95.
TEST(ColmajorDirect, TwoBoostersOnOneDataset) {
  for (const std::string quant : {"stochastic", "none"}) {
    std::map<std::string, std::pair<std::string, std::string>> models;
    for (const std::string plan : {"auto", kOff}) {
      const Setting setting{"sampled", plan, quant};
      Setting more = setting;
      more.extra["feature_fraction"] = "0.95";
      const Dataset train(DataOf("sampled"), ParamString(setting, -1));
      for (const Setting* s : {&setting, static_cast<const Setting*>(&more)}) {
        Booster booster(train, ParamString(*s, -1));
        booster.Update(6);
        (s == &setting ? models[plan].first : models[plan].second) = booster.Model();
      }
    }
    EXPECT_EQ(models["auto"], models[kOff]) << quant;
    EXPECT_NE(models["auto"].first, models["auto"].second) << quant;
  }
}

// After ResetTrainingData the view is rebuilt from the new Dataset; colmajor_fill:off (no store at all) is the
// reference every arm must reproduce.
TEST(ColmajorDirect, ResetTrainingDataMatchesNoStore) {
  for (const std::string quant : {"stochastic", "none"}) {
    const auto train = [&](const std::string& plan) {
      const Setting setting{"sampled", plan, quant};
      const std::string params = ParamString(setting, -1);
      const Dataset first(DataOf("sampled"), params);
      const Dataset second(DataOf("sampled", 1), params, &first);
      Booster booster(first, params);
      booster.Update(5);
      booster.ResetTrainingData(second);
      booster.Update(5);
      return booster.Model();
    };
    const std::string reference = train("auto,colmajor_fill:off");
    ASSERT_FALSE(reference.empty()) << quant;
    std::vector<std::string> plans = {"auto", kOff};
    if (quant != "none") {
      plans.push_back("auto,view_mode:mask");
    }
    for (const std::string& plan : plans) {
      EXPECT_EQ(train(plan), reference) << quant << " " << plan;
    }
  }
}

// Low feature_fraction: the store is uploaded from the columns, equals the host reference, and no full view or
// row-major matrix is ever built.
TEST(ColmajorDirect, CompactRegimeStoreMatchesTheColumns) {
  for (const std::string shape : {"sampled", "tall"}) {
    SCOPED_TRACE(shape);
    const Logged run = TrainLogged({shape}, {""}, 3, "diag", true);
    EXPECT_EQ(Count(run.log, kStore), 1) << Tail(run.log);
    EXPECT_TRUE(Has(run.log, "column-major store built from the Dataset's columns")) << Tail(run.log);
    EXPECT_TRUE(Has(run.log, "FALCATA_VERIFY: column-major 4-bit store matches the Dataset's columns"))
        << Tail(run.log);
    EXPECT_FALSE(Has(run.log, kFullView)) << Tail(run.log);
    EXPECT_FALSE(Has(run.log, kMask)) << Tail(run.log);
    EXPECT_EQ(run.model, ModelOff({shape}));
  }
}

// Every column sampled, or a high feature_fraction the pair-joint construct cannot serve (wide15; chunked under the
// threshold alone): the full view is filled once from the columns (several staging chunks on the wide shape),
// byte-exact, and the store is never on the device.
TEST(ColmajorDirect, MaskRegimeHoldsNoStore) {
  for (const auto& [shape, plan] : {std::make_pair("ff1", "auto"), std::make_pair("chunked", kThresholdOnly),
                                    std::make_pair("wide15", "auto")}) {
    SCOPED_TRACE(shape);
    const Logged run = TrainLogged({shape, plan}, {""}, 3, "diag", true);
    EXPECT_EQ(Count(run.log, kMask), 1) << Tail(run.log);
    EXPECT_TRUE(Has(run.log, "no column-major store on the device")) << Tail(run.log);
    EXPECT_TRUE(Has(run.log, "the full view filled from the Dataset's columns matches the host-packed 4-bit row data"))
        << Tail(run.log);
    EXPECT_FALSE(Has(run.log, kStore)) << Tail(run.log);
    EXPECT_FALSE(Has(run.log, kFullView)) << Tail(run.log);
    EXPECT_EQ(run.model, ModelOff({shape}));
  }
}

// ResetParameter(feature_fraction) moves the matrix to the other regime: compact -> mask releases the store,
// mask -> compact releases the full view; the model matches colmajor_direct:off throughout.
TEST(ColmajorDirect, RegimeFollowsFeatureFractionChanges) {
  const std::vector<std::string> steps = {"", "0.95", "0.2"};
  const Logged run = TrainLogged({"sampled", kThresholdOnly}, steps);
  std::vector<std::string> lines;
  size_t at = 0;
  for (size_t end = run.log.find('\n'); end != std::string::npos; end = run.log.find('\n', at)) {
    const std::string line = run.log.substr(at, end - at);
    if (Has(line, "regime (") || line.rfind("STEP", 0) == 0) {
      lines.push_back(line);
    }
    at = end + 1;
  }
  ASSERT_EQ(lines.size(), 5u) << Tail(run.log);
  EXPECT_TRUE(Has(lines[0], kStore)) << lines[0];
  EXPECT_EQ(lines[1], "STEP 0.95");
  EXPECT_TRUE(Has(lines[2], kMask)) << lines[2];
  EXPECT_TRUE(Has(lines[2], "column-major store released")) << lines[2];
  EXPECT_EQ(lines[3], "STEP 0.2");
  EXPECT_TRUE(Has(lines[4], kStore)) << lines[4];
  EXPECT_TRUE(Has(lines[4], "full view released")) << lines[4];
  EXPECT_EQ(run.model, ModelOff({"sampled"}, steps));
}

class ColmajorViewPairRule : public testing::TestWithParam<std::tuple<const char*, const char*, const char*>> {};

// cuda_plan key view_pair_rule (default on): at or above view_mask_ff (0.85) auto keeps the compact regime where the
// pair-joint construct serves the compact view (6-bin chunked at 0.9) and takes mask where it cannot (15-bin wide15
// at 0.9). Below the threshold, from 0.5, columns wider than 8 bins that the construct cannot serve take mask too
// (wide15 at 0.8), narrower ones stay compact (chunked at 0.8), and below 0.5 compact (wide15 at 0.3). Under
// view_pair_rule:off the threshold alone decides. Every arm trains the colmajor_direct:off model.
TEST_P(ColmajorViewPairRule, PicksTheRegime) {
  const std::string shape = std::get<0>(GetParam());
  const std::string fraction = std::get<1>(GetParam());
  const std::string regime = std::get<2>(GetParam());
  const Params extra = {{"feature_fraction", fraction}};
  const Logged run = TrainLogged({shape, "auto", "stochastic", extra});
  EXPECT_EQ(Count(run.log, regime), 1) << Tail(run.log);
  EXPECT_EQ(Count(run.log, kStore) + Count(run.log, kMask), 1) << Tail(run.log);
  if (std::stod(fraction) >= 0.85) {
    // the prediction is the construct's own choice: served runs the pair-joint kernel, not served never does
    const bool served = Has(run.log, "): served") && !Has(run.log, "): not served");
    EXPECT_EQ(served, regime == kStore) << Tail(run.log);
    EXPECT_EQ(PairJoint(run.log), regime == kStore) << Tail(run.log);
  }
  const Logged threshold = TrainLogged({shape, kThresholdOnly, "stochastic", extra});
  EXPECT_EQ(Count(threshold.log, std::stod(fraction) >= 0.85 ? kMask : kStore), 1) << Tail(threshold.log);
  const std::string off = ModelOff({shape, "auto", "stochastic", extra});
  EXPECT_EQ(run.model, off);
  EXPECT_EQ(threshold.model, off);
}

INSTANTIATE_TEST_SUITE_P(Widths, ColmajorViewPairRule,
                         testing::Values(std::make_tuple("chunked", "0.9", kStore),
                                         std::make_tuple("chunked", "0.8", kStore),
                                         std::make_tuple("wide15", "0.9", kMask),
                                         std::make_tuple("wide15", "0.8", kMask),
                                         std::make_tuple("wide15", "0.3", kStore)));

// The pair-joint construct never reads a pack-codec view (pack_bit3 takes chunked's 6-bin columns): there the rule
// must not keep the compact regime, so chunked at 0.9 takes mask (as the threshold alone did).
TEST(ColmajorDirect, ViewPairRuleDeclinesOnThePackCodec) {
  const Logged run = TrainLogged({"chunked", "auto,pack_bit3:on"});
  EXPECT_EQ(Count(run.log, kMask), 1) << Tail(run.log);
  EXPECT_FALSE(Has(run.log, kStore)) << Tail(run.log);
  EXPECT_FALSE(PairJoint(run.log)) << Tail(run.log);
  EXPECT_EQ(run.model, TrainLogged({"chunked", "auto,colmajor_direct:off,pack_bit3:on"}).model);
}

// The runtime tuner (and its view probe) was removed on 2026-10-15: old plan strings with tuner / view_probe_lo /
// view_probe_hi log a warning and train the default plan's model, 300+ rounds write no wisdom file under $HOME, and
// the regime is the static rule's (no probe, no switch).
TEST(ColmajorDirect, RemovedTunerKeysAreIgnoredAndNothingIsCached) {
  const auto home = std::filesystem::temp_directory_path() / "falcata-test-no-wisdom-file";
  std::filesystem::remove_all(home);
  std::filesystem::create_directories(home);
  const Setting defaults{"probe", "auto", "stochastic", {{"feature_fraction", "0.9"}}};
  Setting old = defaults;
  old.plan = "auto,tuner:on,view_probe_lo:0,view_probe_hi:1";
  Logged run;
  std::string model;
  {
    const train_harness::ScopedSwitch home_switch("HOME", home.string().c_str());
    run = TrainLogged(old, {""}, 300);
    model = TrainLogged(defaults, {""}, 300).model;
  }
  for (const std::string key : {"tuner", "view_probe_lo", "view_probe_hi"}) {
    EXPECT_TRUE(Has(run.log, "cuda_plan key " + key + " was removed (2026-10-15): ignored")) << Tail(run.log);
  }
  EXPECT_FALSE(Has(run.log, "tuner probe")) << Tail(run.log);
  EXPECT_EQ(Count(run.log, kStore) + Count(run.log, kMask), 1) << Tail(run.log);
  EXPECT_FALSE(std::filesystem::exists(home / ".cache" / "falcata"));
  EXPECT_EQ(run.model, model);
  std::filesystem::remove_all(home);
}

// update(train_set) replaces the row data: the regime is decided again and its view built from the new Dataset's
// columns.
TEST(ColmajorDirect, RegimeIsDecidedAgainOnANewTrainingSet) {
  const std::vector<std::string> steps = {"", "reset", ""};
  const std::string off = ModelOff({"sampled"}, steps);
  for (const std::string plan : {"auto", "auto,view_mode:mask"}) {
    SCOPED_TRACE(plan);
    const Logged run = TrainLogged({"sampled", plan}, steps);
    const std::string kind = plan == "auto" ? kStore : kMask;
    const size_t reset = run.log.find("STEP reset");
    ASSERT_NE(reset, std::string::npos);
    EXPECT_EQ(Count(run.log.substr(0, reset), "regime ("), 1) << Tail(run.log);
    EXPECT_EQ(Count(run.log.substr(reset), "regime ("), 1) << Tail(run.log);
    EXPECT_EQ(Count(run.log.substr(0, reset), kind), 1) << Tail(run.log);
    EXPECT_EQ(Count(run.log.substr(reset), kind), 1) << Tail(run.log);
    EXPECT_EQ(run.model, off);
  }
}

// Forced compact: the full view lives while consecutive trees sample every column, is released on the first sampled
// tree, and filled again when the trees go back to every column.
TEST(ColmajorDirect, CompactRegimeKeepsAndReleasesTheFullView) {
  // 0.999 rounds to every column; a reset to exactly 1.0 would keep the previous tree's sample (ColSampler::SetConfig
  // stops resampling at 1.0 without restoring the mask)
  const std::vector<std::string> steps = {"", "0.3", "0.999"};
  const Logged run = TrainLogged({"ff1", "auto,view_mode:compact"}, steps);
  EXPECT_EQ(Count(run.log, std::string(kFullView) + "column-major store for a tree without a compact view"), 2)
      << Tail(run.log);
  EXPECT_EQ(Count(run.log, kReleased), 1) << Tail(run.log);
  EXPECT_EQ(run.model, ModelOff({"ff1"}, steps));
}

// Codec trees: when the original per-column view is absent (orig_split_view:off), the fill reads the store and the
// split view builder takes the full view once and keeps it; with orig_split_view:on the original columns serve splits
// directly with no full view.
TEST(ColmajorDirect, PackCodecSplitViewTakesTheFullViewOnce) {
  const std::string split_view =
      std::string(kFullView) + "column-major store for a split view the compact matrix cannot serve";
  const std::vector<std::string> steps = {"", ""};
  const std::string plan = "auto,pack_bit3:on,orig_split_view:off";
  const Logged run = TrainLogged({"sampled", plan}, steps, 3, "diag", true);
  EXPECT_EQ(Count(run.log, split_view), 1) << Tail(run.log);
  EXPECT_FALSE(Has(run.log, kReleased)) << Tail(run.log);
  EXPECT_EQ(run.model, TrainLogged({"sampled", plan + ",colmajor_direct:off"}, steps).model);
  const Logged original = TrainLogged({"sampled", "auto,pack_bit3:on,orig_split_view:on"}, steps, 3, "diag", true);
  EXPECT_EQ(Count(original.log, split_view), 0) << Tail(original.log);
  EXPECT_EQ(original.model, run.model);
}

// With too little free device memory for the store, the compact view and the reserve (FALCATA_DEBUG=vramfree caps the
// figure the check sees), feature_fraction 0.2 trains in the mask regime, with a diag line saying why.
TEST(ColmajorDirect, CompactRegimeThatDoesNotFitFallsBackToMask) {
  const Logged run = TrainLogged({"sampled"}, {""}, 3, "diag,vramfree=1");
  EXPECT_TRUE(Has(run.log, "colmajor_direct: the compact regime does not fit (store ")) << Tail(run.log);
  EXPECT_TRUE(Has(run.log, "colmajor_direct: mask regime (the compact regime does not fit;")) << Tail(run.log);
  EXPECT_FALSE(Has(run.log, kStore)) << Tail(run.log);
  EXPECT_EQ(run.model, ModelOff({"sampled"}));
}

struct Need {
  int64_t store = -1;
  int64_t view = -1;
  int64_t split_view = -1;
  int64_t reserve = -1;
};

Need NeedOf(const std::string& log) {
  static const std::regex line(
      "the compact regime needs store (\\d+) \\+ compact view (\\d+) \\+ split view (\\d+) \\+ reserve (\\d+) MiB, "
      "(\\d+) MiB");
  std::smatch match;
  Need need;
  if (std::regex_search(log, match, line)) {
    need = {std::stoll(match[1]), std::stoll(match[2]), std::stoll(match[3]), std::stoll(match[4])};
  } else {
    ADD_FAILURE() << "no memory need line: " << Tail(log);
  }
  return need;
}

// Where the split kernels cannot read the packed compact matrix in place (orig_split_view:off, split_packed_read:off)
// they get the one-byte view of the sampled columns, which the compact regime's memory check counts: with free memory
// capped between the need without it and the need with it, mask; uncapped, compact. With orig_split_view:on,
// split_view is 0.
TEST(ColmajorDirect, MemoryCheckCountsTheOneByteSplitView) {
  const Params extra = {{"feature_fraction", "0.2"}};
  const std::string plan = "auto,orig_split_view:off,split_packed_read:off";
  const Logged run = TrainLogged({"probe", plan, "stochastic", extra});
  const Need need = NeedOf(run.log);
  EXPECT_GT(need.split_view, 100) << Tail(run.log);  // 80 sampled columns x 2M rows
  EXPECT_EQ(Count(run.log, kStore), 1) << Tail(run.log);
  const std::string cap =
      "diag,vramfree=" + std::to_string(need.store + need.view + need.reserve + need.split_view / 2);
  const Logged capped = TrainLogged({"probe", plan, "stochastic", extra}, {""}, 3, cap.c_str());
  EXPECT_TRUE(Has(capped.log, "colmajor_direct: mask regime (the compact regime does not fit;")) << Tail(capped.log);
  const std::string off =
      TrainLogged({"probe", std::string(kOff) + ",orig_split_view:off,split_packed_read:off", "stochastic", extra})
          .model;
  EXPECT_EQ(run.model, off);
  EXPECT_EQ(capped.model, off);
  const Logged original = TrainLogged({"probe", "auto,orig_split_view:on,split_packed_read:off", "stochastic", extra});
  EXPECT_EQ(NeedOf(original.log).split_view, 0) << Tail(original.log);
  EXPECT_EQ(original.model, run.model);
}

// Per-node sampling keeps the per-split loop only with the shared-stream masks (cuda_plan key level_bynode_masks off;
// on, the level flows take the per-node masks); CEGB always keeps it.
struct OutsideHybrid {
  const char* name;
  Params params;
  const char* plan_extra;
};

class ColmajorOutsideTheHybridFlow : public testing::TestWithParam<OutsideHybrid> {
 protected:
  Setting Make(const std::string& plan, const std::string& quant) const {
    Setting setting{"probe", plan + GetParam().plan_extra, quant, {{"feature_fraction", "0.2"}}};
    for (const auto& kv : GetParam().params) {
      setting.extra[kv.first] = kv.second;
    }
    return setting;
  }
};

// Non-quantized training without the hybrid flow counts the one-byte view when orig_split_view is off (and 0 MiB with
// orig_split_view:on), and never trades the compact regime for mask on memory: the mask kernels would sum the floats
// in another order.
TEST_P(ColmajorOutsideTheHybridFlow, NonQuantizedKeepsTheCompactRegime) {
  const Logged run = TrainLogged(Make("auto", "none"), {""}, 3, "diag,vramfree=1");
  EXPECT_EQ(NeedOf(run.log).split_view, 0) << Tail(run.log);
  EXPECT_EQ(Count(run.log, kStore), 1) << Tail(run.log);
  EXPECT_FALSE(Has(run.log, kMask)) << Tail(run.log);
  const Logged off_view = TrainLogged(Make("auto,orig_split_view:off", "none"), {""}, 3, "diag,vramfree=1");
  EXPECT_GT(NeedOf(off_view.log).split_view, 100) << Tail(off_view.log);
  EXPECT_FALSE(Has(off_view.log, kMask)) << Tail(off_view.log);
  const std::string off = TrainLogged(Make(kOff, "none")).model;
  EXPECT_EQ(run.model, off);
  EXPECT_EQ(off_view.model, off);
}

// Quantized training outside the hybrid flow builds every histogram with the per-leaf construct, which reads the whole
// matrix: the mask regime is taken at any feature_fraction (it crashed reading a full view that the compact regime had
// not built). Forced compact still trains, filling the full view on first use.
TEST_P(ColmajorOutsideTheHybridFlow, QuantizedTakesTheMaskRegime) {
  const Logged run = TrainLogged(Make("auto", "stochastic"));
  EXPECT_TRUE(Has(run.log, "colmajor_direct: mask regime (the per-leaf quantized construct reads every column;"))
      << Tail(run.log);
  const Logged forced = TrainLogged(Make("auto,view_mode:compact", "stochastic"));
  EXPECT_TRUE(Has(forced.log, "full view filled from the column-major store for the per-leaf quantized construct"))
      << Tail(forced.log);
  const std::string off = TrainLogged(Make(kOff, "stochastic")).model;
  EXPECT_EQ(run.model, off);
  EXPECT_EQ(forced.model, off);
}

const OutsideHybrid kBynode = {"bynode", {{"feature_fraction_bynode", "0.8"}}, ",level_bynode_masks:off"};
const OutsideHybrid kCegb = {"cegb", {{"cegb_penalty_split", "0.001"}}, ""};

std::string FlowName(const testing::TestParamInfo<OutsideHybrid>& info) { return info.param.name; }

INSTANTIATE_TEST_SUITE_P(Flows, ColmajorOutsideTheHybridFlow, testing::Values(kBynode, kCegb), FlowName);

// With the hybrid flow the split kernels read the packed compact matrix in place: no one-byte view is counted.
TEST(ColmajorDirect, MemoryCheckLeavesOutTheSplitViewUnderThePackedRead) {
  const Logged run = TrainLogged({"probe", "auto", "stochastic", {{"feature_fraction", "0.2"}}});
  EXPECT_EQ(NeedOf(run.log).split_view, 0) << Tail(run.log);
}

#else

// the checks above train on the card; a build without CUDA reports them as skipped instead of leaving them out
TEST(ColmajorDirect, DeviceChecks) { GTEST_SKIP() << "requires a CUDA build (USE_CUDA)"; }

#endif  // USE_CUDA

// view_mode takes auto|compact|mask, view_mask_ff a number and view_pair_rule on|off; anything else is refused (the
// plan is resolved at Dataset construction too, so this needs no GPU).
TEST(ColmajorDirect, ViewModePlanKeysRefuseBadValues) {
  const train_harness::Data data = train_harness::RandomData(2000, 8, 9, 0);
  for (const std::string bad :
       {"view_mode:sometimes", "view_mask_ff:high", "view_mask_ff:-1", "view_pair_rule:sometimes"}) {
    const std::string params = "device_type=cpu verbosity=-1 cuda_plan=auto," + bad;
    DatasetHandle dataset = nullptr;
    EXPECT_NE(FLC_DatasetCreateFromMat(data.x.data(), C_API_DTYPE_FLOAT32, data.rows, data.cols, 1, params.c_str(),
                                       nullptr, &dataset), 0) << bad;
    EXPECT_NE(std::string(FLC_GetLastError()).find("cuda_plan: bad value"), std::string::npos)
        << bad << ": " << FLC_GetLastError();
    if (dataset != nullptr) {
      EXPECT_EQ(FLC_DatasetFree(dataset), 0) << FLC_GetLastError();
    }
  }
}

}  // namespace
