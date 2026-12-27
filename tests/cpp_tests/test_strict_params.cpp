/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>

#include <Falcata/c_api.h>
#include <Falcata/config.h>
#include <Falcata/utils/log.h>

#include <stdexcept>
#include <string>
#include <unordered_map>

using Falcata::Config;
using Falcata::Log;
using Falcata::LogLevel;

TEST(StrictParams, PermissiveDefaultAndStrictRejectionEvenAtQuietVerbosity) {
  // Default permissive mode keeps unknown parameters non-fatal.
  EXPECT_NO_THROW(Config::ValidateParameters("objective=regression oblivious_tree=true verbose=-1"));
  EXPECT_NO_THROW(Config::Str2Map("objective=regression oblivious_tree=true verbose=-1"));

  // Strict mode rejects oblivious_tree and grow_policy even at verbosity=-1 and suggests tree_growth="oblivious".
  EXPECT_EQ(FLC_ValidateParameters("objective=regression strict_params=true verbose=-1 oblivious_tree=true"), -1);
  std::string err = FLC_GetLastError();
  EXPECT_NE(err.find("oblivious_tree"), std::string::npos) << err;
  EXPECT_NE(err.find("tree_growth=\"oblivious\""), std::string::npos) << err;

  EXPECT_EQ(
      FLC_ValidateParameters(
          "objective=regression strict_parameter_validation=true verbosity=-1 grow_policy=symmetric"),
      -1);
  err = FLC_GetLastError();
  EXPECT_NE(err.find("grow_policy"), std::string::npos) << err;
  EXPECT_NE(err.find("tree_growth=\"oblivious\""), std::string::npos) << err;

  // Value-aware hint for grow_policy=lossguide mentions leaf_wise or oblivious.
  EXPECT_EQ(FLC_ValidateParameters("strict_params=true verbose=-1 grow_policy=lossguide"), -1);
  err = FLC_GetLastError();
  EXPECT_NE(err.find("leaf_wise"), std::string::npos) << err;

  // Typo suggestion for misspelling.
  EXPECT_EQ(FLC_ValidateParameters("objective=regression strict_params=true num_leavs=16 verbose=-1"), -1);
  err = FLC_GetLastError();
  EXPECT_NE(err.find("num_leavs"), std::string::npos) << err;
  EXPECT_NE(err.find("num_leaves"), std::string::npos) << err;

  // Direct Config::Str2Map and direct Config::Set with map both enforce strict_params=true.
  EXPECT_THROW(Config::Str2Map("objective=regression strict_params=true verbose=-1 grow_policy=Depthwise"),
               std::runtime_error);
  {
    Config cfg;
    std::unordered_map<std::string, std::string> raw_map = {
        {"strict_params", "true"}, {"num_leavs", "16"}, {"device_type", "cpu"}};
    EXPECT_THROW(cfg.Set(raw_map), std::runtime_error);
  }

  // Malformed tokens (=key, key=a=b, malformed strict_params=true=oops) are rejected cleanly.
  EXPECT_EQ(FLC_ValidateParameters("strict_params=true =num_leaves=7"), -1);
  EXPECT_EQ(FLC_ValidateParameters("strict_params=true=oops num_leaves=7"), -1);
  EXPECT_THROW(Config::Str2Map("strict_params=true =num_leaves=7"), std::runtime_error);

  // Raw-key C API rejects keys containing spaces, quotes, '=', or empty strings without splitting.
  {
    const char* bad_keys[] = {"num_leaves max_depth", "num_leaves=", "'num_leaves'", ""};
    EXPECT_EQ(FLC_ValidateParameterKeys(4, bad_keys, nullptr, 1), -1);
    const char* ok_keys[] = {"num_leaves", "colsample_bytree", "tree_growth"};
    EXPECT_EQ(FLC_ValidateParameterKeys(3, ok_keys, nullptr, 1), 0) << FLC_GetLastError();
    EXPECT_EQ(FLC_ValidateParameterKeys(4, bad_keys, nullptr, 0), 0);
  }

  // Canonical strict_params=false overrides alias strict_parameter_validation=true.
  EXPECT_EQ(
      FLC_ValidateParameters("strict_params=false strict_parameter_validation=true oblivious_tree=true"),
      0)
      << FLC_GetLastError();

  // Valid canonical keys and supported aliases pass cleanly; nullptr input is safe.
  EXPECT_EQ(FLC_ValidateParameters(nullptr), 0);
  EXPECT_EQ(
      FLC_ValidateParameters(
          "objective=regression strict_params=true verbose=-1 tree_growth=oblivious colsample_bytree=0.8 eta=0.1"),
      0)
      << FLC_GetLastError();

  // ValidateParameters must not mutate global log level.
  Log::ResetLogLevel(LogLevel::Info);
  EXPECT_EQ(FLC_ValidateParameters("strict_params=true verbose=-1 num_leaves=16"), 0);
  EXPECT_EQ(Log::CurrentLevel(), LogLevel::Info);

  // Invalid bool value for strict_params is rejected cleanly.
  EXPECT_EQ(FLC_ValidateParameters("strict_params=notabool num_leaves=16"), -1);
}
