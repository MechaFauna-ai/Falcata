/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <gtest/gtest.h>
#include <Falcata/c_api.h>

#include <cmath>
#include <cstdint>
#include <filesystem>  // NOLINT(build/c++17)
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "../../src/fpga/fpga_ir.hpp"

namespace {

using Falcata::FpgaExport::BitsToFloat;
using Falcata::FpgaExport::FloatBitsToOrderKey;
using Falcata::FpgaExport::FloatThresholdBelow;
using Falcata::FpgaExport::FloatToBits;
using Falcata::FpgaExport::IsFloatBitsNaN;
using Falcata::FpgaExport::ParseFpgaExportOptions;
using Falcata::FpgaExport::SignedBitsNeeded;

TEST(FpgaExport, FloatOrderKeyExactIEEE754) {
  const std::vector<float> vals = {
      -std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::max(),
      -1000.5f,
      -1.0f,
      -1e-35f,
      -std::numeric_limits<float>::denorm_min(),
      -0.0f,
      +0.0f,
      +std::numeric_limits<float>::denorm_min(),
      +1e-35f,
      +1.0f,
      +1000.5f,
      +std::numeric_limits<float>::max(),
      +std::numeric_limits<float>::infinity(),
  };

  for (float x : vals) {
    for (float t_raw : vals) {
      // Threshold -0.0f normalized to +0.0f per contract.
      const float t = FloatThresholdBelow(static_cast<double>(t_raw));
      const bool expected = (x <= t_raw);
      const bool got = (FloatBitsToOrderKey(FloatToBits(x)) <= FloatBitsToOrderKey(FloatToBits(t)));
      EXPECT_EQ(got, expected) << "x=" << x << " t=" << t_raw;
    }
  }

  EXPECT_TRUE(IsFloatBitsNaN(FloatToBits(std::numeric_limits<float>::quiet_NaN())));
  EXPECT_TRUE(IsFloatBitsNaN(FloatToBits(-std::numeric_limits<float>::quiet_NaN())));
  EXPECT_FALSE(IsFloatBitsNaN(FloatToBits(std::numeric_limits<float>::infinity())));
  EXPECT_FALSE(IsFloatBitsNaN(FloatToBits(-std::numeric_limits<float>::infinity())));
  EXPECT_FALSE(IsFloatBitsNaN(FloatToBits(0.0f)));
}

TEST(FpgaExport, FloatThresholdBelowExact) {
  // Double slightly below 1.0f must round down to nextafter(1.0f, -inf).
  const double d_below = 1.0 - 1e-12;
  const float t = FloatThresholdBelow(d_below);
  EXPECT_LT(t, 1.0f);
  EXPECT_LE(static_cast<double>(t), d_below);
  EXPECT_GT(static_cast<double>(std::nextafter(t, std::numeric_limits<float>::infinity())), d_below);

  // Double slightly above 1.0f must map to 1.0f.
  const double d_above = 1.0 + 1e-12;
  EXPECT_EQ(FloatThresholdBelow(d_above), 1.0f);

  // Negative zero threshold normalizes to +0.0f.
  EXPECT_EQ(FloatToBits(FloatThresholdBelow(-0.0)), 0x00000000u);
}

TEST(FpgaExport, SignedBitsNeededExactBounds) {
  EXPECT_EQ(SignedBitsNeeded(0, 0), 2);
  EXPECT_EQ(SignedBitsNeeded(-2, 1), 2);
  EXPECT_EQ(SignedBitsNeeded(-2, 2), 3);
  EXPECT_EQ(SignedBitsNeeded(-4, 3), 3);
  EXPECT_EQ(SignedBitsNeeded(-128, 127), 8);
  EXPECT_EQ(SignedBitsNeeded(-129, 127), 9);
  EXPECT_EQ(SignedBitsNeeded(-128, 128), 9);
}

TEST(FpgaExport, CAbiExportAndRefusal) {
  std::ostringstream oss;
  oss << std::setprecision(17)
      << "tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\nlabel_index=0\n"
      << "max_feature_idx=1\nobjective=regression\nfeature_names=f0 f1\nfeature_infos=none none\n\n"
      << "Tree=0\nnum_leaves=2\nnum_cat=0\nsplit_feature=0\nsplit_gain=1\n"
      << "threshold=0.5\ndecision_type=2\nleft_child=-1\nright_child=-2\n"
      << "leaf_value=-1.25 2.5\nleaf_weight=1 1\nleaf_count=1 1\n"
      << "internal_value=0\ninternal_weight=2\ninternal_count=2\nshrinkage=1\n\nend of trees\n";
  const std::string model_str = oss.str();

  BoosterHandle booster = nullptr;
  int n_iter = 0;
  ASSERT_EQ(FLC_BoosterLoadModelFromString(model_str.c_str(), &n_iter, &booster), 0);
  ASSERT_NE(booster, nullptr);

  const auto tmp_dir =
      std::filesystem::temp_directory_path() /
      ("falcata_cpp_fpga_test_" + std::to_string(reinterpret_cast<uintptr_t>(booster)));
  struct CleanupGuard {
    std::filesystem::path dir;
    ~CleanupGuard() {
      std::error_code ec;
      std::filesystem::remove_all(dir, ec);
    }
  } guard{tmp_dir};
  const std::string tmp_str = tmp_dir.string();

  EXPECT_EQ(falcata_export_fpga(booster, "{\"frac_bits\":16,\"clock_ns\":4.0}", tmp_str.c_str()), 0);
  EXPECT_TRUE(std::filesystem::is_regular_file(tmp_dir / "rtl/falcata_model.v"));
  EXPECT_TRUE(std::filesystem::is_regular_file(tmp_dir / "ref/falcata_model_ref.h"));
  EXPECT_TRUE(std::filesystem::is_regular_file(tmp_dir / "report.json"));

  // Unsupported reload, negative start_iteration, unknown key, and script-injection target must fail cleanly.
  EXPECT_EQ(falcata_export_fpga(booster, "{\"reload\":\"processor\"}", tmp_str.c_str()), -1);
  EXPECT_EQ(falcata_export_fpga(booster, "{\"start_iteration\":-1}", tmp_str.c_str()), -1);
  EXPECT_EQ(falcata_export_fpga(booster, "{\"frac_bit\":16}", tmp_str.c_str()), -1);
  EXPECT_EQ(falcata_export_fpga(booster, "{\"target\":\"xc7a100t]; exec id\"}", tmp_str.c_str()), -1);
  EXPECT_EQ(falcata_export_fpga(booster, "{\"tolerance\":1e-18}", tmp_str.c_str()), -1);

  FLC_BoosterFree(booster);
}

}  // namespace
