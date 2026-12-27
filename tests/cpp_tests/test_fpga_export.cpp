/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <gtest/gtest.h>
#include <Falcata/c_api.h>
#include <Falcata/utils/json11.h>

#include <clocale>
#include <cmath>
#include <cstdint>
#include <filesystem>  // NOLINT(build/c++17)
#include <fstream>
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

TEST(FpgaExport, ManifestPreservesUserFilesAndPrunesStaleExports) {
  const std::string model_2t =
      "tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\nlabel_index=0\n"
      "max_feature_idx=0\nobjective=regression\nfeature_names=f0\nfeature_infos=none\n\n"
      "Tree=0\nnum_leaves=2\nnum_cat=0\nsplit_feature=0\nsplit_gain=1\n"
      "threshold=0.5\ndecision_type=2\nleft_child=-1\nright_child=-2\n"
      "leaf_value=-1.0 1.0\nleaf_weight=1 1\nleaf_count=1 1\n"
      "internal_value=0\ninternal_weight=2\ninternal_count=2\nshrinkage=1\n\n"
      "Tree=1\nnum_leaves=2\nnum_cat=0\nsplit_feature=0\nsplit_gain=1\n"
      "threshold=1.5\ndecision_type=2\nleft_child=-1\nright_child=-2\n"
      "leaf_value=-0.5 0.5\nleaf_weight=1 1\nleaf_count=1 1\n"
      "internal_value=0\ninternal_weight=2\ninternal_count=2\nshrinkage=1\n\nend of trees\n";

  BoosterHandle booster = nullptr;
  int n_iter = 0;
  ASSERT_EQ(FLC_BoosterLoadModelFromString(model_2t.c_str(), &n_iter, &booster), 0);
  ASSERT_NE(booster, nullptr);

  const auto tmp_dir =
      std::filesystem::temp_directory_path() /
      ("falcata_cpp_fpga_manifest_" + std::to_string(reinterpret_cast<uintptr_t>(booster)));
  struct CleanupGuard {
    std::filesystem::path dir;
    ~CleanupGuard() {
      std::error_code ec;
      std::filesystem::remove_all(dir, ec);
    }
  } guard{tmp_dir};

  std::filesystem::create_directories(tmp_dir / "rtl");
  std::filesystem::create_directories(tmp_dir / "tb");
  std::filesystem::create_directories(tmp_dir / "syn");
  {
    std::ofstream(tmp_dir / "rtl/user_wrapper.v") << "// user rtl\n";
    std::ofstream(tmp_dir / "tb/user_tb.sv") << "// user tb\n";
    std::ofstream(tmp_dir / "syn/user.xdc") << "# user xdc\n";
  }

  const std::string tmp_str = tmp_dir.string();
  ASSERT_EQ(falcata_export_fpga(booster, "{\"frac_bits\":16,\"emit_axi_stream\":true}", tmp_str.c_str()), 0);
  EXPECT_TRUE(std::filesystem::is_regular_file(tmp_dir / "rtl/user_wrapper.v"));
  EXPECT_TRUE(std::filesystem::is_regular_file(tmp_dir / "tb/user_tb.sv"));
  EXPECT_TRUE(std::filesystem::is_regular_file(tmp_dir / "syn/user.xdc"));
  EXPECT_TRUE(std::filesystem::is_regular_file(tmp_dir / "rtl/tree_0001.v"));
  EXPECT_TRUE(std::filesystem::is_regular_file(tmp_dir / "rtl/falcata_model_axis.v"));
  EXPECT_TRUE(std::filesystem::is_regular_file(tmp_dir / "tb/vectors.hex"));

  // Re-exporting 1 tree without AXI-Stream or test vectors must prune stale exporter files
  // while preserving every user-owned file.
  ASSERT_EQ(
      falcata_export_fpga(
          booster,
          "{\"frac_bits\":16,\"num_iteration\":1,\"emit_axi_stream\":false,\"write_test_vectors\":false}",
          tmp_str.c_str()),
      0);
  EXPECT_TRUE(std::filesystem::is_regular_file(tmp_dir / "rtl/user_wrapper.v"));
  EXPECT_TRUE(std::filesystem::is_regular_file(tmp_dir / "tb/user_tb.sv"));
  EXPECT_TRUE(std::filesystem::is_regular_file(tmp_dir / "syn/user.xdc"));
  EXPECT_FALSE(std::filesystem::exists(tmp_dir / "rtl/tree_0001.v"));
  EXPECT_FALSE(std::filesystem::exists(tmp_dir / "rtl/falcata_model_axis.v"));
  EXPECT_FALSE(std::filesystem::exists(tmp_dir / "tb/vectors.hex"));

  // Generated scripts must list explicit exported trees rather than globbing rtl/tree_*.v.
  {
    std::ifstream ifs(tmp_dir / "syn/yosys_nextpnr.sh");
    std::stringstream buf;
    buf << ifs.rdbuf();
    const std::string sh = buf.str();
    EXPECT_NE(sh.find("../rtl/tree_0000.v"), std::string::npos);
    EXPECT_EQ(sh.find("tree_*.v"), std::string::npos);
  }

  // Symlinked output paths must be refused without truncating the symlink target.
  const auto victim = tmp_dir / "outside_victim.v";
  {
    std::ofstream(victim) << "// keep me intact\n";
  }
  std::filesystem::remove(tmp_dir / "rtl/comparators.v");
  std::error_code sym_ec;
  std::filesystem::create_symlink(victim, tmp_dir / "rtl/comparators.v", sym_ec);
  if (!sym_ec) {
    EXPECT_EQ(falcata_export_fpga(booster, "{\"frac_bits\":16,\"num_iteration\":1}", tmp_str.c_str()), -1);
    std::ifstream ifs(victim);
    std::stringstream buf;
    buf << ifs.rdbuf();
    EXPECT_EQ(buf.str(), "// keep me intact\n");
  }

  FLC_BoosterFree(booster);
}

TEST(FpgaExport, InfiniteThresholdsAndGowinReloadHarnessSizing) {
  // Model with -inf and -150 thresholds (previously inverted uniform_real_distribution bounds)
  // and 1-feature binned export with reload="leaves" (previously sliced feat_sr out of range).
  const std::string model_inf =
      "tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\nlabel_index=0\n"
      "max_feature_idx=0\nobjective=regression\nfeature_names=f0\nfeature_infos=none\n\n"
      "Tree=0\nnum_leaves=3\nnum_cat=0\nsplit_feature=0 0\nsplit_gain=2 1\n"
      "threshold=-150.0 -inf\ndecision_type=2 2\nleft_child=1 -3\nright_child=-1 -2\n"
      "leaf_value=-1.25 0.5 2.75\nleaf_weight=1 1 1\nleaf_count=1 1 1\n"
      "internal_value=0 0\ninternal_weight=3 2\ninternal_count=3 2\nshrinkage=1\n\nend of trees\n";

  BoosterHandle booster = nullptr;
  int n_iter = 0;
  ASSERT_EQ(FLC_BoosterLoadModelFromString(model_inf.c_str(), &n_iter, &booster), 0);
  ASSERT_NE(booster, nullptr);

  const auto tmp_dir =
      std::filesystem::temp_directory_path() /
      ("falcata_cpp_fpga_inf_" + std::to_string(reinterpret_cast<uintptr_t>(booster)));
  struct CleanupGuard {
    std::filesystem::path dir;
    ~CleanupGuard() {
      std::error_code ec;
      std::filesystem::remove_all(dir, ec);
    }
  } guard{tmp_dir};

  const std::string tmp_str = tmp_dir.string();
  ASSERT_EQ(
      falcata_export_fpga(
          booster,
          "{\"input\":\"binned\",\"reload\":\"leaves\",\"frac_bits\":24,\"num_synthetic_rows\":32}",
          tmp_str.c_str()),
      0);

  // Verify gowin_ooc_top.v declares feat_sr wide enough for features + cfg_we + cfg_addr + cfg_wdata.
  std::ifstream ifs(tmp_dir / "syn/gowin_ooc_top.v");
  std::stringstream buf;
  buf << ifs.rdbuf();
  const std::string gw = buf.str();
  EXPECT_NE(gw.find("feat_sr[7:0]"), std::string::npos);
  EXPECT_EQ(gw.find("reg [7:0] feat_sr"), std::string::npos);
  EXPECT_NE(gw.find(".cfg_wdata (feat_sr["), std::string::npos);

  FLC_BoosterFree(booster);
}

TEST(FpgaExport, LocaleIndependentOptionsAndReportJson) {
  const char* prev_loc_ptr = std::setlocale(LC_NUMERIC, nullptr);
  const std::string prev_loc = (prev_loc_ptr != nullptr) ? prev_loc_ptr : "C";
  struct LocaleGuard {
    std::string saved;
    ~LocaleGuard() { std::setlocale(LC_NUMERIC, saved.c_str()); }
  } loc_guard{prev_loc};

  // Try installing a decimal-comma locale when available on the system; regardless, verify JSON round-trip.
  for (const char* cand : {"de_DE.UTF-8", "fr_FR.UTF-8", "de_DE.utf8", "fr_FR.utf8"}) {
    if (std::setlocale(LC_NUMERIC, cand) != nullptr) {
      break;
    }
  }

  const auto opts = ParseFpgaExportOptions("{\"clock_ns\":4.5,\"tolerance\":1.25e-5,\"frac_bits\":16}");
  EXPECT_DOUBLE_EQ(opts.clock_ns, 4.5);
  EXPECT_DOUBLE_EQ(opts.tolerance, 1.25e-5);
  EXPECT_EQ(opts.frac_bits, 16);

  json11_internal_lightgbm::Json::object obj;
  obj["clock_ns"] = json11_internal_lightgbm::Json(4.5);
  obj["ratio"] = json11_internal_lightgbm::Json(1.75);
  const std::string dumped = json11_internal_lightgbm::Json(obj).dump();
  std::string err;
  const auto parsed = json11_internal_lightgbm::Json::parse(dumped, &err);
  EXPECT_TRUE(err.empty()) << "dumped=" << dumped << " err=" << err;
  EXPECT_DOUBLE_EQ(parsed["clock_ns"].number_value(), 4.5);
  EXPECT_DOUBLE_EQ(parsed["ratio"].number_value(), 1.75);
}

}  // namespace
