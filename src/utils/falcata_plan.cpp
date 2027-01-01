/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/falcata_plan.h>

#include <Falcata/config.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/log.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <mutex>
#include <string>
#include <vector>

namespace Falcata {

bool* FalcataPlan::KeySlot(const std::string& key) {
  if (key == "hybrid") return &hybrid;
  if (key == "nonquant_deterministic") return &nonquant_deterministic;
  if (key == "nonquant_hist_cost") return &nonquant_hist_cost;
  if (key == "nonquant_host_fixed") return &nonquant_host_fixed;
  if (key == "nonquant_fixed_prescale") return &nonquant_fixed_prescale;
  if (key == "compact_quant") return &compact_quant;
  if (key == "row_batch") return &row_batch;
  if (key == "fused_root_hist") return &fused_root_hist;
  if (key == "root_hist_slot_major") return &root_hist_slot_major;
  if (key == "root_hist_tile_stride") return &root_hist_tile_stride;
  if (key == "root_hist_run_copy") return &root_hist_run_copy;
  if (key == "root_hist_prefetch") return &root_hist_prefetch;
  if (key == "root_hist_l2_prefetch") return &root_hist_l2_prefetch;
  if (key == "colmajor_align") return &colmajor_align;
  if (key == "root_hist_short_blocks") return &root_hist_short_blocks;
  if (key == "fast_rowdata") return &fast_rowdata;
  if (key == "dense_rowdata") return &dense_rowdata;
  if (key == "rowdata_4bit") return &rowdata_4bit;
  if (key == "gpu_construct") return &gpu_construct;
  if (key == "unified_memory") return &unified_memory;
  if (key == "construct_staging_pool") return &construct_staging_pool;
  if (key == "construct_h2d_overlap") return &construct_h2d_overlap;
  if (key == "construct_tile_bin") return &construct_tile_bin;
  if (key == "construct_tile_bin_f32") return &construct_tile_bin_f32;
  if (key == "construct_tile_bin_f32_host") return &construct_tile_bin_f32_host;
  if (key == "efb_precheck") return &efb_precheck;
  if (key == "split_packed_read") return &split_packed_read;
  if (key == "split_packed_read8") return &split_packed_read8;
  if (key == "split_packed_read8_cost") return &split_packed_read8_cost;
  if (key == "orig_split_view") return &orig_split_view;
  if (key == "compact_dense_wide_skip") return &compact_dense_wide_skip;
  if (key == "one_sync") return &one_sync;
  if (key == "batch_reghist") return &batch_reghist;
  if (key == "gh_interleave") return &gh_interleave;
  if (key == "small_leaf_construct") return &small_leaf_construct;
  if (key == "robust_scale") return &robust_scale;
  if (key == "quant_ef") return &quant_ef;
  if (key == "compact_prefill") return &compact_prefill;
  if (key == "compact_prefill_dt") return &compact_prefill_dt;
  if (key == "pack_bit3") return &pack_bit3;
  if (key == "pack_radix5") return &pack_radix5;
  if (key == "pack_radix6") return &pack_radix6;
  if (key == "pack_radix7") return &pack_radix7;
  if (key == "l2_policy") return &l2_policy;
  if (key == "colmajor_fill") return &colmajor_fill;
  if (key == "colmajor_direct") return &colmajor_direct;
  if (key == "view_pair_rule") return &view_pair_rule;
  if (key == "tiled_fill") return &tiled_fill;
  if (key == "warp_find") return &warp_find;
  if (key == "warp_find_mid_ppl") return &warp_find_mid_ppl;
  if (key == "find_prune_fp32") return &find_prune_fp32;
  if (key == "find_select_int") return &find_select_int;
  if (key == "find_compact_survivors") return &find_compact_survivors;
  if (key == "find_prune_sure") return &find_prune_sure;
  if (key == "find_split_small") return &find_split_small;
  if (key == "find_group_direction") return &find_group_direction;
  if (key == "warp_find_mixed_cat") return &warp_find_mixed_cat;
  if (key == "find_nonquant_thread") return &find_nonquant_thread;
  if (key == "warp_find_fp32") return &warp_find_fp32;
  if (key == "pair_hist") return &pair_hist;
  if (key == "per_pair_rows") return &per_pair_rows;
  if (key == "compact_row_interleave") return &compact_row_interleave;
  if (key == "pair_hist_rows") return &pair_hist_rows;
  if (key == "pair_block_rows") return &pair_block_rows;
  if (key == "pair_capped_rows") return &pair_capped_rows;
  if (key == "pair_block_map") return &pair_block_map;
  if (key == "async_tree_start") return &async_tree_start;
  if (key == "tree_meta_batch") return &tree_meta_batch;
  if (key == "pair_pad") return &pair_pad;
  if (key == "pair_code5") return &pair_code5;
  if (key == "pair_code5_words") return &pair_code5_words;
  if (key == "pair_code5_pack2") return &pair_code5_pack2;
  if (key == "pair_code5_l2_store") return &pair_code5_l2_store;
  if (key == "pair_code_wide") return &pair_code_wide;
  if (key == "pair_code_radix") return &pair_code_radix;
  if (key == "pair_code_wide_regs") return &pair_code_wide_regs;
  if (key == "pair_code5_flat") return &pair_code5_flat;
  if (key == "pair_code5_slots") return &pair_code5_slots;
  if (key == "pair_code5_tall") return &pair_code5_tall;
  if (key == "pair_code5_epilogue") return &pair_code5_epilogue;
  if (key == "pair_code5_flat_table") return &pair_code5_flat_table;
  if (key == "level_row_blocks") return &level_row_blocks;
  if (key == "dense_level_row_blocks") return &dense_level_row_blocks;
  if (key == "dense_block_map") return &dense_block_map;
  if (key == "sparse_batched_level") return &sparse_batched_level;
  if (key == "all_rows_direct") return &all_rows_direct;
  if (key == "apply_row_batch") return &apply_row_batch;
  if (key == "sync_used_tasks") return &sync_used_tasks;
  if (key == "sync_copy_batched") return &sync_copy_batched;
  if (key == "fix_subtract_fused") return &fix_subtract_fused;
  if (key == "fix_subtract_masked") return &fix_subtract_masked;
  if (key == "apply_inner_rows") return &apply_inner_rows;
  if (key == "apply_genbit_rows") return &apply_genbit_rows;
  if (key == "aggregate_load_first") return &aggregate_load_first;
  if (key == "oob_node_table") return &oob_node_table;
  if (key == "bagged_code_view") return &bagged_code_view;
  if (key == "bagging_fused_scan") return &bagging_fused_scan;
  if (key == "softmax_registers") return &softmax_registers;
  if (key == "softmax_fp64_lean") return &softmax_fp64_lean;
  if (key == "gradient_fp64_lean") return &gradient_fp64_lean;
  if (key == "rf_device_objective") return &rf_device_objective;
  if (key == "rf_lazy_train_score") return &rf_lazy_train_score;
  if (key == "level_bynode_masks") return &level_bynode_masks;
  if (key == "forest_batched") return &forest_batched;
  if (key == "forest_single_job_device") return &forest_single_job_device;
  if (key == "forest_count_hist") return &forest_count_hist;
  if (key == "zero_slots_kernel") return &zero_slots_kernel;
  if (key == "root_sums_warp") return &root_sums_warp;
  if (key == "minmax_warp") return &minmax_warp;
  if (key == "colmajor_split") return &colmajor_split;
  if (key == "skip_unsplittable") return &skip_unsplittable;
  if (key == "skip_empty_tail") return &skip_empty_tail;
  if (key == "gap_copy_once") return &gap_copy_once;
  if (key == "pdl_level_chain") return &pdl_level_chain;
  if (key == "leaf_map_no_zero") return &leaf_map_no_zero;
  if (key == "leaf_map_small_blocks") return &leaf_map_small_blocks;
  if (key == "early_leaf_map") return &early_leaf_map;
  if (key == "readback_kernel") return &readback_kernel;
  if (key == "readback_fused") return &readback_fused;
  if (key == "sync_used_narrow") return &sync_used_narrow;
  if (key == "split_counts_early") return &split_counts_early;
  if (key == "invalidate_async") return &invalidate_async;
  if (key == "level_apply_first") return &level_apply_first;
  if (key == "gradients_no_sync") return &gradients_no_sync;
  if (key == "tree_end_prealloc") return &tree_end_prealloc;
  if (key == "const_hess_reads") return &const_hess_reads;
  if (key == "const_hess_no_write") return &const_hess_no_write;
  if (key == "robust_scale_async") return &robust_scale_async;
  if (key == "discretize_root_sums") return &discretize_root_sums;
  if (key == "grad_minmax_fuse") return &grad_minmax_fuse;
  if (key == "dirty_final_slots") return &dirty_final_slots;
  if (key == "hist_zero_quant_half") return &hist_zero_quant_half;
  if (key == "final_map_only") return &final_map_only;
  if (key == "final_readback_first") return &final_readback_first;
  if (key == "shape_memo") return &shape_memo;
  if (key == "wide_partitions") return &wide_partitions;
  if (key == "dense_wide_hist") return &dense_wide_hist;
  if (key == "dense_wide_hist_96k") return &dense_wide_hist_96k;
  if (key == "dense_vec_narrow") return &dense_vec_narrow;
  if (key == "seq_eval_score") return &seq_eval_score;
  if (key == "device_levels") return &device_levels;
  if (key == "device_tree") return &device_tree;
  if (key == "selective_r3_device") return &selective_r3_device;
  if (key == "device_tree_lean_end") return &device_tree_lean_end;
  if (key == "device_bynode_masks") return &device_bynode_masks;
  if (key == "device_level_graph") return &device_level_graph;
  if (key == "device_level_graph_update") return &device_level_graph_update;
  if (key == "device_graph_indirect") return &device_graph_indirect;
  if (key == "index_parity_canonical") return &index_parity_canonical;
  if (key == "final_level_sub_in_find") return &final_level_sub_in_find;
  if (key == "hist_subtract_vec4") return &hist_subtract_vec4;
  if (key == "multiclass_concurrent") return &multiclass_concurrent;
  if (key == "partition_pack_gh") return &partition_pack_gh;
  return nullptr;
}

namespace {
// Never destroyed: readers (e.g. AllocatePinnedHost / CUDADeviceSharesHostMemory) may run during shutdown.
std::mutex& GlobalPlanMutex() {
  static std::mutex* mu = new std::mutex();
  return *mu;
}
}  // namespace

FalcataPlan& FalcataPlan::Mutable() {
  static FalcataPlan plan;
  return plan;
}

bool FalcataPlan::ReadUnifiedMemory() {
  std::lock_guard<std::mutex> lock(GlobalPlanMutex());
  return Mutable().unified_memory;
}

int FalcataPlan::ReadZeroCopyCols() {
  std::lock_guard<std::mutex> lock(GlobalPlanMutex());
  return Mutable().zerocopy_cols;
}

bool FalcataPlan::ReadEFBPrecheck() {
  std::lock_guard<std::mutex> lock(GlobalPlanMutex());
  return Mutable().efb_precheck;
}

int FalcataPlan::ReadPinBins() {
  std::lock_guard<std::mutex> lock(GlobalPlanMutex());
  return Mutable().pin_bins;
}

void FalcataPlan::ResolveFromConfig(const Config& config) {
  bool overridden = false;
  const FalcataPlan plan = FromConfig(config, &overridden);
  {
    std::lock_guard<std::mutex> lock(GlobalPlanMutex());
    Mutable() = plan;
  }
  if (overridden) {
    Log::Info("cuda_plan: hybrid=%d one_sync=%d device_tree=%d "
              "compact_quant=%d row_batch=%d fast_rowdata=%d rowdata_4bit=%d "
              "gpu_construct=%d efb_precheck=%d "
              "batch_reghist=%d gh_interleave=%d split_packed_read=%d "
              "small_leaf_construct=%d",
              plan.hybrid, plan.one_sync, plan.device_tree,
              plan.compact_quant, plan.row_batch, plan.fast_rowdata, plan.rowdata_4bit,
              plan.gpu_construct, plan.efb_precheck,
              plan.batch_reghist, plan.gh_interleave, plan.split_packed_read,
              plan.small_leaf_construct);
  }
}

FalcataPlan FalcataPlan::FromConfig(const Config& config, bool* overridden_out) {
  FalcataPlan plan;  // defaults = the auto plan
  plan.quant_training = config.ResolvedQuantMode() != QuantMode::kNone;
  // deterministic=true asks for run-to-run identity: on the non-quantized path (quant_mode=none or
  // use_quantized_grad=false set explicitly, or a request the quantized mode cannot serve, see
  // Config::CheckParamConflict) that is the deterministic histogram
  // construct. Set before the tokens, so an explicit nonquant_deterministic key still wins.
  plan.nonquant_deterministic = config.deterministic;
  std::string spec = Common::Trim(config.cuda_plan);
  std::transform(spec.begin(), spec.end(), spec.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  bool overridden = false;
  for (const std::string& raw : Common::Split(spec.c_str(), ',')) {
    const std::string token = Common::Trim(raw);
    if (token.empty() || token == std::string("auto")) continue;
    const std::vector<std::string> kv = Common::Split(token.c_str(), ':');
    if (kv.size() != 2) {
      Log::Fatal("cuda_plan: bad token \"%s\" (expected key:on|off)", token.c_str());
    }
    // removed keys: accepted with any value and ignored, so old plan strings keep working
    if (kv[0] == std::string("construct_jit") || kv[0] == std::string("tuner") ||
        kv[0] == std::string("view_probe_lo") || kv[0] == std::string("view_probe_hi")) {
      Log::Warning("cuda_plan key %s was removed (2026-10-15): ignored", kv[0].c_str());
      continue;
    }
    // removed in 1.2 (FULL_DEVICE_PLAN P1) with the flows only their non-default value reached: an old plan string
    // naming them now trains the default model (the keys were documented as bit-identical, batch_kernels:off up to
    // the order of exact-gain ties)
    if (kv[0] == std::string("batch_kernels") || kv[0] == std::string("batch_apply") ||
        kv[0] == std::string("selective") || kv[0] == std::string("batch_wide") ||
        kv[0] == std::string("cat_hybrid") || kv[0] == std::string("apply_struct_fused") ||
        kv[0] == std::string("gap_copy_fused") || kv[0] == std::string("graph_quant") ||
        // (FULL_DEVICE_PLAN P3) the non-quantized graph loop's keys: the complete device tree trains graph_loop:on's
        // model; graph_loop:off's (the one-sync flow, now device_tree:off) and graph_det:on's (double-slot nodes)
        // equal it only empirically
        kv[0] == std::string("graph_loop") || kv[0] == std::string("graph_det") ||
        // (FULL_DEVICE_PLAN P5) the per-split categorical record of the host level loop: cat_level_record:off's
        // model is the level record's (bit-identical, #174)
        kv[0] == std::string("cat_level_record") ||
        // (FULL_DEVICE_PLAN P7) selective trees run on the device levels up to their first binding level whenever
        // device_tree and device_levels are on (dynamic R1, the same model); device_tree:off is their host reference
        kv[0] == std::string("selective_device_prefix")) {
      Log::Warning("cuda_plan key %s was removed in 1.2: ignored", kv[0].c_str());
      continue;
    }
    // the non-boolean keys: view_mode, pin_bins, zerocopy_cols and the view_* numbers
    auto parse_auto_always_never = [&](const char* key_name, int v_auto, int v_always, int v_never) {
      if (kv[1] == std::string("auto")) {
        return v_auto;
      } else if (kv[1] == std::string("always")) {
        return v_always;
      } else if (kv[1] == std::string("never")) {
        return v_never;
      }
      Log::Fatal("cuda_plan: bad value \"%s\" for key \"%s\" (expected auto|always|never)",
                 kv[1].c_str(), key_name);
      return v_auto;
    };
    if (kv[0] == std::string("pin_bins")) {
      plan.pin_bins = parse_auto_always_never("pin_bins", kPinBinsAuto, kPinBinsAlways, kPinBinsNever);
      overridden = true;
      continue;
    }
    if (kv[0] == std::string("zerocopy_cols")) {
      plan.zerocopy_cols = parse_auto_always_never(
          "zerocopy_cols", kZeroCopyColsAuto, kZeroCopyColsAlways, kZeroCopyColsNever);
      plan.zerocopy_cols_explicit = true;
      overridden = true;
      continue;
    }
    if (kv[0] == std::string("view_mode")) {
      if (kv[1] == std::string("auto")) {
        plan.view_mode = kViewModeAuto;
      } else if (kv[1] == std::string("compact")) {
        plan.view_mode = kViewModeCompact;
      } else if (kv[1] == std::string("mask")) {
        plan.view_mode = kViewModeMask;
      } else {
        Log::Fatal("cuda_plan: bad value \"%s\" for key \"view_mode\" (expected auto|compact|mask)", kv[1].c_str());
      }
      overridden = true;
      continue;
    }
    // the integer keys: construct_tile_rows (even, [2, 384]) and construct_tile_threads (power of two, [32, 1024])
    const bool tile_rows_key = kv[0] == std::string("construct_tile_rows");
    if (tile_rows_key || kv[0] == std::string("construct_tile_threads")) {
      char* end = nullptr;
      const long value = std::strtol(kv[1].c_str(), &end, 10);  // NOLINT(runtime/int)
      const bool valid = end != kv[1].c_str() && *end == '\0' &&
        (tile_rows_key ? (value >= 2 && value <= kConstructTileMaxRows && value % 2 == 0)
                       : (value >= 32 && value <= 1024 && (value & (value - 1)) == 0));
      if (!valid) {
        Log::Fatal("cuda_plan: bad value \"%s\" for key \"%s\" (expected %s)", kv[1].c_str(), kv[0].c_str(),
                   tile_rows_key ? "an even number in [2, 384]" : "a power of two in [32, 1024]");
      }
      (tile_rows_key ? plan.construct_tile_rows : plan.construct_tile_threads) = static_cast<int>(value);
      overridden = true;
      continue;
    }
    if (kv[0] == std::string("device_tree_live_grid")) {
      char* end = nullptr;
      const long value = std::strtol(kv[1].c_str(), &end, 10);  // NOLINT(runtime/int)
      if (end == kv[1].c_str() || *end != '\0' || value < 0 || value > 4096) {
        Log::Fatal("cuda_plan: bad value \"%s\" for key \"device_tree_live_grid\" (expected an integer in "
                   "[0, 4096])", kv[1].c_str());
      }
      plan.device_tree_live_grid = static_cast<int>(value);
      overridden = true;
      continue;
    }
    if (kv[0] == std::string("forest_group")) {
      char* end = nullptr;
      const long value = std::strtol(kv[1].c_str(), &end, 10);  // NOLINT(runtime/int)
      if (end == kv[1].c_str() || *end != '\0' || value < 0 || value > 1024) {
        Log::Fatal("cuda_plan: bad value \"%s\" for key \"forest_group\" (expected an integer in [0, 1024])",
                   kv[1].c_str());
      }
      plan.forest_group = static_cast<int>(value);
      overridden = true;
      continue;
    }
    if (kv[0] == std::string("ridge_retries")) {
      char* end = nullptr;
      const long value = std::strtol(kv[1].c_str(), &end, 10);  // NOLINT(runtime/int)
      if (end == kv[1].c_str() || *end != '\0' || value < 0 || value > 1024) {
        Log::Fatal("cuda_plan: bad value \"%s\" for key \"ridge_retries\" (expected an integer in [0, 1024])",
                   kv[1].c_str());
      }
      plan.ridge_retries = static_cast<int>(value);
      overridden = true;
      continue;
    }
    double* number = kv[0] == std::string("view_mask_ff") ? &plan.view_mask_ff :
                     kv[0] == std::string("root_hist_block_rounds") ? &plan.root_hist_block_rounds :
                     kv[0] == std::string("find_split_waves") ? &plan.find_split_waves : nullptr;
    if (number != nullptr) {
      char* end = nullptr;
      const double value = std::strtod(kv[1].c_str(), &end);
      if (end == kv[1].c_str() || *end != '\0' || !(value >= 0.0)) {
        Log::Fatal("cuda_plan: bad value \"%s\" for key \"%s\" (expected a number >= 0)", kv[1].c_str(),
                   kv[0].c_str());
      }
      *number = value;
      overridden = true;
      continue;
    }
    bool value;
    if (kv[1] == std::string("on") || kv[1] == std::string("1") || kv[1] == std::string("true")) {
      value = true;
    } else if (kv[1] == std::string("off") || kv[1] == std::string("0") || kv[1] == std::string("false")) {
      value = false;
    } else {
      Log::Fatal("cuda_plan: bad value \"%s\" for key \"%s\" (expected on|off)",
                 kv[1].c_str(), kv[0].c_str());
      return plan;
    }
    bool* slot = plan.KeySlot(kv[0]);
    if (slot == nullptr) {
      Log::Fatal("cuda_plan: unknown key \"%s\"", kv[0].c_str());
    }
    *slot = value;
    if (kv[0] == std::string("partition_pack_gh")) {
      plan.partition_pack_gh_forced = value;
    }
    if (kv[0] == std::string("robust_scale")) {
      plan.robust_scale_explicit = true;
    }
    overridden = true;
  }
  if (overridden_out != nullptr) {
    *overridden_out = overridden;
  }
  return plan;
}

namespace {

bool VerifyFromEnv() {
  const char* env = std::getenv("FALCATA_VERIFY");
  return env != nullptr && std::string(env) == std::string("1");
}

// a treestall/memberstall pause: [0, 100000] microseconds; strtoll saturates, so a huge number clamps too
int StallMicroseconds(const char* value) {
  return static_cast<int>(std::min<int64_t>(std::max<int64_t>(0, std::strtoll(value, nullptr, 10)), 100000));
}

FalcataDebugOptions DebugFromEnv() {
  FalcataDebugOptions o;
  const char* env = std::getenv("FALCATA_DEBUG");
  if (env == nullptr) return o;
  for (const std::string& raw : Common::Split(env, ',')) {
    const std::string token = Common::Trim(raw);
    if (token == std::string("diag")) {
      o.diag = true;
    } else if (token == std::string("debug")) {
      o.debug = true;
    } else if (token == std::string("dump")) {
      o.dump = true;
    } else if (token == std::string("bynode")) {
      o.bynode = true;
    } else if (token == std::string("r3shadow") || token == std::string("r3shadow=both")) {
      o.r3shadow = o.r3seq = true;
      o.r3par = token != std::string("r3shadow");
    } else if (token == std::string("r3shadow=par")) {
      o.r3shadow = o.r3par = true;
    } else if (token == std::string("r3fault")) {
      o.r3fault = true;
    } else if (token == std::string("r3rebuild")) {
      o.r3rebuild = true;
    } else if (token.rfind("treestall=", 0) == 0) {
      o.treestall_us = StallMicroseconds(token.c_str() + 10);
    } else if (token.rfind("memberstall=", 0) == 0) {
      o.memberstall_us = StallMicroseconds(token.c_str() + 12);
    } else if (token.rfind("vramfree=", 0) == 0) {
      o.vramfree_mib = std::min<int64_t>(std::max<int64_t>(0, std::atoll(token.c_str() + 9)), int64_t{1} << 40);
    } else if (token.rfind("smcount=", 0) == 0) {
      // an integer, clamped to [1, 65536] (with a warning); anything else is refused loudly and leaves the hook off
      const char* v = token.c_str() + 8;
      char* end = nullptr;
      errno = 0;
      const long n = std::strtol(v, &end, 10);  // NOLINT(runtime/int)
      if (end == v || *end != '\0' || errno == ERANGE) {
        Log::Warning("FALCATA_DEBUG: smcount=\"%s\" is not an integer; the token is ignored", v);
      } else {
        o.smcount = static_cast<int>(std::min<long>(std::max<long>(1, n), 65536));  // NOLINT(runtime/int)
        if (o.smcount != n) {
          Log::Warning("FALCATA_DEBUG: smcount=%ld clamped to %d", n, o.smcount);
        }
      }
    } else if (token.rfind("smsites=", 0) == 0) {
      // a bit mask of FalcataSMSite (decimal, 0x hex or 0 octal); garbage is refused loudly, 0 is warned about
      const char* v = token.c_str() + 8;
      char* end = nullptr;
      errno = 0;
      const unsigned long m = std::strtoul(v, &end, 0);  // NOLINT(runtime/int)
      if (end == v || *end != '\0' || errno == ERANGE || *v == '-') {
        Log::Warning("FALCATA_DEBUG: smsites=\"%s\" is not a bit mask; the token is ignored", v);
      } else {
        o.smsites = static_cast<unsigned>(m);
        if (o.smsites == 0u) {
          Log::Warning("FALCATA_DEBUG: smsites=0 applies smcount to no site");
        }
      }
    } else if (token.rfind("predict_kernel=", 0) == 0) {
      o.predict_kernel = token.substr(15);
    } else if (token.rfind("predict_ilp=", 0) == 0) {
      o.predict_ilp = std::atoi(token.c_str() + 12);
    } else if (token.rfind("predict_tile_trees=", 0) == 0) {
      o.predict_tile_trees = std::atoi(token.c_str() + 19);
    } else if (token.rfind("predict_tile_rows=", 0) == 0) {
      o.predict_tile_rows = std::atoi(token.c_str() + 18);
    } else if (token.rfind("predict_wave_groups=", 0) == 0) {
      o.predict_wave_groups = std::atoi(token.c_str() + 20);
    } else if (token.rfind("predict_spans=", 0) == 0) {
      o.predict_spans = std::atoi(token.c_str() + 14);
    } else if (token.rfind("predict_target_blocks=", 0) == 0) {
      o.predict_target_blocks = std::atoi(token.c_str() + 22);
    } else if (token.rfind("predict_stage=", 0) == 0) {
      o.predict_stage = std::atoi(token.c_str() + 14) != 0 ? 1 : 0;
    } else if (token.rfind("predict_task_groups=", 0) == 0) {
      o.predict_task_groups = std::atoi(token.c_str() + 20);
    } else if (token.rfind("predict_out_chunk=", 0) == 0) {
      o.predict_out_chunk = std::atoi(token.c_str() + 18);
    } else if (token.rfind("predict_group_lanes=", 0) == 0) {
      o.predict_group_lanes = std::atoi(token.c_str() + 20);
    } else if (token.rfind("predict_threads=", 0) == 0) {
      o.predict_threads = std::atoi(token.c_str() + 16);
    } else if (token.rfind("predict_compact=", 0) == 0) {
      o.predict_compact = std::atoi(token.c_str() + 16) != 0 ? 1 : 0;
    } else if (token.rfind("predict_chunk_rows=", 0) == 0) {
      o.predict_chunk_rows = std::max<int64_t>(0, std::atoll(token.c_str() + 19));
    } else if (!token.empty()) {
      Log::Warning("FALCATA_DEBUG: unknown token \"%s\" ignored", token.c_str());
    }
  }
  return o;
}

bool& VerifySwitch() {
  static bool enabled = VerifyFromEnv();
  return enabled;
}

FalcataDebugOptions& DebugSwitches() {
  static FalcataDebugOptions opts = DebugFromEnv();
  return opts;
}

}  // namespace

bool FalcataVerifyEnabled() { return VerifySwitch(); }

const FalcataDebugOptions& FalcataDebug() { return DebugSwitches(); }

void FalcataReloadSwitchesForTesting() {
  VerifySwitch() = VerifyFromEnv();
  DebugSwitches() = DebugFromEnv();
}

}  // namespace Falcata
