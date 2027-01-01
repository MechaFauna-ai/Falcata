/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/c_api.h>

#include <Falcata/boosting.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/log.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "boosting/gbdt.h"
#include "c_api_booster_internal.hpp"
#include "c_api_internal.hpp"
#include "compressor/add.hpp"
#include "compressor/auto_compressor.hpp"
#include "compressor/born_again.hpp"
#include "compressor/compilers.hpp"
#include "compressor/inspect.hpp"
#include "compressor/lossless_encoding.hpp"
#include "compressor/quickscorer.hpp"

using Falcata::Booster;
using Falcata::FLC_APIHandleException;
using Falcata::Log;

namespace {

// A hybrid ensemble (DiverseEnsemble with linear or neural members) is no GBDT: the compressors only know trees.
void CheckOnlyTrees(const Falcata::GBDT* gbdt) {
  if (gbdt == nullptr) {
    Log::Fatal("This model combines trees with linear or neural members. Only models made of trees can be compressed; "
               "predict with the booster itself.");
  }
}

}  // namespace

int FLC_BoosterInspectStructure(BoosterHandle handle,
                                int64_t* out_summary,
                                int32_t* out_per_tree_leaves,
                                int32_t max_trees) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_summary);
  const Falcata::Booster* ref = reinterpret_cast<const Falcata::Booster*>(handle);
  const Falcata::GBDT* gbdt = dynamic_cast<const Falcata::GBDT*>(ref->GetBoosting());
  CheckOnlyTrees(gbdt);
  Falcata::Compressor::InspectBoosterStructure(
      *gbdt, out_summary, out_per_tree_leaves, max_trees);
  API_END();
}

int FLC_BoosterExtractTreeSubset(BoosterHandle handle,
                                 const int32_t* tree_indices,
                                 int32_t num_indices,
                                 int average_output,
                                 BoosterHandle* out_booster) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(tree_indices);
  CHECK_NOTNULL(out_booster);
  const Falcata::Booster* ref = reinterpret_cast<const Falcata::Booster*>(handle);
  const Falcata::GBDT* gbdt = dynamic_cast<const Falcata::GBDT*>(ref->GetBoosting());
  CheckOnlyTrees(gbdt);
  std::unique_ptr<Falcata::GBDT> subset = Falcata::Compressor::ExtractTreeSubset(
      *gbdt, tree_indices, num_indices, average_output != 0);
  auto out = std::unique_ptr<Falcata::Booster>(new Falcata::Booster(std::move(subset)));
  *out_booster = out.release();
  API_END();
}

int FLC_BoosterConvertRawScores(BoosterHandle handle,
                                const double* raw_scores,
                                int64_t nrow,
                                int64_t num_iteration,
                                int num_threads,
                                double* out_scores) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(raw_scores);
  CHECK_NOTNULL(out_scores);
  const Falcata::Booster* ref = reinterpret_cast<const Falcata::Booster*>(handle);
  const Falcata::GBDT* gbdt = dynamic_cast<const Falcata::GBDT*>(ref->GetBoosting());
  CheckOnlyTrees(gbdt);
  Falcata::Compressor::ConvertRawScores(
      *gbdt, raw_scores, nrow, num_iteration, num_threads, out_scores);
  API_END();
}

int FLC_CompressBornAgain(BoosterHandle handle,
                          int mode,
                          int objective,
                          double decision_threshold,
                          double tolerance,
                          int64_t max_dp_states,
                          int64_t max_leaves,
                          double time_limit_s,
                          int fallback_to_heuristic,
                          int post_prune,
                          BoosterHandle* out_booster,
                          int64_t* out_stats_i64,
                          double* out_compress_time_s) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_booster);
  const Falcata::Booster* ref = reinterpret_cast<const Falcata::Booster*>(handle);
  const Falcata::GBDT* gbdt = dynamic_cast<const Falcata::GBDT*>(ref->GetBoosting());
  CheckOnlyTrees(gbdt);
  Falcata::Compressor::BornAgainConfig cfg;
  cfg.mode = (mode == 1)
                 ? Falcata::Compressor::BornAgainMode::kExact
                 : Falcata::Compressor::BornAgainMode::kSign;
  if (objective == 1) {
    cfg.objective = Falcata::Compressor::BornAgainObjective::kLeavesDepth;
  } else if (objective == 2) {
    cfg.objective = Falcata::Compressor::BornAgainObjective::kHeuristic;
  } else {
    cfg.objective = Falcata::Compressor::BornAgainObjective::kDepthLeaves;
  }
  cfg.decision_threshold = decision_threshold;
  cfg.tolerance = tolerance;
  cfg.max_dp_states = max_dp_states;
  cfg.max_leaves = max_leaves;
  cfg.time_limit_s = time_limit_s;
  cfg.fallback_to_heuristic = (fallback_to_heuristic != 0);
  cfg.post_prune = (post_prune != 0);

  Falcata::Compressor::BornAgainStats st;
  std::unique_ptr<Falcata::GBDT> compressed = Falcata::Compressor::CompressBornAgain(*gbdt, cfg, &st);
  auto out = std::unique_ptr<Falcata::Booster>(new Falcata::Booster(std::move(compressed)));
  *out_booster = out.release();
  if (out_stats_i64 != nullptr) {
    out_stats_i64[0] = st.original_num_trees;
    out_stats_i64[1] = st.original_num_nodes;
    out_stats_i64[2] = st.original_num_leaves;
    out_stats_i64[3] = st.original_max_depth;
    out_stats_i64[4] = st.compressed_num_nodes;
    out_stats_i64[5] = st.compressed_num_leaves;
    out_stats_i64[6] = st.compressed_max_depth;
    out_stats_i64[7] = st.active_features;
    out_stats_i64[8] = st.total_unique_thresholds;
    out_stats_i64[9] = st.dp_states_visited;
    out_stats_i64[10] = st.dp_cache_hits;
    out_stats_i64[11] = st.pruned_merges;
    out_stats_i64[12] = (st.exact_optimal ? 1 : 0) |
                        (st.lossless ? 2 : 0) |
                        (st.hit_budget ? 4 : 0);
  }
  if (out_compress_time_s != nullptr) {
    *out_compress_time_s = st.compress_time_s;
  }
  API_END();
}

int FLC_CompressAdd(BoosterHandle handle,
                    int mode,
                    int var_order,
                    double decision_threshold,
                    double leaf_precision,
                    int64_t max_nodes,
                    int eliminate_infeasible,
                    AddModelHandle* out_add,
                    int64_t* out_stats_i64,
                    double* out_compress_time_s) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_add);
  const Falcata::Booster* ref = reinterpret_cast<const Falcata::Booster*>(handle);
  const Falcata::GBDT* gbdt = dynamic_cast<const Falcata::GBDT*>(ref->GetBoosting());
  CheckOnlyTrees(gbdt);
  Falcata::Compressor::AddConfig cfg;
  cfg.mode = (mode == 1)
                 ? Falcata::Compressor::AddMode::kSign
                 : Falcata::Compressor::AddMode::kExact;
  if (var_order == 1) {
    cfg.var_order = Falcata::Compressor::AddVarOrder::kTopDown;
  } else if (var_order == 2) {
    cfg.var_order = Falcata::Compressor::AddVarOrder::kIndex;
  } else {
    cfg.var_order = Falcata::Compressor::AddVarOrder::kFrequency;
  }
  cfg.decision_threshold = decision_threshold;
  cfg.leaf_precision = leaf_precision;
  cfg.max_nodes = max_nodes;
  cfg.eliminate_infeasible = (eliminate_infeasible != 0);

  Falcata::Compressor::AddStats st;
  auto model = Falcata::Compressor::CompressAdd(*gbdt, cfg, &st);
  *out_add = model.release();
  if (out_stats_i64 != nullptr) {
    out_stats_i64[0] = st.original_num_trees;
    out_stats_i64[1] = st.original_num_nodes;
    out_stats_i64[2] = st.original_num_leaves;
    out_stats_i64[3] = st.original_max_depth;
    out_stats_i64[4] = st.num_dags;
    out_stats_i64[5] = st.dag_internal_nodes;
    out_stats_i64[6] = st.dag_terminal_nodes;
    out_stats_i64[7] = st.dag_max_depth;
    out_stats_i64[8] = st.active_features;
    out_stats_i64[9] = st.total_unique_predicates;
    out_stats_i64[10] = st.isomorphic_shares;
    out_stats_i64[11] = st.redundant_eliminated;
    out_stats_i64[12] = st.infeasible_eliminated;
    out_stats_i64[13] = st.early_sign_collapses;
    out_stats_i64[14] = st.memory_bytes;
  }
  if (out_compress_time_s != nullptr) {
    *out_compress_time_s = st.compress_time_s;
  }
  API_END();
}

int FLC_AddFree(AddModelHandle handle) {
  API_BEGIN();
  delete reinterpret_cast<Falcata::Compressor::AddModel*>(handle);
  API_END();
}

int FLC_AddPredictFloat32(AddModelHandle handle,
                          const float* data,
                          int64_t num_rows,
                          int num_cols,
                          int raw_score,
                          int num_threads,
                          double* out) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  reinterpret_cast<const Falcata::Compressor::AddModel*>(handle)->PredictFloat32(
      data, num_rows, num_cols, raw_score != 0, num_threads, out);
  API_END();
}

int FLC_AddPredictFloat64(AddModelHandle handle,
                          const double* data,
                          int64_t num_rows,
                          int num_cols,
                          int raw_score,
                          int num_threads,
                          double* out) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  reinterpret_cast<const Falcata::Compressor::AddModel*>(handle)->PredictFloat64(
      data, num_rows, num_cols, raw_score != 0, num_threads, out);
  API_END();
}

int FLC_AddSerializeOwned(AddModelHandle handle,
                          int64_t* out_len,
                          char** out_buf) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_len);
  CHECK_NOTNULL(out_buf);
  std::string bytes =
      reinterpret_cast<const Falcata::Compressor::AddModel*>(handle)->Serialize();
  std::unique_ptr<char[]> owned(new char[bytes.size()]);
  if (!bytes.empty()) {
    std::memcpy(owned.get(), bytes.data(), bytes.size());
  }
  *out_len = static_cast<int64_t>(bytes.size());
  *out_buf = owned.release();
  API_END();
}

int FLC_AddDeserialize(const char* data,
                       int64_t len,
                       AddModelHandle* out_add) {
  API_BEGIN();
  CHECK_NOTNULL(data);
  CHECK_NOTNULL(out_add);
  std::string bytes(data, static_cast<size_t>(len));
  auto model = Falcata::Compressor::AddModel::Deserialize(bytes);
  *out_add = model.release();
  API_END();
}

int FLC_CompressQuickScorer(BoosterHandle handle,
                            int variant,
                            int block_size,
                            QuickScorerHandle* out_qs,
                            int64_t* out_stats_i64,
                            double* out_compress_time_s) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_qs);
  const Falcata::Booster* ref = reinterpret_cast<const Falcata::Booster*>(handle);
  const Falcata::GBDT* gbdt = dynamic_cast<const Falcata::GBDT*>(ref->GetBoosting());
  CheckOnlyTrees(gbdt);
  Falcata::Compressor::QuickScorerConfig cfg;
  if (variant == 0) {
    cfg.variant = Falcata::Compressor::QuickScorerVariant::kQuickScorer;
  } else if (variant == 1) {
    cfg.variant = Falcata::Compressor::QuickScorerVariant::kVQuickScorer;
  } else {
    cfg.variant = Falcata::Compressor::QuickScorerVariant::kRapidScorer;
  }
  cfg.block_size = block_size;

  Falcata::Compressor::QuickScorerStats st;
  auto model = Falcata::Compressor::CompressQuickScorer(*gbdt, cfg, &st);
  *out_qs = model.release();
  if (out_stats_i64 != nullptr) {
    out_stats_i64[0] = st.original_num_trees;
    out_stats_i64[1] = st.original_num_nodes;
    out_stats_i64[2] = st.original_num_leaves;
    out_stats_i64[3] = st.original_max_depth;
    out_stats_i64[4] = st.num_blocks;
    out_stats_i64[5] = st.num_single_word_trees;
    out_stats_i64[6] = st.num_wide_trees;
    out_stats_i64[7] = st.active_features;
    out_stats_i64[8] = st.total_splits;
    out_stats_i64[9] = st.unique_thresholds;
    out_stats_i64[10] = st.total_mask_updates;
    out_stats_i64[11] = st.memory_bytes;
    out_stats_i64[12] = st.used_avx2 ? 1 : 0;
  }
  if (out_compress_time_s != nullptr) {
    *out_compress_time_s = st.compress_time_s;
  }
  API_END();
}

int FLC_QuickScorerFree(QuickScorerHandle handle) {
  API_BEGIN();
  delete reinterpret_cast<Falcata::Compressor::QuickScorerModel*>(handle);
  API_END();
}

int FLC_QuickScorerPredictFloat32(QuickScorerHandle handle,
                                  const float* data,
                                  int64_t num_rows,
                                  int num_cols,
                                  int raw_score,
                                  int num_threads,
                                  double* out) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  reinterpret_cast<const Falcata::Compressor::QuickScorerModel*>(handle)->PredictFloat32(
      data, num_rows, num_cols, raw_score != 0, num_threads, out);
  API_END();
}

int FLC_QuickScorerPredictFloat64(QuickScorerHandle handle,
                                  const double* data,
                                  int64_t num_rows,
                                  int num_cols,
                                  int raw_score,
                                  int num_threads,
                                  double* out) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  reinterpret_cast<const Falcata::Compressor::QuickScorerModel*>(handle)->PredictFloat64(
      data, num_rows, num_cols, raw_score != 0, num_threads, out);
  API_END();
}

int FLC_CompilerEmitCSourceOwned(BoosterHandle handle,
                                 int64_t* out_len,
                                 char** out_buf,
                                 int64_t* out_stats_i64,
                                 double* out_emit_time_s) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_len);
  CHECK_NOTNULL(out_buf);
  const Falcata::Booster* ref = reinterpret_cast<const Falcata::Booster*>(handle);
  const Falcata::GBDT* gbdt = dynamic_cast<const Falcata::GBDT*>(ref->GetBoosting());
  CheckOnlyTrees(gbdt);
  Falcata::Compressor::CodegenStats st;
  std::string src = Falcata::Compressor::EmitTreeliteCSource(*gbdt, &st);
  std::unique_ptr<char[]> owned(new char[src.size()]);
  if (!src.empty()) {
    std::memcpy(owned.get(), src.data(), src.size());
  }
  *out_len = static_cast<int64_t>(src.size());
  *out_buf = owned.release();
  if (out_stats_i64 != nullptr) {
    out_stats_i64[0] = st.original_num_trees;
    out_stats_i64[1] = st.original_num_nodes;
    out_stats_i64[2] = st.original_num_leaves;
    out_stats_i64[3] = st.original_max_depth;
    out_stats_i64[4] = st.num_features;
    out_stats_i64[5] = st.source_bytes;
  }
  if (out_emit_time_s != nullptr) {
    *out_emit_time_s = st.emit_time_s;
  }
  API_END();
}

int FLC_CompilerEmitLlvmIrOwned(BoosterHandle handle,
                                int64_t* out_len,
                                char** out_buf,
                                int64_t* out_stats_i64,
                                double* out_emit_time_s) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_len);
  CHECK_NOTNULL(out_buf);
  const Falcata::Booster* ref = reinterpret_cast<const Falcata::Booster*>(handle);
  const Falcata::GBDT* gbdt = dynamic_cast<const Falcata::GBDT*>(ref->GetBoosting());
  CheckOnlyTrees(gbdt);
  Falcata::Compressor::CodegenStats st;
  std::string ir = Falcata::Compressor::EmitLleavesLlvmIr(*gbdt, &st);
  std::unique_ptr<char[]> owned(new char[ir.size()]);
  if (!ir.empty()) {
    std::memcpy(owned.get(), ir.data(), ir.size());
  }
  *out_len = static_cast<int64_t>(ir.size());
  *out_buf = owned.release();
  if (out_stats_i64 != nullptr) {
    out_stats_i64[0] = st.original_num_trees;
    out_stats_i64[1] = st.original_num_nodes;
    out_stats_i64[2] = st.original_num_leaves;
    out_stats_i64[3] = st.original_max_depth;
    out_stats_i64[4] = st.num_features;
    out_stats_i64[5] = st.source_bytes;
  }
  if (out_emit_time_s != nullptr) {
    *out_emit_time_s = st.emit_time_s;
  }
  API_END();
}

int FLC_CompilerRunLlvmRangeParallel(void* fn_ptr,
                                     const float* data,
                                     int64_t num_rows,
                                     int num_cols,
                                     int raw_score,
                                     int num_threads,
                                     double* out) {
  API_BEGIN();
  CHECK_NOTNULL(fn_ptr);
  Falcata::Compressor::RunLlvmRangeParallel(
      fn_ptr, data, num_rows, num_cols, raw_score, num_threads, out);
  API_END();
}

int FLC_CompilerExtractHummingbirdOwned(BoosterHandle handle,
                                        int max_leaves_per_block,
                                        int64_t* out_len,
                                        char** out_buf,
                                        int64_t* out_stats_i64,
                                        double* out_emit_time_s) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_len);
  CHECK_NOTNULL(out_buf);
  const Falcata::Booster* ref = reinterpret_cast<const Falcata::Booster*>(handle);
  const Falcata::GBDT* gbdt = dynamic_cast<const Falcata::GBDT*>(ref->GetBoosting());
  CheckOnlyTrees(gbdt);
  auto hb = Falcata::Compressor::ExtractHummingbirdGemm(*gbdt, max_leaves_per_block);

  std::string buf;
  auto write_pod = [&](const auto& v) {
    buf.append(reinterpret_cast<const char*>(&v), sizeof(v));
  };
  const int32_t nf = hb.num_features;
  const int32_t nb = static_cast<int32_t>(hb.blocks.size());
  write_pod(nf);
  write_pod(nb);
  write_pod(hb.output_transform_kind);
  write_pod(hb.average_divisor);
  write_pod(hb.constant_bias);
  write_pod(hb.output_transform_param);
  for (const auto& blk : hb.blocks) {
    const int32_t nt = blk.num_trees;
    const int32_t ni = blk.num_internal;
    const int32_t nl = blk.num_leaves;
    write_pod(nt);
    write_pod(ni);
    write_pod(nl);
    if (ni > 0) {
      buf.append(reinterpret_cast<const char*>(blk.feat_idx.data()),
                 static_cast<size_t>(ni) * sizeof(int32_t));
      buf.append(reinterpret_cast<const char*>(blk.thresholds.data()),
                 static_cast<size_t>(ni) * sizeof(float));
      buf.append(reinterpret_cast<const char*>(blk.default_left.data()),
                 static_cast<size_t>(ni) * sizeof(uint8_t));
      buf.append(reinterpret_cast<const char*>(blk.c_matrix.data()),
                 blk.c_matrix.size() * sizeof(float));
    }
    if (nl > 0) {
      buf.append(reinterpret_cast<const char*>(blk.d_bias.data()),
                 static_cast<size_t>(nl) * sizeof(float));
      buf.append(reinterpret_cast<const char*>(blk.leaf_values.data()),
                 static_cast<size_t>(nl) * sizeof(double));
    }
  }

  std::unique_ptr<char[]> owned(new char[buf.size()]);
  if (!buf.empty()) {
    std::memcpy(owned.get(), buf.data(), buf.size());
  }
  *out_len = static_cast<int64_t>(buf.size());
  *out_buf = owned.release();
  if (out_stats_i64 != nullptr) {
    out_stats_i64[0] = hb.stats.original_num_trees;
    out_stats_i64[1] = hb.stats.original_num_nodes;
    out_stats_i64[2] = hb.stats.original_num_leaves;
    out_stats_i64[3] = hb.stats.original_max_depth;
    out_stats_i64[4] = hb.stats.num_features;
    out_stats_i64[5] = static_cast<int64_t>(buf.size());
  }
  if (out_emit_time_s != nullptr) {
    *out_emit_time_s = hb.stats.emit_time_s;
  }
  API_END();
}

int FLC_CompileTensorModel(BoosterHandle handle,
                           int max_leaves_per_block,
                           int batch_size,
                           TensorModelHandle* out_model,
                           int64_t* out_stats_i64,
                           double* out_compress_time_s) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_model);
  const Falcata::Booster* ref = reinterpret_cast<const Falcata::Booster*>(handle);
  const Falcata::GBDT* gbdt = dynamic_cast<const Falcata::GBDT*>(ref->GetBoosting());
  CheckOnlyTrees(gbdt);
  Falcata::Compressor::TensorStats st;
  auto model = Falcata::Compressor::CompileTensorModel(*gbdt, max_leaves_per_block, batch_size, &st);
  *out_model = model.release();
  if (out_stats_i64 != nullptr) {
    out_stats_i64[0] = st.original_num_trees;
    out_stats_i64[1] = st.original_num_nodes;
    out_stats_i64[2] = st.original_num_leaves;
    out_stats_i64[3] = st.original_max_depth;
    out_stats_i64[4] = st.num_features;
    out_stats_i64[5] = st.num_blocks;
    out_stats_i64[6] = st.matrix_bytes;
  }
  if (out_compress_time_s != nullptr) {
    *out_compress_time_s = st.compress_time_s;
  }
  API_END();
}

int FLC_TensorModelFree(TensorModelHandle handle) {
  API_BEGIN();
  delete reinterpret_cast<Falcata::Compressor::TensorModel*>(handle);
  API_END();
}

int FLC_TensorModelPredictFloat32(TensorModelHandle handle,
                                  const float* data,
                                  int64_t num_rows,
                                  int num_cols,
                                  int raw_score,
                                  int num_threads,
                                  double* out) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  reinterpret_cast<const Falcata::Compressor::TensorModel*>(handle)->PredictFloat32(
      data, num_rows, num_cols, raw_score != 0, num_threads, out);
  API_END();
}

int FLC_TensorModelSerializeOwned(TensorModelHandle handle,
                                  int64_t* out_len,
                                  char** out_buf) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_len);
  CHECK_NOTNULL(out_buf);
  const std::string bytes = reinterpret_cast<const Falcata::Compressor::TensorModel*>(handle)->Serialize();
  std::unique_ptr<char[]> owned(new char[bytes.size()]);
  if (!bytes.empty()) {
    std::memcpy(owned.get(), bytes.data(), bytes.size());
  }
  *out_len = static_cast<int64_t>(bytes.size());
  *out_buf = owned.release();
  API_END();
}

int FLC_TensorModelDeserialize(const char* data,
                               int64_t len,
                               int batch_size,
                               TensorModelHandle* out_model) {
  API_BEGIN();
  CHECK_NOTNULL(out_model);
  if (len < 0) {
    Log::Fatal("FLC_TensorModelDeserialize: len must be non-negative, got %" PRId64 ".", len);
  }
  auto model = Falcata::Compressor::TensorModel::Deserialize(data, static_cast<size_t>(len), batch_size);
  *out_model = model.release();
  API_END();
}

int FLC_CompileNativeModel(BoosterHandle handle,
                           int backend_kind,
                           int opt_level,
                           const char* compiler_override,
                           CompiledNativeHandle* out_model,
                           int64_t* out_stats_i64,
                           double* out_times_f64,
                           char* out_compiler_used,
                           int64_t out_compiler_used_cap) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_model);
  if (backend_kind != 0 && backend_kind != 1) {
    Log::Fatal("FLC_CompileNativeModel: backend_kind must be 0 (C) or 1 (LLVM), got %d.", backend_kind);
  }
  const Falcata::Booster* ref = reinterpret_cast<const Falcata::Booster*>(handle);
  const Falcata::GBDT* gbdt = dynamic_cast<const Falcata::GBDT*>(ref->GetBoosting());
  CheckOnlyTrees(gbdt);
  Falcata::Compressor::NativeCompileStats st;
  const auto kind = (backend_kind == 0) ? Falcata::Compressor::NativeCompilerKind::kC
                                        : Falcata::Compressor::NativeCompilerKind::kLlvm;
  auto model = Falcata::Compressor::CompileNativeModel(*gbdt, kind, opt_level, compiler_override, &st);
  *out_model = model.release();
  if (out_stats_i64 != nullptr) {
    out_stats_i64[0] = st.original_num_trees;
    out_stats_i64[1] = st.original_num_nodes;
    out_stats_i64[2] = st.original_num_leaves;
    out_stats_i64[3] = st.original_max_depth;
    out_stats_i64[4] = st.num_features;
    out_stats_i64[5] = st.source_bytes;
    out_stats_i64[6] = st.so_bytes;
  }
  if (out_times_f64 != nullptr) {
    out_times_f64[0] = st.emit_time_s;
    out_times_f64[1] = st.compile_time_s;
    out_times_f64[2] = st.total_time_s;
  }
  if (out_compiler_used != nullptr && out_compiler_used_cap > 0) {
    const size_t copy_n = std::min<size_t>(st.compiler_used.size(), static_cast<size_t>(out_compiler_used_cap - 1));
    if (copy_n > 0) {
      std::memcpy(out_compiler_used, st.compiler_used.data(), copy_n);
    }
    out_compiler_used[copy_n] = '\0';
  }
  API_END();
}

int FLC_CompiledNativeFree(CompiledNativeHandle handle) {
  API_BEGIN();
  delete reinterpret_cast<Falcata::Compressor::CompiledNativeModel*>(handle);
  API_END();
}

int FLC_CompiledNativePredictFloat32(CompiledNativeHandle handle,
                                     const float* data,
                                     int64_t num_rows,
                                     int num_cols,
                                     int raw_score,
                                     int num_threads,
                                     double* out) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  reinterpret_cast<const Falcata::Compressor::CompiledNativeModel*>(handle)->PredictFloat32(
      data, num_rows, num_cols, raw_score != 0, num_threads, out);
  API_END();
}

int FLC_CompileFilGpu(BoosterHandle handle,
                      FilModelHandle* out_fil,
                      int64_t* out_stats_i64,
                      double* out_compress_time_s) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_fil);
  const Falcata::Booster* ref = reinterpret_cast<const Falcata::Booster*>(handle);
  const Falcata::GBDT* gbdt = dynamic_cast<const Falcata::GBDT*>(ref->GetBoosting());
  CheckOnlyTrees(gbdt);
  Falcata::Compressor::FilStats st;
  auto model = Falcata::Compressor::CompileFilGpu(*gbdt, &st);
  *out_fil = model.release();
  if (out_stats_i64 != nullptr) {
    out_stats_i64[0] = st.original_num_trees;
    out_stats_i64[1] = st.original_num_nodes;
    out_stats_i64[2] = st.original_num_leaves;
    out_stats_i64[3] = st.original_max_depth;
    out_stats_i64[4] = st.num_features;
    out_stats_i64[5] = st.gpu_bytes;
  }
  if (out_compress_time_s != nullptr) {
    *out_compress_time_s = st.compress_time_s;
  }
  API_END();
}

int FLC_FilGpuFree(FilModelHandle handle) {
  API_BEGIN();
  delete reinterpret_cast<Falcata::Compressor::FilGpuModel*>(handle);
  API_END();
}

int FLC_FilGpuPredictFloat32(FilModelHandle handle,
                             const float* data,
                             int64_t num_rows,
                             int num_cols,
                             int raw_score,
                             double* out) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  reinterpret_cast<const Falcata::Compressor::FilGpuModel*>(handle)->PredictFloat32(
      data, num_rows, num_cols, raw_score != 0, out);
  API_END();
}

int FLC_FilGpuBenchmarkDeviceMs(FilModelHandle handle,
                                const float* data,
                                int64_t num_rows,
                                int num_cols,
                                int raw_score,
                                int repeats,
                                double* out,
                                double* out_kernel_ms) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_kernel_ms);
  *out_kernel_ms =
      reinterpret_cast<const Falcata::Compressor::FilGpuModel*>(handle)->BenchmarkDeviceKernelMs(
          data, num_rows, num_cols, raw_score != 0, repeats, out);
  API_END();
}

int FLC_CompressLosslessEncodingOwned(BoosterHandle handle,
                                      int use_interval_narrowing,
                                      int use_depth_conditioning,
                                      int64_t* out_len,
                                      char** out_buf,
                                      int64_t* out_stats_i64,
                                      double* out_compress_time_s) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_len);
  CHECK_NOTNULL(out_buf);
  const Falcata::Booster* ref = reinterpret_cast<const Falcata::Booster*>(handle);
  const Falcata::GBDT* gbdt = dynamic_cast<const Falcata::GBDT*>(ref->GetBoosting());
  CheckOnlyTrees(gbdt);
  Falcata::Compressor::LosslessEncodingConfig cfg;
  cfg.use_interval_narrowing = (use_interval_narrowing != 0);
  cfg.use_depth_conditioning = (use_depth_conditioning != 0);

  Falcata::Compressor::LosslessEncodingStats st;
  std::string payload = Falcata::Compressor::CompressLosslessEncoding(*gbdt, cfg, &st);
  std::unique_ptr<char[]> owned(new char[payload.size()]);
  if (!payload.empty()) {
    std::memcpy(owned.get(), payload.data(), payload.size());
  }
  *out_len = static_cast<int64_t>(payload.size());
  *out_buf = owned.release();
  if (out_stats_i64 != nullptr) {
    out_stats_i64[0] = st.original_num_trees;
    out_stats_i64[1] = st.original_num_nodes;
    out_stats_i64[2] = st.original_num_leaves;
    out_stats_i64[3] = st.original_max_depth;
    out_stats_i64[4] = st.meta_bytes;
    out_stats_i64[5] = st.topology_bytes;
    out_stats_i64[6] = st.feature_bytes;
    out_stats_i64[7] = st.decision_bytes;
    out_stats_i64[8] = st.threshold_dict_bytes;
    out_stats_i64[9] = st.threshold_idx_bytes;
    out_stats_i64[10] = st.leaf_bytes;
    out_stats_i64[11] = st.total_compressed_bytes;
    out_stats_i64[12] = st.unique_thresholds;
    out_stats_i64[13] = (st.unique_leaves << 1) | (st.used_leaf_dict ? 1 : 0);
  }
  if (out_compress_time_s != nullptr) {
    *out_compress_time_s = st.compress_time_s;
  }
  API_END();
}

int FLC_DecompressLosslessEncoding(const char* data,
                                   int64_t len,
                                   BoosterHandle* out_booster,
                                   double* out_decompress_time_s) {
  API_BEGIN();
  CHECK_NOTNULL(data);
  CHECK_NOTNULL(out_booster);
  std::string payload(data, static_cast<size_t>(len));
  double dt = 0.0;
  std::unique_ptr<Falcata::GBDT> gbdt =
      Falcata::Compressor::DecompressLosslessEncoding(payload, &dt);
  auto out = std::unique_ptr<Falcata::Booster>(new Falcata::Booster(std::move(gbdt)));
  *out_booster = out.release();
  if (out_decompress_time_s != nullptr) {
    *out_decompress_time_s = dt;
  }
  API_END();
}

int FLC_CompressAuto(BoosterHandle handle,
                     int mode,
                     int goal,
                     int device_policy,
                     int sign_only,
                     int target_threads,
                     int allow_aot,
                     int hybrid_leaf_cutoff,
                     int gpu_backend,
                     int eager_gpu,
                     double time_budget_s,
                     double parity_atol,
                     const float* cal_data,
                     int64_t cal_rows,
                     int32_t cal_cols,
                     AutoModelHandle* out_auto,
                     double* out_compress_time_s) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_auto);
  const Falcata::Booster* ref = reinterpret_cast<const Falcata::Booster*>(handle);
  Falcata::Compressor::AutoConfig cfg;
  cfg.mode = static_cast<Falcata::Compressor::AutoMode>(mode);
  cfg.goal = static_cast<Falcata::Compressor::AutoGoal>(goal);
  cfg.device_policy = static_cast<Falcata::Compressor::AutoDevicePolicy>(device_policy);
  cfg.sign_only = (sign_only != 0);
  cfg.target_threads = target_threads;
  cfg.allow_aot = allow_aot;
  cfg.hybrid_leaf_cutoff = hybrid_leaf_cutoff;
  cfg.gpu_backend = static_cast<Falcata::Compressor::AutoGpuBackend>(gpu_backend);
  cfg.eager_gpu = (eager_gpu != 0);
  cfg.time_budget_s = time_budget_s;
  cfg.parity_atol = parity_atol;
  cfg.cal_data = cal_data;
  cfg.cal_rows = cal_rows;
  cfg.cal_cols = cal_cols;
  auto model = Falcata::Compressor::CompressAuto(*ref, cfg, out_compress_time_s);
  *out_auto = model.release();
  API_END();
}

int FLC_AutoFree(AutoModelHandle handle) {
  API_BEGIN();
  delete reinterpret_cast<Falcata::Compressor::AutoCompressorModel*>(handle);
  API_END();
}

int FLC_AutoPredictFloat32(AutoModelHandle handle,
                           const float* data,
                           int64_t num_rows,
                           int32_t num_cols,
                           int raw_score,
                           int num_threads,
                           int device_override,
                           int data_on_device,
                           int* out_used_device,
                           int64_t* out_len,
                           double* out) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  reinterpret_cast<const Falcata::Compressor::AutoCompressorModel*>(handle)->PredictFloat32(
      data, num_rows, num_cols, raw_score != 0, num_threads, device_override,
      data_on_device != 0, out_used_device, out_len, out);
  API_END();
}

int FLC_AutoPredictFloat64(AutoModelHandle handle,
                           const double* data,
                           int64_t num_rows,
                           int32_t num_cols,
                           int raw_score,
                           int num_threads,
                           int device_override,
                           int data_on_device,
                           int* out_used_device,
                           int64_t* out_len,
                           double* out) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  reinterpret_cast<const Falcata::Compressor::AutoCompressorModel*>(handle)->PredictFloat64(
      data, num_rows, num_cols, raw_score != 0, num_threads, device_override,
      data_on_device != 0, out_used_device, out_len, out);
  API_END();
}

int FLC_AutoGetPlanJsonOwned(AutoModelHandle handle,
                             int64_t* out_len,
                             char** out_buf) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_len);
  CHECK_NOTNULL(out_buf);
  std::string js =
      reinterpret_cast<const Falcata::Compressor::AutoCompressorModel*>(handle)->GetPlanJson();
  std::unique_ptr<char[]> owned(new char[js.size()]);
  if (!js.empty()) {
    std::memcpy(owned.get(), js.data(), js.size());
  }
  *out_len = static_cast<int64_t>(js.size());
  *out_buf = owned.release();
  API_END();
}

int FLC_AutoGetBooster(AutoModelHandle handle,
                       BoosterHandle* out_booster) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_booster);
  auto bst =
      reinterpret_cast<const Falcata::Compressor::AutoCompressorModel*>(handle)->CloneBooster();
  *out_booster = bst.release();
  API_END();
}

int FLC_AutoSerializeOwned(AutoModelHandle handle,
                           int64_t* out_len,
                           char** out_buf) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_len);
  CHECK_NOTNULL(out_buf);
  std::string bytes =
      reinterpret_cast<const Falcata::Compressor::AutoCompressorModel*>(handle)->Serialize();
  std::unique_ptr<char[]> owned(new char[bytes.size()]);
  if (!bytes.empty()) {
    std::memcpy(owned.get(), bytes.data(), bytes.size());
  }
  *out_len = static_cast<int64_t>(bytes.size());
  *out_buf = owned.release();
  API_END();
}

int FLC_AutoDeserialize(const char* data,
                        int64_t len,
                        int eager_gpu,
                        AutoModelHandle* out_auto) {
  API_BEGIN();
  CHECK_NOTNULL(data);
  CHECK_NOTNULL(out_auto);
  std::string bytes(data, static_cast<size_t>(len));
  auto model = Falcata::Compressor::AutoCompressorModel::Deserialize(bytes, eager_gpu != 0);
  *out_auto = model.release();
  API_END();
}
