/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/c_api.h>

#include <Falcata/utils/log.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include "boosting/ensemble_pearson_selector.hpp"
#include "boosting/gbdt.h"
#include "c_api_booster_internal.hpp"
#include "c_api_internal.hpp"

using Falcata::Booster;
using Falcata::FLC_APIHandleException;
using Falcata::GBDT;
using Falcata::Log;

namespace {

constexpr const char* kName = "FLC_EnsembleSelectPearson";

/*! \brief The selected members, with each family's weight split evenly over its members. */
struct Members {
  std::vector<const GBDT*> boosters;
  std::vector<double> weights;
  std::vector<int> iterations;
};

Members SelectMembers(const std::vector<double>& weights, const BoosterHandle* handles, const int* family_ids,
                      const int* num_iterations, int num_members) {
  std::vector<int> count(weights.size(), 0);
  for (int m = 0; m < num_members; ++m) {
    ++count[family_ids[m]];
  }
  for (size_t f = 0; f < weights.size(); ++f) {
    if (weights[f] != 0.0 && count[f] == 0) {  // the merged booster would silently leave it out
      Log::Fatal("%s: family %d was selected but has no member booster", kName, static_cast<int>(f));
    }
  }
  Members out;
  for (int m = 0; m < num_members; ++m) {
    const int f = family_ids[m];
    if (weights[f] == 0.0) {
      continue;
    }
    const GBDT* booster = dynamic_cast<const GBDT*>(reinterpret_cast<const Booster*>(handles[m])->GetBoosting());
    CHECK_NOTNULL(booster);
    out.boosters.push_back(booster);
    out.weights.push_back(weights[f] / count[f]);
    if (num_iterations != nullptr) {
      out.iterations.push_back(num_iterations[m]);
    }
  }
  return out;
}

}  // namespace

bool Falcata::ConvertLinkFamilies(const char* caller, const double* oof, int64_t n_rows, int n_families,
                                  void* const* member_handles, const int* member_family_ids, int num_members,
                                  std::vector<double>* converted, std::vector<uint8_t>* has_link) {
  const size_t N = static_cast<size_t>(n_rows);
  const size_t M = static_cast<size_t>(n_families);
  std::vector<const Booster*> fam_rep(M, nullptr);
  for (int m = 0; m < num_members; ++m) {
    const int fid = member_family_ids[m];
    if (fid < 0 || fid >= n_families) {
      Log::Fatal("%s: member_family_ids[%d]=%d out of range [0, %d)", caller, m, fid, n_families);
    }
    if (fam_rep[static_cast<size_t>(fid)] == nullptr) {
      fam_rep[static_cast<size_t>(fid)] = reinterpret_cast<const Booster*>(member_handles[m]);
    }
  }
  has_link->assign(M, 0u);
  bool any_link = false;
  std::vector<double> col_in;
  std::vector<double> col_out;
  for (size_t j = 0; j < M; ++j) {
    if (fam_rep[j] == nullptr || !fam_rep[j]->HasNonIdentityOutputTransform()) {
      continue;
    }
    if (!any_link) {
      any_link = true;
      converted->assign(oof, oof + N * M);
      col_in.resize(N);
      col_out.resize(N);
    }
    (*has_link)[j] = 1u;
    for (size_t i = 0; i < N; ++i) {
      col_in[i] = oof[i * M + j];
    }
    fam_rep[j]->ConvertOutputScores(n_rows, col_in.data(), col_out.data());
    for (size_t i = 0; i < N; ++i) {
      if (!std::isfinite(col_in[i]) || !std::isfinite(col_out[i])) {
        Log::Fatal("%s: OOF at row %zu, family %zu is non-finite: raw score %g, converted %g", caller, i, j, col_in[i],
                   col_out[i]);
      }
      (*converted)[i * M + j] = col_out[i];
    }
  }
  return any_link;
}

int FLC_EnsembleSelectPearson(const double* oof,
                              const double* y,
                              const double* sample_weight,
                              const uint8_t* fold_ids,
                              int64_t n_rows,
                              int n_models,
                              int method_kind,
                              int top_k,
                              const double* shrinkages,
                              int num_shrinkages,
                              int fit_intercept,
                              const BoosterHandle* member_handles,
                              const int* member_family_ids,
                              const int* member_num_iterations,
                              int num_members,
                              int num_threads,
                              double* out_weights,
                              double* out_intercept,
                              double* out_shrinkage,
                              double* out_correlation,
                              double* out_heldout_correlation,
                              double* out_model_correlations,
                              BoosterHandle* out_merged_booster) {
  API_BEGIN();
  CHECK_NOTNULL(oof);
  CHECK_NOTNULL(y);
  CHECK_NOTNULL(out_weights);
  if (method_kind < 0 || method_kind > 2) {
    Log::Fatal("FLC_EnsembleSelectPearson: method_kind must be 0 (best), 1 (top_k) or 2 (blend), got %d", method_kind);
  }
  if (num_shrinkages < 0 || (num_shrinkages > 0 && shrinkages == nullptr)) {
    Log::Fatal("FLC_EnsembleSelectPearson: shrinkages is null or num_shrinkages (%d) is negative", num_shrinkages);
  }
  if (out_merged_booster != nullptr) {
    *out_merged_booster = nullptr;
  }
  std::vector<double> converted;
  std::vector<uint8_t> has_link;
  if (num_members > 0 && n_rows > 0 && n_models > 0) {
    if (member_handles == nullptr || member_family_ids == nullptr) {
      Log::Fatal("%s: member_handles and member_family_ids are needed for %d members", kName, num_members);
    }
    for (int m = 0; m < num_members; ++m) {
      CHECK_NOTNULL(member_handles[m]);
      const auto* boosting = reinterpret_cast<const Booster*>(member_handles[m])->GetBoosting();
      if (boosting->NumberOfClasses() != 1 || boosting->NumModelPerIteration() != 1) {
        Log::Fatal("%s: members need one output per row", kName);
      }
    }
    if (Falcata::ConvertLinkFamilies(kName, oof, n_rows, n_models, member_handles, member_family_ids, num_members,
                                     &converted, &has_link)) {
      oof = converted.data();
    }
  }
  const auto result = Falcata::pearson_selector::Select(
      oof, y, sample_weight, fold_ids, n_rows, n_models, static_cast<Falcata::pearson_selector::Method>(method_kind),
      top_k, std::vector<double>(shrinkages, shrinkages + num_shrinkages), fit_intercept != 0, num_threads);
  bool selected_link = false;  // scaling and shifting its predictions is not possible inside one booster
  for (size_t f = 0; f < has_link.size(); ++f) {
    selected_link = selected_link || (has_link[f] != 0u && result.weights[f] != 0.0);
  }
  if (num_members > 0 && out_merged_booster != nullptr && !selected_link) {
    const Members members =
        SelectMembers(result.weights, member_handles, member_family_ids, member_num_iterations, num_members);
    *out_merged_booster = new Booster(GBDT::BuildMergedEnsemble(
        members.boosters, members.weights, /*strided_members=*/false, members.iterations, result.intercept));
  }
  std::copy(result.weights.begin(), result.weights.end(), out_weights);
  if (out_intercept != nullptr) *out_intercept = result.intercept;
  if (out_shrinkage != nullptr) *out_shrinkage = result.shrinkage;
  if (out_correlation != nullptr) *out_correlation = result.correlation;
  if (out_heldout_correlation != nullptr) *out_heldout_correlation = result.heldout_correlation;
  if (out_model_correlations != nullptr) {
    std::copy(result.model_correlations.begin(), result.model_correlations.end(), out_model_correlations);
  }
  API_END();
}
