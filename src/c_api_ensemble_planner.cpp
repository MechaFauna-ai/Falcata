/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/c_api.h>
#include <Falcata/utils/log.h>

#include <cstdint>
#include <cstring>
#include <string>

#include "boosting/diverse_ensemble_planner.hpp"
#include "c_api_internal.hpp"

using Falcata::CheckedMulI64;
using Falcata::FLC_APIHandleException;
using Falcata::Log;

int FLC_EnsemblePlanAutoGating(
    const char* request_json,
    const char* base_params_str,
    int64_t buffer_len,
    int64_t* out_len,
    char* out_str) {
  API_BEGIN();
  CHECK_NOTNULL(request_json);
  CHECK_NOTNULL(out_len);
  if (buffer_len < 0) {
    Log::Fatal("FLC_EnsemblePlanAutoGating: buffer_len must be >= 0, got %" PRId64, buffer_len);
  }
  const std::string json = Falcata::PlanEnsembleAutoGatingJSON(request_json, base_params_str);
  *out_len = static_cast<int64_t>(json.size()) + 1;
  if (*out_len <= buffer_len && out_str != nullptr) {
    std::memcpy(out_str, json.c_str(), static_cast<size_t>(*out_len));
  }
  API_END();
}

int FLC_EnsembleClassifySpecs(
    const char* task,
    const char* default_device_type,
    const char* base_params_str,
    int num_specs,
    const char* const* spec_names,
    const char* const* spec_params_strs,
    const int32_t* explicit_archetypes,
    const uint32_t* spec_input_flags,
    int32_t* out_archetype_ids,
    int32_t* out_boosting_kinds,
    uint32_t* out_spec_flags,
    uint32_t* out_compat_flags) {
  API_BEGIN();
  CHECK_NOTNULL(task);
  Falcata::ClassifyEnsembleSpecs(
      task,
      default_device_type,
      base_params_str,
      num_specs,
      spec_names,
      spec_params_strs,
      explicit_archetypes,
      spec_input_flags,
      out_archetype_ids,
      out_boosting_kinds,
      out_spec_flags,
      out_compat_flags);
  API_END();
}

int FLC_EnsembleBuildSpecFeatureMasks(
    int n_raw,
    int n_after_ctr,
    int n_after_fp_inter,
    int n_after_fp,
    int n_after_oblique,
    int n_total_cols,
    const int8_t* sparse_mask,
    int sparse_mask_len,
    int oblique_uses_orig_num,
    int fp_num_groupby,
    int fp_groupby_stride,
    int num_specs,
    const uint32_t* spec_mask_flags,
    int8_t* out_masks,
    int* out_any_masked) {
  API_BEGIN();
  if (num_specs > 0 && n_total_cols > 0) {
    (void)CheckedMulI64(static_cast<int64_t>(num_specs),
                        static_cast<int64_t>(n_total_cols),
                        "FLC_EnsembleBuildSpecFeatureMasks");
  }
  Falcata::BuildEnsembleSpecFeatureMasks(
      n_raw,
      n_after_ctr,
      n_after_fp_inter,
      n_after_fp,
      n_after_oblique,
      n_total_cols,
      sparse_mask,
      sparse_mask_len,
      oblique_uses_orig_num != 0,
      fp_num_groupby,
      fp_groupby_stride,
      num_specs,
      spec_mask_flags,
      out_masks,
      out_any_masked);
  API_END();
}
