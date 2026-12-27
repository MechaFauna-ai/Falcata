/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#include <Falcata/c_api.h>
#include <Falcata/dataset.h>
#include <Falcata/utils/log.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

#include "c_api_internal.hpp"

using Falcata::FLC_APIHandleException;

int FLC_DatasetCreateFromPackedBits(const uint8_t* data,
                                    int32_t nrow,
                                    int32_t ncol,
                                    int32_t bits_per_value,
                                    int32_t row_major,
                                    int32_t bitorder_msb,
                                    int32_t missing_code,
                                    const char* parameters,
                                    DatasetHandle* out) {
  API_BEGIN();
  if (out == nullptr) {
    Falcata::Log::Fatal("FLC_DatasetCreateFromPackedBits: out handle cannot be null.");
  }
  auto ds = Falcata::Dataset::CreateFromPackedBits(data, nrow, ncol, bits_per_value, row_major,
                                                   bitorder_msb, missing_code, parameters);
  *out = ds.release();
  API_END();
}

int FLC_DatasetCreateFromPlinkBed(const char* bed_path,
                                  const char* bim_path,
                                  const char* fam_path,
                                  int32_t n_samples,
                                  int32_t n_variants,
                                  int32_t a1_dosage,
                                  int32_t load_fam_label,
                                  const char* parameters,
                                  DatasetHandle* out) {
  API_BEGIN();
  if (out == nullptr) {
    Falcata::Log::Fatal("FLC_DatasetCreateFromPlinkBed: out handle cannot be null.");
  }
  auto ds = Falcata::Dataset::CreateFromPlinkBed(bed_path, bim_path, fam_path, n_samples, n_variants,
                                                 a1_dosage, load_fam_label, parameters);
  *out = ds.release();
  API_END();
}

int FLC_DatasetCreateFromPlinkPgen(const char* pgen_path,
                                   const char* pvar_path,
                                   const char* psam_path,
                                   int32_t n_samples,
                                   int32_t n_variants,
                                   const char* parameters,
                                   DatasetHandle* out) {
  API_BEGIN();
  if (out == nullptr) {
    Falcata::Log::Fatal("FLC_DatasetCreateFromPlinkPgen: out handle cannot be null.");
  }
  auto ds = Falcata::Dataset::CreateFromPlinkPgen(pgen_path, pvar_path, psam_path,
                                                  n_samples, n_variants, parameters);
  *out = ds.release();
  API_END();
}

int FLC_DatasetGetFeatureBitWidths(DatasetHandle handle,
                                   uint8_t* out_bit_widths,
                                   int32_t buffer_len,
                                   int32_t* out_num_features,
                                   uint64_t* out_host_bytes) {
  API_BEGIN();
  if (handle == nullptr) {
    Falcata::Log::Fatal("FLC_DatasetGetFeatureBitWidths: dataset handle cannot be null.");
  }
  const auto* ds = reinterpret_cast<const Falcata::Dataset*>(handle);
  std::vector<uint8_t> bts;
  uint64_t total_bytes = 0;
  ds->GetFeatureBitWidths(out_bit_widths != nullptr ? &bts : nullptr, &total_bytes);
  if (out_num_features != nullptr) {
    *out_num_features = ds->num_total_features();
  }
  if (out_host_bytes != nullptr) {
    *out_host_bytes = total_bytes;
  }
  if (out_bit_widths != nullptr) {
    const int32_t n_copy = std::min<int32_t>(buffer_len, static_cast<int32_t>(bts.size()));
    if (n_copy > 0) {
      std::memcpy(out_bit_widths, bts.data(), static_cast<size_t>(n_copy));
    }
  }
  API_END();
}
