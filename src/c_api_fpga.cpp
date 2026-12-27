/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/c_api.h>

#include <cinttypes>
#include <cstring>
#include <string>

#include "boosting/gbdt.h"
#include "c_api_booster_internal.hpp"
#include "c_api_internal.hpp"
#include "fpga/fpga_export.hpp"

using Falcata::FLC_APIHandleException;

namespace Falcata {

void Booster::ExportFpga(const char* options_json,
                         const char* out_dir,
                         const float* calib_data,
                         int32_t calib_nrow,
                         int32_t calib_ncol,
                         int64_t report_buf_len,
                         int64_t* out_report_len,
                         char* out_report_json) const {
  SHARED_LOCK(mutex_);
  const GBDT* gbdt = dynamic_cast<const GBDT*>(boosting_.get());
  if (gbdt == nullptr) {
    Log::Fatal("FPGA export: booster does not contain a GBDT/RF model");
  }
  const FpgaExport::FpgaExportOptions opts =
      FpgaExport::ParseFpgaExportOptions(options_json);
  FpgaExport::FpgaExportReport report;
  FpgaExport::ExportBoosterToFpga(
      *gbdt, opts, std::string(out_dir), calib_data, calib_nrow, calib_ncol, &report);

  const int64_t needed = static_cast<int64_t>(report.report_json.size()) + 1;
  if (out_report_len != nullptr) {
    *out_report_len = needed;
  }
  if (out_report_json != nullptr && report_buf_len > 0) {
    if (report_buf_len >= needed) {
      std::memcpy(out_report_json, report.report_json.c_str(), static_cast<size_t>(needed));
    } else {
      std::memcpy(out_report_json, report.report_json.c_str(), static_cast<size_t>(report_buf_len - 1));
      out_report_json[report_buf_len - 1] = '\0';
    }
  }
}

}  // namespace Falcata

int FLC_BoosterExportFpga(BoosterHandle handle,
                          const char* options_json,
                          const char* out_dir,
                          const float* calib_data,
                          int32_t calib_nrow,
                          int32_t calib_ncol,
                          int64_t report_buf_len,
                          int64_t* out_report_len,
                          char* out_report_json) {
  API_BEGIN();
  CHECK_NOTNULL(handle);
  CHECK_NOTNULL(out_dir);
  if (calib_nrow < 0 || calib_ncol < 0) {
    Falcata::Log::Fatal("FPGA export: calib_nrow (%d) and calib_ncol (%d) must be non-negative",
                        calib_nrow, calib_ncol);
  }
  if (calib_nrow > 0 && calib_data == nullptr) {
    Falcata::Log::Fatal("FPGA export: calib_data is NULL with calib_nrow=%d", calib_nrow);
  }
  if (calib_data != nullptr && calib_nrow == 0 && calib_ncol > 0) {
    // Allowed empty calibration matrix.
  }
  if (report_buf_len < 0) {
    Falcata::Log::Fatal("FPGA export: report_buf_len (%" PRId64 ") must be non-negative",
                        static_cast<int64_t>(report_buf_len));
  }
  const Falcata::Booster* ref = reinterpret_cast<const Falcata::Booster*>(handle);
  ref->ExportFpga(options_json, out_dir, calib_data, calib_nrow, calib_ncol,
                  report_buf_len, out_report_len, out_report_json);
  API_END();
}

int falcata_export_fpga(BoosterHandle model,
                        const char* options,
                        const char* out_dir) {
  return FLC_BoosterExportFpga(model, options, out_dir, nullptr, 0, 0, 0, nullptr, nullptr);
}
