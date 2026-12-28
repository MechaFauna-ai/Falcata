/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#include <Falcata/c_api.h>

#include "boosting/hurdle_reconcile.hpp"
#include "c_api_internal.hpp"

using Falcata::FLC_APIHandleException;

int FLC_HurdleReconcile(const void* p_pos,
                        const void* p_neg,
                        const void* mag_pos,
                        const void* mag_neg,
                        int data_type,
                        int64_t nrow,
                        int32_t num_seeds,
                        int64_t row_stride,
                        int64_t seed_stride,
                        int policy,
                        int is_device,
                        int device_id,
                        void* cuda_stream,
                        int num_threads,
                        double* out_masses,
                        double* out_cond_means,
                        double* out_signed_mean,
                        int64_t* out_excess_count,
                        double* out_max_excess) {
  API_BEGIN();
  if (is_device != 0 && is_device != 1) {
    Falcata::Log::Fatal("FLC_HurdleReconcile: is_device (%d) must be 0 or 1", is_device);
  }
  const Falcata::HurdleInputs in{p_pos, p_neg, mag_pos, mag_neg, data_type, nrow, num_seeds, row_stride, seed_stride};
  const Falcata::HurdleOutputs out{out_masses, out_cond_means, out_signed_mean};
  const Falcata::HurdleExcessStats stats =
      Falcata::HurdleReconcile(in, policy, is_device, device_id, cuda_stream, num_threads, out);
  if (out_excess_count != nullptr) {
    *out_excess_count = stats.count;
  }
  if (out_max_excess != nullptr) {
    *out_max_excess = stats.max;
  }
  API_END();
}

int FLC_HurdleReconcileEx(const void* p_pos,
                          const void* p_neg,
                          const void* mag_pos,
                          const void* mag_neg,
                          int data_type,
                          int64_t nrow,
                          int32_t num_seeds,
                          int64_t row_stride,
                          int64_t seed_stride,
                          int policy,
                          int device_mode,
                          int device_id,
                          void* cuda_stream,
                          int num_threads,
                          double* out_masses,
                          double* out_cond_means,
                          double* out_signed_mean,
                          int64_t* out_excess_count,
                          double* out_max_excess) {
  API_BEGIN();
  const Falcata::HurdleInputs in{p_pos, p_neg, mag_pos, mag_neg, data_type, nrow, num_seeds, row_stride, seed_stride};
  const Falcata::HurdleOutputs out{out_masses, out_cond_means, out_signed_mean};
  const Falcata::HurdleExcessStats stats =
      Falcata::HurdleReconcile(in, policy, device_mode, device_id, cuda_stream, num_threads, out);
  if (out_excess_count != nullptr) {
    *out_excess_count = stats.count;
  }
  if (out_max_excess != nullptr) {
    *out_max_excess = stats.max;
  }
  API_END();
}
