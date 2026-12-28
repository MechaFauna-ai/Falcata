/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_INCLUDE_FALCATA_UTILS_TOMEK_LINKS_HPP_
#define FALCATA_INCLUDE_FALCATA_UTILS_TOMEK_LINKS_HPP_

#include <cstdint>

namespace Falcata {

/*!
 * \brief Exact 2-pass minority-seeded Tomek Links detector on CPU (OpenMP).
 *
 * Outputs a uint8_t row_mult vector `out_keep_mult[0..num_rows-1]` where:
 *   - 1 = keep row
 *   - 0 = removed Tomek link
 * so the result plugs directly into FLC_BoosterSetRowMult or composes with
 * other row_mult masks via saturating multiplication.
 *
 * \param X              row-major float32 feature matrix (num_rows x num_features)
 * \param y              binary label vector (num_rows; > 0.5 treated as positive)
 * \param num_rows       number of rows
 * \param num_features   number of features
 * \param standardize    if non-zero, z-score each feature ignoring non-finite values
 * \param remove_mode    0 = remove majority endpoint only; 1 = remove both endpoints
 * \param out_keep_mult  output uint8_t buffer of length num_rows (1=keep, 0=remove)
 * \param out_num_links  optional output count of Tomek link pairs detected
 * \param out_elapsed_ms optional output wall-clock milliseconds
 */
void FindTomekLinksCPU(const float* X,
                       const float* y,
                       int32_t num_rows,
                       int32_t num_features,
                       int standardize,
                       int remove_mode,
                       uint8_t* out_keep_mult,
                       int32_t* out_num_links,
                       double* out_elapsed_ms,
                       const uint8_t* fold_ids = nullptr,
                       uint8_t* out_exempt_fold = nullptr);

#ifdef USE_CUDA
/*!
 * \brief Exact 2-pass minority-seeded Tomek Links detector on CUDA.
 *
 * Same interface and semantics as FindTomekLinksCPU (outputs uint8_t keep_mult: 1=keep, 0=remove).
 */
void FindTomekLinksCUDA(const float* X,
                        const float* y,
                        int32_t num_rows,
                        int32_t num_features,
                        int standardize,
                        int remove_mode,
                        uint8_t* out_keep_mult,
                        int32_t* out_num_links,
                        double* out_elapsed_ms,
                        const uint8_t* fold_ids = nullptr,
                        uint8_t* out_exempt_fold = nullptr);
#endif  // USE_CUDA

#ifdef USE_METAL
/*!
 * \brief Exact 2-pass minority-seeded Tomek Links detector on Apple Metal GPU.
 *
 * Same interface and semantics as FindTomekLinksCPU (outputs uint8_t keep_mult: 1=keep, 0=remove).
 */
void FindTomekLinksMetal(const float* X,
                         const float* y,
                         int32_t num_rows,
                         int32_t num_features,
                         int standardize,
                         int remove_mode,
                         uint8_t* out_keep_mult,
                         int32_t* out_num_links,
                         double* out_elapsed_ms,
                         const uint8_t* fold_ids = nullptr,
                         uint8_t* out_exempt_fold = nullptr);
#endif  // USE_METAL

/*!
 * \brief Dispatch Tomek Links detection to GPU or CPU.
 *
 * \param device_type      0 = auto (CUDA or Metal if available, else CPU),
 *                         1 = CPU, 2 = CUDA (fatal if built without CUDA),
 *                         3 = Metal (fatal if built without Metal).
 * \param fold_ids         optional uint8_t CV fold assignments; when provided with ``out_exempt_fold``,
 *                         records the partner's fold for cross-fold removed rows (255 = no exemption) so
 *                         CV members do not drop training rows solely due to a held-out fold partner.
 * \param out_exempt_fold  optional uint8_t output buffer of length num_rows (255 = none, 0..254 = exempt fold)
 */
void FindTomekLinks(const float* X,
                    const float* y,
                    int32_t num_rows,
                    int32_t num_features,
                    int standardize,
                    int remove_mode,
                    int device_type,
                    uint8_t* out_keep_mult,
                    int32_t* out_num_links,
                    double* out_elapsed_ms,
                    const uint8_t* fold_ids = nullptr,
                    uint8_t* out_exempt_fold = nullptr);

}  // namespace Falcata

#endif  // FALCATA_INCLUDE_FALCATA_UTILS_TOMEK_LINKS_HPP_
