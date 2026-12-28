/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_SRC_BOOSTING_METAL_METAL_BOOSTING_OPS_HPP_
#define FALCATA_SRC_BOOSTING_METAL_METAL_BOOSTING_OPS_HPP_

#ifdef USE_METAL

#include <Falcata/meta.h>

#include <cstdint>

namespace Falcata {
namespace metal {

enum class MetalCountMetricKind : int {
  kGammaDeviance = 0,
  kPoissonDeviance = 1,
  kMeanGammaDeviance = 2,
  kTweedieDeviance = 3,
  kNegBinNLL = 4,
  kNegBinDeviance = 5,
};

enum class MetalScoreTransformKind : int {
  kIdentity = 0,
  kExp = 1,
};

// Langevin (SGLB) Gaussian gradient noise with exact Philox4x32-10 RNG matching CPU.
// Returns true if executed on Metal GPU, false to fall back to CPU.
bool MetalLangevinAddNoise(data_size_t num_data,
                           int num_planes,
                           double noise_std,
                           int iter,
                           uint32_t seed,
                           const label_t* weights,
                           score_t* gradients);

// Nesterov lookahead update: dst[i] = cur_f[i] + beta * (cur_f[i] - prev_f[i]).
// Returns true if executed on Metal GPU, false to fall back to CPU.
bool MetalNesterovUpdateLookahead(int64_t total_size,
                                  const double* cur_f,
                                  const double* prev_f,
                                  double beta,
                                  double* dst);

// Nesterov adaptive restart inner product: sum_i gradients[i] * (cur_f[i] - prev_f[i]).
// Returns true if executed on Metal GPU, false to fall back to CPU.
bool MetalNesterovGradDot(int64_t total_size,
                          const double* cur_f,
                          const double* prev_f,
                          const score_t* gradients,
                          double* out_dot);

// Negative Binomial gradients & hessians on Metal GPU.
bool MetalNegBinGetGradients(data_size_t num_data,
                             const double* score,
                             const label_t* label,
                             const label_t* weights,
                             double r,
                             score_t* gradients,
                             score_t* hessians);

// Negative Binomial profile-MLE Newton step sums (sum_g, sum_h, sum_hf) on Metal GPU.
bool MetalNegBinProfileMLESums(data_size_t num_data,
                               const double* score,
                               const label_t* label,
                               const label_t* weights,
                               double r,
                               double log_r,
                               double psi_r,
                               double psi1_r,
                               double* out_sum_g,
                               double* out_sum_h,
                               double* out_sum_hf);

// Count / deviance / NegBin metric reduction on Metal GPU.
bool MetalCountDevianceReduce(MetalCountMetricKind kind,
                              data_size_t num_data,
                              const double* score,
                              const label_t* label,
                              const label_t* weights,
                              MetalScoreTransformKind transform,
                              double param,
                              double* out_sum_loss);

// Survival AFT gradients & hessians on Metal GPU (dist: 0=Normal, 1=Logistic, 2=Extreme).
bool MetalSurvivalAFTGetGradients(data_size_t num_data,
                                  int dist_type,
                                  double scale,
                                  const double* score,
                                  const label_t* label,
                                  const label_t* label_upper_bound,
                                  const label_t* weights,
                                  score_t* gradients,
                                  score_t* hessians);

// Survival AFT negative log-likelihood reduction on Metal GPU.
// Sets *out_has_nonfinite = true if any positive-weight row has a non-finite score.
bool MetalSurvivalAFTNLL(data_size_t num_data,
                         int dist_type,
                         double scale,
                         const double* score,
                         const label_t* label,
                         const label_t* label_upper_bound,
                         const label_t* weights,
                         double* out_sum_loss,
                         bool* out_has_nonfinite);

// Survival Cox proportional hazards (Breslow ties) gradients & hessians on Metal GPU.
// Sets *out_has_nonfinite = true if any row has a non-finite score.
bool MetalSurvivalCoxGetGradients(data_size_t num_data,
                                  const double* score,
                                  const label_t* weights,
                                  const data_size_t* sort_order,
                                  const data_size_t* tie_first,
                                  const data_size_t* tie_last,
                                  const double* sorted_w,
                                  const double* sorted_event_w,
                                  score_t* gradients,
                                  score_t* hessians,
                                  bool* out_has_nonfinite);

// Survival Cox Breslow negative partial log-likelihood reduction on Metal GPU.
// Sets *out_has_nonfinite = true if any row has a non-finite score.
bool MetalSurvivalCoxNLL(data_size_t num_data,
                         const double* score,
                         const label_t* weights,
                         const data_size_t* sort_order,
                         const data_size_t* tie_first,
                         const double* sorted_w,
                         const double* sorted_event_w,
                         double* out_nll,
                         bool* out_has_nonfinite);

}  // namespace metal
}  // namespace Falcata

#endif  // USE_METAL
#endif  // FALCATA_SRC_BOOSTING_METAL_METAL_BOOSTING_OPS_HPP_
