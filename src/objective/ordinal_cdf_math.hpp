/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_OBJECTIVE_ORDINAL_CDF_MATH_HPP_
#define FALCATA_SRC_OBJECTIVE_ORDINAL_CDF_MATH_HPP_

#include <Falcata/meta.h>

#include <cmath>

namespace Falcata {

#ifdef __CUDACC__
#define FALCATA_ORD_HD __host__ __device__ __forceinline__
#else
#define FALCATA_ORD_HD inline
#endif

/*
 * Thresholds are ascending. Output k of objective=ordinal_cdf models a tail probability that shrinks away from zero:
 *   P(y <= t_k)  for t_k <= 0 (the first num_lower outputs)
 *   P(y >= t_k)  for t_k > 0  (the others)
 */

/*! \brief The 0/1 target of threshold t for label y */
FALCATA_ORD_HD double OrdinalTarget(const double y, const double t) {
  return (t > 0.0 ? y >= t : y <= t) ? 1.0 : 0.0;
}

FALCATA_ORD_HD double OrdinalSigmoid(const double x) {
  if (x >= 0.0) {
    return 1.0 / (1.0 + exp(-x));
  }
  const double ex = exp(x);
  return ex / (1.0 + ex);
}

/*! \brief Gradient and Hessian of the binary log loss at raw score x */
FALCATA_ORD_HD void OrdinalGradHess(const double x, const double target, const double weight, score_t* grad,
                                    score_t* hess) {
  const double em = exp(-fabs(x));
  const double denom = 1.0 + em;
  const double p = (x >= 0.0) ? (1.0 / denom) : (em / denom);
  const double h = em / (denom * denom);
  *grad = static_cast<score_t>((p - target) * weight);
  *hess = static_cast<score_t>((h > static_cast<double>(kEpsilon) ? h : static_cast<double>(kEpsilon)) * weight);
}

/*! \brief Binary log loss at raw score x, without overflow for large |x| */
FALCATA_ORD_HD double OrdinalLogLoss(const double x, const double target) {
  return (x > 0.0 ? x : 0.0) - x * target + log1p(exp(-fabs(x)));
}

/*!
 * \brief Raw scores of one row, in[k * in_stride], to consistent tail probabilities, out[k * out_stride]. May run in
 *        place.
 *
 * The outputs are fitted separately, so their sigmoids need not form a distribution. The two thresholds next to zero
 * bound disjoint events: if their probabilities add up to more than 1, both are divided by the sum. From there a
 * running minimum outwards makes each side monotone. Every label bin then has a non-negative probability.
 */
FALCATA_ORD_HD void OrdinalConvertRow(const double* in, const size_t in_stride, double* out, const size_t out_stride,
                                      const int num_outputs, const int num_lower) {
  double lower_cap = 1.0;
  double upper_cap = 1.0;
  if (num_lower > 0 && num_lower < num_outputs) {
    const double lower = OrdinalSigmoid(in[static_cast<size_t>(num_lower - 1) * in_stride]);
    const double upper = OrdinalSigmoid(in[static_cast<size_t>(num_lower) * in_stride]);
    const double sum = lower + upper;
    if (sum > 1.0) {
      lower_cap = lower / sum;
      upper_cap = upper / sum;
    }
  }
  double running = lower_cap;
  for (int k = num_lower - 1; k >= 0; --k) {
    const double p = OrdinalSigmoid(in[static_cast<size_t>(k) * in_stride]);
    running = p > running ? running : p;
    out[static_cast<size_t>(k) * out_stride] = running;
  }
  running = upper_cap;
  for (int k = num_lower; k < num_outputs; ++k) {
    const double p = OrdinalSigmoid(in[static_cast<size_t>(k) * in_stride]);
    running = p > running ? running : p;
    out[static_cast<size_t>(k) * out_stride] = running;
  }
}

/*! \brief Expected value of a row of tail probabilities p[k * stride]: center + sum_k coef[k] * p[k] */
FALCATA_ORD_HD double OrdinalExpectedValue(const double* p, const size_t stride, const double* coef,
                                           const int num_outputs, const double center) {
  double value = center;
  for (int k = 0; k < num_outputs; ++k) {
#ifdef __CUDA_ARCH__
    value = __dadd_rn(value, __dmul_rn(coef[k], p[static_cast<size_t>(k) * stride]));
#else
    value += coef[k] * p[static_cast<size_t>(k) * stride];
#endif
  }
  return value;
}

#undef FALCATA_ORD_HD

}  // namespace Falcata

#endif  // FALCATA_SRC_OBJECTIVE_ORDINAL_CDF_MATH_HPP_
