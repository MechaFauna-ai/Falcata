/*!
 * Copyright (c) 2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 *
 * The loss an objective minimizes, row by row, shared by the CPU and the CUDA
 * code (oob_early_stopping_window). Each formula is the antiderivative of that
 * objective's gradient, up to a constant that depends on the label alone.
 */
#ifndef FALCATA_POINTWISE_LOSS_H_
#define FALCATA_POINTWISE_LOSS_H_

#include <Falcata/meta.h>
#include <Falcata/tree_split_math.h>

#include <cmath>

namespace Falcata {

struct PointwiseLoss {
  enum class Kind : int {
    kL2 = 0,
    kL1 = 1,
    kHuber = 2,               // param: alpha
    kFair = 3,                // param: c
    kPoisson = 4,
    kQuantile = 5,            // param: alpha
    kMAPE = 6,
    kGamma = 7,
    kTweedie = 8,             // param: variance power, in [1, 2)
    kNegativeBinomial = 9,    // param: dispersion r
    kBinary = 10,             // param: sigmoid; param2 / param3: focal exponent of positives / negatives; margin
    kCrossEntropy = 11,       // param: sigmoid (labels in [0, 1])
    kCrossEntropyLambda = 12  // the row weight is part of the loss
  };
  Kind kind = Kind::kL2;
  double param = 1.0;
  double param2 = 0.0;
  double param3 = 0.0;
  /*! \brief kBinary: shift of the positives' margin */
  double margin = 0.0;
  /*! \brief kBinary: the objective's class weights */
  double positive_weight = 1.0;
  double negative_weight = 1.0;
  /*! \brief the scores fit sign(label) * sqrt(|label|) */
  bool sqrt_label = false;

  bool operator==(const PointwiseLoss& other) const {
    return kind == other.kind && param == other.param && param2 == other.param2 && param3 == other.param3 &&
           margin == other.margin && positive_weight == other.positive_weight &&
           negative_weight == other.negative_weight && sqrt_label == other.sqrt_label;
  }

  /*! \brief whether Value() already holds the row weight */
  FLC_HOSTDEV bool WeightInLoss() const { return kind == Kind::kCrossEntropyLambda; }

  /*! \brief log(1 + exp(x)) */
  FLC_HOSTDEV static double Softplus(double x) {
    return x > 0.0 ? x + log1p(exp(-x)) : log1p(exp(x));
  }

  /*! \brief Loss of one row. weight is read by kCrossEntropyLambda alone */
  FLC_HOSTDEV double Value(double score, double label, double weight) const {
    if (sqrt_label) {
      label = static_cast<label_t>(label >= 0.0 ? sqrt(label) : -sqrt(-label));  // as the objective stores it
    }
    const double diff = score - label;
    const double abs_diff = fabs(diff);
    switch (kind) {
      case Kind::kL2:
        return 0.5 * diff * diff;
      case Kind::kL1:
        return abs_diff;
      case Kind::kHuber:
        return abs_diff <= param ? 0.5 * diff * diff : param * (abs_diff - 0.5 * param);
      case Kind::kFair: {
        const double x = abs_diff / param;
        // the series where x - log1p(x) cancels
        const double h = x < 1e-4 ? x * x * (0.5 - x * (1.0 / 3.0 - 0.25 * x)) : x - log1p(x);
        return param * param * h;
      }
      case Kind::kPoisson:
        return exp(score) - label * score;
      case Kind::kQuantile:
        return diff >= 0.0 ? (1.0 - param) * diff : -param * diff;
      case Kind::kMAPE:
        return abs_diff / fmax(1.0, fabs(label));
      case Kind::kGamma:
        return score + label * exp(-score);
      case Kind::kTweedie: {
        // expm1: without the constant 1 / (2 - param), which would swamp the loss near param = 2
        const double a = expm1((2.0 - param) * score) / (2.0 - param);
        if (label == 0.0) {
          return a;
        }
        return a - label * (param == 1.0 ? score : expm1((1.0 - param) * score) / (1.0 - param));
      }
      case Kind::kNegativeBinomial: {
        const double delta = score - log(param);
        return param * Softplus(delta) + label * Softplus(-delta);
      }
      case Kind::kBinary: {
        const bool is_pos = label > 0.0;
        const double x = is_pos ? param * score - margin : -param * score;
        const double gamma = is_pos ? param2 : param3;
        double loss = Softplus(-x);
        if (gamma > 0.0) {
          loss *= exp(-gamma * Softplus(x));
        }
        return loss * (is_pos ? positive_weight : negative_weight);
      }
      case Kind::kCrossEntropy:
        // both terms on their own: Softplus(x) - label * x cancels for confident scores
        return label * Softplus(-param * score) + (1.0 - label) * Softplus(param * score);
      case Kind::kCrossEntropyLambda: {
        const double u = weight * Softplus(score);
        double loss = (1.0 - label) * u;
        if (label > 0.0) {
          // -log(1 - exp(-u)); for a tiny u that is -log(u), with log(softplus(score)) = score there
          loss -= label * (u > 1.0 ? log1p(-exp(-u)) : u > 1e-12 ? log(-expm1(-u)) : log(weight) + fmin(score, log(Softplus(score) + 1e-300)));
        }
        return loss;
      }
    }
    return 0.0;
  }
};

}  // namespace Falcata

#endif  // FALCATA_POINTWISE_LOSS_H_
