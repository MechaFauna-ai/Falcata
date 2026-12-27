/*!
 * Copyright (c) 2022-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2022-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */

#ifdef USE_CUDA

#include <vector>

#include "cuda_regression_metric.hpp"

namespace Falcata {

template <typename HOST_METRIC, typename CUDA_METRIC>
std::vector<double> CUDARegressionMetricInterface<HOST_METRIC, CUDA_METRIC>::Eval(const double* score, const ObjectiveFunction* objective) const {
  const double* score_convert = score;
  if (objective != nullptr && objective->NeedConvertOutputCUDA()) {
    this->score_convert_buffer_.Resize(static_cast<size_t>(this->num_data_) * static_cast<size_t>(this->num_class_));
    score_convert = objective->ConvertOutputCUDA(this->num_data_, score, this->score_convert_buffer_.RawData());
  }
  double sum_loss = 0.0, sum_weight = 0.0;
  this->LaunchEvalKernel(score_convert, &sum_loss, &sum_weight);
  const double eval_score = this->AverageLoss(sum_loss, sum_weight);
  return std::vector<double>{eval_score};
}

CUDARMSEMetric::CUDARMSEMetric(const Config& config): CUDARegressionMetricInterface<RMSEMetric, CUDARMSEMetric>(config) {}

CUDAL2Metric::CUDAL2Metric(const Config& config): CUDARegressionMetricInterface<L2Metric, CUDAL2Metric>(config) {}

CUDAQuantileMetric::CUDAQuantileMetric(const Config& config): CUDARegressionMetricInterface<QuantileMetric, CUDAQuantileMetric>(config), alpha_(config.alpha) {}

CUDAL1Metric::CUDAL1Metric(const Config& config): CUDARegressionMetricInterface<L1Metric, CUDAL1Metric>(config) {}

CUDAHuberLossMetric::CUDAHuberLossMetric(const Config& config): CUDARegressionMetricInterface<HuberLossMetric, CUDAHuberLossMetric>(config), alpha_(config.alpha) {}

CUDAFairLossMetric::CUDAFairLossMetric(const Config& config): CUDARegressionMetricInterface<FairLossMetric, CUDAFairLossMetric>(config) , fair_c_(config.fair_c) {}

CUDAPoissonMetric::CUDAPoissonMetric(const Config& config): CUDARegressionMetricInterface<PoissonMetric, CUDAPoissonMetric>(config) {}

std::vector<double> CUDAPoissonMetric::Eval(const double* score, const ObjectiveFunction* objective) const {
  double sum_loss = 0.0, sum_weight = 0.0;
  if (objective != nullptr) {
    double transform_param = 0.0;
    const ObjectiveFunction::CUDAOutputTransform transform = objective->GetCUDAOutputTransform(&transform_param);
    if (transform == ObjectiveFunction::CUDAOutputTransform::kExp) {
      this->LaunchEvalKernelFusedExp(score, &sum_loss, &sum_weight);
      return std::vector<double>{this->AverageLoss(sum_loss, sum_weight)};
    } else if (transform != ObjectiveFunction::CUDAOutputTransform::kIdentity) {
      this->score_convert_buffer_.Resize(static_cast<size_t>(this->num_data_) * static_cast<size_t>(this->num_class_));
      const double* score_convert = objective->ConvertOutputCUDA(this->num_data_, score, this->score_convert_buffer_.RawData());
      this->LaunchEvalKernel(score_convert, &sum_loss, &sum_weight);
      return std::vector<double>{this->AverageLoss(sum_loss, sum_weight)};
    }
  }
  this->LaunchEvalKernel(score, &sum_loss, &sum_weight);
  return std::vector<double>{this->AverageLoss(sum_loss, sum_weight)};
}

CUDAMAPEMetric::CUDAMAPEMetric(const Config& config): CUDARegressionMetricInterface<MAPEMetric, CUDAMAPEMetric>(config) {}

CUDAGammaMetric::CUDAGammaMetric(const Config& config): CUDARegressionMetricInterface<GammaMetric, CUDAGammaMetric>(config) {}

CUDAGammaDevianceMetric::CUDAGammaDevianceMetric(const Config& config): CUDARegressionMetricInterface<GammaDevianceMetric, CUDAGammaDevianceMetric>(config) {}

CUDATweedieMetric::CUDATweedieMetric(const Config& config): CUDARegressionMetricInterface<TweedieMetric, CUDATweedieMetric>(config) , tweedie_variance_power_(config.tweedie_variance_power) {}

CUDAPoissonDevianceMetric::CUDAPoissonDevianceMetric(const Config& config)
    : CUDARegressionMetricInterface<PoissonDevianceMetric, CUDAPoissonDevianceMetric>(config) {}

std::vector<double> CUDAPoissonDevianceMetric::Eval(const double* score, const ObjectiveFunction* objective) const {
  double sum_loss = 0.0, sum_weight = 0.0;
  if (objective != nullptr) {
    double transform_param = 0.0;
    const ObjectiveFunction::CUDAOutputTransform transform = objective->GetCUDAOutputTransform(&transform_param);
    if (transform == ObjectiveFunction::CUDAOutputTransform::kExp) {
      this->LaunchEvalKernelFusedExp(score, &sum_loss, &sum_weight);
      return std::vector<double>{this->AverageLoss(sum_loss, sum_weight)};
    } else if (transform != ObjectiveFunction::CUDAOutputTransform::kIdentity) {
      this->score_convert_buffer_.Resize(static_cast<size_t>(this->num_data_) * static_cast<size_t>(this->num_class_));
      const double* score_convert = objective->ConvertOutputCUDA(this->num_data_, score, this->score_convert_buffer_.RawData());
      this->LaunchEvalKernel(score_convert, &sum_loss, &sum_weight);
      return std::vector<double>{this->AverageLoss(sum_loss, sum_weight)};
    }
  }
  this->LaunchEvalKernel(score, &sum_loss, &sum_weight);
  return std::vector<double>{this->AverageLoss(sum_loss, sum_weight)};
}

CUDAMeanGammaDevianceMetric::CUDAMeanGammaDevianceMetric(const Config& config)
    : CUDARegressionMetricInterface<MeanGammaDevianceMetric, CUDAMeanGammaDevianceMetric>(config) {}

std::vector<double> CUDAMeanGammaDevianceMetric::Eval(const double* score, const ObjectiveFunction* objective) const {
  double sum_loss = 0.0, sum_weight = 0.0;
  if (objective != nullptr) {
    double transform_param = 0.0;
    const ObjectiveFunction::CUDAOutputTransform transform = objective->GetCUDAOutputTransform(&transform_param);
    if (transform == ObjectiveFunction::CUDAOutputTransform::kExp) {
      this->LaunchEvalKernelFusedExp(score, &sum_loss, &sum_weight);
      return std::vector<double>{this->AverageLoss(sum_loss, sum_weight)};
    } else if (transform != ObjectiveFunction::CUDAOutputTransform::kIdentity) {
      this->score_convert_buffer_.Resize(static_cast<size_t>(this->num_data_) * static_cast<size_t>(this->num_class_));
      const double* score_convert = objective->ConvertOutputCUDA(this->num_data_, score, this->score_convert_buffer_.RawData());
      this->LaunchEvalKernel(score_convert, &sum_loss, &sum_weight);
      return std::vector<double>{this->AverageLoss(sum_loss, sum_weight)};
    }
  }
  this->LaunchEvalKernel(score, &sum_loss, &sum_weight);
  return std::vector<double>{this->AverageLoss(sum_loss, sum_weight)};
}

CUDATweedieDevianceMetric::CUDATweedieDevianceMetric(const Config& config): CUDARegressionMetricInterface<TweedieDevianceMetric, CUDATweedieDevianceMetric>(config), tweedie_variance_power_(config.tweedie_variance_power) {}

std::vector<double> CUDATweedieDevianceMetric::Eval(const double* score, const ObjectiveFunction* objective) const {
  double sum_loss = 0.0, sum_weight = 0.0;
  if (objective != nullptr) {
    double transform_param = 0.0;
    const ObjectiveFunction::CUDAOutputTransform transform = objective->GetCUDAOutputTransform(&transform_param);
    if (transform == ObjectiveFunction::CUDAOutputTransform::kExp) {
      this->LaunchEvalKernelFusedExp(score, &sum_loss, &sum_weight);
      return std::vector<double>{this->AverageLoss(sum_loss, sum_weight)};
    } else if (transform != ObjectiveFunction::CUDAOutputTransform::kIdentity) {
      this->score_convert_buffer_.Resize(static_cast<size_t>(this->num_data_) * static_cast<size_t>(this->num_class_));
      const double* score_convert = objective->ConvertOutputCUDA(this->num_data_, score, this->score_convert_buffer_.RawData());
      this->LaunchEvalKernel(score_convert, &sum_loss, &sum_weight);
      return std::vector<double>{this->AverageLoss(sum_loss, sum_weight)};
    }
  }
  this->LaunchEvalKernel(score, &sum_loss, &sum_weight);
  return std::vector<double>{this->AverageLoss(sum_loss, sum_weight)};
}

CUDANegBinMetric::CUDANegBinMetric(const Config& config): CUDARegressionMetricInterface<NegBinMetric, CUDANegBinMetric>(config), default_dispersion_(config.negbin_dispersion), active_dispersion_(config.negbin_dispersion) {}

std::vector<double> CUDANegBinMetric::Eval(const double* score, const ObjectiveFunction* objective) const {
  active_dispersion_ = (objective != nullptr && objective->GetNegBinDispersion() > 0.0)
                           ? objective->GetNegBinDispersion()
                           : default_dispersion_;
  double sum_loss = 0.0, sum_weight = 0.0;
  if (objective != nullptr) {
    double transform_param = 0.0;
    const ObjectiveFunction::CUDAOutputTransform transform = objective->GetCUDAOutputTransform(&transform_param);
    if (transform == ObjectiveFunction::CUDAOutputTransform::kExp) {
      this->LaunchEvalKernelFusedExp(score, &sum_loss, &sum_weight);
      return std::vector<double>{this->AverageLoss(sum_loss, sum_weight)};
    } else if (transform != ObjectiveFunction::CUDAOutputTransform::kIdentity) {
      this->score_convert_buffer_.Resize(static_cast<size_t>(this->num_data_) * static_cast<size_t>(this->num_class_));
      const double* score_convert = objective->ConvertOutputCUDA(this->num_data_, score, this->score_convert_buffer_.RawData());
      this->LaunchEvalKernel(score_convert, &sum_loss, &sum_weight);
      return std::vector<double>{this->AverageLoss(sum_loss, sum_weight)};
    }
  }
  this->LaunchEvalKernel(score, &sum_loss, &sum_weight);
  return std::vector<double>{this->AverageLoss(sum_loss, sum_weight)};
}

CUDANegBinDevianceMetric::CUDANegBinDevianceMetric(const Config& config): CUDARegressionMetricInterface<NegBinDevianceMetric, CUDANegBinDevianceMetric>(config), default_dispersion_(config.negbin_dispersion), active_dispersion_(config.negbin_dispersion) {}

std::vector<double> CUDANegBinDevianceMetric::Eval(const double* score, const ObjectiveFunction* objective) const {
  active_dispersion_ = (objective != nullptr && objective->GetNegBinDispersion() > 0.0)
                           ? objective->GetNegBinDispersion()
                           : default_dispersion_;
  double sum_loss = 0.0, sum_weight = 0.0;
  if (objective != nullptr) {
    double transform_param = 0.0;
    const ObjectiveFunction::CUDAOutputTransform transform = objective->GetCUDAOutputTransform(&transform_param);
    if (transform == ObjectiveFunction::CUDAOutputTransform::kExp) {
      this->LaunchEvalKernelFusedExp(score, &sum_loss, &sum_weight);
      return std::vector<double>{this->AverageLoss(sum_loss, sum_weight)};
    } else if (transform != ObjectiveFunction::CUDAOutputTransform::kIdentity) {
      this->score_convert_buffer_.Resize(static_cast<size_t>(this->num_data_) * static_cast<size_t>(this->num_class_));
      const double* score_convert = objective->ConvertOutputCUDA(this->num_data_, score, this->score_convert_buffer_.RawData());
      this->LaunchEvalKernel(score_convert, &sum_loss, &sum_weight);
      return std::vector<double>{this->AverageLoss(sum_loss, sum_weight)};
    }
  }
  this->LaunchEvalKernel(score, &sum_loss, &sum_weight);
  return std::vector<double>{this->AverageLoss(sum_loss, sum_weight)};
}

CUDAR2Metric::CUDAR2Metric(const Config& config)
    : CUDAPointwiseMetricInterface<R2Metric, CUDAR2Metric>(config) {}

std::vector<double> CUDAR2Metric::Eval(const double* score, const ObjectiveFunction* objective) const {
  const double* score_convert = score;
  if (objective != nullptr && objective->NeedConvertOutputCUDA()) {
    this->score_convert_buffer_.Resize(static_cast<size_t>(this->num_data_) * static_cast<size_t>(this->num_class_));
    score_convert = objective->ConvertOutputCUDA(this->num_data_, score, this->score_convert_buffer_.RawData());
  }
  double residual_sum_squares = 0.0;
  double sum_weight = 0.0;
  this->LaunchEvalKernel(score_convert, &residual_sum_squares, &sum_weight);
  if (std::fabs(this->total_sum_squares_) < kZeroThreshold) {
    return std::vector<double>(1, std::fabs(residual_sum_squares) < kZeroThreshold ? 1.0 : 0.0);
  }
  return std::vector<double>(1, 1.0 - (residual_sum_squares / this->total_sum_squares_));
}

}  // namespace Falcata

#endif  // USE_CUDA
