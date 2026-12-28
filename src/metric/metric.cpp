/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/metric.h>
#include <Falcata/objective_function.h>

#include <string>

#include "binary_metric.hpp"
#include "era_metric.hpp"
#include "fairness_metric.hpp"
#include "map_metric.hpp"
#include "multi_quantile_metric.hpp"
#include "multiclass_metric.hpp"
#include "ordinal_cdf_metric.hpp"
#include "pearson_metric.hpp"
#include "rank_metric.hpp"
#include "regression_metric.hpp"
#include "distributional_metric.hpp"
#include "rmse_with_uncertainty_metric.hpp"
#include "survival_metric.hpp"
#include "xentropy_metric.hpp"

#include "cuda/cuda_binary_metric.hpp"
#include "cuda/cuda_era_metric.hpp"
#include "cuda/cuda_fairness_metric.hpp"
#include "cuda/cuda_multi_quantile_metric.hpp"
#include "cuda/cuda_multiclass_metric.hpp"
#include "cuda/cuda_ordinal_cdf_metric.hpp"
#include "cuda/cuda_pearson_metric.hpp"
#include "cuda/cuda_rank_metric.hpp"
#include "cuda/cuda_ranking_binary_metric.hpp"
#include "cuda/cuda_regression_metric.hpp"
#include "cuda/cuda_distributional_metric.hpp"
#include "cuda/cuda_rmse_with_uncertainty_metric.hpp"
#include "cuda/cuda_survival_metric.hpp"
#include "cuda/cuda_xentropy_metric.hpp"

namespace Falcata {

Metric* Metric::CreateMetric(const std::string& type, const Config& config) {
  #ifdef USE_CUDA
  // the CUDA metrics convert the score only through a CUDA objective (ConvertOutputCUDA): gbdt, dart, and rf get them
  // exactly when the objective factory builds a CUDA objective for them (its own predicate). RF+GOSS, objectives
  // without a CUDA kernel, and custom objectives keep the host objective, and with it the host metrics.
  if (ObjectiveFunction::BoostsOnDevice(config)) {
    if (type == std::string("l2")) {
      return new CUDAL2Metric(config);
    } else if (type == std::string("rmse")) {
      return new CUDARMSEMetric(config);
    } else if (type == std::string("l1")) {
      return new CUDAL1Metric(config);
    } else if (type == std::string("quantile")) {
      return new CUDAQuantileMetric(config);
    } else if (type == std::string("multi_quantile")) {
      return new CUDAMultiQuantileMetric(config);
    } else if (type == std::string("ordinal_cdf")) {
      return new CUDAOrdinalLogLossMetric(config);
    } else if (type == std::string("ordinal_rmse")) {
      return new CUDAOrdinalRMSEMetric(config);
    } else if (type == std::string("huber")) {
      return new CUDAHuberLossMetric(config);
    } else if (type == std::string("fair")) {
      return new CUDAFairLossMetric(config);
    } else if (type == std::string("poisson")) {
      return new CUDAPoissonMetric(config);
    } else if (type == std::string("poisson_deviance")) {
      return new CUDAPoissonDevianceMetric(config);
    } else if (type == std::string("binary_logloss")) {
      return new CUDABinaryLoglossMetric(config);
    } else if (type == std::string("binary_focal")) {
      return new CUDABinaryFocalMetric(config);
    } else if (type == std::string("binary_error")) {
      return new CUDABinaryErrorMetric(config);
    } else if (type == std::string("fpr_diff")) {
      return new CUDAFPRDiffMetric(config);
    } else if (type == std::string("fnr_diff")) {
      return new CUDAFNRDiffMetric(config);
    } else if (type == std::string("equalized_odds_diff")) {
      return new CUDAEqualizedOddsDiffMetric(config);
    } else if (type == std::string("demographic_parity_diff")) {
      return new CUDADemographicParityDiffMetric(config);
    } else if (type == std::string("auc")) {
      return new CUDAAUCMetric(config);
    } else if (type == std::string("average_precision")) {
      return new CUDAAveragePrecisionMetric(config);
    } else if (type == std::string("auc_mu")) {
      return new CUDAAucMuMetric(config);
    } else if (type == std::string("ndcg")) {
      return new CUDANDCGMetric(config);
    } else if (type == std::string("map")) {
      return new CUDAMapMetric(config);
    } else if (type == std::string("multi_logloss")) {
      return new CUDAMultiSoftmaxLoglossMetric(config);
    } else if (type == std::string("multi_error")) {
      return new CUDAMultiErrorMetric(config);
    } else if (type == std::string("multi_rmse") || type == std::string("multi_regression")) {
      return new CUDAMultiRMSEMetric(config);
    } else if (type == std::string("multi_binary_logloss")) {
      return new CUDAMultiBinaryLoglossMetric(config);
    } else if (type == std::string("cross_entropy")) {
      return new CUDACrossEntropyMetric(config);
    } else if (type == std::string("cross_entropy_lambda")) {
      return new CUDACrossEntropyLambdaMetric(config);
    } else if (type == std::string("kullback_leibler")) {
      return new CUDAKullbackLeiblerDivergence(config);
    } else if (type == std::string("mape")) {
      return new CUDAMAPEMetric(config);
    } else if (type == std::string("gamma")) {
      return new CUDAGammaMetric(config);
    } else if (type == std::string("gamma_deviance")) {
      return new CUDAGammaDevianceMetric(config);
    } else if (type == std::string("mean_gamma_deviance")) {
      return new CUDAMeanGammaDevianceMetric(config);
    } else if (type == std::string("tweedie")) {
      return new CUDATweedieMetric(config);
    } else if (type == std::string("tweedie_deviance")) {
      return new CUDATweedieDevianceMetric(config);
    } else if (type == std::string("negbin")) {
      return new CUDANegBinMetric(config);
    } else if (type == std::string("negbin_deviance")) {
      return new CUDANegBinDevianceMetric(config);
    } else if (type == std::string("r2")) {
      return new CUDAR2Metric(config);
    } else if (type == std::string("pearson")) {
      return new CUDAPearsonMetric(config);
    } else if (type == std::string("aft_nll")) {
      return new CUDAAFTNLLMetric(config);
    } else if (type == std::string("cox_nll")) {
      return new CUDACoxNLLMetric(config);
    } else if (type == std::string("c_index")) {
      return new CUDACIndexMetric(config);
    } else if (type == std::string("rmse_with_uncertainty")) {
      return new CUDARMSEWithUncertaintyMetric(config);
    } else if (type == std::string("dist_nll")) {
      return new CUDADistributionalMetric(config, DistScoringRule::kNLL);
    } else if (type == std::string("dist_crps")) {
      return new CUDADistributionalMetric(config, DistScoringRule::kCRPS);
    } else if (type == std::string("era_corr")) {
      return new CUDAEraCorrMetric(config);
    } else if (type == std::string("era_sharpe")) {
      return new CUDAEraSharpeMetric(config);
    }
  } else {
  #endif  // USE_CUDA
    if (type == std::string("l2")) {
      return new L2Metric(config);
    } else if (type == std::string("rmse")) {
      return new RMSEMetric(config);
    } else if (type == std::string("l1")) {
      return new L1Metric(config);
    } else if (type == std::string("quantile")) {
      return new QuantileMetric(config);
    } else if (type == std::string("multi_quantile")) {
      return new MultiQuantileMetric(config);
    } else if (type == std::string("ordinal_cdf")) {
      return new OrdinalLogLossMetric(config);
    } else if (type == std::string("ordinal_rmse")) {
      return new OrdinalRMSEMetric(config);
    } else if (type == std::string("huber")) {
      return new HuberLossMetric(config);
    } else if (type == std::string("fair")) {
      return new FairLossMetric(config);
    } else if (type == std::string("poisson")) {
      return new PoissonMetric(config);
    } else if (type == std::string("poisson_deviance")) {
      return new PoissonDevianceMetric(config);
    } else if (type == std::string("binary_logloss")) {
      return new BinaryLoglossMetric(config);
    } else if (type == std::string("binary_focal")) {
      return new BinaryFocalMetric(config);
    } else if (type == std::string("binary_error")) {
      return new BinaryErrorMetric(config);
    } else if (type == std::string("fpr_diff")) {
      return new FPRDiffMetric(config);
    } else if (type == std::string("fnr_diff")) {
      return new FNRDiffMetric(config);
    } else if (type == std::string("equalized_odds_diff")) {
      return new EqualizedOddsDiffMetric(config);
    } else if (type == std::string("demographic_parity_diff")) {
      return new DemographicParityDiffMetric(config);
    } else if (type == std::string("auc")) {
      return new AUCMetric(config);
    } else if (type == std::string("average_precision")) {
      return new AveragePrecisionMetric(config);
    } else if (type == std::string("auc_mu")) {
      return new AucMuMetric(config);
    } else if (type == std::string("ndcg")) {
      return new NDCGMetric(config);
    } else if (type == std::string("map")) {
      return new MapMetric(config);
    } else if (type == std::string("multi_logloss")) {
      return new MultiSoftmaxLoglossMetric(config);
    } else if (type == std::string("multi_error")) {
      return new MultiErrorMetric(config);
    } else if (type == std::string("multi_rmse") || type == std::string("multi_regression")) {
      return new MultiRMSEMetric(config);
    } else if (type == std::string("multi_binary_logloss")) {
      return new MultiBinaryLoglossMetric(config);
    } else if (type == std::string("cross_entropy")) {
      return new CrossEntropyMetric(config);
    } else if (type == std::string("cross_entropy_lambda")) {
      return new CrossEntropyLambdaMetric(config);
    } else if (type == std::string("kullback_leibler")) {
      return new KullbackLeiblerDivergence(config);
    } else if (type == std::string("mape")) {
      return new MAPEMetric(config);
    } else if (type == std::string("gamma")) {
      return new GammaMetric(config);
    } else if (type == std::string("gamma_deviance")) {
      return new GammaDevianceMetric(config);
    } else if (type == std::string("mean_gamma_deviance")) {
      return new MeanGammaDevianceMetric(config);
    } else if (type == std::string("tweedie")) {
      return new TweedieMetric(config);
    } else if (type == std::string("tweedie_deviance")) {
      return new TweedieDevianceMetric(config);
    } else if (type == std::string("negbin")) {
      return new NegBinMetric(config);
    } else if (type == std::string("negbin_deviance")) {
      return new NegBinDevianceMetric(config);
    } else if (type == std::string("r2")) {
      return new R2Metric(config);
    } else if (type == std::string("pearson")) {
      return new PearsonMetric(config);
    } else if (type == std::string("aft_nll")) {
      return new AFTNLLMetric(config);
    } else if (type == std::string("cox_nll")) {
      return new CoxNLLMetric(config);
    } else if (type == std::string("c_index")) {
      return new CIndexMetric(config);
    } else if (type == std::string("rmse_with_uncertainty")) {
      return new RMSEWithUncertaintyMetric(config);
    } else if (type == std::string("dist_nll")) {
      return new DistributionalMetric(config, DistScoringRule::kNLL);
    } else if (type == std::string("dist_crps")) {
      return new DistributionalMetric(config, DistScoringRule::kCRPS);
    } else if (type == std::string("era_corr")) {
      return new EraCorrMetric(config);
    } else if (type == std::string("era_sharpe")) {
      return new EraSharpeMetric(config);
    }
  #ifdef USE_CUDA
  }
  #endif  // USE_CUDA
  // "custom" (also none/null/na) asks for no built-in metric. Any other unknown name was skipped silently, so a typo
  // (metric="aucc") trained with no metric at all -- and with nothing for early stopping to watch
  if (type != std::string("custom")) {
    Log::Fatal("Unknown metric type name: %s", type.c_str());
  }
  return nullptr;
}

}  // namespace Falcata
