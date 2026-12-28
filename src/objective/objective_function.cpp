/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <Falcata/objective_function.h>
#include <Falcata/falcata_plan.h>

#include <string>

#include "binary_objective.hpp"
#include "era_objective.hpp"
#include "fairgbm_objective.hpp"
#include "multi_label_objective.hpp"
#include "multi_quantile_objective.hpp"
#include "multi_regression_objective.hpp"
#include "multiclass_objective.hpp"
#include "ordinal_cdf_objective.hpp"
#include "rank_objective.hpp"
#include "regression_objective.hpp"
#include "distributional_objective.hpp"
#include "rmse_with_uncertainty_objective.hpp"
#include "survival_objective.hpp"
#include "xentropy_objective.hpp"

#include <Falcata/cuda/cuda_objective_function.hpp>

#include "cuda/cuda_binary_objective.hpp"
#include "cuda/cuda_era_objective.hpp"
#include "cuda/cuda_fairgbm_objective.hpp"
#include "cuda/cuda_multi_quantile_objective.hpp"
#include "cuda/cuda_multiclass_objective.hpp"
#include "cuda/cuda_ordinal_cdf_objective.hpp"
#include "cuda/cuda_rank_objective.hpp"
#include "cuda/cuda_regression_objective.hpp"
#include "cuda/cuda_distributional_objective.hpp"
#include "cuda/cuda_rmse_with_uncertainty_objective.hpp"
#include "cuda/cuda_survival_objective.hpp"

namespace Falcata {

#ifdef USE_CUDA
ObjectiveFunction* ObjectiveFunction::CreateObjectiveFunctionCUDA(const std::string& type, const Config& config) {
  if (type == std::string("regression")) {
    return new CUDARegressionL2loss(config);
  } else if (type == std::string("regression_l1")) {
    return new CUDARegressionL1loss(config);
  } else if (type == std::string("quantile")) {
    return new CUDARegressionQuantileloss(config);
  } else if (type == std::string("multi_quantile")) {
    return new CUDAMultiQuantileLoss(config);
  } else if (type == std::string("ordinal_cdf")) {
    return new CUDAOrdinalCDFLoss(config);
  } else if (type == std::string("huber")) {
    return new CUDARegressionHuberLoss(config);
  } else if (type == std::string("fair")) {
    return new CUDARegressionFairLoss(config);
  } else if (type == std::string("poisson")) {
    return new CUDARegressionPoissonLoss(config);
  } else if (type == std::string("binary")) {
    return new CUDABinaryLogloss(config);
  } else if (type == std::string("fairgbm")) {
    return new CUDAFairGBMLoss(config);
  } else if (type == std::string("lambdarank")) {
    return new CUDALambdarankNDCG(config);
  } else if (type == std::string("rank_xendcg")) {
    return new CUDARankXENDCG(config);
  } else if (type == std::string("query_softmax")) {
    return new CUDAQuerySoftMax(config);
  } else if (type == std::string("yetirank")) {
    return new CUDAYetiRank(config);
  } else if (type == std::string("multi_regression")) {
    return new CUDAMultiRegressionL2(config);
  } else if (type == std::string("multiclass")) {
    return new CUDAMulticlassSoftmax(config);
  } else if (type == std::string("multiclassova")) {
    return new CUDAMulticlassOVA(config);
  } else if (type == std::string("multi_label")) {
    return new CUDAMultiLabelBinaryLogloss(config);
  } else if (type == std::string("cross_entropy")) {
    return new CUDACrossEntropy(config);
  } else if (type == std::string("cross_entropy_lambda")) {
    return new CUDACrossEntropyLambda(config);
  } else if (type == std::string("mape")) {
    return new CUDARegressionMAPELoss(config);
  } else if (type == std::string("gamma")) {
    return new CUDARegressionGammaLoss(config);
  } else if (type == std::string("tweedie")) {
    return new CUDARegressionTweedieLoss(config);
  } else if (type == std::string("negative_binomial")) {
    return new CUDARegressionNegBinLoss(config);
  } else if (type == std::string("survival_aft")) {
    return new CUDASurvivalAFTLoss(config);
  } else if (type == std::string("survival_cox")) {
    return new CUDASurvivalCoxLoss(config);
  } else if (type == std::string("rmse_with_uncertainty")) {
    return new CUDARMSEWithUncertaintyLoss(config);
  } else if (type == std::string("distributional")) {
    return new CUDADistributionalLoss(config);
  } else if (type == std::string("era_corr")) {
    return new CUDAEraCorrObjective(config);
  } else if (type == std::string("era_sharpe")) {
    return new CUDAEraSharpeObjective(config);
  } else if (type == std::string("custom")) {
    Log::Warning("Using customized objective with cuda. This requires copying gradients from CPU to GPU, which can be slow.");
    return nullptr;
  }
  Log::Fatal("Unknown objective type name: %s", type.c_str());
  return nullptr;
}
#endif  // USE_CUDA

bool ObjectiveFunction::HasCUDAObjective(const std::string& type) {
  // the types CreateObjectiveFunctionCUDA builds a CUDA class for
  for (const char* cuda_type : {"regression", "regression_l1", "quantile", "multi_quantile", "ordinal_cdf", "huber", "fair", "poisson", "binary", "fairgbm",
                                "lambdarank", "rank_xendcg", "query_softmax", "yetirank", "multi_regression", "multiclass", "multiclassova", "multi_label",
                                "cross_entropy", "cross_entropy_lambda", "mape", "gamma", "tweedie", "negative_binomial",
                                "survival_aft", "survival_cox", "rmse_with_uncertainty", "distributional",
                                "era_corr", "era_sharpe"}) {
    if (type == std::string(cuda_type)) {
      return true;
    }
  }
  return false;
}

bool ObjectiveFunction::RFBoostsOnDevice(const Config& config) {
  #ifdef USE_CUDA
  #ifdef SCORE_T_USE_DOUBLE
  const bool goss_on_device = false;
  #else
  const bool goss_on_device = (config.num_gpu > 1);
  #endif  // SCORE_T_USE_DOUBLE
  return config.boosting == std::string("rf") && config.device_type == std::string("cuda") &&
         (config.data_sample_strategy != std::string("goss") || goss_on_device) &&
         HasCUDAObjective(config.objective) &&
         (config.num_gpu > 1 || FalcataPlan::FromConfig(config).rf_device_objective);
  #else
  (void)config;
  return false;
  #endif  // USE_CUDA
}

bool ObjectiveFunction::BoostsOnDevice(const Config& config) {
  #ifdef USE_CUDA
  #ifdef SCORE_T_USE_DOUBLE
  if (config.data_sample_strategy == std::string("goss")) {
    return false;
  }
  #endif  // SCORE_T_USE_DOUBLE
  if (config.device_type != std::string("cuda") || !HasCUDAObjective(config.objective)) {
    return false;
  }
  return config.boosting == std::string("gbdt") || config.boosting == std::string("dart") || RFBoostsOnDevice(config);
  #else
  (void)config;
  return false;
  #endif  // USE_CUDA
}

ObjectiveFunction* ObjectiveFunction::CreateObjectiveFunction(const std::string& type, const Config& config) {
  #ifdef USE_CUDA
  // cuda_plan key rf_device_objective: a random forest boosts on the device too (its constant gradients from the
  // objective's kernel, once) when RFBoostsOnDevice; otherwise rf keeps the host objective
  #ifdef SCORE_T_USE_DOUBLE
  const bool goss_host_only = (config.data_sample_strategy == std::string("goss"));
  #else
  const bool goss_host_only = false;
  #endif  // SCORE_T_USE_DOUBLE
  if (config.device_type == std::string("cuda") &&
      !goss_host_only &&
      (config.boosting != std::string("rf") || RFBoostsOnDevice(config))) {
    ObjectiveFunction* objective = CreateObjectiveFunctionCUDA(type, config);
    if (config.boosting == std::string("rf")) {
      // the metric factory gave rf the CUDA metrics by the same predicate: the factory must agree with it
      CHECK(objective != nullptr && objective->IsCUDAObjective());
    } else if (objective != nullptr && type == config.objective) {
      // gbdt: the metric factory decides by HasCUDAObjective (BoostsOnDevice); the list must match the classes
      CHECK(objective->IsCUDAObjective() == HasCUDAObjective(type));
    }
    return objective;
  } else {
  #endif  // USE_CUDA
    if (type == std::string("regression")) {
      return new RegressionL2loss(config);
    } else if (type == std::string("regression_l1")) {
      return new RegressionL1loss(config);
    } else if (type == std::string("quantile")) {
      return new RegressionQuantileloss(config);
    } else if (type == std::string("multi_quantile")) {
      return new MultiQuantileLoss(config);
    } else if (type == std::string("ordinal_cdf")) {
      return new OrdinalCDFLoss(config);
    } else if (type == std::string("huber")) {
      return new RegressionHuberLoss(config);
    } else if (type == std::string("fair")) {
      return new RegressionFairLoss(config);
    } else if (type == std::string("poisson")) {
      return new RegressionPoissonLoss(config);
    } else if (type == std::string("binary")) {
      return new BinaryLogloss(config);
    } else if (type == std::string("fairgbm")) {
      return new FairGBMLoss(config);
    } else if (type == std::string("lambdarank")) {
      return new LambdarankNDCG(config);
    } else if (type == std::string("rank_xendcg")) {
      return new RankXENDCG(config);
    } else if (type == std::string("query_softmax")) {
      return new QuerySoftMax(config);
    } else if (type == std::string("yetirank")) {
      return new YetiRank(config);
    } else if (type == std::string("multi_regression")) {
      return new MultiRegressionL2(config);
    } else if (type == std::string("multiclass")) {
      return new MulticlassSoftmax(config);
    } else if (type == std::string("multiclassova")) {
      return new MulticlassOVA(config);
    } else if (type == std::string("multi_label")) {
      return new MultiLabelBinaryLogloss(config);
    } else if (type == std::string("cross_entropy")) {
      return new CrossEntropy(config);
    } else if (type == std::string("cross_entropy_lambda")) {
      return new CrossEntropyLambda(config);
    } else if (type == std::string("mape")) {
      return new RegressionMAPELOSS(config);
    } else if (type == std::string("gamma")) {
      return new RegressionGammaLoss(config);
    } else if (type == std::string("tweedie")) {
      return new RegressionTweedieLoss(config);
    } else if (type == std::string("negative_binomial")) {
      return new RegressionNegBinLoss(config);
    } else if (type == std::string("survival_aft")) {
      return new SurvivalAFTLoss(config);
    } else if (type == std::string("survival_cox")) {
      return new SurvivalCoxLoss(config);
    } else if (type == std::string("rmse_with_uncertainty")) {
      return new RMSEWithUncertaintyLoss(config);
    } else if (type == std::string("distributional")) {
      return new DistributionalLoss(config);
    } else if (type == std::string("era_corr")) {
      return new EraCorrObjective(config);
    } else if (type == std::string("era_sharpe")) {
      return new EraSharpeObjective(config);
    } else if (type == std::string("custom")) {
      return nullptr;
    }
  #ifdef USE_CUDA
  }
  #endif  // USE_CUDA
  Log::Fatal("Unknown objective type name: %s", type.c_str());
  return nullptr;
}

ObjectiveFunction* ObjectiveFunction::CreateObjectiveFunction(const std::string& str) {
  auto strs = Common::Split(str.c_str(), ' ');
  if (strs.empty()) {
    Log::Fatal("Unknown objective type name: '%s'", str.c_str());
  }
  auto type = strs[0];
  if (type == std::string("regression")) {
    return new RegressionL2loss(strs);
  } else if (type == std::string("regression_l1")) {
    return new RegressionL1loss(strs);
  } else if (type == std::string("quantile")) {
    return new RegressionQuantileloss(strs);
  } else if (type == std::string("multi_quantile")) {
    return new MultiQuantileLoss(strs);
  } else if (type == std::string("ordinal_cdf")) {
    return new OrdinalCDFLoss(strs);
  } else if (type == std::string("huber")) {
    return new RegressionHuberLoss(strs);
  } else if (type == std::string("fair")) {
    return new RegressionFairLoss(strs);
  } else if (type == std::string("poisson")) {
    return new RegressionPoissonLoss(strs);
  } else if (type == std::string("binary")) {
    return new BinaryLogloss(strs);
  } else if (type == std::string("fairgbm")) {
    return new FairGBMLoss(strs);
  } else if (type == std::string("lambdarank")) {
    return new LambdarankNDCG(strs);
  } else if (type == std::string("rank_xendcg")) {
    return new RankXENDCG(strs);
  } else if (type == std::string("query_softmax")) {
    return new QuerySoftMax(strs);
  } else if (type == std::string("yetirank")) {
    return new YetiRank(strs);
  } else if (type == std::string("multi_regression")) {
    return new MultiRegressionL2(strs);
  } else if (type == std::string("multiclass")) {
    return new MulticlassSoftmax(strs);
  } else if (type == std::string("multiclassova")) {
    return new MulticlassOVA(strs);
  } else if (type == std::string("multi_label")) {
    return new MultiLabelBinaryLogloss(strs);
  } else if (type == std::string("cross_entropy")) {
    return new CrossEntropy(strs);
  } else if (type == std::string("cross_entropy_lambda")) {
    return new CrossEntropyLambda(strs);
  } else if (type == std::string("mape")) {
    return new RegressionMAPELOSS(strs);
  } else if (type == std::string("gamma")) {
    return new RegressionGammaLoss(strs);
  } else if (type == std::string("tweedie")) {
    return new RegressionTweedieLoss(strs);
  } else if (type == std::string("negative_binomial")) {
    return new RegressionNegBinLoss(strs);
  } else if (type == std::string("survival_aft")) {
    return new SurvivalAFTLoss(strs);
  } else if (type == std::string("survival_cox")) {
    return new SurvivalCoxLoss(strs);
  } else if (type == std::string("rmse_with_uncertainty")) {
    return new RMSEWithUncertaintyLoss(strs);
  } else if (type == std::string("distributional")) {
    return new DistributionalLoss(strs);
  } else if (type == std::string("era_corr")) {
    return new EraCorrObjective(strs);
  } else if (type == std::string("era_sharpe")) {
    return new EraSharpeObjective(strs);
  } else if (type == std::string("custom")) {
    return nullptr;
  }
  Log::Fatal("Unknown objective type name: %s", type.c_str());
  return nullptr;
}

}  // namespace Falcata
