/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_INCLUDE_FALCATA_OBJECTIVE_FUNCTION_H_
#define FALCATA_INCLUDE_FALCATA_OBJECTIVE_FUNCTION_H_

#include <Falcata/config.h>
#include <Falcata/dataset.h>
#include <Falcata/meta.h>
#include <Falcata/pointwise_loss.h>
#include <Falcata/utils/log.h>

#include <string>
#include <utility>
#include <functional>
#include <vector>

namespace Falcata {
/*!
* \brief The interface of Objective Function.
*/
class ObjectiveFunction {
 public:
  /*! \brief virtual destructor */
  virtual ~ObjectiveFunction() {}

  /*!
  * \brief Initialize
  * \param metadata Label data
  * \param num_data Number of data
  */
  virtual void Init(const Metadata& metadata, data_size_t num_data) = 0;

  /*!
  * \brief calculating first order derivative of loss function
  * \param score prediction score in this round
  * \gradients Output gradients
  * \hessians Output hessians
  */
  virtual void GetGradients(const double* score,
    score_t* gradients, score_t* hessians) const = 0;

    /*!
  * \brief calculating first order derivative of loss function, used only for bagging by query in lambdarank
  * \param score prediction score in this round
  * \param num_sampled_queries number of in-bag queries
  * \param sampled_query_indices indices of in-bag queries
  * \gradients Output gradients
  * \hessians Output hessians
  */
  virtual void GetGradientsWithSampledQueries(const double* score, const data_size_t /*num_sampled_queries*/, const data_size_t* /*sampled_query_indices*/,
    score_t* gradients, score_t* hessians) const { GetGradients(score, gradients, hessians); }

  virtual const char* GetName() const = 0;

  /*!
  * \brief The loss the gradients belong to, for objectives whose loss is a sum over rows (and targets); false for the
  *        others. The parameters are those of the current iteration (negative_binomial re-estimates its dispersion).
  */
  virtual bool GetPointwiseLoss(PointwiseLoss* /*out*/) const { return false; }

  /*!
  * \brief Targets that still train: GetGradients may leave the planes of the others as they are. Empty: all of them.
  *        Only multi-target objectives with independent targets use it.
  */
  virtual void SetActiveTargets(const std::vector<bool>& /*active*/) const {}

  virtual bool IsConstantHessian() const { return false; }

  /*! \brief A pointwise (or softmax) gradient formula that a device backend can evaluate without the host */
  struct DeviceGradientSpec {
    enum class Kind {
      kL2, kLogistic, kSoftmax, kOneVsAll, kHuber, kFair, kPoisson, kGamma, kTweedie, kCrossEntropy
    };
    Kind kind = Kind::kL2;
    const label_t* label = nullptr;
    /*! \brief Row weights, or nullptr */
    const label_t* weights = nullptr;
    /*! \brief kLogistic: the sigmoid slope and the weights of the two classes (label > 0 is positive) */
    double sigmoid = 1.0;
    double negative_weight = 1.0;
    double positive_weight = 1.0;
    /*! \brief kSoftmax: the hessian factor */
    double factor = 1.0;
    /*! \brief kHuber: delta; kFair: c; kPoisson: exp(poisson_max_delta_step); kTweedie: the variance power */
    double param = 0.0;
    /*! \brief kOneVsAll: the negative and the positive weight of every class */
    std::vector<std::pair<double, double>> class_weights;
  };
  /*!
  * \brief Describe GetGradients for a device backend
  * \return false when this objective, with its current settings, has no such description
  */
  virtual bool GetDeviceGradientSpec(DeviceGradientSpec* /*out*/) const { return false; }

  /*! \brief Zero the gradients of missing (NaN) labels again, after noise was added to every gradient. Takes device
   *         memory for a CUDA objective. Only the multi-target objectives have missing labels. */
  virtual void ZeroMissingLabelNoise(score_t* /*gradients*/) const {}

  /*! \brief Whether this objective sees only one GPU's share of the rows: a target may then have no label here */
  virtual bool IsDataShard() const { return false; }

  virtual bool IsRenewTreeOutput() const { return false; }

  virtual double RenewTreeOutput(double ori_output, std::function<double(const label_t*, int)>,
                                 const data_size_t*,
                                 const data_size_t*,
                                 data_size_t) const { return ori_output; }

  /*!
   * \brief False if every gradient of a target of a multi-target objective is 0 (it has no usable label): a
   *        random_sample sketch then leaves it out
   */
  virtual bool TargetHasGradients(int /*target*/) const { return true; }

  /*! \brief Whether some rows lack a label, so that HasLabelledRow must be asked */
  virtual bool HasMissingLabels() const { return false; }

  /*! \brief Whether leaf renewal excludes a subset of rows (e.g. missing labels or zero weights),
   *         so honest-tree estimation bucketing must filter excluded rows. */
  virtual bool HasRenewalRowFilter() const { return HasMissingLabels(); }

  /*! \brief Rank-local device pointer to sample weights on CUDA, or nullptr if unweighted/CPU. */
  virtual const label_t* GetCUDAWeights() const { return nullptr; }

  /*!
   * \brief Whether these rows have any label to renew a leaf from. A machine without one is left out of the average
   *        of the machines' renewed outputs.
   */
  virtual bool HasLabelledRow(const data_size_t* /*index_mapper*/, const data_size_t* /*bagging_mapper*/,
                              data_size_t num_data_in_leaf) const {
    return num_data_in_leaf > 0;
  }

  virtual double RenewTreeOutputForClass(int /*class_id*/,
                                         double ori_output,
                                         std::function<double(const label_t*, int)> residual_getter,
                                         const data_size_t* index_mapper,
                                         const data_size_t* bagging_mapper,
                                         data_size_t num_data_in_leaf) const {
    return RenewTreeOutput(ori_output, residual_getter, index_mapper, bagging_mapper, num_data_in_leaf);
  }

  virtual void RenewTreeOutputCUDA(const double* /*score*/, const data_size_t* /*data_indices_in_leaf*/, const data_size_t* /*num_data_in_leaf*/,
    const data_size_t* /*data_start_in_leaf*/, const int /*num_leaves*/, double* /*leaf_value*/) const {}

  virtual void RenewTreeOutputCUDAForClass(int /*class_id*/,
                                           const double* score,
                                           const data_size_t* data_indices_in_leaf,
                                           const data_size_t* num_data_in_leaf,
                                           const data_size_t* data_start_in_leaf,
                                           int num_leaves,
                                           double* leaf_value) const {
    RenewTreeOutputCUDA(score, data_indices_in_leaf, num_data_in_leaf, data_start_in_leaf, num_leaves, leaf_value);
  }

  virtual void RenewTreeOutputVectorCUDA(const double* /*score*/,
                                         const data_size_t* /*data_indices_in_leaf*/,
                                         const data_size_t* /*num_data_in_leaf*/,
                                         const data_size_t* /*data_start_in_leaf*/,
                                         int /*num_leaves*/,
                                         int /*leaf_value_dim*/,
                                         double* /*leaf_values_vec*/,
                                         double* /*leaf_value_scalar*/ = nullptr) const {}

  virtual double BoostFromScore(int /*class_id*/) const { return 0.0; }

  /*!
  * \brief Initial score computed over the active row_mult[0..num_data-1] multiplicities.
  *        When row_mult is nullptr, behaves identically to BoostFromScore(class_id).
  */
  virtual double BoostFromScoreWithRowMult(int class_id, const uint8_t* /*row_mult*/) const {
    return BoostFromScore(class_id);
  }

  /*!
  * \brief Optimal constant intercept given a per-row GLM offset / log(exposure) vector.
  *        Returns 0.0 by default; log-link count objectives return the exact MLE rate intercept.
  */
  virtual double BoostFromScoreWithOffset(int /*class_id*/, const double* /*offset*/,
                                          const uint8_t* /*row_mult*/) const {
    return 0.0;
  }

  /*!
  * \brief Current Negative Binomial size/dispersion parameter r (Var = mu + mu^2 / r),
  *        or a negative sentinel when not applicable.
  */
  virtual double GetNegBinDispersion() const { return -1.0; }

  /*! \brief Return true if this CUDA objective has decoupled per-target gradients and implements
   *  LaunchSingleTargetCUDAGradient() on an arbitrary non-blocking stream. */
  virtual bool SupportsSingleTargetCUDAGradient() const { return false; }

  /*! \brief Compute gradients (and optionally hessians when write_hess is true) for a single target
   *  plane [0..num_data) on the caller-supplied CUDA stream (zero default-stream sync). */
  virtual void LaunchSingleTargetCUDAGradient(
      int /*target_id*/, const double* /*target_score*/,
      score_t* /*target_grad*/, score_t* /*target_hess*/,
      bool /*write_hess*/, void* /*cuda_stream*/) const {}

  /*!
  * \brief Clear any cached constant-hessian buffer optimization so the next GetGradients
  *        call always writes fresh unscaled hessians.
  */
  virtual void InvalidateConstHessCache() const {}

  /*!
  * \brief Synchronize row-count-derived objective state (such as is_unbalance class weights)
  *        with the caller's active row_mult (nullptr restores full-dataset weights).
  *        Optional owner/version tags let objectives skip redundant recomputation when the
  *        same booster calls again with an unchanged mask, while remaining safe when multiple
  *        boosters share one ObjectiveFunction instance.
  */
  virtual void UpdateRowMult(const uint8_t* /*host_row_mult*/,
                             const uint8_t* /*cuda_row_mult*/ = nullptr,
                             const void* /*owner*/ = nullptr,
                             uint64_t /*version*/ = 0) const {}

  /*!
  * \brief Transactional lifecycle hooks invoked by GBDT for stateful objectives (such as FairGBM
  *        dual Lagrange multipliers): commit staged state when an iteration is kept, discard staged
  *        state when an iteration is rejected, roll back one committed iteration, reset state on
  *        refit, or transfer compatible state across parameter/metadata rebuilds.
  */
  virtual void OnCommitIter() const {}
  virtual void OnDiscardIter() const {}
  virtual void OnRollbackIter() const {}
  virtual void OnResetState() const {}
  virtual bool HasStatefulIterHistory() const { return false; }
  virtual void TransferStateFrom(const ObjectiveFunction* /*prev*/) const {}

  virtual bool ClassNeedTrain(int /*class_id*/) const { return true; }

  virtual bool ClassNeedTrainWithRowMult(int class_id, const uint8_t* /*row_mult*/) const {
    return ClassNeedTrain(class_id);
  }

  virtual bool SkipEmptyClass() const { return false; }

  virtual int NumModelPerIteration() const { return 1; }

  virtual int NumPredictOneRow() const { return 1; }

  /*! \brief The prediction should be accurate or not. True will disable early stopping for prediction. */
  virtual bool NeedAccuratePrediction() const { return true; }

  /*! \brief Return the number of positive samples. Return 0 if no binary classification tasks.*/
  virtual data_size_t NumPositiveData() const { return 0; }

  virtual void ConvertOutput(const double* input, double* output) const {
    output[0] = input[0];
  }

  /*!
  * \brief Built-in output transform kind for device-side prediction conversion.
  *        Objectives that do not override DescribeOutputTransform default to kHostOnly
  *        and fall back to ConvertOutput on the host.
  */
  enum class OutputTransformKind : int {
    kNone = 0,           // identity (raw score is the prediction)
    kSigmoid = 1,        // 1.0 / (1.0 + exp(-param * x))
    kSoftmax = 2,        // row-wise softmax over num_output classes
    kExp = 3,            // exp(x)
    kRegSqrt = 4,        // Sign(x) * x * x
    kSoftplus = 5,       // max(x, 0.0) + log1p(exp(-fabs(x)))
    kNormalize = 6,      // row-wise max(x, 0.0) / sum_j max(x_j, 0.0), uniform 1/K if sum <= 0
    kMeanVariance = 7,   // 2-output [mu, log_std] -> [mu, exp(2 * clamp(log_std))]
    kSortQuantiles = 8,  // row-wise ascending sort for non-crossing multi-quantile outputs
    kHostOnly = 9,       // custom or unsupported on device: fall back to host ConvertOutput
    kDistributional = 10,  // multi-parameter distributional output transform (param encodes DistFamily)
    kOrdinalCDF = 11,      // sigmoid, then row-wise monotone tail probabilities (param: outputs with threshold <= 0)
  };

  struct OutputTransform {
    OutputTransformKind kind = OutputTransformKind::kHostOnly;
    double param = 1.0;
  };

  virtual OutputTransform DescribeOutputTransform() const {
    return OutputTransform{OutputTransformKind::kHostOnly, 1.0};
  }

  /*!
  * \brief Whether raw scores of the two objectives mean the same, output by output. Only objective=ordinal_cdf
  *        answers false: against another objective or against other thresholds.
  */
  virtual bool HasSameOutputs(const ObjectiveFunction& other) const {
    return other.DescribeOutputTransform().kind != OutputTransformKind::kOrdinalCDF;
  }

  virtual std::string ToString() const = 0;

  ObjectiveFunction() = default;
  /*! \brief Disable copy */
  ObjectiveFunction& operator=(const ObjectiveFunction&) = delete;
  /*! \brief Disable copy */
  ObjectiveFunction(const ObjectiveFunction&) = delete;

  /*!
  * \brief Create object of objective function
  * \param type Specific type of objective function
  * \param config Config for objective function
  */
  FALCATA_EXPORT static ObjectiveFunction* CreateObjectiveFunction(const std::string& type,
    const Config& config);

  /*!
  * \brief Load objective function from string object
  */
  FALCATA_EXPORT static ObjectiveFunction* CreateObjectiveFunction(const std::string& str);

  /*!
  * \brief Whether CreateObjectiveFunctionCUDA builds a CUDA objective for this type (the others fall back to the
  * host class there)
  */
  FALCATA_EXPORT static bool HasCUDAObjective(const std::string& type);

  /*!
  * \brief Whether a random forest (boosting=rf) boosts on the CUDA device: device cuda, cuda_plan key
  * rf_device_objective, no GOSS, and an objective with a CUDA kernel. The objective factory and the metric factory
  * both decide by it, so rf gets the CUDA metrics exactly when its objective is a CUDA objective (the CUDA metrics
  * convert the score only through a CUDA objective).
  */
  FALCATA_EXPORT static bool RFBoostsOnDevice(const Config& config);

  /*!
  * \brief Whether gbdt, dart, or rf gets a CUDA objective from CreateObjectiveFunction: device cuda, an
  * objective with a CUDA kernel, and for rf RFBoostsOnDevice (which excludes GOSS). The metric factory gives
  * the CUDA metrics exactly then: a CUDA metric converts the score only through a CUDA objective
  * (ConvertOutputCUDA), so beside a host objective (RF+GOSS, objectives without a CUDA kernel, custom) it
  * would evaluate the raw scores. Booster::ResetConfig rebuilds the objective and all metrics together when
  * a reset names the objective (data_sample_strategy cannot change).
  */
  FALCATA_EXPORT static bool BoostsOnDevice(const Config& config);

  /*!
  * \brief Whether boosting is done on CUDA
  */
  virtual bool IsCUDAObjective() const { return false; }

  #ifdef USE_CUDA
  /*!
  * \brief Per-1024-row block min/max partials produced by a CUDA objective's
  * GetGradients kernel (cuda_plan key grad_minmax_fuse) so CUDAGradientDiscretizer
  * can skip its full-dataset ReduceMinMax pass.
  */
  struct CUDAPrecomputedGradMinMax {
    static constexpr int kBlockSize = 1024;
    const score_t* grad_min_blocks = nullptr;
    const score_t* grad_max_blocks = nullptr;
    const score_t* hess_min_blocks = nullptr;
    const score_t* hess_max_blocks = nullptr;
    const score_t* for_gradients = nullptr;
    const score_t* for_hessians = nullptr;
    data_size_t num_data = 0;
    int num_blocks = 0;
  };

  virtual bool GetPrecomputedGradMinMax(int /*class_id*/, CUDAPrecomputedGradMinMax* /*out*/) const {
    return false;
  }

  /*!
  * \brief Closed-form output transform of a CUDA objective so CUDA metrics can fuse it into their eval kernels
  */
  enum class CUDAOutputTransform {
    kOther = 0,
    kIdentity = 1,
    kSigmoid = 2,
    kExp = 3,
    kSoftmax = 4,
  };

  /*!
  * \brief Convert output for CUDA version
  */
  virtual const double* ConvertOutputCUDA(data_size_t /*num_data*/, const double* input, double* /*output*/) const {
    return input;
  }

  virtual bool NeedConvertOutputCUDA () const { return false; }

  virtual CUDAOutputTransform GetCUDAOutputTransform(double* /*param*/) const {
    return NeedConvertOutputCUDA() ? CUDAOutputTransform::kOther : CUDAOutputTransform::kIdentity;
  }

  virtual void SetNCCLInfo(
    ncclComm_t /*nccl_communicator*/,
    int /*nccl_gpu_rank*/,
    int /*local_gpu_rank*/,
    int /*gpu_device_id*/,
    data_size_t /*global_num_data*/) {}

  /*!
  * \brief Create object of objective function on CUDA
  * \param type Specific type of objective function
  * \param config Config for objective function
  */
  FALCATA_EXPORT static ObjectiveFunction* CreateObjectiveFunctionCUDA(const std::string& type,
    const Config& config);

  #endif  // USE_CUDA
};

/*! \brief Refuses an objective that renews leaf outputs, which linear leaves do not predict with (#1555) */
inline void CheckObjectiveFitsLinearTrees(const ObjectiveFunction* objective_function) {
  if (objective_function != nullptr && objective_function->IsRenewTreeOutput()) {
    Log::Fatal("Cannot use %s objective when fitting linear trees.", objective_function->GetName());
  }
}

}  // namespace Falcata

#endif   // FALCATA_INCLUDE_FALCATA_OBJECTIVE_FUNCTION_H_
