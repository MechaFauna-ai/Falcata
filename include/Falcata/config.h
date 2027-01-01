/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 *
 * \note
 * - desc and descl2 fields must be written in reStructuredText format;
 * - nested sections can be placed only at the bottom of parent's section;
 * - [no-automatically-extract]
 *       - do not automatically extract this parameter into a Config property with the same name in Config::GetMembersFromString(). Use if:
 *           - specialized extraction logic for this param exists in Config::GetMembersFromString()
 * - [no-save]
 *       - this param should not be saved into a model text representation via Config::SaveMembersToString(). Use if:
 *           - param is only used by the CLI (especially the "predict" and "convert_model" tasks)
 *           - param is related to Falcata writing files (e.g. "output_model", "save_binary")
 */
#ifndef FALCATA_INCLUDE_FALCATA_CONFIG_H_
#define FALCATA_INCLUDE_FALCATA_CONFIG_H_

#include <Falcata/export.h>
#include <Falcata/meta.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/log.h>

#include <string>
#include <algorithm>
#include <cctype>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Falcata {

/*! \brief Types of tasks */
enum TaskType {
  // KRefitTree (capital K) is the upstream LightGBM spelling, kept as is
  kTrain, kPredict, kConvertModel, KRefitTree, kSaveBinary
};
const int kDefaultNumLeaves = 31;

// Gradient/hessian quantization mode (resolved from the ``quant_mode`` param).
enum class QuantMode : int {
  kNone = 0,        // full-precision fp64 accumulation
  kStochastic = 1,  // Falcata-native quantized training (stochastic rounding)
  kFixedPoint = 2,  // deterministic fixed-point quant with gap-gated robust scale
};

// CUDA histogram/gain math precision (resolved from the ``cuda_precision`` param).
enum class CudaPrecision : int {
  kFP64 = 0,
  kFP32 = 1,
};

struct Config {
 public:
  Config() {}
  explicit Config(std::unordered_map<std::string, std::string> parameters_map) {
    Set(parameters_map);
  }
  /*!
  * \brief A prediction's parameters (see SetForPrediction)
  * \param parameters The prediction's parameter string, as the C API's predict functions take it (may be nullptr)
  */
  FALCATA_EXPORT static Config ForPrediction(const char* parameters);
  std::string ToString() const;
  /*!
  * \brief Get string value by specific name of key
  * \param params Store the key and value for params
  * \param name Name of key
  * \param out Value will assign to out if key exists
  * \return True if key exists
  */
  inline static bool GetString(
    const std::unordered_map<std::string, std::string>& params,
    const std::string& name, std::string* out);

  /*!
  * \brief Get int value by specific name of key
  * \param params Store the key and value for params
  * \param name Name of key
  * \param out Value will assign to out if key exists
  * \return True if key exists
  */
  inline static bool GetInt(
    const std::unordered_map<std::string, std::string>& params,
    const std::string& name, int* out);

  /*!
  * \brief Get double value by specific name of key
  * \param params Store the key and value for params
  * \param name Name of key
  * \param out Value will assign to out if key exists
  * \return True if key exists
  */
  inline static bool GetDouble(
    const std::unordered_map<std::string, std::string>& params,
    const std::string& name, double* out);

  /*!
  * \brief Get bool value by specific name of key
  * \param params Store the key and value for params
  * \param name Name of key
  * \param out Value will assign to out if key exists
  * \return True if key exists
  */
  inline static bool GetBool(
    const std::unordered_map<std::string, std::string>& params,
    const std::string& name, bool* out);

  /*!
  * \brief Sort aliases by length and then alphabetically
  * \param x Alias 1
  * \param y Alias 2
  * \return true if x has higher priority than y
  */
  inline static bool SortAlias(const std::string& x, const std::string& y);

  static void KeepFirstValues(const std::unordered_map<std::string, std::vector<std::string>>& params, std::unordered_map<std::string, std::string>* out);
  static void KV2Map(std::unordered_map<std::string, std::vector<std::string>>* params, const char* kv);
  static void SetVerbosity(const std::unordered_map<std::string, std::vector<std::string>>& params);
  static std::unordered_map<std::string, std::string> Str2Map(const char* parameters);

  #ifndef __NVCC__
  #pragma region Parameters

  #pragma region Core Parameters
  #endif  // __NVCC__

  // [no-automatically-extract]
  // [no-save]
  // alias = config_file
  // desc = path of config file
  // desc = **Note**: can be used only in CLI version
  std::string config = "";

  // [no-automatically-extract]
  // [no-save]
  // type = enum
  // default = train
  // options = train, predict, convert_model, refit
  // alias = task_type
  // desc = ``train``, for training, aliases: ``training``
  // desc = ``predict``, for prediction, aliases: ``prediction``, ``test``
  // desc = ``convert_model``, for converting model file into if-else format, see more information in `Convert Parameters <#convert-parameters>`__
  // desc = ``refit``, for refitting existing models with new data, aliases: ``refit_tree``
  // desc = ``save_binary``, load train (and validation) data then save dataset to binary file. Typical usage: ``save_binary`` first, then run multiple ``train`` tasks in parallel using the saved binary file
  // desc = **Note**: can be used only in CLI version; for language-specific packages you can use the correspondent functions
  TaskType task = TaskType::kTrain;

  // [no-automatically-extract]
  // [no-save]
  // type = enum
  // options = regression, regression_l1, huber, fair, poisson, quantile, multi_quantile, mape, gamma, tweedie, negative_binomial, survival_aft, survival_cox, rmse_with_uncertainty, distributional, era_corr, era_sharpe, binary, fairgbm, multiclass, multiclassova, multi_label, cross_entropy, cross_entropy_lambda, lambdarank, rank_xendcg, query_softmax, yetirank
  // alias = objective_type, app, application, loss
  // desc = regression application
  // descl2 = ``regression``, L2 loss, aliases: ``regression_l2``, ``l2``, ``mean_squared_error``, ``mse``, ``l2_root``, ``root_mean_squared_error``, ``rmse``
  // descl2 = ``regression_l1``, L1 loss, aliases: ``l1``, ``mean_absolute_error``, ``mae``
  // descl2 = ``huber``, `Huber loss <https://en.wikipedia.org/wiki/Huber_loss>`__
  // descl2 = ``fair``, `Fair loss <https://www.kaggle.com/c/allstate-claims-severity/discussion/24520>`__
  // descl2 = ``poisson``, `Poisson regression <https://en.wikipedia.org/wiki/Poisson_regression>`__, alias: ``count:poisson``
  // descl2 = ``quantile``, `Quantile regression <https://en.wikipedia.org/wiki/Quantile_regression>`__
  // descl2 = ``multi_quantile``, joint multi-quantile pinball regression over a vector of levels ``quantile_alpha`` (aliases: ``multiquantile``, ``quantile_multi``); supports both ``tree_mode="scalar"`` and shared-structure GPU ``tree_mode="vector_leaf"`` with optional ``quantile_non_crossing=true``
  // descl2 = ``mape``, `MAPE loss <https://en.wikipedia.org/wiki/Mean_absolute_percentage_error>`__, aliases: ``mean_absolute_percentage_error``
  // descl2 = ``gamma``, Gamma regression with log-link (alias: ``reg:gamma``). It might be useful, e.g., for modeling insurance claims severity, or for any target that might be `gamma-distributed <https://en.wikipedia.org/wiki/Gamma_distribution#Occurrence_and_applications>`__
  // descl2 = ``tweedie``, Tweedie regression with log-link (alias: ``reg:tweedie``). It might be useful, e.g., for modeling total loss in insurance, or for any target that might be `tweedie-distributed <https://en.wikipedia.org/wiki/Tweedie_distribution#Occurrence_and_applications>`__
  // descl2 = ``negative_binomial``, Negative Binomial count regression with log-link and size/dispersion parameter ``negbin_dispersion`` (``Var(Y) = mu + mu^2 / r``, aliases: ``negbin``, ``nb``, ``count:negbin``, ``count:negative_binomial``); set ``negbin_estimate_dispersion=true`` to estimate ``r`` via profile MLE during training
  // descl2 = ``survival_aft``, Accelerated Failure Time survival regression with log-link (aliases: ``survival:aft``, ``aft``). Supports uncensored, right-, left-, and interval-censored targets via ``label_upper_bound`` or signed labels
  // descl2 = ``survival_cox``, Cox proportional hazards partial likelihood (aliases: ``survival:cox``, ``cox``) with Breslow ties and signed survival labels (``>0`` event, ``<0`` right-censored)
  // descl2 = ``rmse_with_uncertainty``, Gaussian negative log-likelihood regression predicting both mean and aleatoric variance ``[mean, variance]`` with natural-gradient Hessians (aliases: ``rmsewithuncertainty``, ``gaussian_nll``); pairs with SGLB (``langevin=true``) and ``predict_virtual_ensemble`` for data/knowledge uncertainty decomposition
  // descl2 = ``distributional``, multi-parameter distributional gradient boosting (NGBoost / XGBoostLSS style, aliases: ``dist``, ``ngboost``, ``lss``) predicting full conditional distributions via ``dist_family`` (``normal``, ``student_t``, ``laplace``, ``lognormal``, ``gamma``, ``negbin``) with Fisher-information natural gradients or observed Hessians on scalar or vector leaves
  // descl2 = ``era_corr``, per-era Pearson correlation boosting objective across ``Dataset.era`` strata (alias: ``era_correlation``) for temporally shifted / multi-era datasets such as Numerai and TabReD
  // descl2 = ``era_sharpe``, per-era correlation Sharpe-ratio boosting objective across ``Dataset.era`` strata, up-weighting lagging eras via the exact Sharpe chain rule to reduce cross-era variance and drawdowns
  // descl2 = ``ordinal_cdf``, ordinal regression on cumulative indicators, one binary log loss per threshold of ``ordinal_thresholds`` (aliases: ``ordinal``, ``ordinal_regression``); made for zero-inflated, heavy-tailed or censored targets. Predicts monotone tail probabilities, and their expected value through ``FLC_BoosterOrdinalExpectedValue``
  // descl2 = ``era_corr`` and ``era_sharpe`` take several targets like ``multi_regression``: set ``num_class`` to the number of label columns; every target gets its own per-era statistics, and NaN labels are missing
  // desc = binary classification application
  // descl2 = ``binary``, binary `log loss <https://en.wikipedia.org/wiki/Cross_entropy>`__ classification (or logistic regression)
  // descl2 = requires labels in {0, 1}; labels strictly between 0 and 1 are not used as probabilities, and give a warning. See ``cross-entropy`` application for general probability labels in [0, 1]
  // descl2 = ``fairgbm``, fairness-constrained binary classification (alias ``fair_binary``) enforcing group fairness across ``Dataset.constraint_group`` via Proxy-Lagrangian dual ascent (`equalized_odds`, `fpr_parity`, `fnr_parity`, `demographic_parity`)
  // desc = multi-class classification application
  // descl2 = ``multiclass``, `softmax <https://en.wikipedia.org/wiki/Softmax_function>`__ objective function, aliases: ``softmax``
  // descl2 = ``multiclassova``, `One-vs-All <https://en.wikipedia.org/wiki/Multiclass_classification#One-vs.-rest>`__ binary objective function, aliases: ``multiclass_ova``, ``ova``, ``ovr``
  // descl2 = ``multi_label``, independent multi-label binary logloss over a 2D ``[num_data, num_class]`` target matrix with labels in ``[0, 1]`` (aliases: ``multilabel``, ``multi_binary``, ``binary_multi``); supports both ``tree_mode="scalar"`` and shared-structure GPU ``tree_mode="vector_leaf"`` with SketchBoost
  // descl2 = ``num_class`` should be set as well
  // desc = cross-entropy application
  // descl2 = ``cross_entropy``, objective function for cross-entropy (with optional linear weights), aliases: ``xentropy``
  // descl2 = ``cross_entropy_lambda``, alternative parameterization of cross-entropy, aliases: ``xentlambda``
  // descl2 = label is anything in interval [0, 1]
  // desc = ranking application
  // descl2 = ``lambdarank``, `lambdarank <https://proceedings.neurips.cc/paper/2006/hash/af44c4c56f385c43f2529f9b1b018f6a-Abstract.html>`__ objective. `label_gain <#label_gain>`__ can be used to set the gain (weight) of ``int`` label and all values in ``label`` must be smaller than number of elements in ``label_gain``
  // descl2 = ``rank_xendcg``, `XE_NDCG_MART <https://arxiv.org/abs/1911.09798>`__ ranking objective function, aliases: ``xendcg``, ``xe_ndcg``, ``xe_ndcg_mart``, ``xendcg_mart``
  // descl2 = ``rank_xendcg`` is faster than and achieves the similar performance as ``lambdarank``
  // descl2 = for ``lambdarank`` and the default ``ndcg`` metric, label should be ``int`` type, and larger number represents the higher relevance (e.g. 0:bad, 1:fair, 2:good, 3:perfect)
  // descl2 = ``query_softmax``, CatBoost-style listwise query softmax cross-entropy ranking objective (aliases: ``querysmax``, ``query_smax``, ``listnet``); normalizes each query's target distribution by total relevance ``sum(y)`` (all-zero queries produce zero gradients), supports non-negative continuous or integer labels (set ``metric=None`` for fractional labels), and uses inverse temperature ``query_softmax_beta``
  // descl2 = ``yetirank``, CatBoost-style `YetiRank <https://proceedings.mlr.press/v14/gulin11a.html>`__ stochastic adjacent-pair ranking objective (alias: ``yeti_rank``); supports finite continuous or integer labels (set ``metric=None`` for non-integer or negative labels) and is controlled by ``yetirank_permutations``, ``yetirank_decay``, ``sigmoid``, and ``objective_seed``
  // desc = custom objective function (gradients and hessians not computed directly by Falcata)
  // descl2 = ``custom``
  // descl2 = must be passed through parameters explicitly in the C API
  // descl2 = **Note**: cannot be used in CLI version
  std::string objective = "regression";

  // [no-automatically-extract]
  // [no-save]
  // type = enum
  // alias = boosting_type, boost
  // options = gbdt, rf, dart
  // desc = ``gbdt``, traditional Gradient Boosting Decision Tree, aliases: ``gbrt``
  // desc = ``rf``, Random Forest, aliases: ``random_forest``
  // desc = ``dart``, `Dropouts meet Multiple Additive Regression Trees <https://arxiv.org/abs/1505.01866>`__
  // descl2 = **Note**: internally, Falcata uses ``gbdt`` mode for the first ``1 / learning_rate`` iterations
  std::string boosting = "gbdt";

  // [no-automatically-extract]
  // type = enum
  // options = bagging, goss, mvs
  // desc = ``bagging``, Randomly Bagging Sampling
  // descl2 = **Note**: ``bagging`` is only effective when ``bagging_freq > 0`` and ``bagging_fraction < 1.0``
  // desc = ``goss``, Gradient-based One-Side Sampling
  // desc = ``mvs``, Minimal Variance Sampling (gradient-norm importance sampling with unbiased ``1 / p`` reweighting, CPU and CUDA including ``num_gpu > 1``; requires ``bagging_fraction < 1.0``)
  // desc = *New in version 4.0.0*
  std::string data_sample_strategy = "bagging";

  // alias = train, train_data, train_data_file, data_filename
  // desc = path of training data, Falcata will train from this data
  // desc = **Note**: can be used only in CLI version
  std::string data = "";

  // alias = test, valid_data, valid_data_file, test_data, test_data_file, valid_filenames
  // default = ""
  // desc = path(s) of validation/test data, Falcata will output metrics for these data
  // desc = support multiple validation data, separated by ``,``
  // desc = **Note**: can be used only in CLI version
  std::vector<std::string> valid;

  // alias = num_iteration, n_iter, num_tree, num_trees, num_round, num_rounds, nrounds, num_boost_round, n_estimators, max_iter
  // check = >=0
  // desc = number of boosting iterations
  // desc = **Note**: internally, Falcata constructs ``num_class * num_iterations`` trees for multi-class classification problems
  int num_iterations = 100;

  // alias = shrinkage_rate, eta
  // check = >0.0
  // desc = shrinkage rate
  // desc = in ``dart``, it also affects on normalization weights of dropped trees
  double learning_rate = 0.1;

  // check = >0
  // desc = number of boosting iterations grown on the same gradients and hessians (gradient-batched boosting)
  // desc = ``1`` (default) computes new gradients for every iteration. With ``K > 1`` the gradients of one iteration are reused for the next ``K - 1``: every tree is a Newton step from the same point, and ``num_iterations`` still counts trees
  // desc = each tree is shrunk by ``min(learning_rate, 1 / K)``, so a batch moves at most one full step along its average tree
  // desc = the trees of a batch must differ: needs ``bagging_freq=1`` with a bagging fraction, ``feature_fraction``, ``feature_fraction_bylevel``, ``feature_fraction_bynode``, ``extra_trees``, ``honest`` without ``honest_fixed_separation`` or ``split_axis=sparse_oblique`` (binary objectives: also ``pos_bagging_fraction`` / ``neg_bagging_fraction``)
  // desc = only with ``boosting=gbdt``; not with a custom objective, GOSS, MVS, ``langevin``, ``model_shrink_rate > 0``, ``bagging_by_query``, ``row_mult``, or ``tree_mode=vector_leaf``
  // desc = a parameter reset keeps the current batch on single-GPU/CPU unless it changes the objective or ``trees_per_gradient`` (multi-GPU NCCL resets always invalidate the current batch); the value is written to model files only when above ``1``
  // [no-save]
  int trees_per_gradient = 1;

  // default = 31
  // alias = num_leaf, max_leaves, max_leaf, max_leaf_nodes
  // check = >1
  // check = <=131072
  // desc = max number of leaves in one tree
  int num_leaves = kDefaultNumLeaves;

  // [no-automatically-extract]
  // [no-save]
  // type = enum
  // options = serial, feature, data, voting
  // alias = tree, tree_type, tree_learner_type
  // desc = ``serial``, single machine tree learner
  // desc = ``feature``, feature parallel tree learner, aliases: ``feature_parallel``
  // desc = ``data``, data parallel tree learner, aliases: ``data_parallel``
  // desc = ``voting``, voting parallel tree learner, aliases: ``voting_parallel``
  // desc = refer to `Distributed Learning Guide <./Parallel-Learning-Guide.rst>`__ to get more details
  std::string tree_learner = "serial";

  // [no-save]
  // type = enum
  // options = scalar, vector_leaf
  // desc = controls whether each tree leaf stores one output or a vector of outputs
  // desc = ``scalar`` is the production path and remains the default
  // desc = ``vector_leaf`` trains ONE shared-structure multi-output tree per iteration on CPU or CUDA for ``multi_regression``, ``multi_quantile``, ``multiclass``, ``multiclassova``, and ``multi_label`` (supporting arbitrary ``num_class > 1`` via SketchBoost gradient sketching when ``num_class > 16`` or ``sketch_method != "none"``); with ``objective=regression`` it exposes the T=1 model and prediction plumbing
  std::string tree_mode = "scalar";

  // type = enum
  // options = auto, none, top_k, random_proj, random_sample
  // desc = used only in ``tree_mode=vector_leaf`` multi-target training (CPU and CUDA)
  // desc = SketchBoost gradient-matrix sketching strategy for split scoring (when sketching is active or Hessians vary per target, exact full-output Newton leaf values are refitted on all ``num_class`` outputs; unsketched shared-Hessian ``multi_regression`` and ``multi_quantile`` keep the exact split-finder leaf values directly): ``auto`` (exact when ``num_class <= 16``, ``random_proj`` when ``num_class > 16`` or ``sketch_outputs < num_class``, but ``top_k`` there if ``lambda_l1``, ``max_delta_step`` or ``monotone_constraints`` is set, or if targets have missing labels; with ``boosting=rf`` it is ``random_sample`` instead of ``top_k``), ``none`` (exact unsketched, requires ``num_class <= 16``), ``top_k`` (top-K outputs by gradient L2 energy), ``random_proj`` (Rademacher random projection), or ``random_sample`` (uniform random subset of K outputs per round)
  // desc = ``random_proj`` cannot be combined with ``lambda_l1``, ``max_delta_step`` or ``monotone_constraints``: they limit each target separately, and a projection mixes the targets
  // desc = with ``boosting=rf``, ``top_k`` picks nearly the same targets for every tree, because a forest's gradients do not change between trees; use ``random_proj`` or ``random_sample``
  std::string sketch_method = "auto";

  // check = >=0
  // alias = sketch_dim
  // desc = used only in ``tree_mode=vector_leaf`` multi-target training (CPU and CUDA)
  // desc = number of sketched gradient dimensions ``K`` in ``[2, min(num_class, 16)]`` used for split scoring under SketchBoost; ``0`` selects ``min(num_class, 16)`` automatically when sketching is active
  int sketch_outputs = 0;

  // type = multi-double
  // default = None
  // desc = used only in ``tree_mode=vector_leaf`` multi-target training (CPU, CUDA, and Metal)
  // desc = importance of each target when choosing the shared splits, one finite value ``>= 0`` per output (``num_class`` values, not all ``0``): target ``t``'s part of the split gain is multiplied by ``target_weights[t]``, so ``1.0,0.3,0.3`` lets two auxiliary targets guide the splits without overpowering the first
  // desc = leaf values and evaluation metrics do not use it: every target, even one with weight ``0``, gets its own unweighted leaf values. Unset or all ``1`` means equal weights
  std::vector<double> target_weights;

  // type = enum
  // options = none, mean, boltzmann, directional, directional_gain
  // alias = era_splitting
  // desc = era-aware split scoring mode for temporally shifted / multi-era datasets such as Numerai and TabReD (requires ``Dataset(..., era=...)``): ``none`` (default pooled splitting), ``mean`` (equal-weighted mean of per-era gains), ``boltzmann`` (scale-invariant Boltzmann soft-min over per-era gains using ``era_split_beta``), ``directional`` (DeLise directional era splitting maximizing cross-era split-direction agreement), or ``directional_gain`` (mean per-era gain weighted by ``agreement ** era_split_directional_power``)
  // desc = with multi-target ``tree_mode=vector_leaf`` the gain of an era is summed over the targets, and the agreement is the mean of the targets' agreements weighted by their pooled gains; leaf values are the exact Newton values of every target
  std::string era_split_mode = "none";

  // desc = Boltzmann temperature parameter ``beta`` for ``era_split_mode=boltzmann``; negative values act as a soft-min penalizing splits that fail in any era (default ``-1.0``), ``0.0`` recovers equal-weighted mean gain, and positive values act as a soft-max
  double era_split_beta = -1.0;

  // check = >=0.0
  // desc = directional agreement exponent ``p`` for ``era_split_mode=directional_gain`` (``mean_era_gain * agreement ** p``)
  double era_split_directional_power = 2.0;

  // check = >=0
  // check = <=256
  // desc = maximum number of chronological era buckets ``E`` used in per-era split histograms (``0`` uses all distinct eras up to 256; when ``num_eras > E``, chronological eras are merged into ``E`` contiguous equal-era-count blocks)
  int era_split_buckets = 16;

  // check = >=1
  // desc = minimum number of active eras (with both left and right children non-empty) required for a split candidate to be accepted under era splitting
  int era_split_min_eras = 2;

  // alias = growing_strategy
  // type = enum
  // options = leaf_wise, oblivious
  // desc = tree growth strategy: ``leaf_wise`` (default LightGBM best-first) or ``oblivious`` (symmetric trees where all nodes at the same depth share one split condition, as in TF-DF/YDF ``OBLIVIOUS`` and CatBoost)
  std::string tree_growth = "leaf_wise";

  // type = enum
  // options = axis_aligned, sparse_oblique
  // desc = split axis strategy: ``axis_aligned`` (default single-feature splits) or ``sparse_oblique`` (native per-node sparse random linear projections following TF-DF/YDF ``SPARSE_OBLIQUE`` and Tomita et al., JMLR 2020)
  std::string split_axis = "axis_aligned";

  // check = >0.0
  // desc = exponent controlling the number of candidate sparse oblique projections evaluated per node: ``ceil(P ** exponent)`` capped by ``sparse_oblique_max_num_projections``
  double sparse_oblique_num_projections_exponent = 1.0;

  // check = >=1
  // desc = upper bound on the number of candidate sparse oblique projections evaluated per node
  int sparse_oblique_max_num_projections = 256;

  // check = >=1.0
  // desc = average number of non-zero numerical features per sparse oblique projection (minimum 2 when at least 2 numerical features are available)
  double sparse_oblique_projection_density_factor = 2.0;

  // type = enum
  // options = min_max, standard_deviation, none
  // desc = per-feature normalization applied inside sparse oblique projections before combining features
  std::string sparse_oblique_normalization = "min_max";

  // type = enum
  // options = continuous, binary, mhld
  // desc = weight distribution for sparse oblique projections: ``continuous`` (uniform in [-1, 1]), ``binary`` ({-1, +1}), or ``mhld`` (supervised gradient-stratum Hellinger-weighted LDA + Fisher projections without random sparse projections; automatically enables MHLD even when ``sparse_oblique_mhld=false`` and keeps axis-aligned candidates as fallback)
  std::string sparse_oblique_weights = "continuous";

  // type = enum
  // options = histogram, adaptive, exact
  // desc = per-node split-finding algorithm for sparse oblique projections: ``histogram`` (128-bin histogram on every node), ``adaptive`` (exact sorted splits for small nodes with ``count <= sparse_oblique_exact_threshold`` and 128-bin histograms for larger nodes, following arXiv:2603.00326), or ``exact`` (exact sorted splits on every node)
  std::string sparse_oblique_split_mode = "histogram";

  // check = >=2
  // desc = maximum node row count that uses exact sorted split evaluation when ``sparse_oblique_split_mode=adaptive`` (on CUDA, nodes with ``<= 512`` rows use a single-pass shared-memory bitonic sort kernel)
  int sparse_oblique_exact_threshold = 256;

  // desc = if ``true``, augments random sparse oblique projections with supervised gradient-stratum Hellinger-weighted LDA (MHLD) + Fisher oblique projections at every node; automatically enabled when ``sparse_oblique_weights=mhld``
  bool sparse_oblique_mhld = false;

  // check = >=2
  // check = <=32
  // desc = maximum number of top gradient-correlated active features included in each per-node MHLD covariance/LDA solve
  int sparse_oblique_mhld_max_features = 16;

  // check = >=1e-12
  // desc = dimensionless relative ridge regularization (scaled by average diagonal feature variance) added during MHLD oblique projection solves
  double sparse_oblique_mhld_reg = 1e-3;

  // desc = random seed for per-node sparse oblique projection generation
  int sparse_oblique_seed = 17;

  // alias = num_thread, nthread, nthreads, n_jobs
  // desc = used only in ``train``, ``prediction`` and ``refit`` tasks or in correspondent functions of language-specific packages
  // desc = number of threads for Falcata
  // desc = ``0`` means default number of threads in OpenMP
  // desc = for the best speed, set this to the number of **real CPU cores**, not the number of threads (most CPUs use `hyper-threading <https://en.wikipedia.org/wiki/Hyper-threading>`__ to generate 2 threads per CPU core)
  // desc = do not set it too large if your dataset is small (for instance, do not use 64 threads for a dataset with 10,000 rows)
  // desc = be aware a task manager or any similar CPU monitoring tool might report that cores not being fully utilized. **This is normal**
  // desc = for distributed learning, do not use all CPU cores because this will cause poor performance for the network communication
  // desc = **Note**: please **don't** change this during training, especially when running multiple jobs simultaneously by external packages, otherwise it may cause undesirable errors
  int num_threads = 0;

  // [no-automatically-extract]
  // [no-save]
  // type = enum
  // options = cpu, cuda, metal
  // alias = device
  // desc = device for the tree learning
  // desc = ``cuda`` is Falcata's primary backend: the CUDA-native tree learner. This is where Falcata's speed lives -- see `Features <./Features.rst#the-cuda-native-training-pipeline>`__ and the related parameters ``quant_mode``, ``cuda_precision``, ``cuda_plan``
  // desc = ``metal`` is Falcata's native Apple Silicon Metal GPU backend (requires macOS build with ``USE_METAL=ON``)
  // desc = ``cpu`` is the portable backend supporting the widest range of operating systems and hardware (both full-precision and quantized training)
  // desc = ``gpu`` selected the legacy OpenCL backend inherited from LightGBM. That backend has been removed: ``gpu`` now logs a warning and behaves exactly as ``cuda``. It is deprecated and will be removed in a future version; use ``cuda``
  // desc = **Note**: on CUDA builds, leaving ``device_type`` unset auto-selects ``cuda`` when a usable GPU is present (a one-time log line reports the choice); pass ``device_type=cpu`` to force CPU training
  // desc = **Note**: in the Python package, ``Booster.predict()`` of a numpy array with a model trained with ``device_type=cuda`` runs on the GPU only when a cost estimate expects the GPU to finish first by a clear margin and the call's device buffers are small (at most 256 MiB and a tenth of the free device memory; feature contributions stay on the CPU); otherwise on the CPU predictor, as in 1.1.0. Either way the result is the CPU predictor's bit for bit (unless ``deterministic=False`` is passed). The estimate's constants were measured on one RTX 5090; pass ``device="cuda"`` or ``device="cpu"`` to ``predict`` to choose (see its docstring and section 8 of `performance <https://github.com/MechaFauna-ai/Falcata/blob/master/docs/performance.md>`__)
  // desc = **Note**: refer to `Installation Guide <./Installation-Guide.rst>`__ to build Falcata with CUDA support
  std::string device_type = "cpu";

  // [no-automatically-extract]
  // alias = random_seed, random_state
  // default = None
  // desc = this seed is used to generate other seeds, e.g. ``data_random_seed``, ``feature_fraction_seed``, etc.
  // desc = by default, this seed is unused in favor of default values of other seeds
  // desc = this seed has lower priority in comparison with other seeds, which means that it will be overridden, if you set other seeds explicitly
  int seed = 0;

  // desc = on ``device_type=cuda``, quantized training (``quant_mode=fixedpoint`` or ``stochastic``) is run-to-run deterministic whatever this parameter says (except leaf-wise ``quant_train_renew_leaf=true``, ``lambdarank``, or ``honest=true`` with ``deterministic=false``, where ``deterministic=true`` enables fixed-order reductions): it sums integer histograms, whose order does not matter. Non-quantized training (``quant_mode=none``) builds its histograms by default with whichever construct is expected to be faster for the training's shape (``cuda_plan`` key ``nonquant_hist_cost``): the float-atomic kernels, whose models can differ in the last bits from run to run, or the fixed-point construct; run-to-run identity there is opt-in and never the reason for the default's choice. What ``true`` does on ``cuda``: when neither ``quant_mode`` nor ``use_quantized_grad`` is set, it selects near-lossless quantized training (``quant_mode=fixedpoint`` at the finest safe ``quant_bins`` for the dataset), whose models are also bit-identical across host machines and GPU models, at quality equal to full-precision training; with ``quant_mode=none`` or ``use_quantized_grad=false`` set explicitly (``quant_mode=auto`` counts as not set), or with a request where automatic deterministic promotion skips quantization (forced splits, monotone or interaction constraints, single-target vector-leaf trees, or sparse oblique splits — though explicit ``quant_mode=fixedpoint``/``stochastic`` supports forced splits, monotone/interaction constraints, and era splitting), training stays non-quantized and uses its deterministic histograms (the ``cuda_plan`` key ``nonquant_deterministic``, which can also be set on its own; an explicit key wins), slower than the default where the default takes the float-atomic kernels. Exceptions, whose models can still vary from run to run with ``true``: multi-target vector-leaf trees without quantization, non-quantized histograms whose widest feature partition exceeds the GPU's shared-memory limit for the fixed-point table, non-quantized era/sparse-oblique/wide-data trees when non-finite gradients or hessians trigger the FP64 fallback, and cross-rank floating-point ``ncclSum`` reductions under ``num_gpu > 1``
  // desc = on ``cpu``, when neither ``force_col_wise`` nor ``force_row_wise`` is set, ``deterministic=true`` skips the timing test and selects column-wise histograms, removing layout-dependent run-to-run variation (an explicit ``force_col_wise=true`` or ``force_row_wise=true`` wins). For histogram accumulation, column-wise feature groups also avoid thread-count-dependent block splitting, whereas ``force_row_wise=true`` or sparse conflicting features bundled into a multi-value group partition rows by ``num_threads`` so results are repeatable for a fixed ``num_threads`` and can differ across thread counts. CPU objectives or samplers with unordered parallel reductions (such as ``survival_aft`` and ``negbin_estimate_dispersion=true``) can still vary across runs or thread counts
  // desc = when you use the different seeds, different Falcata versions, the binaries compiled by different compilers, or in different systems, the results are expected to be different
  // desc = you can `raise issues <https://github.com/MechaFauna-ai/Falcata/issues>`__ in Falcata GitHub repo when you meet the unstable results
  // desc = **Note**: setting this to ``true`` may slow down the training
  // desc = **Note**: on ``cpu``, ``deterministic=true`` fixes the histogram layout without setting ``force_col_wise=true`` or ``force_row_wise=true``; pass ``force_row_wise=true`` only if you explicitly want row-wise histograms
  bool deterministic = false;

  #ifndef __NVCC__
  #pragma endregion

  #pragma region Learning Control Parameters
  #endif  // __NVCC__

  // desc = used only with ``cpu`` device type
  // desc = set this to ``true`` to force col-wise histogram building
  // desc = enabling this is recommended when:
  // descl2 = the number of columns is large, or the total number of bins is large
  // descl2 = ``num_threads`` is large, e.g. ``> 20``
  // descl2 = you want to reduce memory cost
  // desc = **Note**: when both ``force_col_wise`` and ``force_row_wise`` are ``false`` (and ``deterministic`` is ``false``), Falcata will firstly try them both, and then use the faster one. To remove the overhead of testing set the faster one to ``true`` manually
  // desc = **Note**: this parameter cannot be used at the same time with ``force_row_wise``, choose only one of them
  bool force_col_wise = false;

  // desc = used only with ``cpu`` device type
  // desc = set this to ``true`` to force row-wise histogram building
  // desc = enabling this is recommended when:
  // descl2 = the number of data points is large, and the total number of bins is relatively small
  // descl2 = ``num_threads`` is relatively small, e.g. ``<= 16``
  // descl2 = you want to use small ``bagging_fraction`` or ``goss`` sample strategy to speed up
  // desc = **Note**: setting this to ``true`` will double the memory cost for Dataset object. If you have not enough memory, you can try setting ``force_col_wise=true``
  // desc = **Note**: when both ``force_col_wise`` and ``force_row_wise`` are ``false`` (and ``deterministic`` is ``false``), Falcata will firstly try them both, and then use the faster one. To remove the overhead of testing set the faster one to ``true`` manually
  // desc = **Note**: this parameter cannot be used at the same time with ``force_col_wise``, choose only one of them
  bool force_row_wise = false;

  // alias = hist_pool_size
  // desc = max cache size in MB for historical histogram
  // desc = ``< 0`` means no limit
  // desc = **Note**: a limit that holds fewer histograms than ``num_leaves`` can change the model: a histogram that left the cache is built again from the data instead of being subtracted from its parent's, which rounds differently
  // desc = ignored with monotone constraints and ``monotone_constraints_method=intermediate`` or ``advanced``, which need the histograms of all leaves
  // desc = the limit is per model. The members of an ensemble on the CPU share one set of histogram buffers, one per cache slot, each as large as the widest member using that slot needs. A wide member with few leaves beside a narrow member with many can so need more than either alone
  double histogram_pool_size = -1.0;

  // desc = limit the max depth for tree model. This is used to deal with over-fitting when ``#data`` is small. Tree still grows leaf-wise
  // desc = ``<= 0`` means no limit
  int max_depth = -1;

  // alias = min_data_per_leaf, min_data, min_child_samples, min_samples_leaf
  // check = >=0
  // desc = minimal number of data in one leaf. Can be used to deal with over-fitting
  // desc = **Note**: this is an approximation based on the Hessian, so occasionally you may observe splits which produce leaf nodes that have less than this many observations
  // desc = with unequal sample weights the approximation counts a row by its share of the node's Hessian: heavily weighted rows count as several, lightly weighted rows as less than one, and scaling all weights changes nothing. See ``min_sum_hessian_in_leaf`` for a limit on the weight itself
  int min_data_in_leaf = 20;

  // alias = min_sum_hessian_per_leaf, min_sum_hessian, min_hessian, min_child_weight
  // check = >=0.0
  // desc = minimal sum hessian in one leaf. Like ``min_data_in_leaf``, it can be used to deal with over-fitting
  // desc = a row adds ``weight * p * (1 - p)`` for ``binary`` and ``cross_entropy``, so the limit scales with the weights. With unequal weights (e.g. confidences of soft labels) use this limit, not ``min_data_in_leaf``, to demand a minimum of evidence per leaf
  double min_sum_hessian_in_leaf = 1e-3;

  // alias = sub_row, subsample, bagging
  // check = >0.0
  // check = <=1.0
  // desc = like ``feature_fraction``, but this will randomly select part of data without resampling
  // desc = can be used to speed up training
  // desc = can be used to deal with over-fitting
  // desc = **Note**: to enable bagging, ``bagging_freq`` should be set to a non zero value as well
  double bagging_fraction = 1.0;

  // alias = pos_sub_row, pos_subsample, pos_bagging
  // check = >0.0
  // check = <=1.0
  // desc = used only in ``binary`` application
  // desc = used for imbalanced binary classification problem, will randomly sample ``#pos_samples * pos_bagging_fraction`` positive samples in bagging
  // desc = should be used together with ``neg_bagging_fraction``
  // desc = set this to ``1.0`` to disable
  // desc = **Note**: to enable this, you need to set ``bagging_freq`` and ``neg_bagging_fraction`` as well
  // desc = **Note**: if both ``pos_bagging_fraction`` and ``neg_bagging_fraction`` are set to ``1.0``,  balanced bagging is disabled
  // desc = **Note**: if balanced bagging is enabled, ``bagging_fraction`` will be ignored
  double pos_bagging_fraction = 1.0;

  // alias = neg_sub_row, neg_subsample, neg_bagging
  // check = >0.0
  // check = <=1.0
  // desc = used only in ``binary`` application
  // desc = used for imbalanced binary classification problem, will randomly sample ``#neg_samples * neg_bagging_fraction`` negative samples in bagging
  // desc = should be used together with ``pos_bagging_fraction``
  // desc = set this to ``1.0`` to disable
  // desc = **Note**: to enable this, you need to set ``bagging_freq`` and ``pos_bagging_fraction`` as well
  // desc = **Note**: if both ``pos_bagging_fraction`` and ``neg_bagging_fraction`` are set to ``1.0``,  balanced bagging is disabled
  // desc = **Note**: if balanced bagging is enabled, ``bagging_fraction`` will be ignored
  double neg_bagging_fraction = 1.0;

  // alias = subsample_freq
  // desc = frequency for bagging
  // desc = ``0`` means disable bagging; ``k`` means perform bagging at every ``k`` iteration. Every ``k``-th iteration, Falcata will randomly select ``bagging_fraction * 100%`` of the data to use for the next ``k`` iterations
  // desc = **Note**: bagging is only effective when ``0.0 < bagging_fraction < 1.0``
  int bagging_freq = 0;

  // alias = bagging_fraction_seed
  // desc = random seed for bagging
  int bagging_seed = 3;

  // desc = whether to do bagging sample by query
  // desc = *New in version 4.6.0*
  bool bagging_by_query = false;

  // alias = sub_feature, colsample_bytree
  // check = >0.0
  // check = <=1.0
  // desc = Falcata will randomly select a subset of features on each iteration (tree) if ``feature_fraction`` is smaller than ``1.0``. For example, if you set it to ``0.8``, Falcata will select 80% of features before training each tree
  // desc = can be used to speed up training
  // desc = can be used to deal with over-fitting
  double feature_fraction = 1.0;

  // alias = sub_feature_bylevel, colsample_bylevel
  // check = >0.0
  // check = <=1.0
  // desc = Falcata will randomly select a subset of the tree's features for each depth of the tree if ``feature_fraction_bylevel`` is smaller than ``1.0``; all nodes at that depth search the same subset. For example, if you set it to ``0.8``, Falcata will select 80% of the tree's features at each depth
  // desc = can be used to deal with over-fitting
  // desc = the samples nest, as in XGBoost: the tree's sample (``feature_fraction``) contains each level's, which contains the samples of that level's nodes (``feature_fraction_bynode``). The final fraction of a node is ``feature_fraction * feature_fraction_bylevel * feature_fraction_bynode``. In leaf-wise growth the nodes of one depth share the level's sample whenever they are grown; a ``tree_growth=oblivious`` level has one split, so there its node sample is one draw too
  // desc = a level's sample depends only on ``feature_fraction_seed``, the tree's index and the depth, and with a value below ``1.0`` a node's sample depends only on its path from the root besides, so ``device_type=cpu``, ``device_type=cuda`` and ``device_type=metal`` search the same features
  // desc = **Note**: like ``feature_fraction_bynode``, and unlike ``feature_fraction``, this does not speed up training
  // desc = **Note**: not supported with multi-target ``tree_mode=vector_leaf``, ``split_select_weights``, ``always_split_variables``, ``feature_groups`` or ``feature_group_weights``, which are refused with an error
  // desc = **Note**: expected to work with ``num_gpu > 1``, but has not been run there yet
  double feature_fraction_bylevel = 1.0;

  // alias = sub_feature_bynode, colsample_bynode
  // check = >0.0
  // check = <=1.0
  // desc = Falcata will randomly select a subset of features on each tree node if ``feature_fraction_bynode`` is smaller than ``1.0``. For example, if you set it to ``0.8``, Falcata will select 80% of features at each tree node
  // desc = can be used to deal with over-fitting
  // desc = **Note**: unlike ``feature_fraction``, this cannot speed up training
  // desc = **Note**: if both ``feature_fraction`` and ``feature_fraction_bynode`` are smaller than ``1.0``, the final fraction of each node is ``feature_fraction * feature_fraction_bynode`` (times ``feature_fraction_bylevel``, if set)
  // desc = **Note**: on ``device_type=cuda`` a value below ``1.0`` (without ``interaction_constraints``) draws each node's sample from a generator of its own, seeded by the seed, the tree and the node's path, so the level-batched flows can search with it; the samples, and so the models, differ from the CPU learner's and from earlier releases (same number of features per node), unless ``feature_fraction_bylevel`` is below ``1.0``, where both draw the same. With ``interaction_constraints``, or the ``cuda_plan`` key ``level_bynode_masks:off``, every tree grows with the per-split loop and the shared random stream as before, several times slower per round (5-40x measured on forest-like shapes)
  double feature_fraction_bynode = 1.0;

  // desc = random seed for ``feature_fraction``
  int feature_fraction_seed = 2;

  // type = multi-double
  // default = None
  // desc = per-feature non-negative sampling weights for ``feature_fraction`` and ``feature_fraction_bynode`` (matching ranger's ``split.select.weights``)
  // desc = length must equal the number of input features; empty uses uniform sampling
  std::vector<double> split_select_weights;

  // type = multi-int
  // default = None
  // desc = 0-based feature indices always included in every node's candidate split set alongside sampled features (matching ranger's ``always.split.variables``)
  std::vector<int> always_split_variables;

  // type = multi-int
  // default = None
  // desc = 0-based group/block ID per feature for blockForest-style per-group feature sampling at each node
  std::vector<int> feature_groups;

  // type = multi-double
  // default = None
  // desc = optional per-group non-negative split gain multipliers (length equal to number of ``feature_groups``)
  std::vector<double> feature_group_weights;

  // desc = build histograms only for the features sampled at each node, for data with far more features than rows (``p >> n``)
  // desc = used only with ``feature_fraction_bynode < 0.5`` and at least 1024 features; the model can differ from the default path in the last digits
  // desc = on by itself when ``split_select_weights``, ``always_split_variables``, ``feature_groups`` or ``feature_group_weights`` is set
  bool wide_bynode_histograms = false;

  // desc = used only with ``cuda`` device type
  // desc = store sparse columns on the GPU as (row, value) pairs instead of one value per row, which saves GPU memory on very sparse data such as single-cell counts
  // desc = every read of such a column is a binary search, so training can be slower; the model is the same
  // desc = set it in the ``Dataset`` parameters
  bool cuda_compressed_sparse_columns = false;

  // alias = extra_tree
  // desc = use extremely randomized trees
  // desc = if set to ``true``, when evaluating node splits Falcata will check only one randomly-chosen threshold for each feature
  // desc = can be used to speed up training
  // desc = can be used to deal with over-fitting
  bool extra_trees = false;

  // desc = random seed for selecting thresholds when ``extra_trees`` is true
  int extra_seed = 6;

  // alias = early_stopping_rounds, early_stopping, n_iter_no_change
  // desc = will stop training if one metric of one validation data doesn't improve in last ``early_stopping_round`` rounds
  // desc = ``<= 0`` means disable
  // desc = can be used to speed up training
  int early_stopping_round = 0;

  // check = >=0.0
  // desc = when early stopping is used (i.e. ``early_stopping_round > 0``), require the early stopping metric to improve by at least this delta to be considered an improvement
  // desc = *New in version 4.4.0*
  double early_stopping_min_delta = 0.0;

  // desc = Falcata allows you to provide multiple evaluation metrics. Set this to ``true``, if you want to use only the first metric for early stopping
  bool first_metric_only = false;

  // check = >=0
  // desc = stop on the rows that bagging leaves out, without a validation set: training of an output ends when the mean improvement of its last ``oob_early_stopping_window`` trees is no longer positive
  // desc = ``0`` (default) means disable. The improvement of a tree is the training loss before the tree minus the loss after it, both measured on the rows that tree did not train on (weighted by the sample weights)
  // desc = ``multi_regression`` and ``multi_label`` stop each target on its own: a stopped target gets one-leaf trees with value 0 from there on and costs no training time; training ends when every target has stopped
  // desc = the trees of the last window are kept, as in GRNBoost2; the usual settings there are ``learning_rate=0.01``, a high ``num_iterations`` and a window of ``25``
  // desc = needs ``boosting=gbdt``, ``data_sample_strategy=bagging``, ``bagging_freq > 0`` and a bagging fraction below ``1.0`` (with ``pos_bagging_fraction`` / ``neg_bagging_fraction``: both), and one of the objectives ``regression``, ``regression_l1``, ``huber``, ``fair``, ``poisson``, ``quantile``, ``mape``, ``gamma``, ``tweedie``, ``negative_binomial``, ``binary``, ``cross_entropy``, ``cross_entropy_lambda``, ``multi_regression`` or ``multi_label``
  // desc = not supported with custom objectives, ``tree_mode=vector_leaf``, ``nesterov``, ``model_shrink_rate > 0``, ``row_mult`` or ``num_gpu > 1``
  // desc = can be combined with ``early_stopping_round``: whichever fires first ends the training. The value is written to model files only when above ``0``
  // [no-save]
  int oob_early_stopping_window = 0;

  // alias = max_tree_output, max_leaf_output
  // save-as = max_delta_step_from_auto ? -1.0 : max_delta_step
  // desc = used to limit the max output of tree leaves
  // desc = negative values select automatic stabilization: for non-quantized ``binary``, ``multiclass``, ``multiclassova``, ``fairgbm``, ``ordinal_cdf`` and ``survival_cox`` with GBDT (including GOSS) or DART, each constant-leaf tree's training step (excluding the initial class-prior offset) is limited to one unit of the sigmoid-scaled score (binary / OVA / fairgbm / ordinal_cdf) or raw score (softmax / Cox log-hazard)
  // desc = automatic stabilization prevents enormous Newton updates when classification or Cox Hessians approach zero; it is applied in both leaf outputs and split gains, on CPU and CUDA, except with ``tree_mode=vector_leaf``, where it limits only the refitted leaf outputs (an explicit positive value also limits split search)
  // desc = ``0`` disables the constraint and restores the historical unbounded Newton update; use this explicitly to reproduce older classification benchmarks
  // desc = positive values specify a raw leaf-output limit, with final max output ``learning_rate * max_delta_step``, and override automatic stabilization
  // desc = automatic stabilization leaves quantized training (but see ``quant_mode``), regression, custom objectives, other objectives and random forests unconstrained
  // desc = with ``linear_tree=true``, the limit applies to constant split outputs, the centered leaf intercept, and the feature-standardized linear slope norm; linear predictions at extreme out-of-distribution inputs are not hard-clipped
  // desc = **Note**: this changes non-quantized classification and ``survival_cox`` training defaults; large steps may be reduced and more iterations may be needed. It does not guarantee monotonically decreasing loss
  double max_delta_step = -1.0;

  // alias = reg_alpha, l1_regularization
  // check = >=0.0
  // desc = L1 regularization
  double lambda_l1 = 0.0;

  // alias = reg_lambda, lambda, l2_regularization
  // check = >=0.0
  // desc = L2 regularization
  double lambda_l2 = 0.0;

  // check = >=0.0
  // desc = linear tree regularization, corresponds to the parameter ``lambda`` in Eq. 3 of `Gradient Boosting with Piece-Wise Linear Regression Trees <https://arxiv.org/abs/1802.05640>`__
  // desc = for non-constant-Hessian objectives (such as classification, ``ordinal_cdf`` and ``survival_cox``), leaf linear systems also apply a weak scale-invariant unit-Hessian prior in standardized centered coordinates to prevent slope divergence when leaf Hessians collapse
  double linear_lambda = 0.0;

  // desc = used only when ``linear_tree=true``
  // desc = if ``true``, selects tree splits using split-time piecewise-linear residual gain of child ridge-regression models (`GBDT-PL <https://arxiv.org/abs/1802.05640>`__) instead of piecewise-constant split gain, targeting smooth continuous functions
  bool linear_split_gain = false;

  // check = >=1
  // check = <=12
  // desc = used only when ``linear_split_gain=true``
  // desc = maximum number of distinct numerical features (path ancestors plus candidate split feature) included in the split-time linear basis when scoring candidate splits
  int linear_pl_max_features = 5;

  // alias = min_split_gain
  // check = >=0.0
  // desc = the minimal gain to perform split
  // desc = can be used to speed up training
  double min_gain_to_split = 0.0;

  // alias = min_split_loss
  // check = >=0.0
  // desc = minimum split gain required to keep an internal node during bottom-up post-pruning (in Falcata's native ``split_gain`` units, matching XGBoost's ``gamma`` / ``min_split_loss`` 1:1)
  // desc = ``0.0`` disables post-pruning with zero overhead
  // desc = with ``monotone_constraints``, only ``monotone_constraints_method = basic`` is supported
  double post_prune_gamma = 0.0;

  // desc = if ``true``, uses honest trees (Athey & Imbens 2016; TF-DF): partitions active training rows into a disjoint structure split (to choose tree splits) and estimation split (to re-estimate unbiased regularized leaf values)
  // desc = reduces leaf-value overfitting, improves probability calibration (Brier/ECE), and lowers prediction correlation with standard greedy trees in ensembles
  bool honest = false;

  // check = >0.0
  // check = <1.0
  // desc = fraction of active training rows reserved for unbiased leaf-value estimation when ``honest = true``; the remaining ``1 - honest_ratio_leaf_examples`` rows determine split structure
  double honest_ratio_leaf_examples = 0.5;

  // desc = if ``true``, reuses the same deterministic structure/estimation row partition across every tree when ``honest = true``; if ``false``, draws a fresh deterministic separation per tree
  bool honest_fixed_separation = false;

  // desc = random seed for honest tree structure/estimation row separation
  int honest_seed = 23;

  // default = true (for plain boosting=rf, objective=binary)
  // desc = if ``true`` with ``boosting = rf`` and ``objective = binary``, replaces 1-step Newton RF leaf values with prior-smoothed Breiman empirical log-odds ``log(p_hat / (1 - p_hat)) / sigmoid``
  // desc = enabled by default for plain ``boosting = rf`` with ``objective = binary`` and ``data_sample_strategy = bagging`` when ``honest = false``, ``linear_tree = false``, ``monotone_constraints`` is unset, focal/ASL/margin terms are unset, and leaf regularizers (``lambda_l1``, ``lambda_l2``, ``path_smooth``, positive ``max_delta_step``) are unset; pass ``rf_breiman_leaves = false`` to use 1-step Newton leaves (or ``rf_leaf_smoothing`` to control Breiman leaf shrinkage)
  // desc = avoids both the ``+-2`` logit saturation of 1-step Newton binary RF leaves on balanced classes and severe probability saturation to ``1.0`` / ``0.0`` (which ties rows and loses ranking order) when classes are imbalanced
  bool rf_breiman_leaves = false;

  // check = >=0.0
  // desc = prior-centered Beta smoothing pseudo-count used when ``rf_breiman_leaves = true`` (shrinks small leaves smoothly toward the training positive rate)
  double rf_leaf_smoothing = 1.0;

  // alias = rate_drop
  // check = >=0.0
  // check = <=1.0
  // desc = used only in ``dart``
  // desc = dropout rate: a fraction of previous trees to drop during the dropout
  double drop_rate = 0.1;

  // desc = used only in ``dart``
  // desc = max number of dropped trees during one boosting iteration
  // desc = ``<=0`` means no limit
  int max_drop = 50;

  // check = >=0.0
  // check = <=1.0
  // desc = used only in ``dart``
  // desc = probability of skipping the dropout procedure during a boosting iteration
  double skip_drop = 0.5;

  // desc = used only in ``dart``
  // desc = set this to ``true``, if you want to use XGBoost DART mode
  bool xgboost_dart_mode = false;

  // desc = used only in ``dart``
  // desc = set this to ``true``, if you want to use uniform drop
  bool uniform_drop = false;

  // desc = used only in ``dart``
  // desc = random seed to choose dropping models
  int drop_seed = 4;

  // check = >=0.0
  // check = <=1.0
  // desc = used only in ``goss``
  // desc = the retain ratio of large gradient data
  double top_rate = 0.2;

  // check = >=0.0
  // check = <=1.0
  // desc = used only in ``goss``
  // desc = the retain ratio of small gradient data
  double other_rate = 0.1;

  // alias = mvs_regularization
  // desc = regularization parameter ``lambda`` for ``data_sample_strategy=mvs`` in per-row sampling weight ``sqrt(g^2 + lambda * h^2)`` (with minimum probability floor ``1e-4 * bagging_fraction``)
  // desc = negative values (default ``-1.0``) auto-estimate ``lambda = max(sum(g^2) / max(sum(h^2), 1e-12), 1e-6)`` each iteration
  double mvs_reg = -1.0;

  // desc = enable Stochastic Gradient Langevin Boosting (SGLB), injecting calibrated zero-mean Gaussian noise ``sqrt(2 / (learning_rate * diffusion_temperature)) * N(0, 1)`` into per-row gradients each iteration (CPU and CUDA including ``num_gpu > 1``, ``boosting=gbdt`` only)
  bool langevin = false;

  // check = >0.0
  // desc = inverse diffusion temperature ``T`` for ``langevin=true``; larger values inject less gradient noise
  double diffusion_temperature = 10000.0;

  // check = >=0.0
  // desc = per-iteration model shrinkage (weight decay) rate ``gamma`` for SGLB / regularized boosting; ``0.0`` disables shrinkage (CPU and CUDA including ``num_gpu > 1``; incompatible with custom objectives, ``init_model``, and ``init_score``)
  double model_shrink_rate = 0.0;

  // options = constant, decreasing
  // desc = schedule for ``model_shrink_rate``: ``constant`` multiplies existing trees by ``1 - learning_rate * model_shrink_rate`` each round, ``decreasing`` uses ``1 - model_shrink_rate / iter``
  std::string model_shrink_mode = "constant";

  // alias = nesterov_boosting
  // desc = if ``true``, enables Nesterov-accelerated gradient boosting (AGB; Biau et al. 2019 / Lu & Mazumder 2020) with exact lazy tree-weight materialization so inference uses a standard tree forest with zero overhead (opt-in; single-machine CPU or CUDA including ``num_gpu > 1``, ``boosting=gbdt`` only)
  bool nesterov = false;

  // alias = nesterov_momentum
  // check = >0.0
  // check = <1.0
  // desc = maximum Nesterov momentum weight ``beta`` in ``(0, 1)`` used when ``nesterov=true``
  double nesterov_max_momentum = 0.5;

  // options = nesterov, constant
  // desc = momentum schedule for ``nesterov=true``: ``nesterov`` uses ``min(nesterov_max_momentum, (k - 1) / (k + 2))`` since the last restart, ``constant`` uses ``nesterov_max_momentum`` after the first step
  std::string nesterov_schedule = "nesterov";

  // desc = if ``true``, enables O'Donoghue-Candes adaptive gradient restart for ``nesterov=true``, resetting momentum whenever the combined step opposes the negative lookahead gradient
  bool nesterov_restart = true;

  // alias = pgbm
  // desc = compute and store PGBM (Sprangers et al., JMLR 2021) per-leaf delta-method gradient/Hessian variance during single-output GBDT training for probabilistic ``(mean, variance)`` prediction via ``predict_pgbm()``
  bool pgbm_leaf_variance = false;

  // check = >=-1.0
  // check = <=0.5
  // alias = tree_correlation
  // desc = default inter-tree correlation parameter ``rho`` in ``[-1.0, 0.5]`` used by PGBM leaf variance propagation when ``predict_pgbm()`` is called without an explicit ``tree_correlation`` override
  double pgbm_tree_correlation = 0.03;

  // check = >0
  // desc = used for the categorical features
  // desc = minimal number of data per categorical group
  int min_data_per_group = 100;

  // check = >0
  // desc = used for the categorical features
  // desc = limit number of split points considered for categorical features. See `the documentation on how Falcata finds optimal splits for categorical features <./Features.rst#optimal-split-for-categorical-features>`_ for more details
  // desc = can be used to speed up training
  int max_cat_threshold = 32;

  // check = >=0.0
  // desc = used for the categorical features
  // desc = L2 regularization in categorical split
  double cat_l2 = 10.0;

  // check = >=0.0
  // desc = used for the categorical features
  // desc = this can reduce the effect of noises in categorical features, especially for categories with few data
  double cat_smooth = 10.0;

  // check = >0
  // desc = used for the categorical features
  // desc = when number of categories of one feature smaller than or equal to ``max_cat_to_onehot``, one-vs-other split algorithm will be used
  int max_cat_to_onehot = 4;

  // check = >=0
  // desc = used for the categorical features
  // desc = number of random category subsets evaluated per categorical feature and node, replacing the sorted exact search (the ``RANDOM`` categorical algorithm of Yggdrasil Decision Forests, Breiman 2001)
  // desc = each subset draws its size uniformly from ``[1, min(max_cat_threshold, (number of candidate categories + 1) / 2)]`` and then draws that many categories without replacement; the subset with the best split gain wins, under the same ``min_data_in_leaf`` / ``min_sum_hessian_in_leaf`` / ``min_data_per_group`` / ``max_cat_threshold`` constraints as the exact search
  // desc = acts as a regularizer on high-cardinality categorical features
  // desc = ``0`` means use the exact sorted search
  // desc = has no effect on features split one-vs-other (``number of categories <= max_cat_to_onehot``)
  // desc = supported by ``device_type = cpu`` and ``device_type = cuda``; the two devices draw their subsets in different orders, so their models differ (as they do under ``extra_trees``). Multi-target vector leaves (``tree_mode=vector_leaf``) draw the same subsets on both
  int cat_random_search = 0;

  // alias = topk
  // check = >0
  // desc = used only in ``voting`` tree learner, refer to `Voting parallel <./Parallel-Learning-Guide.rst#choose-appropriate-parallel-algorithm>`__
  // desc = set this to larger value for more accurate result, but it will slow down the training speed
  int top_k = 20;

  // type = multi-int
  // alias = mc, monotone_constraint, monotonic_cst
  // default = None
  // desc = used for constraints of monotonic features
  // desc = ``1`` means increasing, ``-1`` means decreasing, ``0`` means non-constraint
  // desc = you need to specify all features in order. For example, ``mc=-1,0,1`` means decreasing for the 1st feature, non-constraint for the 2nd feature and increasing for the 3rd feature
  // desc = with ``tree_mode=vector_leaf`` and several targets, a constraint holds for the raw score of every target, and only ``monotone_constraints_method=basic`` is supported
  std::vector<int8_t> monotone_constraints;

  // type = enum
  // alias = monotone_constraining_method, mc_method
  // options = basic, intermediate, advanced
  // desc = used only if ``monotone_constraints`` is set
  // desc = monotone constraints method
  // descl2 = ``basic``, the most basic monotone constraints method. It does not slow down the training speed at all, but over-constrains the predictions
  // descl2 = ``intermediate``, a `more advanced method <https://hal.science/hal-02862802/document>`__, which may slow down the training speed very slightly. However, this method is much less constraining than the basic method and should significantly improve the results
  // descl2 = ``advanced``, an `even more advanced method <https://hal.science/hal-02862802/document>`__, which may slow down the training speed. However, this method is even less constraining than the intermediate method and should again significantly improve the results
  // desc = all three methods are supported on the CPU and CUDA; vector leaves with several targets support only ``basic``
  std::string monotone_constraints_method = "basic";

  // alias = monotone_splits_penalty, ms_penalty, mc_penalty
  // check = >=0.0
  // desc = used only if ``monotone_constraints`` is set
  // desc = `monotone penalty <https://hal.science/hal-02862802/document>`__: a penalization parameter X forbids any monotone splits on the first X (rounded down) level(s) of the tree. The penalty applied to monotone splits on a given depth is a continuous, increasing function the penalization parameter
  // desc = if ``0.0`` (the default), no penalization is applied
  double monotone_penalty = 0.0;

  // type = multi-double
  // alias = feature_contrib, fc, fp, feature_penalty
  // default = None
  // desc = used to control feature's split gain, will use ``gain[i] = max(0, feature_contri[i]) * gain[i]`` to replace the split gain of i-th feature
  // desc = you need to specify all features in order
  std::vector<double> feature_contri;

  // alias = fs, forced_splits_filename, forced_splits_file, forced_splits
  // desc = path to a ``.json`` file that specifies splits to force at the top of every decision tree before best-first learning commences
  // desc = ``.json`` file can be arbitrarily nested, and each split contains ``feature``, ``threshold`` fields, as well as ``left`` and ``right`` fields representing subsplits
  // desc = categorical splits are forced in a one-hot fashion, with ``left`` representing the split containing the feature value and ``right`` representing other values
  // desc = **Note**: the forced split logic will be ignored, if the split makes gain worse
  // desc = see `this file <https://github.com/MechaFauna-ai/Falcata/blob/master/examples/binary_classification/forced_splits.json>`__ as an example
  std::string forcedsplits_filename = "";

  // check = >=0.0
  // check = <=1.0
  // desc = decay rate of ``refit`` task, will use ``leaf_output = refit_decay_rate * old_leaf_output + (1.0 - refit_decay_rate) * new_leaf_output`` to refit trees
  // desc = used only in ``refit`` task in CLI version or as argument in ``refit`` function in language-specific package
  double refit_decay_rate = 0.9;

  // alias = penalties_coefficient
  // check = >=0.0
  // desc = cost-effective gradient boosting multiplier for all penalties (CatBoost-compatible alias: ``penalties_coefficient``)
  double cegb_tradeoff = 1.0;

  // check = >=0.0
  // desc = cost-effective gradient-boosting penalty for splitting a node
  double cegb_penalty_split = 0.0;

  // alias = per_object_feature_penalties
  // type = multi-double
  // default = 0,0,...,0
  // desc = cost-effective gradient boosting penalty for using a feature (CatBoost-compatible alias: ``per_object_feature_penalties``)
  // desc = applied per data point (supported on CPU and CUDA including ``num_gpu > 1`` for both leaf-wise and oblivious trees)
  std::vector<double> cegb_penalty_feature_lazy;

  // alias = first_feature_use_penalties
  // type = multi-double
  // default = 0,0,...,0
  // desc = cost-effective gradient boosting penalty for using a feature (CatBoost-compatible alias: ``first_feature_use_penalties``)
  // desc = applied once per forest (supported on CPU and CUDA for both leaf-wise and oblivious trees)
  std::vector<double> cegb_penalty_feature_coupled;

  // check = >= 0.0
  // desc = controls smoothing applied to tree nodes
  // desc = helps prevent overfitting on leaves with few samples
  // desc = if ``0.0`` (the default), no smoothing is applied
  // desc = if ``path_smooth > 0`` then ``min_data_in_leaf`` must be at least ``2``
  // desc = larger values give stronger regularization
  // descl2 = the weight of each node is ``w * (n / path_smooth) / (n / path_smooth + 1) + w_p / (n / path_smooth + 1)``, where ``n`` is the number of samples in the node, ``w`` is the optimal node weight to minimise the loss (approximately ``-sum_gradients / sum_hessians``), and ``w_p`` is the weight of the parent node
  // descl2 = note that the parent output ``w_p`` itself has smoothing applied, unless it is the root node, so that the smoothing effect accumulates with the tree depth
  double path_smooth = 0;

  // desc = controls which features can appear in the same branch
  // desc = by default interaction constraints are disabled, to enable them you can specify
  // descl2 = for CLI, lists separated by commas, e.g. ``[0,1,2],[2,3]``
  // descl2 = for Python-package, list of lists, e.g. ``[[0, 1, 2], [2, 3]]``
  // descl2 = for R-package, list of character or numeric vectors, e.g. ``list(c("var1", "var2", "var3"), c("var3", "var4"))`` or ``list(c(1L, 2L, 3L), c(3L, 4L))``. Numeric vectors should use 1-based indexing, where ``1L`` is the first feature, ``2L`` is the second feature, etc.
  // desc = any two features can only appear in the same branch only if there exists a constraint containing both features
  std::string interaction_constraints = "";

  // alias = verbose
  // desc = controls the level of Falcata's verbosity
  // desc = ``< 0``: Fatal, ``= 0``: Error (Warning), ``= 1``: Info, ``> 1``: Debug
  int verbosity = 1;

  // [no-save]
  // alias = strict_parameter_validation
  // desc = if ``true``, reject unknown parameter keys with a fatal error even when ``verbosity`` is ``-1``
  // desc = instead of emitting a warning; suggests canonical keys for common mistakes (such as ``tree_growth="oblivious"`` for ``oblivious_tree`` or ``grow_policy``)
  bool strict_params = false;

  // [no-save]
  // alias = model_input, model_in
  // desc = filename of input model
  // desc = for ``prediction`` task, this model will be applied to prediction data
  // desc = for ``train`` task, training will be continued from this model
  // desc = **Note**: can be used only in CLI version
  std::string input_model = "";

  // [no-save]
  // alias = model_output, model_out
  // desc = filename of output model in training
  // desc = **Note**: can be used only in CLI version
  std::string output_model = "Falcata_model.txt";

  // desc = the feature importance type in the saved model file
  // desc = ``0``: count-based feature importance (numbers of splits are counted); ``1``: gain-based feature importance (values of gain are counted)
  // desc = **Note**: can be used only in CLI version
  int saved_feature_importance_type = 0;

  // [no-save]
  // alias = save_period
  // desc = frequency of saving model file snapshot
  // desc = set this to positive value to enable this function. For example, the model file will be snapshotted at each iteration if ``snapshot_freq=1``
  // desc = **Note**: can be used only in CLI version
  int snapshot_freq = -1;

  // desc = whether to use gradient quantization when training
  // desc = setting this, to ``true`` or ``false``, chooses the mode: on ``cuda``, ``deterministic=true`` then does not switch quantization on by itself
  // desc = an explicit ``quant_mode`` (other than ``auto``) takes precedence; a warning is logged when the two contradict each other
  // desc = enabling this will discretize (quantize) the gradients and hessians into bins of ``num_grad_quant_bins``
  // desc = with quantized training, most arithmetics in the training process will be integer operations
  // desc = gradient quantization can accelerate training, with little accuracy drop in most cases
  // desc = **Note**: supported on ``cuda``, ``metal``, and ``cpu`` device types
  // desc = *New in version 4.0.0*
  bool use_quantized_grad = false;

  // desc = quantization mode for gradients and hessians (Falcata)
  // desc = ``auto``: resolves to ``stochastic`` if ``use_quantized_grad=true``, otherwise ``none``
  // desc = ``none``: non-quantized gradients/hessians; on CUDA, histograms built by default with whichever construct is expected to be faster for the training's shape (``cuda_plan`` key ``nonquant_hist_cost``): float atomics (the summation order, and so the last bits of the model, can change from run to run) or deterministic fixed-point accumulation with fp64 storage; ``deterministic=true`` or the ``cuda_plan`` key ``nonquant_deterministic:on`` guarantee the deterministic constructs (fixed-point, or ordered fp64 kernels; see `performance <https://github.com/MechaFauna-ai/Falcata/blob/master/docs/performance.md>`__ for precision bounds and fallbacks)
  // desc = ``stochastic``: Falcata-native quantized training (same as ``use_quantized_grad=true``): stochastic rounding into ``quant_bins`` bins; aggressive speed end of the trade-off
  // desc = ``fixedpoint``: XGBoost-style deterministic fixed-point quantization with an outlier-robust, gap-gated gradient scale; near-lossless at the default 64 bins. On ``objective=binary`` (CPU and CUDA) when the rarer class has at most 10% of training rows with weight > 0, ``fixedpoint`` automatically disables ``robust_scale``, raises auto ``quant_bins`` to ``256`` (still capped by the CUDA int32 histogram ceiling from 8,355,968 rows upward), and enables ``quant_train_renew_leaf`` unless those settings are given explicitly
  // desc = **Note**: ``stochastic`` and ``fixedpoint`` are supported on ``cuda``, ``metal``, and ``cpu`` device types (automatic rare-class override currently applies on ``cuda`` and ``cpu``)
  // desc = on ``cpu`` and ``cuda``, ``fixedpoint`` charges every split a safety term (an L2 ridge of a few quantization levels). Under very unequal class weights it can be more than any split gains. If a model with one output per row has no split yet and its next tree would not split either, the tree is grown without the term (at most three trees are tried that find no split either), and so is the rest of that model, with the automatic ``max_delta_step`` of non-quantized training unless ``max_delta_step`` is set (an info line says so). Such a model is about as good as a non-quantized one, not better
  // desc = the model file does not record that the term was left out: a loaded model starts with it, like other training state that is not saved, so continued training can add no tree (a warning says so). Rolling back to before the first tree grown without it switches it on again
  // desc = in batched ensemble training on ``cuda`` (``Ensemble``, batched ``cv``), a ``binary`` member without a split is trained once more without the term, with the same rows, features and seeds; the other members are not touched. This is not done when mean early stopping is active, whose best round all members share. Multiclass training (also in ensembles) and ensemble members of other objectives keep the term. If it leaves such a multiclass model, a multiclass or ``binary``/``cross_entropy`` ensemble member without a split, a warning says so and ``quant_mode=none`` trains without it
  std::string quant_mode = "auto";

  // alias = quant_bins
  // check = >=0
  // desc = used only when quantized training is active (``quant_mode`` = ``stochastic`` or ``fixedpoint``)
  // desc = number of bins to quantization gradients and hessians
  // desc = with more bins, the quantized training will be closer to full precision training
  // desc = ``0`` means auto: ``4`` for ``stochastic`` (Falcata default), ``64`` for ``fixedpoint`` (``256`` on ``objective=binary`` when the rarer class has at most 10% of training rows with weight > 0, capped by ``floor(2^31 / rows) - 1`` on CUDA from 8,355,968 rows upward)
  // desc = **Note**: supported on ``cuda``, ``metal``, and ``cpu`` device types
  // desc = *New in version 4.0.0*
  int num_grad_quant_bins = 0;


  // desc = used only if ``use_quantized_grad=true``
  // desc = whether to renew the leaf values with original gradients when quantized training
  // desc = renewing is very helpful for good quantized training accuracy for ranking objectives, and is auto-enabled for ``quant_mode=fixedpoint`` on ``objective=binary`` when the rarer class has at most 10% of training rows with weight > 0 (an explicit ``true`` or ``false`` always wins)
  // desc = **Note**: supported on both ``cuda`` and ``cpu`` device types
  // desc = *New in version 4.0.0*
  bool quant_train_renew_leaf = false;

  // desc = used only if ``use_quantized_grad=true``
  // desc = whether to use stochastic rounding in gradient quantization
  // desc = **Note**: supported on both ``cuda`` and ``cpu`` device types
  // desc = *New in version 4.0.0*
  bool stochastic_rounding = true;

  #ifndef __NVCC__
  #pragma endregion

  #pragma region IO Parameters

  #pragma region Dataset Parameters
  #endif  // __NVCC__

  // alias = linear_trees
  // desc = fit piecewise linear gradient boosting tree
  // desc = tree splits are chosen in the usual way unless ``linear_split_gain=true``, and the model at each leaf is linear instead of constant
  // desc = the linear model at each leaf includes all the numerical features in that leaf's branch
  // desc = the first tree has constant leaf values when ``linear_split_gain=false``; with ``linear_split_gain=true`` linear leaf models are fitted from tree 0 onward
  // desc = categorical features are used for splits as normal but are not used in the linear models
  // desc = missing values should not be encoded as ``0``. Use ``np.nan`` for Python, ``NA`` for the CLI, and ``NA``, ``NA_real_``, or ``NA_integer_`` for R
  // desc = it is recommended to rescale data before training so that features have similar mean and standard deviation
  // desc = **Note**: works with ``cpu``, ``cuda`` and ``metal`` device types and the ``serial`` tree learner, or with ``tree_learner=feature`` on ``device_type=cuda`` and ``num_gpu>1``
  // desc = **Note**: the ``regression_l1``, ``quantile``, ``mape`` and ``multi_quantile`` objectives are not supported with linear tree boosting
  // desc = **Note**: setting ``linear_tree=true`` significantly increases the memory use of Falcata
  // desc = **Note**: if you specify ``monotone_constraints``, constraints will be enforced when choosing the split points (when ``linear_split_gain=false``), but not when fitting the linear models on leaves; ``linear_split_gain=true`` rejects ``monotone_constraints``
  bool linear_tree = false;

  // alias = max_bins
  // check = >1
  // desc = max number of bins that feature values will be bucketed in
  // desc = small number of bins may reduce training accuracy but may increase general power (deal with over-fitting)
  // desc = Falcata will auto compress memory according to ``max_bin``. For example, Falcata will use ``uint8_t`` for feature value if ``max_bin=255``
  int max_bin = 255;

  // alias = cat_high_card_threshold
  // check = >=0
  // desc = maximum total bins (including bin 0 for rare/missing values) for native categorical histograms (``0`` disables the cap)
  // desc = caps native categorical features to the top ``max_cat_bins - 1`` most frequent categories plus bin 0 (subject to ``min_data_in_bin`` and the 99%% coverage rule), preserving Fisher categorical splits; sparse category IDs > 131072 fall back to numerical bins to bound split-bitset memory; values <= 255 keep 8-bit CUDA row storage and shared-memory histograms (values > 256 switch CUDA categorical split finding to the global-memory path); bin 0 routes right, so pair with ``CatCTRPool`` when rare tails carry signal
  int max_cat_bins = 0;

  // type = multi-int
  // default = None
  // desc = max number of bins for each feature
  // desc = if not specified, will use ``max_bin`` for all features
  std::vector<int32_t> max_bin_by_feature;

  // check = >0
  // desc = minimal number of data inside one bin
  // desc = use this to avoid one-data-one-bin (potential over-fitting)
  int min_data_in_bin = 3;

  // check = >=0.0
  // check = <=0.5
  // desc = fraction of ``max_bin`` budget dedicated to finer quantization of the extreme lower and upper 2% tails of each numerical feature (split evenly between both tails while keeping total bins <= ``max_bin``)
  // desc = ``0.0`` disables tail-aware binning and preserves standard equal-frequency binning
  double tail_bin_fraction = 0.0;

  // alias = subsample_for_bin
  // check = >0
  // desc = number of data that sampled to construct feature discrete bins
  // desc = setting this to larger value will give better training result, but may increase data loading time
  // desc = set this to larger value if data is very sparse
  // desc = **Note**: don't set this to small values, otherwise, you may encounter unexpected errors and poor accuracy
  int bin_construct_sample_cnt = 200000;

  // alias = data_seed
  // desc = random seed for sampling data to construct histogram bins
  int data_random_seed = 1;

  // alias = is_sparse, enable_sparse, sparse
  // desc = used to enable/disable sparse optimization
  // desc = **CUDA**: sparse features are not supported with ``device_type=cuda``; this is forced to ``false`` there
  bool is_enable_sparse = true;

  // alias = is_enable_bundle, bundle
  // desc = set this to ``false`` to disable Exclusive Feature Bundling (EFB), which is described in `LightGBM: A Highly Efficient Gradient Boosting Decision Tree <https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html>`__
  // desc = **Note**: disabling this may cause the slow training speed for sparse datasets
  bool enable_bundle = true;

  // desc = set this to ``false`` to disable the special handle of missing value
  bool use_missing = true;

  // options = default_direction, local_imputation, random_local_imputation
  // desc = policy for routing missing values at numerical splits (inspired by TF-DF ``missing_value_policy``)
  // desc = ``default_direction`` learns the gradient-optimal direction (left or right) for missing values at each split
  // desc = ``local_imputation`` imputes missing values using the node's Hessian-weighted observed mean bin (deterministic, robust to missingness shift; equals row frequency for unweighted L2)
  // desc = ``random_local_imputation`` imputes missing values by sampling from the node's Hessian-weighted observed bin distribution (adds diversity across trees/ensembles)
  std::string missing_value_policy = "default_direction";

  // desc = random seed used for ``missing_value_policy = random_local_imputation``
  int missing_imputation_seed = 29;

  // desc = set this to ``true`` to treat all zero as missing values (including the unshown values in LibSVM / sparse matrices)
  // desc = set this to ``false`` to use ``na`` for representing missing values
  // desc = **Note on sparse inputs (CSR/CSC, AnnData, dgCMatrix)**: with the default ``zero_as_missing=false``, both explicitly stored zeros and structurally absent entries mean numeric zero (``0.0``), never missing values (unlike XGBoost, which treats absent entries as missing)
  bool zero_as_missing = false;

  // desc = raw feature value to treat as missing in dense matrix inputs, e.g. ``missing_sentinel=-1``; the value is rewritten to NaN before bin boundaries are found and before rows are binned, exactly as if the caller had converted it to NaN in a float matrix
  // desc = for integer-coded matrices (``int8``/``int16``/``uint8``/``uint16``) and ``float16`` matrices, which either cannot represent NaN at all or should not pay a widening conversion just to mark missing values
  // desc = must be a nonzero finite number and requires ``use_missing=true``; not supported together with ``linear_tree`` or for ``float32``/``float64`` inputs (convert the sentinel to NaN yourself there)
  // desc = honored only by the dense matrix construction paths (``Dataset`` from a numpy array / array list / CUDA device matrix, i.e. ``FLC_DatasetCreateFromMat[s]``, ``FLC_DatasetCreateFromMat[s]Device`` and the device dataset builder); every other input format raises an error when it is set
  // desc = prediction inputs are NOT rewritten: convert the sentinel to NaN in the raw features you predict on
  std::string missing_sentinel = "";

  // desc = set this to ``true`` (the default) to tell Falcata to ignore the features that are unsplittable based on ``min_data_in_leaf``
  // desc = as dataset object is initialized only once and cannot be changed after that, you may need to set this to ``false`` when searching parameters with ``min_data_in_leaf``, otherwise features are filtered by ``min_data_in_leaf`` firstly if you don't reconstruct dataset object
  // desc = **Note**: setting this to ``false`` may slow down the training
  bool feature_pre_filter = true;

  // alias = is_pre_partition
  // desc = used for distributed learning (excluding the ``feature_parallel`` mode)
  // desc = ``true`` if training data are pre-partitioned, and different machines use different partitions
  bool pre_partition = false;

  // alias = two_round_loading, use_two_round_loading
  // desc = set this to ``true`` if data file is too big to fit in memory
  // desc = by default, Falcata will map data file to memory and load features from memory. This will provide faster data loading speed, but may cause run out of memory error when the data file is very big
  // desc = **Note**: works only in case of loading data directly from text file
  bool two_round = false;

  // alias = has_header
  // desc = set this to ``true`` if input data has header
  // desc = **Note**: works only in case of loading data directly from text file
  bool header = false;

  // type = int or string
  // alias = label
  // desc = used to specify the label column
  // desc = use number for index, e.g. ``label=0`` means column\_0 is the label
  // desc = add a prefix ``name:`` for column name, e.g. ``label=name:is_click``
  // desc = if omitted, the first column in the training data is used as the label
  // desc = **Note**: works only in case of loading data directly from text file
  std::string label_column = "";

  // type = int or string
  // alias = weight
  // desc = used to specify the weight column
  // desc = use number for index, e.g. ``weight=0`` means column\_0 is the weight
  // desc = add a prefix ``name:`` for column name, e.g. ``weight=name:weight``
  // desc = **Note**: works only in case of loading data directly from text file
  // desc = **Note**: index starts from ``0`` and it doesn't count the label column when passing type is ``int``, e.g. when label is column\_0, and weight is column\_1, the correct parameter is ``weight=0``
  // desc = **Note**: weights should be non-negative
  std::string weight_column = "";

  // type = int or string
  // alias = group, group_id, query_column, query, query_id
  // desc = used to specify the query/group id column
  // desc = use number for index, e.g. ``query=0`` means column\_0 is the query id
  // desc = add a prefix ``name:`` for column name, e.g. ``query=name:query_id``
  // desc = **Note**: works only in case of loading data directly from text file
  // desc = **Note**: data should be grouped by query\_id, for more information, see `Query Data <#query-data>`__
  // desc = **Note**: index starts from ``0`` and it doesn't count the label column when passing type is ``int``, e.g. when label is column\_0 and query\_id is column\_1, the correct parameter is ``query=0``
  std::string group_column = "";

  // type = multi-int or string
  // alias = ignore_feature, blacklist
  // desc = used to specify some ignoring columns in training
  // desc = use number for index, e.g. ``ignore_column=0,1,2`` means column\_0, column\_1 and column\_2 will be ignored
  // desc = add a prefix ``name:`` for column name, e.g. ``ignore_column=name:c1,c2,c3`` means c1, c2 and c3 will be ignored
  // desc = **Note**: works only in case of loading data directly from text file
  // desc = **Note**: index starts from ``0`` and it doesn't count the label column when passing type is ``int``
  // desc = **Note**: despite the fact that specified columns will be completely ignored during the training, they still should have a valid format allowing Falcata to load file successfully
  std::string ignore_column = "";

  // type = multi-int or string
  // alias = cat_feature, categorical_column, cat_column, categorical_features
  // desc = used to specify categorical features
  // desc = use number for index, e.g. ``categorical_feature=0,1,2`` means column\_0, column\_1 and column\_2 are categorical features
  // desc = add a prefix ``name:`` for column name, e.g. ``categorical_feature=name:c1,c2,c3`` means c1, c2 and c3 are categorical features
  // desc = **Note**: all values will be cast to ``int32`` (integer codes will be extracted from pandas categoricals in the Python-package)
  // desc = **Note**: index starts from ``0`` and it doesn't count the label column when passing type is ``int``
  // desc = **Note**: all values should be less than ``Int32.MaxValue`` (2147483647)
  // desc = **Note**: using large values could be memory consuming. Tree decision rule works best when categorical features are presented by consecutive integers starting from zero
  // desc = **Note**: all negative values will be treated as **missing values**
  // desc = **Note**: the output cannot be monotonically constrained with respect to a categorical feature
  // desc = **Note**: floating point numbers in categorical features will be rounded towards 0
  std::string categorical_feature = "";

  // desc = path to a ``.json`` file that specifies bin upper bounds for some or all features
  // desc = ``.json`` file should contain an array of objects, each containing the word ``feature`` (integer feature index) and ``bin_upper_bound`` (array of thresholds for binning)
  // desc = see `this file <https://github.com/MechaFauna-ai/Falcata/blob/master/examples/regression/forced_bins.json>`__ as an example
  std::string forcedbins_filename = "";

  // [no-save]
  // alias = is_save_binary, is_save_binary_file
  // desc = if ``true``, Falcata will save the dataset (including validation data) to a binary file. This speed ups the data loading for the next time
  // desc = **Note**: ``init_score`` is not saved in binary file
  // desc = **Note**: can be used only in CLI version; for language-specific packages you can use the correspondent function
  bool save_binary = false;

  // desc = use precise floating point number parsing for text parser (e.g. CSV, TSV, LibSVM input)
  // desc = **Note**: setting this to ``true`` may lead to much slower text parsing
  bool precise_float_parser = false;

  // desc = path to a ``.json`` file that specifies customized parser initialized configuration
  // desc = *New in version 4.0.0*
  std::string parser_config_file = "";

  #ifndef __NVCC__
  #pragma endregion

  #pragma region Predict Parameters
  #endif  // __NVCC__

  // [no-save]
  // desc = used only in ``prediction`` task
  // desc = used to specify from which iteration to start the prediction
  // desc = ``<= 0`` means from the first iteration
  int start_iteration_predict = 0;

  // [no-save]
  // desc = used only in ``prediction`` task
  // desc = used to specify how many trained iterations will be used in prediction
  // desc = ``<= 0`` means no limit
  int num_iteration_predict = -1;

  // [no-save]
  // alias = is_predict_raw_score, predict_rawscore, raw_score
  // desc = used only in ``prediction`` task
  // desc = set this to ``true`` to predict only the raw scores
  // desc = set this to ``false`` to predict transformed scores
  bool predict_raw_score = false;

  // [no-save]
  // alias = is_predict_leaf_index, leaf_index
  // desc = used only in ``prediction`` task
  // desc = set this to ``true`` to predict with leaf index of all trees
  bool predict_leaf_index = false;

  // [no-save]
  // alias = is_predict_contrib, contrib
  // desc = used only in ``prediction`` task
  // desc = set this to ``true`` to estimate `SHAP values <https://arxiv.org/abs/1706.06060>`__, which represent how each feature contributes to each prediction
  // desc = produces ``#features + 1`` values where the last value is the expected value of the model output over the training data
  // desc = **Note**: if you want to get more explanation for your model's predictions using SHAP values like SHAP interaction values, you can install `shap package <https://github.com/shap>`__
  // desc = **Note**: unlike the shap package, with ``predict_contrib`` we return a matrix with an extra column, where the last column is the expected value
  // desc = **Note**: this feature is not implemented for linear trees
  bool predict_contrib = false;

  // [no-save]
  // desc = used only in ``prediction`` task
  // desc = control whether or not Falcata raises an error when you try to predict on data with a different number of features than the training data
  // desc = if ``false`` (the default), a fatal error will be raised if the number of features in the dataset you predict on differs from the number seen during training
  // desc = if ``true``, Falcata will attempt to predict on whatever data you provide. This is dangerous because you might get incorrect predictions, but you could use it in situations where it is difficult or expensive to generate some features and you are very confident that they were never chosen for splits in the model
  // desc = **Note**: be very careful setting this parameter to ``true``
  bool predict_disable_shape_check = false;

  // [no-save]
  // desc = used only in ``prediction`` task
  // desc = used only in ``classification`` and ``ranking`` applications
  // desc = used only for predicting normal or raw scores
  // desc = if ``true``, will use early-stopping to speed up the prediction. May affect the accuracy
  // desc = **Note**: cannot be used with ``rf`` boosting type or custom objective function
  bool pred_early_stop = false;

  // [no-save]
  // desc = used only in ``prediction`` task and if ``pred_early_stop=true``
  // desc = the frequency of checking early-stopping prediction
  int pred_early_stop_freq = 10;

  // [no-save]
  // desc = used only in ``prediction`` task and if ``pred_early_stop=true``
  // desc = the threshold of margin in early-stopping prediction
  double pred_early_stop_margin = 10.0;

  // [no-save]
  // alias = predict_result, prediction_result, predict_name, prediction_name, pred_name, name_pred
  // desc = used only in ``prediction`` task
  // desc = filename of prediction result
  // desc = **Note**: can be used only in CLI version
  std::string output_result = "Falcata_predict_result.txt";

  #ifndef __NVCC__
  #pragma endregion

  #pragma region Convert Parameters
  #endif  // __NVCC__

  // [no-save]
  // desc = used only in ``convert_model`` task
  // desc = only ``cpp`` is supported yet; for conversion model to other languages consider using `m2cgen <https://github.com/BayesWitnesses/m2cgen>`__ utility
  // desc = if ``convert_model_language`` is set and ``task=train``, the model will be also converted
  // desc = **Note**: can be used only in CLI version
  std::string convert_model_language = "";

  // [no-save]
  // alias = convert_model_file
  // desc = used only in ``convert_model`` task
  // desc = output filename of converted model
  // desc = **Note**: can be used only in CLI version
  std::string convert_model = "gbdt_prediction.cpp";

  #ifndef __NVCC__
  #pragma endregion

  #pragma endregion

  #pragma region Objective Parameters
  #endif  // __NVCC__

  // desc = used only in ``rank_xendcg`` and ``yetirank`` objectives
  // desc = random seed for objectives, if random process is needed
  int objective_seed = 5;

  // check = >0
  // alias = num_classes
  // desc = used only in ``multi-class`` classification application
  int num_class = 1;

  // alias = unbalance, unbalanced_sets
  // desc = used only in ``binary`` and ``multiclassova`` applications
  // desc = set this to ``true`` if training data are unbalanced
  // desc = **Note**: while enabling this should increase the overall performance metric of your model, it will also result in poor estimates of the individual class probabilities
  // desc = **Note**: this parameter cannot be used at the same time with ``scale_pos_weight``, choose only **one** of them
  bool is_unbalance = false;

  // check = >0.0
  // desc = used only in ``binary`` and ``multiclassova`` applications
  // desc = weight of labels with positive class
  // desc = **Note**: while enabling this should increase the overall performance metric of your model, it will also result in poor estimates of the individual class probabilities
  // desc = **Note**: this parameter cannot be used at the same time with ``is_unbalance``, choose only **one** of them
  double scale_pos_weight = 1.0;

  // check = >0.0
  // desc = used only in ``binary`` and ``multiclassova`` classification and in ``lambdarank`` and ``yetirank`` applications
  // desc = parameter for the sigmoid function
  double sigmoid = 1.0;

  // check = >=0.0
  // desc = used only in ``binary``, ``focal``, and ``multiclassova`` applications
  // desc = focusing parameter gamma for Focal Loss (0.0 reduces to standard binary logloss; ``objective=focal`` / ``binary_focal`` / ``focal_loss`` defaults this to 2.0)
  double focal_gamma = 0.0;

  // check = <1.0
  // desc = used only in ``binary``, ``focal``, and ``multiclassova`` applications
  // desc = optional class-balancing factor alpha in (0, 1) for Focal Loss (positive weight alpha, negative weight 1 - alpha; negative disables)
  // desc = **Note**: this parameter cannot be used at the same time with ``is_unbalance`` or ``scale_pos_weight``
  double focal_alpha = -1.0;

  // check = >=0.0
  // check = <=50.0
  // desc = used only in ``binary``, ``focal``, and ``multiclassova`` applications
  // desc = Asymmetric Loss (ASL) negative-class focusing exponent gamma_neg in [0, 50] (0.0 uses ``focal_gamma`` for both classes; >0.0 suppresses easy majority negatives while preserving full unweighted positive gradients when ``focal_gamma=0.0``)
  double asl_gamma_neg = 0.0;

  // check = >=0.0
  // check = <=50.0
  // desc = used only in ``binary``, ``focal``, and ``multiclassova`` applications
  // desc = LDAM positive-class margin shift delta_pos in [0, 50] (shifts the positive decision margin to ``sigmoid * score - binary_pos_margin``, preserving strict convexity when ``focal_gamma=0.0`` and ``asl_gamma_neg=0.0``)
  double binary_pos_margin = 0.0;

  // options = equalized_odds, fpr_parity, fnr_parity, demographic_parity
  // desc = used only in ``fairgbm`` binary fairness-constrained boosting
  // desc = group fairness constraint enforced via Proxy-Lagrangian dual ascent: ``equalized_odds`` (FPR + FNR parity), ``fpr_parity`` (alias ``predictive_equality``), ``fnr_parity`` (alias ``equal_opportunity``), or ``demographic_parity`` (alias ``statistical_parity``)
  std::string fairness_constraint = "equalized_odds";

  // check = >=0.0
  // alias = multiplier_learning_rate
  // desc = used only in ``fairgbm`` application
  // desc = dual ascent learning rate for Proxy-Lagrangian group fairness multipliers
  double fairness_multiplier_lr = 0.1;

  // check = >0.0
  // check = <1.0
  // alias = fairness_decision_threshold
  // desc = used in ``fairgbm`` application (hard dual mode) and fairness disparity metrics (``fpr_diff``, ``fnr_diff``, ``equalized_odds_diff``, ``demographic_parity_diff``)
  // desc = classification probability threshold in ``(0, 1)`` used to evaluate positive predictions
  double fairness_threshold = 0.5;

  // check = >=0.0
  // alias = fairness_tolerance
  // desc = used only in ``fairgbm`` application
  // desc = allowed group disparity tolerance slack before dual multipliers increase
  double fairness_slack = 0.0;

  // check = >0.0
  // desc = used only in ``fairgbm`` application
  // desc = upper bound on each group Lagrange multiplier to keep primal Hessians well-conditioned
  double fairness_multiplier_max = 100.0;

  // options = hard, soft
  // desc = used only in ``fairgbm`` application
  // desc = how the dual player evaluates group rates: ``hard`` uses thresholded decisions ``I[p >= fairness_threshold]`` (Proxy-Lagrangian), while ``soft`` uses expected probabilities ``p``
  std::string fairness_dual_mode = "hard";

  // check = >0.0
  // desc = used only in ``era_corr`` and ``era_sharpe`` applications
  // desc = variance-smoothing floor ``eps`` (supported range ``[1e-12, 1e6]``) in ``sqrt(var_e(score) + eps^2)`` for per-era Pearson correlation gradients; from a zero start this also sets the output prediction scale (and gain-based thresholds such as ``min_gain_to_split`` scale with ``eps^2``)
  double era_corr_eps = 1e-2;

  // check = >0.0
  // desc = used only in ``era_sharpe`` application
  // desc = variance-smoothing floor ``eps`` in ``sqrt(var_e(r_e) + eps^2)`` for the cross-era correlation Sharpe ratio
  double era_sharpe_eps = 1e-2;

  // check = >=0.0
  // desc = used only in ``era_sharpe`` application
  // desc = minimum per-era weight floor applied to the Sharpe chain-rule weights before renormalizing to mean 1.0
  double era_sharpe_min_weight = 0.1;

  // check = >=0.0
  // desc = in-training feature-neutral boosting penalty strength ``lambda`` (>= 0); ``0.0`` disables neutralization
  // desc = adds a spectrally normalized quadratic exposure penalty over standardized numerical features to every boosting round (shrinking linear feature exposure by roughly ``1 / (1 + lambda)`` while preserving nonlinear interaction signal)
  double feature_neutral_lambda = 0.0;

  // desc = used only when ``feature_neutral_lambda > 0``
  // desc = if ``true``, computes feature standardization and exposure neutralization independently within each ``Dataset.era`` stratum
  bool feature_neutral_per_era = false;

  // check = >=0
  // desc = used only when ``feature_neutral_lambda > 0``
  // desc = maximum number of non-constant numerical features included in the in-training neutralization basis (``0`` uses all numerical features; positive values select a deterministic evenly-spaced subset)
  int feature_neutral_max_features = 0;

  // desc = used only in ``regression``, ``binary``, ``fairgbm``, ``multiclassova`` and ``cross-entropy`` applications
  // desc = adjusts initial score to the mean of labels for faster convergence
  bool boost_from_average = true;

  // desc = used only in ``regression`` application
  // desc = used to fit ``sqrt(label)`` instead of original values and prediction result will be also automatically converted to ``prediction^2``
  // desc = might be useful in case of large-range labels
  bool reg_sqrt = false;

  // check = >0.0
  // desc = used only in ``huber`` and ``quantile`` ``regression`` applications
  // desc = parameter for `Huber loss <https://en.wikipedia.org/wiki/Huber_loss>`__ and `Quantile regression <https://en.wikipedia.org/wiki/Quantile_regression>`__
  double alpha = 0.9;

  // type = multi-double
  // default = None
  // alias = quantile_alphas
  // desc = used only in ``multi_quantile`` application and ``multi_quantile`` metric
  // desc = list of quantile levels in ``(0, 1)`` to fit jointly (at least 2 values, e.g. ``0.1,0.5,0.9``)
  std::vector<double> quantile_alpha;

  // desc = used only in ``multi_quantile`` application
  // desc = if ``true``, enforce non-crossing quantile predictions by sorting each row's quantile outputs in ascending order (requires ascending ``quantile_alpha``)
  bool quantile_non_crossing = false;

  // type = multi-double
  // default = None
  // desc = used only in ``ordinal_cdf`` application
  // desc = strictly ascending label thresholds. Output ``k`` models ``P(y >= t)`` for a threshold ``t > 0`` and ``P(y <= t)`` for ``t <= 0``
  // desc = if not specified, the thresholds are chosen from the training labels, see ``ordinal_threshold_method``. The model stores them
  std::vector<double> ordinal_thresholds;

  // check = >=2
  // desc = used only in ``ordinal_cdf`` application without ``ordinal_thresholds``
  // desc = largest number of thresholds to choose
  int ordinal_num_thresholds = 16;

  // type = enum
  // options = auto, quantile, tick
  // desc = used only in ``ordinal_cdf`` application without ``ordinal_thresholds``
  // desc = ``tick``: one threshold midway between every two adjacent distinct labels
  // desc = ``quantile``: thresholds at equal steps of the label weight on each side of zero, the innermost ones separating zero from the smallest non-zero labels
  // desc = ``auto``: ``tick`` if that needs at most ``ordinal_num_thresholds`` thresholds, otherwise ``quantile``
  std::string ordinal_threshold_method = "auto";

  // check = >0.0
  // desc = used only in ``fair`` ``regression`` application
  // desc = parameter for `Fair loss <https://www.kaggle.com/c/allstate-claims-severity/discussion/24520>`__
  double fair_c = 1.0;

  // check = >0.0
  // desc = used only in ``poisson`` ``regression`` application
  // desc = parameter for `Poisson regression <https://en.wikipedia.org/wiki/Poisson_regression>`__ to safeguard optimization
  double poisson_max_delta_step = 0.7;

  // check = >=1.0
  // check = <2.0
  // desc = used only in ``tweedie`` ``regression`` application
  // desc = used to control the variance of the tweedie distribution
  // desc = set this closer to ``2`` to shift towards a **Gamma** distribution
  // desc = set this closer to ``1`` to shift towards a **Poisson** distribution
  double tweedie_variance_power = 1.5;

  // check = >0.0
  // alias = negbin_theta, negbin_size, nb_dispersion
  // desc = used only in ``negative_binomial`` application and ``negbin`` / ``negbin_deviance`` metrics
  // desc = size / shape parameter ``r > 0`` of the Negative Binomial distribution (``Var(Y) = mu + mu^2 / r``; larger values approach Poisson)
  double negbin_dispersion = 1.0;

  // alias = estimate_negbin_dispersion, auto_negbin_dispersion
  // desc = used only in ``negative_binomial`` application
  // desc = if ``true``, initialize ``negbin_dispersion`` by method of moments and refine it via profile MLE during training
  bool negbin_estimate_dispersion = false;

  // options = normal, logistic, extreme
  // desc = used only in ``survival_aft`` application
  // desc = probability distribution for Accelerated Failure Time survival loss: ``normal``, ``logistic``, or ``extreme``
  std::string aft_loss_distribution = "normal";

  // check = >0.0
  // desc = used only in ``survival_aft`` application
  // desc = scale parameter ``sigma`` of the AFT error distribution
  double aft_loss_distribution_scale = 1.0;

  // options = normal, student_t, laplace, lognormal, gamma, negbin
  // alias = distribution, dist_type
  // desc = used only in ``distributional`` application and ``dist_nll`` / ``dist_crps`` metrics
  // desc = parametric probability distribution family: ``normal`` (``[loc, scale]``), ``student_t`` (``[loc, scale, df]`` with ``df > 2``), ``laplace`` (``[loc, scale]``), ``lognormal`` (``[loc, scale]`` of ``log(y)``), ``gamma`` (``[mean, shape]``), or ``negbin`` (``[mean, dispersion]``)
  std::string dist_family = "normal";

  // options = nll, crps
  // alias = scoring_rule
  // desc = used only in ``distributional`` application
  // desc = proper scoring rule to minimize: ``nll`` (negative log-likelihood, all families) or ``crps`` (closed-form Continuous Ranked Probability Score, supported for ``normal`` and ``laplace``)
  std::string dist_scoring_rule = "nll";

  // alias = natural_gradient
  // desc = used only in ``distributional`` application
  // desc = if ``true``, use Fisher-information natural-gradient Hessians (NGBoost style); if ``false``, use observed second-derivative Hessians with positive floor (XGBoostLSS style)
  bool dist_natural_gradient = true;

  // check = >0
  // desc = used only in ``lambdarank`` application
  // desc = controls the number of top-results to focus on during training, refer to "truncation level" in the Sec. 3 of `LambdaMART paper <https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/>`__
  // desc = this parameter is closely related to the desirable cutoff ``k`` in the metric **NDCG@k** that we aim at optimizing the ranker for. The optimal setting for this parameter is likely to be slightly higher than ``k`` (e.g., ``k + 3``) to include more pairs of documents to train on, but perhaps not too high to avoid deviating too much from the desired target metric **NDCG@k**
  int lambdarank_truncation_level = 30;

  // desc = used only in ``lambdarank`` application
  // desc = set this to ``true`` to normalize the lambdas for different queries, and improve the performance for unbalanced data
  // desc = set this to ``false`` to enforce the original lambdarank algorithm
  bool lambdarank_norm = true;

  // type = multi-double
  // default = 0,1,3,7,15,31,63,...,2^30-1
  // desc = used only in ``lambdarank`` application
  // desc = relevant gain for labels. For example, the gain of label ``2`` is ``3`` in case of default label gains
  // desc = separate by ``,``
  std::vector<double> label_gain;

  // check = >=0.0
  // desc = used only in ``lambdarank`` application when positional information is provided and position bias is modeled
  // desc = larger values reduce the inferred position bias factors
  // desc = *New in version 4.1.0*
  double lambdarank_position_bias_regularization = 0.0;

  // check = >0.0
  // desc = used only in ``query_softmax`` application
  // desc = inverse-temperature scale beta applied to query scores inside the listwise softmax
  double query_softmax_beta = 1.0;

  // check = >0
  // desc = used only in ``yetirank`` application
  // desc = number of stochastic score-perturbed permutations averaged per query at each boosting round
  int yetirank_permutations = 10;

  // check = >0.0
  // check = <=1.0
  // desc = used only in ``yetirank`` application
  // desc = geometric rank-position decay factor in ``(0, 1]`` applied to adjacent pairs ``(r, r + 1)`` as ``yetirank_decay^r``
  double yetirank_decay = 0.85;

  #ifndef __NVCC__
  #pragma endregion

  #pragma region Metric Parameters
  #endif  // __NVCC__

  // [no-automatically-extract]
  // [no-save]
  // alias = metrics, metric_types
  // default = ""
  // type = multi-enum
  // desc = metric(s) to be evaluated on the evaluation set(s)
  // descl2 = ``""`` (empty string or not specified) means that metric corresponding to specified ``objective`` will be used (this is possible only for pre-defined objective functions, otherwise no evaluation metric will be added)
  // descl2 = ``"None"`` (string, **not** a ``None`` value) means that no metric will be registered, aliases: ``na``, ``null``, ``custom``
  // descl2 = ``l1``, absolute loss, aliases: ``mean_absolute_error``, ``mae``, ``regression_l1``
  // descl2 = ``l2``, square loss, aliases: ``mean_squared_error``, ``mse``, ``regression_l2``, ``regression``
  // descl2 = ``rmse``, root square loss, aliases: ``root_mean_squared_error``, ``l2_root``
  // descl2 = ``quantile``, `Quantile regression <https://en.wikipedia.org/wiki/Quantile_regression>`__
  // descl2 = ``multi_quantile``, mean pinball loss across all ``quantile_alpha`` levels on raw (pre-rearrangement) quantile scores for ``multi_quantile`` regression (aliases: ``multiquantile``, ``quantile_multi``, ``multi_pinball``)
  // descl2 = ``ordinal_cdf``, mean binary log loss across all thresholds of ``ordinal_cdf`` regression (aliases: ``ordinal``, ``ordinal_regression``)
  // descl2 = ``ordinal_rmse``, root square loss of the expected value of ``ordinal_cdf`` regression
  // descl2 = ``mape``, `MAPE loss <https://en.wikipedia.org/wiki/Mean_absolute_percentage_error>`__, aliases: ``mean_absolute_percentage_error``
  // descl2 = ``huber``, `Huber loss <https://en.wikipedia.org/wiki/Huber_loss>`__
  // descl2 = ``fair``, `Fair loss <https://www.kaggle.com/c/allstate-claims-severity/discussion/24520>`__
  // descl2 = ``poisson``, negative log-likelihood for `Poisson regression <https://en.wikipedia.org/wiki/Poisson_regression>`__
  // descl2 = ``poisson_deviance``, mean residual deviance for Poisson regression (aliases: ``poisson-deviance``, ``mean_poisson_deviance``)
  // descl2 = ``gamma``, negative log-likelihood for **Gamma** regression
  // descl2 = ``gamma_deviance``, residual deviance for **Gamma** regression
  // descl2 = ``mean_gamma_deviance``, mean residual deviance for **Gamma** regression
  // descl2 = ``tweedie``, negative log-likelihood for **Tweedie** regression
  // descl2 = ``tweedie_deviance``, mean residual deviance for **Tweedie** regression (aliases: ``tweedie-deviance``, ``mean_tweedie_deviance``)
  // descl2 = ``negbin``, negative log-likelihood for **Negative Binomial** regression (aliases: ``negative_binomial``, ``nb``, ``negbin_nll``, ``negative_binomial_nll``)
  // descl2 = ``negbin_deviance``, mean residual deviance for **Negative Binomial** regression (aliases: ``negative_binomial_deviance``, ``nb_deviance``, ``mean_negbin_deviance``)
  // descl2 = ``aft_nll``, negative log-likelihood for **survival_aft** regression (aliases: ``aft-nloglik``, ``aft_nloglik``)
  // descl2 = ``cox_nll``, Breslow negative partial log-likelihood for **survival_cox** (aliases: ``cox-nloglik``, ``cox_nloglik``)
  // descl2 = ``c_index``, Harrell's concordance index for survival models (aliases: ``concordance_index``, ``harrell_c``)
  // descl2 = ``rmse_with_uncertainty``, Gaussian negative log-likelihood for ``rmse_with_uncertainty`` regression (aliases: ``rmsewithuncertainty``, ``gaussian_nll``)
  // descl2 = ``dist_nll``, negative log-likelihood for ``distributional`` regression (aliases: ``distributional``, ``dist``, ``ngboost``, ``lss``)
  // descl2 = ``dist_crps``, closed-form Continuous Ranked Probability Score for ``distributional`` regression with ``normal`` or ``laplace`` family (alias: ``crps``)
  // descl2 = ``pearson``, weighted Pearson correlation between predictions and labels over all rows pooled (higher is better; aliases: ``pearsonr``, ``pearson_corr``). ``0`` for constant predictions. Only for single-output objectives, and not with ``num_machines > 1``
  // descl2 = ``era_corr``, mean per-era Pearson correlation across ``Dataset.era`` strata (higher is better, alias: ``era_correlation``)
  // descl2 = ``era_sharpe``, per-era Pearson correlation Sharpe ratio ``mean(r_e) / std(r_e)`` across ``Dataset.era`` strata (higher is better); with several targets (``multi_regression``, ``era_corr`` or ``era_sharpe`` with ``num_class > 1``) ``era_corr`` and ``era_sharpe`` are the mean over the targets
  // descl2 = ``ndcg``, `NDCG <https://en.wikipedia.org/wiki/Discounted_cumulative_gain#Normalized_DCG>`__, aliases: ``lambdarank``, ``rank_xendcg``, ``xendcg``, ``xe_ndcg``, ``xe_ndcg_mart``, ``xendcg_mart``, ``query_softmax``, ``querysmax``, ``query_smax``, ``listnet``, ``yetirank``, ``yeti_rank``
  // descl2 = ``map``, `MAP <https://makarandtapaswi.wordpress.com/2012/07/02/intuition-behind-average-precision-and-map/>`__, aliases: ``mean_average_precision``
  // descl2 = ``auc``, `AUC <https://en.wikipedia.org/wiki/Receiver_operating_characteristic#Area_under_the_curve>`__
  // descl2 = ``average_precision``, `average precision score <https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html>`__
  // descl2 = ``r2``, `R-squared <https://scikit-learn.org/stable/modules/generated/sklearn.metrics.r2_score.html>`__
  // descl2 = ``binary_logloss``, `log loss <https://en.wikipedia.org/wiki/Cross_entropy>`__, aliases: ``binary``, ``fairgbm``, ``fair_binary``
  // descl2 = ``binary_error``, for one sample: ``0`` for correct classification, ``1`` for error classification
  // descl2 = ``fpr_diff``, max-minus-min group False Positive Rate disparity across ``Dataset.constraint_group`` at ``fairness_threshold`` (aliases: ``fpr_parity``, ``predictive_equality``)
  // descl2 = ``fnr_diff``, max-minus-min group False Negative Rate disparity across ``Dataset.constraint_group`` at ``fairness_threshold`` (aliases: ``fnr_parity``, ``equal_opportunity``)
  // descl2 = ``equalized_odds_diff``, ``max(fpr_diff, fnr_diff)`` across ``Dataset.constraint_group`` at ``fairness_threshold`` (alias: ``equalized_odds``)
  // descl2 = ``demographic_parity_diff``, max-minus-min group Positive Prediction Rate disparity across ``Dataset.constraint_group`` at ``fairness_threshold`` (aliases: ``demographic_parity``, ``statistical_parity``)
  // descl2 = ``auc_mu``, `AUC-mu <https://proceedings.mlr.press/v97/kleiman19a.html>`__
  // descl2 = ``multi_logloss``, log loss for multi-class classification, aliases: ``multiclass``, ``softmax``, ``multiclassova``, ``multiclass_ova``, ``ova``, ``ovr``
  // descl2 = ``multi_binary_logloss``, mean binary log loss across all ``[num_data, num_class]`` targets for ``multi_label`` classification, aliases: ``multi_label``, ``multilabel``, ``multi_binary``, ``binary_multi``, ``multilabel_logloss``
  // descl2 = ``multi_error``, error rate for multi-class classification
  // descl2 = ``cross_entropy``, cross-entropy (with optional linear weights), aliases: ``xentropy``
  // descl2 = ``cross_entropy_lambda``, "intensity-weighted" cross-entropy, aliases: ``xentlambda``
  // descl2 = ``kullback_leibler``, `Kullback-Leibler divergence <https://en.wikipedia.org/wiki/Kullback%E2%80%93Leibler_divergence>`__, aliases: ``kldiv``
  // desc = support multiple metrics, separated by ``,``
  std::vector<std::string> metric;

  // [no-save]
  // check = >0
  // alias = output_freq
  // desc = frequency for metric output
  // desc = **Note**: can be used only in CLI version
  int metric_freq = 1;

  // [no-save]
  // alias = training_metric, is_training_metric, train_metric
  // desc = set this to ``true`` to output metric result over training dataset
  // desc = **Note**: can be used only in CLI version
  bool is_provide_training_metric = false;

  // type = multi-int
  // default = 1,2,3,4,5
  // alias = ndcg_eval_at, ndcg_at, map_eval_at, map_at
  // desc = used only with ``ndcg`` and ``map`` metrics
  // desc = `NDCG <https://en.wikipedia.org/wiki/Discounted_cumulative_gain#Normalized_DCG>`__ and `MAP <https://makarandtapaswi.wordpress.com/2012/07/02/intuition-behind-average-precision-and-map/>`__ evaluation positions, separated by ``,``
  std::vector<int> eval_at;

  // check = >0
  // desc = used only with ``multi_error`` metric
  // desc = threshold for top-k multi-error metric
  // desc = the error on each sample is ``0`` if the true class is among the top ``multi_error_top_k`` predictions, and ``1`` otherwise
  // descl2 = more precisely, the error on a sample is ``0`` if there are at least ``num_classes - multi_error_top_k`` predictions strictly less than the prediction on the true class
  // desc = when ``multi_error_top_k=1`` this is equivalent to the usual multi-error metric
  int multi_error_top_k = 1;

  // type = multi-double
  // default = None
  // desc = used only with ``auc_mu`` metric
  // desc = list representing flattened matrix (in row-major order) giving loss weights for classification errors
  // desc = list should have ``n * n`` elements, where ``n`` is the number of classes
  // desc = the matrix co-ordinate ``[i, j]`` should correspond to the ``i * n + j``-th element of the list
  // desc = if not specified, will use equal weights for all classes
  std::vector<double> auc_mu_weights;

  #ifndef __NVCC__
  #pragma endregion

  #pragma region Network Parameters
  #endif  // __NVCC__

  // check = >0
  // alias = num_machine
  // desc = the number of machines for distributed learning application
  // desc = this parameter is needed to be set in both **socket** and **MPI** versions
  int num_machines = 1;

  // check = >0
  // default = 12400 (random for Dask-package)
  // alias = local_port, port
  // desc = TCP listen port for local machines
  // desc = **Note**: don't forget to allow this port in firewall settings before training
  int local_listen_port = 12400;

  // check = >0
  // desc = socket time-out in minutes
  int time_out = 120;

  // alias = machine_list_file, machine_list, mlist
  // desc = path of file that lists machines for this distributed learning application
  // desc = each line contains one IP and one port for one machine. The format is ``ip port`` (space as a separator)
  // desc = **Note**: can be used only in CLI version
  std::string machine_list_filename = "";

  // alias = workers, nodes
  // desc = list of machines in the following format: ``ip1:port1,ip2:port2``
  std::string machines = "";

  #ifndef __NVCC__
  #pragma endregion

  #pragma region GPU Parameters
  #endif  // __NVCC__

  // desc = OpenCL platform ID of the removed legacy OpenCL backend (``device_type=gpu``)
  // desc = **Note**: has no effect; it is still accepted so that LightGBM parameter files and models that set it keep loading
  int gpu_platform_id = -1;

  // desc = CUDA device ID
  // desc = ``-1`` means the default device
  // desc = in multi-GPU case (``num_gpu>1``) means ID of the master GPU
  int gpu_device_id = -1;

  // desc = list of CUDA device IDs
  // desc = **Note**: can be used only in CUDA implementation (``device_type="cuda"``) and when ``num_gpu>1``
  // desc = if empty, the devices with the smallest IDs will be used
  std::string gpu_device_id_list = "";

  // desc = set this to ``true`` to force double-precision histograms with ``device_type=cuda``, even if ``cuda_precision=fp32``
  // desc = **Note**: otherwise histogram/gain precision is controlled by ``cuda_precision``
  bool gpu_use_dp = false;

  // check = >0
  // desc = number of GPUs used for training on this node (must be ``>= 1``)
  // desc = **Note**: ``num_gpu>1`` is supported on **Linux only** in single-machine CUDA builds (``device_type="cuda"``; Windows CUDA builds are single-GPU only because NCCL has no official Windows distribution, macOS uses single-GPU Apple Silicon Metal, multi-machine CUDA distributed training is not supported, and ``num_threads`` must be unset or ``>= num_gpu``)
  // desc = **Note**: with ``device_type="cuda"``, ``num_gpu>1`` has near-complete single-GPU CUDA feature parity across both row-partitioned data-parallel NCCL (``tree_learner="serial"``) and single-node feature-parallel (``tree_learner="feature"``): ``boosting=gbdt``, ``rf`` (including ``rf_breiman_leaves=true`` and CLI continuation), and ``dart``; all sampling strategies (Philox row bagging, balanced bagging, ``bagging_by_query=true`` when each row-partitioned rank has at least one nonempty query, ``goss``, ``mvs``, ``row_mult``); quantized and non-quantized gradients everywhere single-GPU supports quantization (hybrid level flow and classic leaf-wise per-split flow, ``feature_fraction_bynode``, ``forcedsplits_filename``, CEGB including ``cegb_penalty_feature_lazy``); all tree structures (``tree_growth="oblivious"``, ``split_axis="sparse_oblique"``, ``linear_tree=true`` / ``linear_split_gain=true``, ``honest=true``, ``tree_mode="vector_leaf"`` with SketchBoost); all built-in CUDA objectives (including ``regression_l1``, ``quantile``, ``mape``, ``multi_quantile``, ``survival_cox``, ``distributional``, ``fairgbm``, ``era_corr``, ``era_sharpe``), custom ``fobj``, ``langevin``, ``model_shrink_rate``, ``nesterov``, ``trees_per_gradient > 1``, ``pgbm_leaf_variance=true``, ``era_split_mode``, ``feature_neutral_lambda``, and rotating ``feature_views``. Exceptions requiring ``num_gpu=1``: ``oob_early_stopping_window > 0``, missing (NaN) labels in ``multi_regression`` / ``multi_label`` / ``multi_quantile``, custom per-node feature controls (``split_select_weights``, ``always_split_variables``, ``feature_groups``, ``feature_group_weights``), multi-target ``tree_mode="vector_leaf"`` with ``boosting=rf`` or ``dart``, ``tree_mode="vector_leaf"`` with ``tree_growth="oblivious"`` or ``era_split_mode``, and ``era_corr`` / ``era_sharpe`` with ``num_class > 1``
  // desc = **Note**: ``num_gpu>1`` loads ``libnccl.so.2`` at runtime; install it with the ``multigpu`` extra (``pip install "falcata[multigpu]"``, which pins ``nvidia-nccl-cu12``), or an NCCL 2.x wheel that installs into ``nvidia/nccl/lib`` (e.g. ``nvidia-nccl-cu13``), or a system ``libnccl.so.2`` on the loader path; both wheels verified on the CUDA 13 wheel
  // desc = **Note**: for supported ``boosting=gbdt``, ``rf``, and ``dart`` configurations, if ``libnccl.so.2`` is not found, training logs a warning and continues on one GPU; it does not stop
  // desc = **Note**: in row-partitioned data-parallel training (``tree_learner="serial"``), ranks exchange histograms via NCCL (ReduceScatter plus split AllGather when eligible, falling back to AllReduce) using NCCL's default transport unless you explicitly export ``NCCL_P2P_DISABLE=1``; in single-node feature-parallel training (``tree_learner="feature"``), each GPU holds all rows for its feature stripe and merges split winners on the host. Multi-GPU scaling is strongest on very large datasets (e.g., 50M–200M rows) or batched multi-model ensembles/CV; on small datasets or very fast single-GPU workloads, collective launch overhead dominates
  // desc = **Note**: with quantized gradients (``quant_mode="fixedpoint"``) and constant-Hessian objectives (e.g., L2 regression), ``num_gpu>1`` matched ``num_gpu=1`` closely or bit-for-bit on measured runs because integer histogram sums are order-invariant; per-chunk root-sum FP64 reduction, ``quant_train_renew_leaf=true`` (supported under multi-GPU via cross-rank leaf-stat all-reduce), and non-quantized floating-point reductions can differ slightly across rank counts due to cross-rank summation order (see ``deterministic``)
  int num_gpu = 1;

  // desc = floating-point precision of CUDA histogram accumulation and split-gain math (Falcata)
  // desc = ``fp64``: double-precision accumulation (bit-stable reference)
  // desc = ``fp32``: single-precision split-gain math. During non-quantized training on supported dense numeric data, the float-atomic construct also uses single-precision histogram storage and atomics. The ``nonquant_hist_cost`` planner rule counts that smaller histogram layout when selecting the construct. The fixed-point construct uses fp64 histograms and fp32 gain math. Multi-target vector leaves (``tree_mode=vector_leaf``) keep double-precision gain math; with missing labels, ``missing_value_policy``, ``monotone_constraints``, ``era_split_mode`` or several GPUs they also keep double-precision histograms, with a warning; and ``tree_growth=oblivious`` ignores ``fp32`` with a warning
  // desc = **Note**: can be used only in CUDA implementation (``device_type="cuda"``)
  std::string cuda_precision = "fp64";

  // desc = CUDA execution-plan override string (Falcata)
  // desc = ``auto`` resolves every shape-conditional kernel choice from the data/params via the built-in planner; the resolved plan is logged at startup
  // desc = experts can pin individual decisions with comma-separated ``key:on|off`` overrides after ``auto``, e.g. ``auto,device_tree:off,row_batch:off``
  // desc = nearly all plan decisions preserve the trained model bit for bit. ``robust_scale`` changes the model when it fires for ``quant_mode=fixedpoint`` on extreme label imbalance; on ``objective=binary`` when the rarer class has at most 10% of training rows with weight > 0 it is automatically turned off unless set explicitly (``robust_scale:on`` or ``robust_scale:off``). For non-quantized training, ``nonquant_deterministic:on`` requests deterministic histograms. With determinism off, ``nonquant_hist_cost`` chooses between float atomics and fixed point based on tree work and histogram footprint. Set ``nonquant_hist_cost:off`` with determinism off to use float atomics. The two constructs can give different model bits.
  // desc = **Note**: can be used only in CUDA implementation (``device_type="cuda"``)
  std::string cuda_plan = "auto";

  #ifndef __NVCC__
  #pragma endregion

  #pragma endregion
  #endif  // __NVCC__

  // NOT a parameter: records whether num_grad_quant_bins was 0 ("auto")
  // before ResolveFalcataParams resolved it to a concrete default, so the
  // tree learners can distinguish "auto" (clamp to the dataset-safe ceiling,
  // auto-raise for deterministic fixedpoint, rare-class fixedpoint, or
  // small-leaf stochastic) from an explicit user value. Preserved across
  // partial parameter resets when neither quant_bins nor num_grad_quant_bins
  // is passed.
  //
  // MUST live outside the #ifndef __NVCC__ region above. Anything declared in
  // there is invisible to nvcc, so Config would have one layout in .cu objects
  // and another in .cpp objects -- an ODR violation that silently shifts every
  // member of every class holding a Config by value (Metric, ObjectiveFunction,
  // ...) and ends in wild pointer reads. Only #pragma region markers, which
  // the parameter-doc generator scans for and nvcc warns about, belong inside
  // the guard.
  bool quant_bins_from_auto = false;

  // Preserve whether the caller explicitly chose quant_mode or use_quantized_grad
  // across partial Config::Set() calls so deterministic=true does not overwrite an
  // explicit non-quantized choice on a subsequent unrelated parameter update.
  bool quant_mode_from_user = false;

  // NOT a parameter: records whether quant_train_renew_leaf was left at its
  // unset default rather than explicitly passed by the user, so rare-class
  // fixedpoint binary training can auto-enable leaf renewal without overriding
  // an explicit quant_train_renew_leaf=false.
  // MUST live outside the #ifndef __NVCC__ region above (see ODR note).
  bool quant_train_renew_leaf_from_auto = true;

  // NOT a parameter: records whether rf_breiman_leaves was left unset rather than
  // explicitly passed by the user, so plain boosting=rf + objective=binary enables
  // Breiman leaves automatically without breaking incompatible modes (honest,
  // linear_tree, monotone_constraints, soft labels, focal/ASL/margin) or
  // overriding an explicit rf_breiman_leaves=false.
  // MUST live outside the #ifndef __NVCC__ region above (see ODR note).
  bool rf_breiman_leaves_from_auto = true;
  // 0 = auto or explicit user setting; 1 = inherited from a forest (adapt to
  // CanAutoEnableBreimanBinaryRF() if true); 2 = inherited from an explicit
  // regularized Breiman forest (adapt to CanUseBreimanBinaryRF() if true).
  uint8_t rf_breiman_leaves_inherit_mode = 0;

  // Preserve the automatic step-limit policy across partial parameter resets;
  // serialize the policy (-1), not the learning-rate-specific resolved cap.
  bool max_delta_step_from_auto = false;

  // objective=ordinal_cdf without ordinal_thresholds and num_class: num_class
  // is provisional until the thresholds are chosen from the labels.
  bool ordinal_num_class_from_auto = false;

  /*! \brief the automatic max_delta_step of classification with gbdt or dart, 0 where none applies */
  double AutoStepLimit() const;

  // device_type was resolved by the unset-means-auto probe rather than set by
  // the user; model files must not inherit the machine-local choice (see
  // SaveModelToString: a model trained wherever stays device-portable)
  bool device_type_from_auto = false;

  // Tracks focal_gamma provenance: 0 = unset default, 1 = implicit 2.0 from focal alias, 2 = explicit user value.
  // Only an implicit alias default is cleared/filled across objective resets; explicit values (including 0.0) are preserved.
  uint8_t focal_gamma_source = 0;

  size_t file_load_progress_interval_bytes = size_t(10) * 1024 * 1024 * 1024;

  bool is_parallel = false;
  bool is_data_based_parallel = false;
  /*!
  * \brief Parse a prediction's parameters: every member as Set parses it, but never the choice of a training device
  *        (no GPU probe, so a CPU prediction does not initialize CUDA) and none of the training checks (a prediction
  *        may carry the parameters the model was trained with -- the scikit-learn wrappers pass them all -- and reads
  *        only what predicts: num_threads, early stopping, the shape check, gpu_device_id, file and output options)
  */
  FALCATA_EXPORT void SetForPrediction(const std::unordered_map<std::string, std::string>& params);

  FALCATA_EXPORT void Set(const std::unordered_map<std::string, std::string>& params);
  static const std::unordered_map<std::string, std::string>& alias_table();
  static const std::unordered_map<std::string, std::vector<std::string>>& parameter2aliases();

  // Falcata typed accessors. Valid only after Set() has run (quant_mode "auto"
  // and num_grad_quant_bins 0 are resolved to concrete values there).
  QuantMode ResolvedQuantMode() const {
    if (quant_mode == "fixedpoint") return QuantMode::kFixedPoint;
    if (quant_mode == "stochastic") return QuantMode::kStochastic;
    return QuantMode::kNone;
  }
  CudaPrecision ResolvedCudaPrecision() const {
    return cuda_precision == "fp32" ? CudaPrecision::kFP32 : CudaPrecision::kFP64;
  }
  /*! \brief max_delta_step if the user set one, else 0: the automatic cap of classification objectives does not count */
  double UserMaxDeltaStep() const { return max_delta_step_from_auto ? 0.0 : max_delta_step; }
  /*! \brief Whether an option limits the outputs of each target of a vector leaf (a threshold or cap in that
   *         target's own units, or a monotone constraint). A random projection mixes the targets, so such a limit has no meaning on its planes. */
  bool HasPerTargetLeafLimit() const {
    return lambda_l1 > 0.0 || UserMaxDeltaStep() > 0.0 || HasMonotoneConstraint();
  }
  /*! \brief Whether monotone_constraints constrains any feature */
  bool HasMonotoneConstraint() const {
    return std::any_of(monotone_constraints.begin(), monotone_constraints.end(), [](int8_t type) { return type != 0; });
  }
  /*! \brief Whether Breiman empirical log-odds binary RF leaves are supported for this config
   *         (including when explicitly requested alongside leaf regularizers). */
  bool CanUseBreimanBinaryRF() const {
    const bool is_plain_binary =
        (objective == std::string("binary") || objective == std::string("binary_logloss")) &&
        focal_gamma <= 0.0 && focal_alpha < 0.0 &&
        asl_gamma_neg <= 0.0 && binary_pos_margin <= 0.0;
    return boosting == std::string("rf") &&
           data_sample_strategy == std::string("bagging") &&
           is_plain_binary &&
           !honest &&
           !linear_tree &&
           !HasMonotoneConstraint();
  }
  /*! \brief Whether plain binary RF Breiman empirical log-odds leaves should be auto-enabled by default. */
  bool CanAutoEnableBreimanBinaryRF() const {
    return CanUseBreimanBinaryRF() &&
           UserMaxDeltaStep() <= 0.0 &&
           lambda_l1 <= 0.0 &&
           lambda_l2 <= 0.0 &&
           path_smooth <= 0.0;
  }
  /*! \brief sketch_method of multi-target vector-leaf training with "auto" resolved: none, top_k, random_proj or
   *         random_sample (the one rule for every device). labels_differ: targets miss their labels in different rows,
   *         so each needs its own Hessians, which a projection cannot keep. Only the tree learner knows that. */
  std::string ResolvedSketchMethod(bool labels_differ = false) const {
    if (sketch_method != "auto") return sketch_method;
    if (num_class <= 16 && (sketch_outputs <= 0 || sketch_outputs >= num_class)) return "none";
    if (!HasPerTargetLeafLimit() && !labels_differ) return "random_proj";
    // a forest's gradients are the same for every tree, so top_k would pick the same targets each time
    return boosting == "rf" ? "random_sample" : "top_k";
  }
  /*! \brief The number of sketch planes when sketching is active */
  int ResolvedSketchOutputs() const { return sketch_outputs > 0 ? sketch_outputs : std::min(num_class, 16); }
  static const std::unordered_set<std::string>& parameter_set();
  std::vector<std::vector<double>> auc_mu_weights_matrix;
  std::vector<std::vector<int>> interaction_constraints_vector;
  static const std::unordered_map<std::string, std::string>& ParameterTypes();
  static const std::string DumpAliases();

  /*! \brief Fatal if oob_early_stopping_window > 0 is set with a mode it does not support */
  void CheckOOBEarlyStopping() const;
  /*! \brief Validate parameter keys without mutating log level or allocating bins/accelerator memory. */
  FALCATA_EXPORT static void ValidateParameters(const char* parameters);
  /*! \brief Validate an array of raw parameter keys (plus optional values) when strict_flag != 0. */
  FALCATA_EXPORT static void ValidateParameterKeys(int32_t num_keys, const char* const* keys,
                                                   const char* const* values, int32_t strict_flag);
  /*! \brief Check all keys in an already-parsed map when strict_params is enabled; fatal on unknown keys. */
  FALCATA_EXPORT static void CheckStrictUnknownKeys(const std::unordered_map<std::string, std::string>& params);
  /*! \brief Return true if strict_params (or strict_parameter_validation) is enabled in params. */
  FALCATA_EXPORT static bool IsStrictParamsEnabled(const std::unordered_map<std::string, std::string>& params);
  /*! \brief Return a helpful suggestion for an unknown parameter key (optionally informed by its value). */
  FALCATA_EXPORT static std::string UnknownParameterHint(const std::string& key, const std::string& value = "");
  /*! \brief Validate that multi-GPU CUDA training is not paired with unsupported boosting or sampling modes. */
  void CheckMultiGPUBoostingSupport() const;

 private:
  void CheckParamConflict(const std::unordered_map<std::string, std::string>& params);
  /*! \brief the checks Set and SetForPrediction share: what guards a value the predictor reads too (num_threads) */
  void CheckSharedParams() const;
  void ResolveFalcataParams();
  void GetMembersFromString(const std::unordered_map<std::string, std::string>& params);
  std::string SaveMembersToString() const;
  void GetAucMuWeights();
  void GetInteractionConstraints();
};

inline bool Config::GetString(
  const std::unordered_map<std::string, std::string>& params,
  const std::string& name, std::string* out) {
  if (params.count(name) > 0 && !params.at(name).empty()) {
    *out = params.at(name);
    return true;
  }
  return false;
}

inline bool Config::GetInt(
  const std::unordered_map<std::string, std::string>& params,
  const std::string& name, int* out) {
  if (params.count(name) > 0 && !params.at(name).empty()) {
    if (!Common::AtoiAndCheck(params.at(name).c_str(), out)) {
      Log::Fatal("Parameter %s should be of type int, got \"%s\"",
                 name.c_str(), params.at(name).c_str());
    }
    return true;
  }
  return false;
}

inline bool Config::GetDouble(
  const std::unordered_map<std::string, std::string>& params,
  const std::string& name, double* out) {
  if (params.count(name) > 0 && !params.at(name).empty()) {
    if (!Common::AtofAndCheck(params.at(name).c_str(), out)) {
      Log::Fatal("Parameter %s should be of type double, got \"%s\"",
                 name.c_str(), params.at(name).c_str());
    }
    return true;
  }
  return false;
}

inline bool Config::GetBool(
  const std::unordered_map<std::string, std::string>& params,
  const std::string& name, bool* out) {
  if (params.count(name) > 0 && !params.at(name).empty()) {
    std::string value = params.at(name);
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c){ return std::tolower(c); });
    if (value == std::string("false") || value == std::string("-")) {
      *out = false;
    } else if (value == std::string("true") || value == std::string("+")) {
      *out = true;
    } else {
      Log::Fatal("Parameter %s should be \"true\"/\"+\" or \"false\"/\"-\", got \"%s\"",
                 name.c_str(), params.at(name).c_str());
    }
    return true;
  }
  return false;
}

inline bool Config::SortAlias(const std::string& x, const std::string& y) {
  return x.size() < y.size() || (x.size() == y.size() && x < y);
}

struct ParameterAlias {
  static void KeyAliasTransform(std::unordered_map<std::string, std::string>* params) {
    const bool strict_mode = Config::IsStrictParamsEnabled(*params);
    std::unordered_map<std::string, std::string> tmp_map;
    std::vector<std::string> unknown_keys;
    for (const auto& pair : *params) {
      auto alias = Config::alias_table().find(pair.first);
      if (alias != Config::alias_table().end()) {  // found alias
        auto alias_set = tmp_map.find(alias->second);
        if (alias_set != tmp_map.end()) {  // alias already set
          if (Config::SortAlias(alias_set->second, pair.first)) {
            Log::Warning("%s is set with %s=%s, %s=%s will be ignored. Current value: %s=%s",
                         alias->second.c_str(), alias_set->second.c_str(), params->at(alias_set->second).c_str(),
                         pair.first.c_str(), pair.second.c_str(), alias->second.c_str(), params->at(alias_set->second).c_str());
          } else {
            Log::Warning("%s is set with %s=%s, will be overridden by %s=%s. Current value: %s=%s",
                         alias->second.c_str(), alias_set->second.c_str(), params->at(alias_set->second).c_str(),
                         pair.first.c_str(), pair.second.c_str(), alias->second.c_str(), pair.second.c_str());
            tmp_map[alias->second] = pair.first;
          }
        } else {  // alias not set
          tmp_map.emplace(alias->second, pair.first);
        }
      } else if (Config::parameter_set().find(pair.first) == Config::parameter_set().end()) {
        unknown_keys.push_back(pair.first);
      }
    }
    if (!unknown_keys.empty()) {
      if (strict_mode) {
        Config::CheckStrictUnknownKeys(*params);
      } else {
        for (const auto& k : unknown_keys) {
          Log::Warning("Unknown parameter: %s", k.c_str());
        }
      }
    }
    for (const auto& pair : tmp_map) {
      auto alias = params->find(pair.first);
      if (alias == params->end()) {  // not find
        params->emplace(pair.first, params->at(pair.second));
        params->erase(pair.second);
      } else {
        Log::Warning("%s is set=%s, %s=%s will be ignored. Current value: %s=%s",
                     pair.first.c_str(), alias->second.c_str(), pair.second.c_str(), params->at(pair.second).c_str(),
                     pair.first.c_str(), alias->second.c_str());
      }
    }
  }
};

inline std::string ParseObjectiveAlias(const std::string& type) {
  if (type == std::string("regression") || type == std::string("regression_l2")
    || type == std::string("mean_squared_error") || type == std::string("mse") || type == std::string("l2")
    || type == std::string("l2_root") || type == std::string("root_mean_squared_error") || type == std::string("rmse")) {
    return "regression";
  } else if (type == std::string("regression_l1") || type == std::string("mean_absolute_error")
    || type == std::string("l1") || type == std::string("mae")) {
    return "regression_l1";
  } else if (type == std::string("focal") || type == std::string("binary_focal") || type == std::string("focal_loss")) {
    return "binary";
  } else if (type == std::string("fairgbm") || type == std::string("fair_binary")) {
    return "fairgbm";
  } else if (type == std::string("multiclass") || type == std::string("softmax")) {
    return "multiclass";
  } else if (type == std::string("multiclassova") || type == std::string("multiclass_ova") || type == std::string("ova") || type == std::string("ovr")) {
    return "multiclassova";
  } else if (type == std::string("multi_label") || type == std::string("multilabel")
             || type == std::string("multi_binary") || type == std::string("binary_multi")) {
    return "multi_label";
  } else if (type == std::string("xentropy") || type == std::string("cross_entropy")) {
    return "cross_entropy";
  } else if (type == std::string("xentlambda") || type == std::string("cross_entropy_lambda")) {
    return "cross_entropy_lambda";
  } else if (type == std::string("mean_absolute_percentage_error") || type == std::string("mape")) {
    return "mape";
  } else if (type == std::string("count:poisson")) {
    return "poisson";
  } else if (type == std::string("reg:tweedie")) {
    return "tweedie";
  } else if (type == std::string("reg:gamma")) {
    return "gamma";
  } else if (type == std::string("negative_binomial") || type == std::string("negbin") || type == std::string("nb")
             || type == std::string("count:negbin") || type == std::string("count:negative_binomial")) {
    return "negative_binomial";
  } else if (type == std::string("survival_aft") || type == std::string("survival:aft") || type == std::string("aft")) {
    return "survival_aft";
  } else if (type == std::string("survival_cox") || type == std::string("survival:cox") || type == std::string("cox")) {
    return "survival_cox";
  } else if (type == std::string("rmse_with_uncertainty") || type == std::string("rmsewithuncertainty")
             || type == std::string("gaussian_nll")) {
    return "rmse_with_uncertainty";
  } else if (type == std::string("distributional") || type == std::string("dist")
             || type == std::string("ngboost") || type == std::string("lss")) {
    return "distributional";
  } else if (type == std::string("era_corr") || type == std::string("era_correlation")) {
    return "era_corr";
  } else if (type == std::string("era_sharpe")) {
    return "era_sharpe";
  } else if (type == std::string("multi_quantile") || type == std::string("multiquantile")
             || type == std::string("quantile_multi")) {
    return "multi_quantile";
  } else if (type == std::string("ordinal_cdf") || type == std::string("ordinal")
             || type == std::string("ordinal_regression")) {
    return "ordinal_cdf";
  } else if (type == std::string("rank_xendcg") || type == std::string("xendcg") || type == std::string("xe_ndcg")
             || type == std::string("xe_ndcg_mart") || type == std::string("xendcg_mart")) {
    return "rank_xendcg";
  } else if (type == std::string("query_softmax") || type == std::string("querysmax")
             || type == std::string("query_smax") || type == std::string("listnet")) {
    return "query_softmax";
  } else if (type == std::string("yetirank") || type == std::string("yeti_rank")) {
    return "yetirank";
  } else if (type == std::string("none") || type == std::string("null") || type == std::string("custom") || type == std::string("na")) {
    return "custom";
  }
  return type;
}

inline std::string ParseMetricAlias(const std::string& type) {
  if (type == std::string("regression") || type == std::string("regression_l2") || type == std::string("l2") || type == std::string("mean_squared_error") || type == std::string("mse")) {
    return "l2";
  } else if (type == std::string("l2_root") || type == std::string("root_mean_squared_error") || type == std::string("rmse")) {
    return "rmse";
  } else if (type == std::string("regression_l1") || type == std::string("l1") || type == std::string("mean_absolute_error") || type == std::string("mae")) {
    return "l1";
  } else if (type == std::string("binary_logloss") || type == std::string("binary")
             || type == std::string("fairgbm") || type == std::string("fair_binary")) {
    return "binary_logloss";
  } else if (type == std::string("fpr_diff") || type == std::string("fpr_parity") || type == std::string("predictive_equality")) {
    return "fpr_diff";
  } else if (type == std::string("fnr_diff") || type == std::string("fnr_parity") || type == std::string("equal_opportunity")) {
    return "fnr_diff";
  } else if (type == std::string("equalized_odds_diff") || type == std::string("equalized_odds")) {
    return "equalized_odds_diff";
  } else if (type == std::string("demographic_parity_diff") || type == std::string("demographic_parity")
             || type == std::string("statistical_parity")) {
    return "demographic_parity_diff";
  } else if (type == std::string("focal") || type == std::string("binary_focal") || type == std::string("focal_loss")) {
    return "binary_focal";
  } else if (type == std::string("ndcg") || type == std::string("lambdarank") || type == std::string("rank_xendcg")
             || type == std::string("xendcg") || type == std::string("xe_ndcg") || type == std::string("xe_ndcg_mart") || type == std::string("xendcg_mart")
             || type == std::string("query_softmax") || type == std::string("querysmax") || type == std::string("query_smax") || type == std::string("listnet")
             || type == std::string("yetirank") || type == std::string("yeti_rank")) {
    return "ndcg";
  } else if (type == std::string("map") || type == std::string("mean_average_precision")) {
    return "map";
  } else if (type == std::string("multi_logloss") || type == std::string("multiclass") || type == std::string("softmax") || type == std::string("multiclassova") || type == std::string("multiclass_ova") || type == std::string("ova") || type == std::string("ovr")) {
    return "multi_logloss";
  } else if (type == std::string("multi_binary_logloss") || type == std::string("multi_label")
             || type == std::string("multilabel") || type == std::string("multi_binary")
             || type == std::string("binary_multi") || type == std::string("multilabel_logloss")) {
    return "multi_binary_logloss";
  } else if (type == std::string("xentropy") || type == std::string("cross_entropy")) {
    return "cross_entropy";
  } else if (type == std::string("xentlambda") || type == std::string("cross_entropy_lambda")) {
    return "cross_entropy_lambda";
  } else if (type == std::string("kldiv") || type == std::string("kullback_leibler")) {
    return "kullback_leibler";
  } else if (type == std::string("mean_absolute_percentage_error") || type == std::string("mape")) {
    return "mape";
  } else if (type == std::string("poisson_deviance") || type == std::string("poisson-deviance")
             || type == std::string("mean_poisson_deviance")) {
    return "poisson_deviance";
  } else if (type == std::string("tweedie_deviance") || type == std::string("tweedie-deviance")
             || type == std::string("mean_tweedie_deviance")) {
    return "tweedie_deviance";
  } else if (type == std::string("mean_gamma_deviance")) {
    return "mean_gamma_deviance";
  } else if (type == std::string("negbin") || type == std::string("negative_binomial") || type == std::string("nb")
             || type == std::string("negbin_nll") || type == std::string("negative_binomial_nll")
             || type == std::string("count:negbin") || type == std::string("count:negative_binomial")) {
    return "negbin";
  } else if (type == std::string("negbin_deviance") || type == std::string("negative_binomial_deviance")
             || type == std::string("nb_deviance") || type == std::string("mean_negbin_deviance")) {
    return "negbin_deviance";
  } else if (type == std::string("aft_nll") || type == std::string("aft-nloglik") || type == std::string("aft_nloglik")
             || type == std::string("survival_aft") || type == std::string("survival:aft") || type == std::string("aft")) {
    return "aft_nll";
  } else if (type == std::string("cox_nll") || type == std::string("cox-nloglik") || type == std::string("cox_nloglik")
             || type == std::string("survival_cox") || type == std::string("survival:cox") || type == std::string("cox")) {
    return "cox_nll";
  } else if (type == std::string("c_index") || type == std::string("concordance_index") || type == std::string("harrell_c")) {
    return "c_index";
  } else if (type == std::string("rmse_with_uncertainty") || type == std::string("rmsewithuncertainty")
             || type == std::string("gaussian_nll")) {
    return "rmse_with_uncertainty";
  } else if (type == std::string("era_corr") || type == std::string("era_correlation")) {
    return "era_corr";
  } else if (type == std::string("era_sharpe")) {
    return "era_sharpe";
  } else if (type == std::string("pearson") || type == std::string("pearsonr") || type == std::string("pearson_corr")) {
    return "pearson";
  } else if (type == std::string("dist_nll") || type == std::string("distributional")
             || type == std::string("dist") || type == std::string("ngboost") || type == std::string("lss")) {
    return "dist_nll";
  } else if (type == std::string("dist_crps") || type == std::string("crps")) {
    return "dist_crps";
  } else if (type == std::string("multi_quantile") || type == std::string("multiquantile")
             || type == std::string("quantile_multi") || type == std::string("multi_pinball")) {
    return "multi_quantile";
  } else if (type == std::string("ordinal_cdf") || type == std::string("ordinal")
             || type == std::string("ordinal_regression")) {
    return "ordinal_cdf";
  } else if (type == std::string("none") || type == std::string("null") || type == std::string("custom") || type == std::string("na")) {
    return "custom";
  }
  return type;
}

}   // namespace Falcata

#endif   // FALCATA_INCLUDE_FALCATA_CONFIG_H_
