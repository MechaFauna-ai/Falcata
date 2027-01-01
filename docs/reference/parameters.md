# Parameters Reference

This page lists every Falcata configuration parameter, its default value, type, valid options, aliases, and constraints.

!!! info "Single source of truth"
    The parameter definitions below are generated directly from `include/Falcata/config.h` by `.ci/parameter-generator.py`, keeping this reference automatically synchronized with the C++ engine.

## Parameter Format

Parameters can be passed as a Python `dict` (`falcata.train(params, ...)`), as keyword arguments to scikit-learn estimators (`FalcataRegressor(num_leaves=63, ...)`), as an R named `list`, or as `key=value` pairs in a CLI config file (`falcata config=train.conf`).

- **Boolean values**: `true` / `false` (or Python `True` / `False`, `1` / `0`).
- **Multi-value parameters**: comma-separated strings (`"0,1,2"`) or Python lists (`[0, 1, 2]`).
- **Aliases**: all listed aliases resolve to the canonical parameter name. If both a canonical name and an alias are provided, the canonical name takes precedence.
- **CUDA-specific defaults**: on CUDA builds, leaving `device_type` unset automatically selects `device_type=cuda` when a usable NVIDIA GPU is present. Pass `device_type="cpu"` explicitly to run on CPU.

For deep dives on Falcata-specific flags, see:

- [Quantized Training & Determinism](../guides/quantized-training.md) (`quant_mode`, `quant_bins`, `cuda_precision`, `deterministic`)
- [CUDA Execution Plan & Environment Variables](../guides/cuda-plan-and-env.md) (`cuda_plan`, `FALCATA_DEBUG`, `FALCATA_VERIFY`)
- [Random Forests, Vector Leaves & Linear Trees](../guides/advanced-features.md) (`boosting`, `tree_mode`, `linear_tree`)
- [Multi-GPU & Distributed Training](../guides/multi-gpu-and-distributed.md) (`num_gpu`, `gpu_device_id`, `tree_learner`)

<!-- start params list -->

## Core Parameters

#### config

default = `""`, type = string, aliases: `config_file`

- path of config file
- **Note**: can be used only in CLI version

#### task

default = `train`, type = enum, options: `train`, `predict`, `convert_model`, `refit`, aliases: `task_type`

- `train`, for training, aliases: `training`
- `predict`, for prediction, aliases: `prediction`, `test`
- `convert_model`, for converting model file into if-else format, see more information in [Convert Parameters](#convert-parameters)
- `refit`, for refitting existing models with new data, aliases: `refit_tree`
- `save_binary`, load train (and validation) data then save dataset to binary file. Typical usage: `save_binary` first, then run multiple `train` tasks in parallel using the saved binary file
- **Note**: can be used only in CLI version; for language-specific packages you can use the correspondent functions

#### objective

default = `regression`, type = enum, options: `regression`, `regression_l1`, `huber`, `fair`, `poisson`, `quantile`, `multi_quantile`, `mape`, `gamma`, `tweedie`, `negative_binomial`, `survival_aft`, `survival_cox`, `rmse_with_uncertainty`, `distributional`, `era_corr`, `era_sharpe`, `binary`, `fairgbm`, `multiclass`, `multiclassova`, `multi_label`, `cross_entropy`, `cross_entropy_lambda`, `lambdarank`, `rank_xendcg`, `query_softmax`, `yetirank`, aliases: `objective_type`, `app`, `application`, `loss`

- regression application
    - `regression`, L2 loss, aliases: `regression_l2`, `l2`, `mean_squared_error`, `mse`, `l2_root`, `root_mean_squared_error`, `rmse`
    - `regression_l1`, L1 loss, aliases: `l1`, `mean_absolute_error`, `mae`
    - `huber`, [Huber loss](https://en.wikipedia.org/wiki/Huber_loss)
    - `fair`, [Fair loss](https://www.kaggle.com/c/allstate-claims-severity/discussion/24520)
    - `poisson`, [Poisson regression](https://en.wikipedia.org/wiki/Poisson_regression), alias: `count:poisson`
    - `quantile`, [Quantile regression](https://en.wikipedia.org/wiki/Quantile_regression)
    - `multi_quantile`, joint multi-quantile pinball regression over a vector of levels `quantile_alpha` (aliases: `multiquantile`, `quantile_multi`); supports both `tree_mode="scalar"` and shared-structure GPU `tree_mode="vector_leaf"` with optional `quantile_non_crossing=true`
    - `mape`, [MAPE loss](https://en.wikipedia.org/wiki/Mean_absolute_percentage_error), aliases: `mean_absolute_percentage_error`
    - `gamma`, Gamma regression with log-link (alias: `reg:gamma`). It might be useful, e.g., for modeling insurance claims severity, or for any target that might be [gamma-distributed](https://en.wikipedia.org/wiki/Gamma_distribution#Occurrence_and_applications)
    - `tweedie`, Tweedie regression with log-link (alias: `reg:tweedie`). It might be useful, e.g., for modeling total loss in insurance, or for any target that might be [tweedie-distributed](https://en.wikipedia.org/wiki/Tweedie_distribution#Occurrence_and_applications)
    - `negative_binomial`, Negative Binomial count regression with log-link and size/dispersion parameter `negbin_dispersion` (`Var(Y) = mu + mu^2 / r`, aliases: `negbin`, `nb`, `count:negbin`, `count:negative_binomial`); set `negbin_estimate_dispersion=true` to estimate `r` via profile MLE during training
    - `survival_aft`, Accelerated Failure Time survival regression with log-link (aliases: `survival:aft`, `aft`). Supports uncensored, right-, left-, and interval-censored targets via `label_upper_bound` or signed labels
    - `survival_cox`, Cox proportional hazards partial likelihood (aliases: `survival:cox`, `cox`) with Breslow ties and signed survival labels (`>0` event, `<0` right-censored)
    - `rmse_with_uncertainty`, Gaussian negative log-likelihood regression predicting both mean and aleatoric variance `[mean, variance]` with natural-gradient Hessians (aliases: `rmsewithuncertainty`, `gaussian_nll`); pairs with SGLB (`langevin=true`) and `predict_virtual_ensemble` for data/knowledge uncertainty decomposition
    - `distributional`, multi-parameter distributional gradient boosting (NGBoost / XGBoostLSS style, aliases: `dist`, `ngboost`, `lss`) predicting full conditional distributions via `dist_family` (`normal`, `student_t`, `laplace`, `lognormal`, `gamma`, `negbin`) with Fisher-information natural gradients or observed Hessians on scalar or vector leaves
    - `era_corr`, per-era Pearson correlation boosting objective across `Dataset.era` strata (alias: `era_correlation`) for temporally shifted / multi-era datasets such as Numerai and TabReD
    - `era_sharpe`, per-era correlation Sharpe-ratio boosting objective across `Dataset.era` strata, up-weighting lagging eras via the exact Sharpe chain rule to reduce cross-era variance and drawdowns
    - `ordinal_cdf`, ordinal regression on cumulative indicators, one binary log loss per threshold of `ordinal_thresholds` (aliases: `ordinal`, `ordinal_regression`); made for zero-inflated, heavy-tailed or censored targets. Predicts monotone tail probabilities, and their expected value through `FLC_BoosterOrdinalExpectedValue`
    - `era_corr` and `era_sharpe` take several targets like `multi_regression`: set `num_class` to the number of label columns; every target gets its own per-era statistics, and NaN labels are missing
- binary classification application
    - `binary`, binary [log loss](https://en.wikipedia.org/wiki/Cross_entropy) classification (or logistic regression)
    - requires labels in {0, 1}; labels strictly between 0 and 1 are not used as probabilities, and give a warning. See `cross-entropy` application for general probability labels in [0, 1]
    - `fairgbm`, fairness-constrained binary classification (alias `fair_binary`) enforcing group fairness across `Dataset.constraint_group` via Proxy-Lagrangian dual ascent (`equalized_odds`, `fpr_parity`, `fnr_parity`, `demographic_parity`)
- multi-class classification application
    - `multiclass`, [softmax](https://en.wikipedia.org/wiki/Softmax_function) objective function, aliases: `softmax`
    - `multiclassova`, [One-vs-All](https://en.wikipedia.org/wiki/Multiclass_classification#One-vs.-rest) binary objective function, aliases: `multiclass_ova`, `ova`, `ovr`
    - `multi_label`, independent multi-label binary logloss over a 2D `[num_data, num_class]` target matrix with labels in `[0, 1]` (aliases: `multilabel`, `multi_binary`, `binary_multi`); supports both `tree_mode="scalar"` and shared-structure GPU `tree_mode="vector_leaf"` with SketchBoost
    - `num_class` should be set as well
- cross-entropy application
    - `cross_entropy`, objective function for cross-entropy (with optional linear weights), aliases: `xentropy`
    - `cross_entropy_lambda`, alternative parameterization of cross-entropy, aliases: `xentlambda`
    - label is anything in interval [0, 1]
- ranking application
    - `lambdarank`, [lambdarank](https://proceedings.neurips.cc/paper/2006/hash/af44c4c56f385c43f2529f9b1b018f6a-Abstract.html) objective. [label_gain](#label_gain) can be used to set the gain (weight) of `int` label and all values in `label` must be smaller than number of elements in `label_gain`
    - `rank_xendcg`, [XE_NDCG_MART](https://arxiv.org/abs/1911.09798) ranking objective function, aliases: `xendcg`, `xe_ndcg`, `xe_ndcg_mart`, `xendcg_mart`
    - `rank_xendcg` is faster than and achieves the similar performance as `lambdarank`
    - for `lambdarank` and the default `ndcg` metric, label should be `int` type, and larger number represents the higher relevance (e.g. 0:bad, 1:fair, 2:good, 3:perfect)
    - `query_softmax`, CatBoost-style listwise query softmax cross-entropy ranking objective (aliases: `querysmax`, `query_smax`, `listnet`); normalizes each query's target distribution by total relevance `sum(y)` (all-zero queries produce zero gradients), supports non-negative continuous or integer labels (set `metric=None` for fractional labels), and uses inverse temperature `query_softmax_beta`
    - `yetirank`, CatBoost-style [YetiRank](https://proceedings.mlr.press/v14/gulin11a.html) stochastic adjacent-pair ranking objective (alias: `yeti_rank`); supports finite continuous or integer labels (set `metric=None` for non-integer or negative labels) and is controlled by `yetirank_permutations`, `yetirank_decay`, `sigmoid`, and `objective_seed`
- custom objective function (gradients and hessians not computed directly by Falcata)
    - `custom`
    - must be passed through parameters explicitly in the C API
    - **Note**: cannot be used in CLI version

#### boosting

default = `gbdt`, type = enum, options: `gbdt`, `rf`, `dart`, aliases: `boosting_type`, `boost`

- `gbdt`, traditional Gradient Boosting Decision Tree, aliases: `gbrt`
- `rf`, Random Forest, aliases: `random_forest`
- `dart`, [Dropouts meet Multiple Additive Regression Trees](https://arxiv.org/abs/1505.01866)
    - **Note**: internally, Falcata uses `gbdt` mode for the first `1 / learning_rate` iterations

#### data_sample_strategy

default = `bagging`, type = enum, options: `bagging`, `goss`, `mvs`

- `bagging`, Randomly Bagging Sampling
    - **Note**: `bagging` is only effective when `bagging_freq > 0` and `bagging_fraction < 1.0`
- `goss`, Gradient-based One-Side Sampling
- `mvs`, Minimal Variance Sampling (gradient-norm importance sampling with unbiased `1 / p` reweighting, CPU and CUDA including `num_gpu > 1`; requires `bagging_fraction < 1.0`)
- *New in version 4.0.0*

#### data

default = `""`, type = string, aliases: `train`, `train_data`, `train_data_file`, `data_filename`

- path of training data, Falcata will train from this data
- **Note**: can be used only in CLI version

#### valid

default = `""`, type = multi-string, aliases: `test`, `valid_data`, `valid_data_file`, `test_data`, `test_data_file`, `valid_filenames`

- path(s) of validation/test data, Falcata will output metrics for these data
- support multiple validation data, separated by `,`
- **Note**: can be used only in CLI version

#### num_iterations

default = `100`, type = int, aliases: `num_iteration`, `n_iter`, `num_tree`, `num_trees`, `num_round`, `num_rounds`, `nrounds`, `num_boost_round`, `n_estimators`, `max_iter`, constraints: `num_iterations >= 0`

- number of boosting iterations
- **Note**: internally, Falcata constructs `num_class * num_iterations` trees for multi-class classification problems

#### learning_rate

default = `0.1`, type = double, aliases: `shrinkage_rate`, `eta`, constraints: `learning_rate > 0.0`

- shrinkage rate
- in `dart`, it also affects on normalization weights of dropped trees

#### trees_per_gradient

default = `1`, type = int, constraints: `trees_per_gradient > 0`

- number of boosting iterations grown on the same gradients and hessians (gradient-batched boosting)
- `1` (default) computes new gradients for every iteration. With `K > 1` the gradients of one iteration are reused for the next `K - 1`: every tree is a Newton step from the same point, and `num_iterations` still counts trees
- each tree is shrunk by `min(learning_rate, 1 / K)`, so a batch moves at most one full step along its average tree
- the trees of a batch must differ: needs `bagging_freq=1` with a bagging fraction, `feature_fraction`, `feature_fraction_bylevel`, `feature_fraction_bynode`, `extra_trees`, `honest` without `honest_fixed_separation` or `split_axis=sparse_oblique` (binary objectives: also `pos_bagging_fraction` / `neg_bagging_fraction`)
- only with `boosting=gbdt`; not with a custom objective, GOSS, MVS, `langevin`, `model_shrink_rate > 0`, `bagging_by_query`, `row_mult`, or `tree_mode=vector_leaf`
- a parameter reset keeps the current batch on single-GPU/CPU unless it changes the objective or `trees_per_gradient` (multi-GPU NCCL resets always invalidate the current batch); the value is written to model files only when above `1`

#### num_leaves

default = `31`, type = int, aliases: `num_leaf`, `max_leaves`, `max_leaf`, `max_leaf_nodes`, constraints: `1 < num_leaves <= 131072`

- max number of leaves in one tree

#### tree_learner

default = `serial`, type = enum, options: `serial`, `feature`, `data`, `voting`, aliases: `tree`, `tree_type`, `tree_learner_type`

- `serial`, single machine tree learner
- `feature`, feature parallel tree learner, aliases: `feature_parallel`
- `data`, data parallel tree learner, aliases: `data_parallel`
- `voting`, voting parallel tree learner, aliases: `voting_parallel`
- refer to [Distributed Learning Guide](../guides/multi-gpu-and-distributed.md) to get more details

#### tree_mode

default = `scalar`, type = enum, options: `scalar`, `vector_leaf`

- controls whether each tree leaf stores one output or a vector of outputs
- `scalar` is the production path and remains the default
- `vector_leaf` trains ONE shared-structure multi-output tree per iteration on CPU or CUDA for `multi_regression`, `multi_quantile`, `multiclass`, `multiclassova`, and `multi_label` (supporting arbitrary `num_class > 1` via SketchBoost gradient sketching when `num_class > 16` or `sketch_method != "none"`); with `objective=regression` it exposes the T=1 model and prediction plumbing

#### sketch_method

default = `auto`, type = enum, options: `auto`, `none`, `top_k`, `random_proj`, `random_sample`

- used only in `tree_mode=vector_leaf` multi-target training (CPU and CUDA)
- SketchBoost gradient-matrix sketching strategy for split scoring (when sketching is active or Hessians vary per target, exact full-output Newton leaf values are refitted on all `num_class` outputs; unsketched shared-Hessian `multi_regression` and `multi_quantile` keep the exact split-finder leaf values directly): `auto` (exact when `num_class <= 16`, `random_proj` when `num_class > 16` or `sketch_outputs < num_class`, but `top_k` there if `lambda_l1`, `max_delta_step` or `monotone_constraints` is set, or if targets have missing labels; with `boosting=rf` it is `random_sample` instead of `top_k`), `none` (exact unsketched, requires `num_class <= 16`), `top_k` (top-K outputs by gradient L2 energy), `random_proj` (Rademacher random projection), or `random_sample` (uniform random subset of K outputs per round)
- `random_proj` cannot be combined with `lambda_l1`, `max_delta_step` or `monotone_constraints`: they limit each target separately, and a projection mixes the targets
- with `boosting=rf`, `top_k` picks nearly the same targets for every tree, because a forest's gradients do not change between trees; use `random_proj` or `random_sample`

#### sketch_outputs

default = `0`, type = int, aliases: `sketch_dim`, constraints: `sketch_outputs >= 0`

- used only in `tree_mode=vector_leaf` multi-target training (CPU and CUDA)
- number of sketched gradient dimensions `K` in `[2, min(num_class, 16)]` used for split scoring under SketchBoost; `0` selects `min(num_class, 16)` automatically when sketching is active

#### target_weights

default = `None`, type = multi-double

- used only in `tree_mode=vector_leaf` multi-target training (CPU, CUDA, and Metal)
- importance of each target when choosing the shared splits, one finite value `>= 0` per output (`num_class` values, not all `0`): target `t`'s part of the split gain is multiplied by `target_weights[t]`, so `1.0,0.3,0.3` lets two auxiliary targets guide the splits without overpowering the first
- leaf values and evaluation metrics do not use it: every target, even one with weight `0`, gets its own unweighted leaf values. Unset or all `1` means equal weights

#### era_split_mode

default = `none`, type = enum, options: `none`, `mean`, `boltzmann`, `directional`, `directional_gain`, aliases: `era_splitting`

- era-aware split scoring mode for temporally shifted / multi-era datasets such as Numerai and TabReD (requires `Dataset(..., era=...)`): `none` (default pooled splitting), `mean` (equal-weighted mean of per-era gains), `boltzmann` (scale-invariant Boltzmann soft-min over per-era gains using `era_split_beta`), `directional` (DeLise directional era splitting maximizing cross-era split-direction agreement), or `directional_gain` (mean per-era gain weighted by `agreement ** era_split_directional_power`)
- with multi-target `tree_mode=vector_leaf` the gain of an era is summed over the targets, and the agreement is the mean of the targets' agreements weighted by their pooled gains; leaf values are the exact Newton values of every target

#### era_split_beta

default = `-1.0`, type = double

- Boltzmann temperature parameter `beta` for `era_split_mode=boltzmann`; negative values act as a soft-min penalizing splits that fail in any era (default `-1.0`), `0.0` recovers equal-weighted mean gain, and positive values act as a soft-max

#### era_split_directional_power

default = `2.0`, type = double, constraints: `era_split_directional_power >= 0.0`

- directional agreement exponent `p` for `era_split_mode=directional_gain` (`mean_era_gain * agreement ** p`)

#### era_split_buckets

default = `16`, type = int, constraints: `0 <= era_split_buckets <= 256`

- maximum number of chronological era buckets `E` used in per-era split histograms (`0` uses all distinct eras up to 256; when `num_eras > E`, chronological eras are merged into `E` contiguous equal-era-count blocks)

#### era_split_min_eras

default = `2`, type = int, constraints: `era_split_min_eras >= 1`

- minimum number of active eras (with both left and right children non-empty) required for a split candidate to be accepted under era splitting

#### tree_growth

default = `leaf_wise`, type = enum, options: `leaf_wise`, `oblivious`, aliases: `growing_strategy`

- tree growth strategy: `leaf_wise` (default LightGBM best-first) or `oblivious` (symmetric trees where all nodes at the same depth share one split condition, as in TF-DF/YDF `OBLIVIOUS` and CatBoost)

#### split_axis

default = `axis_aligned`, type = enum, options: `axis_aligned`, `sparse_oblique`

- split axis strategy: `axis_aligned` (default single-feature splits) or `sparse_oblique` (native per-node sparse random linear projections following TF-DF/YDF `SPARSE_OBLIQUE` and Tomita et al., JMLR 2020)

#### sparse_oblique_num_projections_exponent

default = `1.0`, type = double, constraints: `sparse_oblique_num_projections_exponent > 0.0`

- exponent controlling the number of candidate sparse oblique projections evaluated per node: `ceil(P ** exponent)` capped by `sparse_oblique_max_num_projections`

#### sparse_oblique_max_num_projections

default = `256`, type = int, constraints: `sparse_oblique_max_num_projections >= 1`

- upper bound on the number of candidate sparse oblique projections evaluated per node

#### sparse_oblique_projection_density_factor

default = `2.0`, type = double, constraints: `sparse_oblique_projection_density_factor >= 1.0`

- average number of non-zero numerical features per sparse oblique projection (minimum 2 when at least 2 numerical features are available)

#### sparse_oblique_normalization

default = `min_max`, type = enum, options: `min_max`, `standard_deviation`, `none`

- per-feature normalization applied inside sparse oblique projections before combining features

#### sparse_oblique_weights

default = `continuous`, type = enum, options: `continuous`, `binary`, `mhld`

- weight distribution for sparse oblique projections: `continuous` (uniform in [-1, 1]), `binary` ({-1, +1}), or `mhld` (supervised gradient-stratum Hellinger-weighted LDA + Fisher projections without random sparse projections; automatically enables MHLD even when `sparse_oblique_mhld=false` and keeps axis-aligned candidates as fallback)

#### sparse_oblique_split_mode

default = `histogram`, type = enum, options: `histogram`, `adaptive`, `exact`

- per-node split-finding algorithm for sparse oblique projections: `histogram` (128-bin histogram on every node), `adaptive` (exact sorted splits for small nodes with `count <= sparse_oblique_exact_threshold` and 128-bin histograms for larger nodes, following arXiv:2603.00326), or `exact` (exact sorted splits on every node)

#### sparse_oblique_exact_threshold

default = `256`, type = int, constraints: `sparse_oblique_exact_threshold >= 2`

- maximum node row count that uses exact sorted split evaluation when `sparse_oblique_split_mode=adaptive` (on CUDA, nodes with `<= 512` rows use a single-pass shared-memory bitonic sort kernel)

#### sparse_oblique_mhld

default = `false`, type = bool

- if `true`, augments random sparse oblique projections with supervised gradient-stratum Hellinger-weighted LDA (MHLD) + Fisher oblique projections at every node; automatically enabled when `sparse_oblique_weights=mhld`

#### sparse_oblique_mhld_max_features

default = `16`, type = int, constraints: `2 <= sparse_oblique_mhld_max_features <= 32`

- maximum number of top gradient-correlated active features included in each per-node MHLD covariance/LDA solve

#### sparse_oblique_mhld_reg

default = `1e-3`, type = double, constraints: `sparse_oblique_mhld_reg >= 1e-12`

- dimensionless relative ridge regularization (scaled by average diagonal feature variance) added during MHLD oblique projection solves

#### sparse_oblique_seed

default = `17`, type = int

- random seed for per-node sparse oblique projection generation

#### num_threads

default = `0`, type = int, aliases: `num_thread`, `nthread`, `nthreads`, `n_jobs`

- used only in `train`, `prediction` and `refit` tasks or in correspondent functions of language-specific packages
- number of threads for Falcata
- `0` means default number of threads in OpenMP
- for the best speed, set this to the number of **real CPU cores**, not the number of threads (most CPUs use [hyper-threading](https://en.wikipedia.org/wiki/Hyper-threading) to generate 2 threads per CPU core)
- do not set it too large if your dataset is small (for instance, do not use 64 threads for a dataset with 10,000 rows)
- be aware a task manager or any similar CPU monitoring tool might report that cores not being fully utilized. **This is normal**
- for distributed learning, do not use all CPU cores because this will cause poor performance for the network communication
- **Note**: please **don't** change this during training, especially when running multiple jobs simultaneously by external packages, otherwise it may cause undesirable errors

#### device_type

default = `cpu`, type = enum, options: `cpu`, `cuda`, `metal`, aliases: `device`

- device for the tree learning
- `cuda` is Falcata's primary backend: the CUDA-native tree learner. This is where Falcata's speed lives -- see [Features](../guides/gpu-training.md) and the related parameters `quant_mode`, `cuda_precision`, `cuda_plan`
- `metal` is Falcata's native Apple Silicon Metal GPU backend (requires macOS build with `USE_METAL=ON`)
- `cpu` is the portable backend supporting the widest range of operating systems and hardware (both full-precision and quantized training)
- `gpu` selected the legacy OpenCL backend inherited from LightGBM. That backend has been removed: `gpu` now logs a warning and behaves exactly as `cuda`. It is deprecated and will be removed in a future version; use `cuda`
- **Note**: on CUDA builds, leaving `device_type` unset auto-selects `cuda` when a usable GPU is present (a one-time log line reports the choice); pass `device_type=cpu` to force CPU training
- **Note**: in the Python package, `Booster.predict()` of a numpy array with a model trained with `device_type=cuda` runs on the GPU only when a cost estimate expects the GPU to finish first by a clear margin and the call's device buffers are small (at most 256 MiB and a tenth of the free device memory; feature contributions stay on the CPU); otherwise on the CPU predictor, as in 1.1.0. Either way the result is the CPU predictor's bit for bit (unless `deterministic=False` is passed). The estimate's constants were measured on one RTX 5090; pass `device="cuda"` or `device="cpu"` to `predict` to choose (see its docstring and section 8 of [performance](https://github.com/MechaFauna-ai/Falcata/blob/master/docs/performance.md))
- **Note**: refer to [Installation Guide](../getting-started/installation.md) to build Falcata with CUDA support

#### seed

default = `None`, type = int, aliases: `random_seed`, `random_state`

- this seed is used to generate other seeds, e.g. `data_random_seed`, `feature_fraction_seed`, etc.
- by default, this seed is unused in favor of default values of other seeds
- this seed has lower priority in comparison with other seeds, which means that it will be overridden, if you set other seeds explicitly

#### deterministic

default = `false`, type = bool

- on `device_type=cuda`, quantized training (`quant_mode=fixedpoint` or `stochastic`) is run-to-run deterministic whatever this parameter says (except leaf-wise `quant_train_renew_leaf=true`, `lambdarank`, or `honest=true` with `deterministic=false`, where `deterministic=true` enables fixed-order reductions): it sums integer histograms, whose order does not matter. Non-quantized training (`quant_mode=none`) builds its histograms by default with whichever construct is expected to be faster for the training's shape (`cuda_plan` key `nonquant_hist_cost`): the float-atomic kernels, whose models can differ in the last bits from run to run, or the fixed-point construct; run-to-run identity there is opt-in and never the reason for the default's choice. What `true` does on `cuda`: when neither `quant_mode` nor `use_quantized_grad` is set, it selects near-lossless quantized training (`quant_mode=fixedpoint` at the finest safe `quant_bins` for the dataset), whose models are also bit-identical across host machines and GPU models, at quality equal to full-precision training; with `quant_mode=none` or `use_quantized_grad=false` set explicitly (`quant_mode=auto` counts as not set), or with a request where automatic deterministic promotion skips quantization (forced splits, monotone or interaction constraints, single-target vector-leaf trees, or sparse oblique splits — though explicit `quant_mode=fixedpoint`/`stochastic` supports forced splits, monotone/interaction constraints, and era splitting), training stays non-quantized and uses its deterministic histograms (the `cuda_plan` key `nonquant_deterministic`, which can also be set on its own; an explicit key wins), slower than the default where the default takes the float-atomic kernels. Exceptions, whose models can still vary from run to run with `true`: multi-target vector-leaf trees without quantization, non-quantized histograms whose widest feature partition exceeds the GPU's shared-memory limit for the fixed-point table, non-quantized era/sparse-oblique/wide-data trees when non-finite gradients or hessians trigger the FP64 fallback, and cross-rank floating-point `ncclSum` reductions under `num_gpu > 1`
- on `cpu`, when neither `force_col_wise` nor `force_row_wise` is set, `deterministic=true` skips the timing test and selects column-wise histograms, removing layout-dependent run-to-run variation (an explicit `force_col_wise=true` or `force_row_wise=true` wins). For histogram accumulation, column-wise feature groups also avoid thread-count-dependent block splitting, whereas `force_row_wise=true` or sparse conflicting features bundled into a multi-value group partition rows by `num_threads` so results are repeatable for a fixed `num_threads` and can differ across thread counts. CPU objectives or samplers with unordered parallel reductions (such as `survival_aft` and `negbin_estimate_dispersion=true`) can still vary across runs or thread counts
- when you use the different seeds, different Falcata versions, the binaries compiled by different compilers, or in different systems, the results are expected to be different
- you can [raise issues](https://github.com/MechaFauna-ai/Falcata/issues) in Falcata GitHub repo when you meet the unstable results
- **Note**: setting this to `true` may slow down the training
- **Note**: on `cpu`, `deterministic=true` fixes the histogram layout without setting `force_col_wise=true` or `force_row_wise=true`; pass `force_row_wise=true` only if you explicitly want row-wise histograms

## Learning Control Parameters

#### force_col_wise

default = `false`, type = bool

- used only with `cpu` device type
- set this to `true` to force col-wise histogram building
- enabling this is recommended when:
    - the number of columns is large, or the total number of bins is large
    - `num_threads` is large, e.g. `> 20`
    - you want to reduce memory cost
- **Note**: when both `force_col_wise` and `force_row_wise` are `false` (and `deterministic` is `false`), Falcata will firstly try them both, and then use the faster one. To remove the overhead of testing set the faster one to `true` manually
- **Note**: this parameter cannot be used at the same time with `force_row_wise`, choose only one of them

#### force_row_wise

default = `false`, type = bool

- used only with `cpu` device type
- set this to `true` to force row-wise histogram building
- enabling this is recommended when:
    - the number of data points is large, and the total number of bins is relatively small
    - `num_threads` is relatively small, e.g. `<= 16`
    - you want to use small `bagging_fraction` or `goss` sample strategy to speed up
- **Note**: setting this to `true` will double the memory cost for Dataset object. If you have not enough memory, you can try setting `force_col_wise=true`
- **Note**: when both `force_col_wise` and `force_row_wise` are `false` (and `deterministic` is `false`), Falcata will firstly try them both, and then use the faster one. To remove the overhead of testing set the faster one to `true` manually
- **Note**: this parameter cannot be used at the same time with `force_col_wise`, choose only one of them

#### histogram_pool_size

default = `-1.0`, type = double, aliases: `hist_pool_size`

- max cache size in MB for historical histogram
- `< 0` means no limit
- **Note**: a limit that holds fewer histograms than `num_leaves` can change the model: a histogram that left the cache is built again from the data instead of being subtracted from its parent's, which rounds differently
- ignored with monotone constraints and `monotone_constraints_method=intermediate` or `advanced`, which need the histograms of all leaves
- the limit is per model. The members of an ensemble on the CPU share one set of histogram buffers, one per cache slot, each as large as the widest member using that slot needs. A wide member with few leaves beside a narrow member with many can so need more than either alone

#### max_depth

default = `-1`, type = int

- limit the max depth for tree model. This is used to deal with over-fitting when `#data` is small. Tree still grows leaf-wise
- `<= 0` means no limit

#### min_data_in_leaf

default = `20`, type = int, aliases: `min_data_per_leaf`, `min_data`, `min_child_samples`, `min_samples_leaf`, constraints: `min_data_in_leaf >= 0`

- minimal number of data in one leaf. Can be used to deal with over-fitting
- **Note**: this is an approximation based on the Hessian, so occasionally you may observe splits which produce leaf nodes that have less than this many observations
- with unequal sample weights the approximation counts a row by its share of the node's Hessian: heavily weighted rows count as several, lightly weighted rows as less than one, and scaling all weights changes nothing. See `min_sum_hessian_in_leaf` for a limit on the weight itself

#### min_sum_hessian_in_leaf

default = `1e-3`, type = double, aliases: `min_sum_hessian_per_leaf`, `min_sum_hessian`, `min_hessian`, `min_child_weight`, constraints: `min_sum_hessian_in_leaf >= 0.0`

- minimal sum hessian in one leaf. Like `min_data_in_leaf`, it can be used to deal with over-fitting
- a row adds `weight * p * (1 - p)` for `binary` and `cross_entropy`, so the limit scales with the weights. With unequal weights (e.g. confidences of soft labels) use this limit, not `min_data_in_leaf`, to demand a minimum of evidence per leaf

#### bagging_fraction

default = `1.0`, type = double, aliases: `sub_row`, `subsample`, `bagging`, constraints: `0.0 < bagging_fraction <= 1.0`

- like `feature_fraction`, but this will randomly select part of data without resampling
- can be used to speed up training
- can be used to deal with over-fitting
- **Note**: to enable bagging, `bagging_freq` should be set to a non zero value as well

#### pos_bagging_fraction

default = `1.0`, type = double, aliases: `pos_sub_row`, `pos_subsample`, `pos_bagging`, constraints: `0.0 < pos_bagging_fraction <= 1.0`

- used only in `binary` application
- used for imbalanced binary classification problem, will randomly sample `#pos_samples * pos_bagging_fraction` positive samples in bagging
- should be used together with `neg_bagging_fraction`
- set this to `1.0` to disable
- **Note**: to enable this, you need to set `bagging_freq` and `neg_bagging_fraction` as well
- **Note**: if both `pos_bagging_fraction` and `neg_bagging_fraction` are set to `1.0`,  balanced bagging is disabled
- **Note**: if balanced bagging is enabled, `bagging_fraction` will be ignored

#### neg_bagging_fraction

default = `1.0`, type = double, aliases: `neg_sub_row`, `neg_subsample`, `neg_bagging`, constraints: `0.0 < neg_bagging_fraction <= 1.0`

- used only in `binary` application
- used for imbalanced binary classification problem, will randomly sample `#neg_samples * neg_bagging_fraction` negative samples in bagging
- should be used together with `pos_bagging_fraction`
- set this to `1.0` to disable
- **Note**: to enable this, you need to set `bagging_freq` and `pos_bagging_fraction` as well
- **Note**: if both `pos_bagging_fraction` and `neg_bagging_fraction` are set to `1.0`,  balanced bagging is disabled
- **Note**: if balanced bagging is enabled, `bagging_fraction` will be ignored

#### bagging_freq

default = `0`, type = int, aliases: `subsample_freq`

- frequency for bagging
- `0` means disable bagging; `k` means perform bagging at every `k` iteration. Every `k`-th iteration, Falcata will randomly select `bagging_fraction * 100%` of the data to use for the next `k` iterations
- **Note**: bagging is only effective when `0.0 < bagging_fraction < 1.0`

#### bagging_seed

default = `3`, type = int, aliases: `bagging_fraction_seed`

- random seed for bagging

#### bagging_by_query

default = `false`, type = bool

- whether to do bagging sample by query
- *New in version 4.6.0*

#### feature_fraction

default = `1.0`, type = double, aliases: `sub_feature`, `colsample_bytree`, constraints: `0.0 < feature_fraction <= 1.0`

- Falcata will randomly select a subset of features on each iteration (tree) if `feature_fraction` is smaller than `1.0`. For example, if you set it to `0.8`, Falcata will select 80% of features before training each tree
- can be used to speed up training
- can be used to deal with over-fitting

#### feature_fraction_bylevel

default = `1.0`, type = double, aliases: `sub_feature_bylevel`, `colsample_bylevel`, constraints: `0.0 < feature_fraction_bylevel <= 1.0`

- Falcata will randomly select a subset of the tree's features for each depth of the tree if `feature_fraction_bylevel` is smaller than `1.0`; all nodes at that depth search the same subset. For example, if you set it to `0.8`, Falcata will select 80% of the tree's features at each depth
- can be used to deal with over-fitting
- the samples nest, as in XGBoost: the tree's sample (`feature_fraction`) contains each level's, which contains the samples of that level's nodes (`feature_fraction_bynode`). The final fraction of a node is `feature_fraction * feature_fraction_bylevel * feature_fraction_bynode`. In leaf-wise growth the nodes of one depth share the level's sample whenever they are grown; a `tree_growth=oblivious` level has one split, so there its node sample is one draw too
- a level's sample depends only on `feature_fraction_seed`, the tree's index and the depth, and with a value below `1.0` a node's sample depends only on its path from the root besides, so `device_type=cpu`, `device_type=cuda` and `device_type=metal` search the same features
- **Note**: like `feature_fraction_bynode`, and unlike `feature_fraction`, this does not speed up training
- **Note**: not supported with multi-target `tree_mode=vector_leaf`, `split_select_weights`, `always_split_variables`, `feature_groups` or `feature_group_weights`, which are refused with an error
- **Note**: expected to work with `num_gpu > 1`, but has not been run there yet

#### feature_fraction_bynode

default = `1.0`, type = double, aliases: `sub_feature_bynode`, `colsample_bynode`, constraints: `0.0 < feature_fraction_bynode <= 1.0`

- Falcata will randomly select a subset of features on each tree node if `feature_fraction_bynode` is smaller than `1.0`. For example, if you set it to `0.8`, Falcata will select 80% of features at each tree node
- can be used to deal with over-fitting
- **Note**: unlike `feature_fraction`, this cannot speed up training
- **Note**: if both `feature_fraction` and `feature_fraction_bynode` are smaller than `1.0`, the final fraction of each node is `feature_fraction * feature_fraction_bynode` (times `feature_fraction_bylevel`, if set)
- **Note**: on `device_type=cuda` a value below `1.0` (without `interaction_constraints`) draws each node's sample from a generator of its own, seeded by the seed, the tree and the node's path, so the level-batched flows can search with it; the samples, and so the models, differ from the CPU learner's and from earlier releases (same number of features per node), unless `feature_fraction_bylevel` is below `1.0`, where both draw the same. With `interaction_constraints`, or the `cuda_plan` key `level_bynode_masks:off`, every tree grows with the per-split loop and the shared random stream as before, several times slower per round (5-40x measured on forest-like shapes)

#### feature_fraction_seed

default = `2`, type = int

- random seed for `feature_fraction`

#### split_select_weights

default = `None`, type = multi-double

- per-feature non-negative sampling weights for `feature_fraction` and `feature_fraction_bynode` (matching ranger's `split.select.weights`)
- length must equal the number of input features; empty uses uniform sampling

#### always_split_variables

default = `None`, type = multi-int

- 0-based feature indices always included in every node's candidate split set alongside sampled features (matching ranger's `always.split.variables`)

#### feature_groups

default = `None`, type = multi-int

- 0-based group/block ID per feature for blockForest-style per-group feature sampling at each node

#### feature_group_weights

default = `None`, type = multi-double

- optional per-group non-negative split gain multipliers (length equal to number of `feature_groups`)

#### wide_bynode_histograms

default = `false`, type = bool

- build histograms only for the features sampled at each node, for data with far more features than rows (`p >> n`)
- used only with `feature_fraction_bynode < 0.5` and at least 1024 features; the model can differ from the default path in the last digits
- on by itself when `split_select_weights`, `always_split_variables`, `feature_groups` or `feature_group_weights` is set

#### cuda_compressed_sparse_columns

default = `false`, type = bool

- used only with `cuda` device type
- store sparse columns on the GPU as (row, value) pairs instead of one value per row, which saves GPU memory on very sparse data such as single-cell counts
- every read of such a column is a binary search, so training can be slower; the model is the same
- set it in the `Dataset` parameters

#### extra_trees

default = `false`, type = bool, aliases: `extra_tree`

- use extremely randomized trees
- if set to `true`, when evaluating node splits Falcata will check only one randomly-chosen threshold for each feature
- can be used to speed up training
- can be used to deal with over-fitting

#### extra_seed

default = `6`, type = int

- random seed for selecting thresholds when `extra_trees` is true

#### early_stopping_round

default = `0`, type = int, aliases: `early_stopping_rounds`, `early_stopping`, `n_iter_no_change`

- will stop training if one metric of one validation data doesn't improve in last `early_stopping_round` rounds
- `<= 0` means disable
- can be used to speed up training

#### early_stopping_min_delta

default = `0.0`, type = double, constraints: `early_stopping_min_delta >= 0.0`

- when early stopping is used (i.e. `early_stopping_round > 0`), require the early stopping metric to improve by at least this delta to be considered an improvement
- *New in version 4.4.0*

#### first_metric_only

default = `false`, type = bool

- Falcata allows you to provide multiple evaluation metrics. Set this to `true`, if you want to use only the first metric for early stopping

#### oob_early_stopping_window

default = `0`, type = int, constraints: `oob_early_stopping_window >= 0`

- stop on the rows that bagging leaves out, without a validation set: training of an output ends when the mean improvement of its last `oob_early_stopping_window` trees is no longer positive
- `0` (default) means disable. The improvement of a tree is the training loss before the tree minus the loss after it, both measured on the rows that tree did not train on (weighted by the sample weights)
- `multi_regression` and `multi_label` stop each target on its own: a stopped target gets one-leaf trees with value 0 from there on and costs no training time; training ends when every target has stopped
- the trees of the last window are kept, as in GRNBoost2; the usual settings there are `learning_rate=0.01`, a high `num_iterations` and a window of `25`
- needs `boosting=gbdt`, `data_sample_strategy=bagging`, `bagging_freq > 0` and a bagging fraction below `1.0` (with `pos_bagging_fraction` / `neg_bagging_fraction`: both), and one of the objectives `regression`, `regression_l1`, `huber`, `fair`, `poisson`, `quantile`, `mape`, `gamma`, `tweedie`, `negative_binomial`, `binary`, `cross_entropy`, `cross_entropy_lambda`, `multi_regression` or `multi_label`
- not supported with custom objectives, `tree_mode=vector_leaf`, `nesterov`, `model_shrink_rate > 0`, `row_mult` or `num_gpu > 1`
- can be combined with `early_stopping_round`: whichever fires first ends the training. The value is written to model files only when above `0`

#### max_delta_step

default = `-1.0`, type = double, aliases: `max_tree_output`, `max_leaf_output`

- used to limit the max output of tree leaves
- negative values select automatic stabilization: for non-quantized `binary`, `multiclass`, `multiclassova`, `fairgbm`, `ordinal_cdf` and `survival_cox` with GBDT (including GOSS) or DART, each constant-leaf tree's training step (excluding the initial class-prior offset) is limited to one unit of the sigmoid-scaled score (binary / OVA / fairgbm / ordinal_cdf) or raw score (softmax / Cox log-hazard)
- automatic stabilization prevents enormous Newton updates when classification or Cox Hessians approach zero; it is applied in both leaf outputs and split gains, on CPU and CUDA, except with `tree_mode=vector_leaf`, where it limits only the refitted leaf outputs (an explicit positive value also limits split search)
- `0` disables the constraint and restores the historical unbounded Newton update; use this explicitly to reproduce older classification benchmarks
- positive values specify a raw leaf-output limit, with final max output `learning_rate * max_delta_step`, and override automatic stabilization
- automatic stabilization leaves quantized training (but see `quant_mode`), regression, custom objectives, other objectives and random forests unconstrained
- with `linear_tree=true`, the limit applies to constant split outputs, the centered leaf intercept, and the feature-standardized linear slope norm; linear predictions at extreme out-of-distribution inputs are not hard-clipped
- **Note**: this changes non-quantized classification and `survival_cox` training defaults; large steps may be reduced and more iterations may be needed. It does not guarantee monotonically decreasing loss

#### lambda_l1

default = `0.0`, type = double, aliases: `reg_alpha`, `l1_regularization`, constraints: `lambda_l1 >= 0.0`

- L1 regularization

#### lambda_l2

default = `0.0`, type = double, aliases: `reg_lambda`, `lambda`, `l2_regularization`, constraints: `lambda_l2 >= 0.0`

- L2 regularization

#### linear_lambda

default = `0.0`, type = double, constraints: `linear_lambda >= 0.0`

- linear tree regularization, corresponds to the parameter `lambda` in Eq. 3 of [Gradient Boosting with Piece-Wise Linear Regression Trees](https://arxiv.org/abs/1802.05640)
- for non-constant-Hessian objectives (such as classification, `ordinal_cdf` and `survival_cox`), leaf linear systems also apply a weak scale-invariant unit-Hessian prior in standardized centered coordinates to prevent slope divergence when leaf Hessians collapse

#### linear_split_gain

default = `false`, type = bool

- used only when `linear_tree=true`
- if `true`, selects tree splits using split-time piecewise-linear residual gain of child ridge-regression models ([GBDT-PL](https://arxiv.org/abs/1802.05640)) instead of piecewise-constant split gain, targeting smooth continuous functions

#### linear_pl_max_features

default = `5`, type = int, constraints: `1 <= linear_pl_max_features <= 12`

- used only when `linear_split_gain=true`
- maximum number of distinct numerical features (path ancestors plus candidate split feature) included in the split-time linear basis when scoring candidate splits

#### min_gain_to_split

default = `0.0`, type = double, aliases: `min_split_gain`, constraints: `min_gain_to_split >= 0.0`

- the minimal gain to perform split
- can be used to speed up training

#### post_prune_gamma

default = `0.0`, type = double, aliases: `min_split_loss`, constraints: `post_prune_gamma >= 0.0`

- minimum split gain required to keep an internal node during bottom-up post-pruning (in Falcata's native `split_gain` units, matching XGBoost's `gamma` / `min_split_loss` 1:1)
- `0.0` disables post-pruning with zero overhead
- with `monotone_constraints`, only `monotone_constraints_method = basic` is supported

#### honest

default = `false`, type = bool

- if `true`, uses honest trees (Athey & Imbens 2016; TF-DF): partitions active training rows into a disjoint structure split (to choose tree splits) and estimation split (to re-estimate unbiased regularized leaf values)
- reduces leaf-value overfitting, improves probability calibration (Brier/ECE), and lowers prediction correlation with standard greedy trees in ensembles

#### honest_ratio_leaf_examples

default = `0.5`, type = double, constraints: `0.0 < honest_ratio_leaf_examples < 1.0`

- fraction of active training rows reserved for unbiased leaf-value estimation when `honest = true`; the remaining `1 - honest_ratio_leaf_examples` rows determine split structure

#### honest_fixed_separation

default = `false`, type = bool

- if `true`, reuses the same deterministic structure/estimation row partition across every tree when `honest = true`; if `false`, draws a fresh deterministic separation per tree

#### honest_seed

default = `23`, type = int

- random seed for honest tree structure/estimation row separation

#### rf_breiman_leaves

default = `true (for plain boosting=rf, objective=binary)`, type = bool

- if `true` with `boosting = rf` and `objective = binary`, replaces 1-step Newton RF leaf values with prior-smoothed Breiman empirical log-odds `log(p_hat / (1 - p_hat)) / sigmoid`
- enabled by default for plain `boosting = rf` with `objective = binary` and `data_sample_strategy = bagging` when `honest = false`, `linear_tree = false`, `monotone_constraints` is unset, focal/ASL/margin terms are unset, and leaf regularizers (`lambda_l1`, `lambda_l2`, `path_smooth`, positive `max_delta_step`) are unset; pass `rf_breiman_leaves = false` to use 1-step Newton leaves (or `rf_leaf_smoothing` to control Breiman leaf shrinkage)
- avoids both the `+-2` logit saturation of 1-step Newton binary RF leaves on balanced classes and severe probability saturation to `1.0` / `0.0` (which ties rows and loses ranking order) when classes are imbalanced

#### rf_leaf_smoothing

default = `1.0`, type = double, constraints: `rf_leaf_smoothing >= 0.0`

- prior-centered Beta smoothing pseudo-count used when `rf_breiman_leaves = true` (shrinks small leaves smoothly toward the training positive rate)

#### drop_rate

default = `0.1`, type = double, aliases: `rate_drop`, constraints: `0.0 <= drop_rate <= 1.0`

- used only in `dart`
- dropout rate: a fraction of previous trees to drop during the dropout

#### max_drop

default = `50`, type = int

- used only in `dart`
- max number of dropped trees during one boosting iteration
- `<=0` means no limit

#### skip_drop

default = `0.5`, type = double, constraints: `0.0 <= skip_drop <= 1.0`

- used only in `dart`
- probability of skipping the dropout procedure during a boosting iteration

#### xgboost_dart_mode

default = `false`, type = bool

- used only in `dart`
- set this to `true`, if you want to use XGBoost DART mode

#### uniform_drop

default = `false`, type = bool

- used only in `dart`
- set this to `true`, if you want to use uniform drop

#### drop_seed

default = `4`, type = int

- used only in `dart`
- random seed to choose dropping models

#### top_rate

default = `0.2`, type = double, constraints: `0.0 <= top_rate <= 1.0`

- used only in `goss`
- the retain ratio of large gradient data

#### other_rate

default = `0.1`, type = double, constraints: `0.0 <= other_rate <= 1.0`

- used only in `goss`
- the retain ratio of small gradient data

#### mvs_reg

default = `-1.0`, type = double, aliases: `mvs_regularization`

- regularization parameter `lambda` for `data_sample_strategy=mvs` in per-row sampling weight `sqrt(g^2 + lambda * h^2)` (with minimum probability floor `1e-4 * bagging_fraction`)
- negative values (default `-1.0`) auto-estimate `lambda = max(sum(g^2) / max(sum(h^2), 1e-12), 1e-6)` each iteration

#### langevin

default = `false`, type = bool

- enable Stochastic Gradient Langevin Boosting (SGLB), injecting calibrated zero-mean Gaussian noise `sqrt(2 / (learning_rate * diffusion_temperature)) * N(0, 1)` into per-row gradients each iteration (CPU and CUDA including `num_gpu > 1`, `boosting=gbdt` only)

#### diffusion_temperature

default = `10000.0`, type = double, constraints: `diffusion_temperature > 0.0`

- inverse diffusion temperature `T` for `langevin=true`; larger values inject less gradient noise

#### model_shrink_rate

default = `0.0`, type = double, constraints: `model_shrink_rate >= 0.0`

- per-iteration model shrinkage (weight decay) rate `gamma` for SGLB / regularized boosting; `0.0` disables shrinkage (CPU and CUDA including `num_gpu > 1`; incompatible with custom objectives, `init_model`, and `init_score`)

#### model_shrink_mode

default = `constant`, type = string, options: `constant`, `decreasing`

- schedule for `model_shrink_rate`: `constant` multiplies existing trees by `1 - learning_rate * model_shrink_rate` each round, `decreasing` uses `1 - model_shrink_rate / iter`

#### nesterov

default = `false`, type = bool, aliases: `nesterov_boosting`

- if `true`, enables Nesterov-accelerated gradient boosting (AGB; Biau et al. 2019 / Lu & Mazumder 2020) with exact lazy tree-weight materialization so inference uses a standard tree forest with zero overhead (opt-in; single-machine CPU or CUDA including `num_gpu > 1`, `boosting=gbdt` only)

#### nesterov_max_momentum

default = `0.5`, type = double, aliases: `nesterov_momentum`, constraints: `0.0 < nesterov_max_momentum < 1.0`

- maximum Nesterov momentum weight `beta` in `(0, 1)` used when `nesterov=true`

#### nesterov_schedule

default = `nesterov`, type = string, options: `nesterov`, `constant`

- momentum schedule for `nesterov=true`: `nesterov` uses `min(nesterov_max_momentum, (k - 1) / (k + 2))` since the last restart, `constant` uses `nesterov_max_momentum` after the first step

#### nesterov_restart

default = `true`, type = bool

- if `true`, enables O'Donoghue-Candes adaptive gradient restart for `nesterov=true`, resetting momentum whenever the combined step opposes the negative lookahead gradient

#### pgbm_leaf_variance

default = `false`, type = bool, aliases: `pgbm`

- compute and store PGBM (Sprangers et al., JMLR 2021) per-leaf delta-method gradient/Hessian variance during single-output GBDT training for probabilistic `(mean, variance)` prediction via `predict_pgbm()`

#### pgbm_tree_correlation

default = `0.03`, type = double, aliases: `tree_correlation`, constraints: `-1.0 <= pgbm_tree_correlation <= 0.5`

- default inter-tree correlation parameter `rho` in `[-1.0, 0.5]` used by PGBM leaf variance propagation when `predict_pgbm()` is called without an explicit `tree_correlation` override

#### min_data_per_group

default = `100`, type = int, constraints: `min_data_per_group > 0`

- used for the categorical features
- minimal number of data per categorical group

#### max_cat_threshold

default = `32`, type = int, constraints: `max_cat_threshold > 0`

- used for the categorical features
- limit number of split points considered for categorical features. See [the documentation on how Falcata finds optimal splits for categorical features](../guides/regularization-and-pruning.md#categorical-features) for more details
- can be used to speed up training

#### cat_l2

default = `10.0`, type = double, constraints: `cat_l2 >= 0.0`

- used for the categorical features
- L2 regularization in categorical split

#### cat_smooth

default = `10.0`, type = double, constraints: `cat_smooth >= 0.0`

- used for the categorical features
- this can reduce the effect of noises in categorical features, especially for categories with few data

#### max_cat_to_onehot

default = `4`, type = int, constraints: `max_cat_to_onehot > 0`

- used for the categorical features
- when number of categories of one feature smaller than or equal to `max_cat_to_onehot`, one-vs-other split algorithm will be used

#### cat_random_search

default = `0`, type = int, constraints: `cat_random_search >= 0`

- used for the categorical features
- number of random category subsets evaluated per categorical feature and node, replacing the sorted exact search (the `RANDOM` categorical algorithm of Yggdrasil Decision Forests, Breiman 2001)
- each subset draws its size uniformly from `[1, min(max_cat_threshold, (number of candidate categories + 1) / 2)]` and then draws that many categories without replacement; the subset with the best split gain wins, under the same `min_data_in_leaf` / `min_sum_hessian_in_leaf` / `min_data_per_group` / `max_cat_threshold` constraints as the exact search
- acts as a regularizer on high-cardinality categorical features
- `0` means use the exact sorted search
- has no effect on features split one-vs-other (`number of categories <= max_cat_to_onehot`)
- supported by `device_type = cpu` and `device_type = cuda`; the two devices draw their subsets in different orders, so their models differ (as they do under `extra_trees`). Multi-target vector leaves (`tree_mode=vector_leaf`) draw the same subsets on both

#### top_k

default = `20`, type = int, aliases: `topk`, constraints: `top_k > 0`

- used only in `voting` tree learner, refer to [Voting parallel](../guides/multi-gpu-and-distributed.md#distributed-learning)
- set this to larger value for more accurate result, but it will slow down the training speed

#### monotone_constraints

default = `None`, type = multi-int, aliases: `mc`, `monotone_constraint`, `monotonic_cst`

- used for constraints of monotonic features
- `1` means increasing, `-1` means decreasing, `0` means non-constraint
- you need to specify all features in order. For example, `mc=-1,0,1` means decreasing for the 1st feature, non-constraint for the 2nd feature and increasing for the 3rd feature
- with `tree_mode=vector_leaf` and several targets, a constraint holds for the raw score of every target, and only `monotone_constraints_method=basic` is supported

#### monotone_constraints_method

default = `basic`, type = enum, options: `basic`, `intermediate`, `advanced`, aliases: `monotone_constraining_method`, `mc_method`

- used only if `monotone_constraints` is set
- monotone constraints method
    - `basic`, the most basic monotone constraints method. It does not slow down the training speed at all, but over-constrains the predictions
    - `intermediate`, a [more advanced method](https://hal.science/hal-02862802/document), which may slow down the training speed very slightly. However, this method is much less constraining than the basic method and should significantly improve the results
    - `advanced`, an [even more advanced method](https://hal.science/hal-02862802/document), which may slow down the training speed. However, this method is even less constraining than the intermediate method and should again significantly improve the results
- all three methods are supported on the CPU and CUDA; vector leaves with several targets support only `basic`

#### monotone_penalty

default = `0.0`, type = double, aliases: `monotone_splits_penalty`, `ms_penalty`, `mc_penalty`, constraints: `monotone_penalty >= 0.0`

- used only if `monotone_constraints` is set
- [monotone penalty](https://hal.science/hal-02862802/document): a penalization parameter X forbids any monotone splits on the first X (rounded down) level(s) of the tree. The penalty applied to monotone splits on a given depth is a continuous, increasing function the penalization parameter
- if `0.0` (the default), no penalization is applied

#### feature_contri

default = `None`, type = multi-double, aliases: `feature_contrib`, `fc`, `fp`, `feature_penalty`

- used to control feature's split gain, will use `gain[i] = max(0, feature_contri[i]) * gain[i]` to replace the split gain of i-th feature
- you need to specify all features in order

#### forcedsplits_filename

default = `""`, type = string, aliases: `fs`, `forced_splits_filename`, `forced_splits_file`, `forced_splits`

- path to a `.json` file that specifies splits to force at the top of every decision tree before best-first learning commences
- `.json` file can be arbitrarily nested, and each split contains `feature`, `threshold` fields, as well as `left` and `right` fields representing subsplits
- categorical splits are forced in a one-hot fashion, with `left` representing the split containing the feature value and `right` representing other values
- **Note**: the forced split logic will be ignored, if the split makes gain worse
- see [this file](https://github.com/MechaFauna-ai/Falcata/blob/master/examples/binary_classification/forced_splits.json) as an example

#### refit_decay_rate

default = `0.9`, type = double, constraints: `0.0 <= refit_decay_rate <= 1.0`

- decay rate of `refit` task, will use `leaf_output = refit_decay_rate * old_leaf_output + (1.0 - refit_decay_rate) * new_leaf_output` to refit trees
- used only in `refit` task in CLI version or as argument in `refit` function in language-specific package

#### cegb_tradeoff

default = `1.0`, type = double, aliases: `penalties_coefficient`, constraints: `cegb_tradeoff >= 0.0`

- cost-effective gradient boosting multiplier for all penalties (CatBoost-compatible alias: `penalties_coefficient`)

#### cegb_penalty_split

default = `0.0`, type = double, constraints: `cegb_penalty_split >= 0.0`

- cost-effective gradient-boosting penalty for splitting a node

#### cegb_penalty_feature_lazy

default = `0,0,...,0`, type = multi-double, aliases: `per_object_feature_penalties`

- cost-effective gradient boosting penalty for using a feature (CatBoost-compatible alias: `per_object_feature_penalties`)
- applied per data point (supported on CPU and CUDA including `num_gpu > 1` for both leaf-wise and oblivious trees)

#### cegb_penalty_feature_coupled

default = `0,0,...,0`, type = multi-double, aliases: `first_feature_use_penalties`

- cost-effective gradient boosting penalty for using a feature (CatBoost-compatible alias: `first_feature_use_penalties`)
- applied once per forest (supported on CPU and CUDA for both leaf-wise and oblivious trees)

#### path_smooth

default = `0`, type = double, constraints: `path_smooth >=  0.0`

- controls smoothing applied to tree nodes
- helps prevent overfitting on leaves with few samples
- if `0.0` (the default), no smoothing is applied
- if `path_smooth > 0` then `min_data_in_leaf` must be at least `2`
- larger values give stronger regularization
    - the weight of each node is `w * (n / path_smooth) / (n / path_smooth + 1) + w_p / (n / path_smooth + 1)`, where `n` is the number of samples in the node, `w` is the optimal node weight to minimise the loss (approximately `-sum_gradients / sum_hessians`), and `w_p` is the weight of the parent node
    - note that the parent output `w_p` itself has smoothing applied, unless it is the root node, so that the smoothing effect accumulates with the tree depth

#### interaction_constraints

default = `""`, type = string

- controls which features can appear in the same branch
- by default interaction constraints are disabled, to enable them you can specify
    - for CLI, lists separated by commas, e.g. `[0,1,2],[2,3]`
    - for Python-package, list of lists, e.g. `[[0, 1, 2], [2, 3]]`
    - for R-package, list of character or numeric vectors, e.g. `list(c("var1", "var2", "var3"), c("var3", "var4"))` or `list(c(1L, 2L, 3L), c(3L, 4L))`. Numeric vectors should use 1-based indexing, where `1L` is the first feature, `2L` is the second feature, etc.
- any two features can only appear in the same branch only if there exists a constraint containing both features

#### verbosity

default = `1`, type = int, aliases: `verbose`

- controls the level of Falcata's verbosity
- `< 0`: Fatal, `= 0`: Error (Warning), `= 1`: Info, `> 1`: Debug

#### strict_params

default = `false`, type = bool, aliases: `strict_parameter_validation`

- if `true`, reject unknown parameter keys with a fatal error even when `verbosity` is `-1`
- instead of emitting a warning; suggests canonical keys for common mistakes (such as `tree_growth="oblivious"` for `oblivious_tree` or `grow_policy`)

#### input_model

default = `""`, type = string, aliases: `model_input`, `model_in`

- filename of input model
- for `prediction` task, this model will be applied to prediction data
- for `train` task, training will be continued from this model
- **Note**: can be used only in CLI version

#### output_model

default = `Falcata_model.txt`, type = string, aliases: `model_output`, `model_out`

- filename of output model in training
- **Note**: can be used only in CLI version

#### saved_feature_importance_type

default = `0`, type = int

- the feature importance type in the saved model file
- `0`: count-based feature importance (numbers of splits are counted); `1`: gain-based feature importance (values of gain are counted)
- **Note**: can be used only in CLI version

#### snapshot_freq

default = `-1`, type = int, aliases: `save_period`

- frequency of saving model file snapshot
- set this to positive value to enable this function. For example, the model file will be snapshotted at each iteration if `snapshot_freq=1`
- **Note**: can be used only in CLI version

#### use_quantized_grad

default = `false`, type = bool

- whether to use gradient quantization when training
- setting this, to `true` or `false`, chooses the mode: on `cuda`, `deterministic=true` then does not switch quantization on by itself
- an explicit `quant_mode` (other than `auto`) takes precedence; a warning is logged when the two contradict each other
- enabling this will discretize (quantize) the gradients and hessians into bins of `num_grad_quant_bins`
- with quantized training, most arithmetics in the training process will be integer operations
- gradient quantization can accelerate training, with little accuracy drop in most cases
- **Note**: supported on `cuda`, `metal`, and `cpu` device types
- *New in version 4.0.0*

#### quant_mode

default = `auto`, type = string

- quantization mode for gradients and hessians (Falcata)
- `auto`: resolves to `stochastic` if `use_quantized_grad=true`, otherwise `none`
- `none`: non-quantized gradients/hessians; on CUDA, histograms built by default with whichever construct is expected to be faster for the training's shape (`cuda_plan` key `nonquant_hist_cost`): float atomics (the summation order, and so the last bits of the model, can change from run to run) or deterministic fixed-point accumulation with fp64 storage; `deterministic=true` or the `cuda_plan` key `nonquant_deterministic:on` guarantee the deterministic constructs (fixed-point, or ordered fp64 kernels; see [performance](https://github.com/MechaFauna-ai/Falcata/blob/master/docs/performance.md) for precision bounds and fallbacks)
- `stochastic`: Falcata-native quantized training (same as `use_quantized_grad=true`): stochastic rounding into `quant_bins` bins; aggressive speed end of the trade-off
- `fixedpoint`: XGBoost-style deterministic fixed-point quantization with an outlier-robust, gap-gated gradient scale; near-lossless at the default 64 bins. On `objective=binary` (CPU and CUDA) when the rarer class has at most 10% of training rows with weight > 0, `fixedpoint` automatically disables `robust_scale`, raises auto `quant_bins` to `256` (still capped by the CUDA int32 histogram ceiling from 8,355,968 rows upward), and enables `quant_train_renew_leaf` unless those settings are given explicitly
- **Note**: `stochastic` and `fixedpoint` are supported on `cuda`, `metal`, and `cpu` device types (automatic rare-class override currently applies on `cuda` and `cpu`)
- on `cpu` and `cuda`, `fixedpoint` charges every split a safety term (an L2 ridge of a few quantization levels). Under very unequal class weights it can be more than any split gains. If a model with one output per row has no split yet and its next tree would not split either, the tree is grown without the term (at most three trees are tried that find no split either), and so is the rest of that model, with the automatic `max_delta_step` of non-quantized training unless `max_delta_step` is set (an info line says so). Such a model is about as good as a non-quantized one, not better
- the model file does not record that the term was left out: a loaded model starts with it, like other training state that is not saved, so continued training can add no tree (a warning says so). Rolling back to before the first tree grown without it switches it on again
- in batched ensemble training on `cuda` (`Ensemble`, batched `cv`), a `binary` member without a split is trained once more without the term, with the same rows, features and seeds; the other members are not touched. This is not done when mean early stopping is active, whose best round all members share. Multiclass training (also in ensembles) and ensemble members of other objectives keep the term. If it leaves such a multiclass model, a multiclass or `binary`/`cross_entropy` ensemble member without a split, a warning says so and `quant_mode=none` trains without it

#### num_grad_quant_bins

default = `0`, type = int, aliases: `quant_bins`, constraints: `num_grad_quant_bins >= 0`

- used only when quantized training is active (`quant_mode` = `stochastic` or `fixedpoint`)
- number of bins to quantization gradients and hessians
- with more bins, the quantized training will be closer to full precision training
- `0` means auto: `4` for `stochastic` (Falcata default), `64` for `fixedpoint` (`256` on `objective=binary` when the rarer class has at most 10% of training rows with weight > 0, capped by `floor(2^31 / rows) - 1` on CUDA from 8,355,968 rows upward)
- **Note**: supported on `cuda`, `metal`, and `cpu` device types
- *New in version 4.0.0*

#### quant_train_renew_leaf

default = `false`, type = bool

- used only if `use_quantized_grad=true`
- whether to renew the leaf values with original gradients when quantized training
- renewing is very helpful for good quantized training accuracy for ranking objectives, and is auto-enabled for `quant_mode=fixedpoint` on `objective=binary` when the rarer class has at most 10% of training rows with weight > 0 (an explicit `true` or `false` always wins)
- **Note**: supported on both `cuda` and `cpu` device types
- *New in version 4.0.0*

#### stochastic_rounding

default = `true`, type = bool

- used only if `use_quantized_grad=true`
- whether to use stochastic rounding in gradient quantization
- **Note**: supported on both `cuda` and `cpu` device types
- *New in version 4.0.0*

## IO Parameters

### Dataset Parameters

#### linear_tree

default = `false`, type = bool, aliases: `linear_trees`

- fit piecewise linear gradient boosting tree
- tree splits are chosen in the usual way unless `linear_split_gain=true`, and the model at each leaf is linear instead of constant
- the linear model at each leaf includes all the numerical features in that leaf's branch
- the first tree has constant leaf values when `linear_split_gain=false`; with `linear_split_gain=true` linear leaf models are fitted from tree 0 onward
- categorical features are used for splits as normal but are not used in the linear models
- missing values should not be encoded as `0`. Use `np.nan` for Python, `NA` for the CLI, and `NA`, `NA_real_`, or `NA_integer_` for R
- it is recommended to rescale data before training so that features have similar mean and standard deviation
- **Note**: works with `cpu`, `cuda` and `metal` device types and the `serial` tree learner, or with `tree_learner=feature` on `device_type=cuda` and `num_gpu>1`
- **Note**: the `regression_l1`, `quantile`, `mape` and `multi_quantile` objectives are not supported with linear tree boosting
- **Note**: setting `linear_tree=true` significantly increases the memory use of Falcata
- **Note**: if you specify `monotone_constraints`, constraints will be enforced when choosing the split points (when `linear_split_gain=false`), but not when fitting the linear models on leaves; `linear_split_gain=true` rejects `monotone_constraints`

#### max_bin

default = `255`, type = int, aliases: `max_bins`, constraints: `max_bin > 1`

- max number of bins that feature values will be bucketed in
- small number of bins may reduce training accuracy but may increase general power (deal with over-fitting)
- Falcata will auto compress memory according to `max_bin`. For example, Falcata will use `uint8_t` for feature value if `max_bin=255`

#### max_cat_bins

default = `0`, type = int, aliases: `cat_high_card_threshold`, constraints: `max_cat_bins >= 0`

- maximum total bins (including bin 0 for rare/missing values) for native categorical histograms (`0` disables the cap)
- caps native categorical features to the top `max_cat_bins - 1` most frequent categories plus bin 0 (subject to `min_data_in_bin` and the 99%% coverage rule), preserving Fisher categorical splits; sparse category IDs > 131072 fall back to numerical bins to bound split-bitset memory; values <= 255 keep 8-bit CUDA row storage and shared-memory histograms (values > 256 switch CUDA categorical split finding to the global-memory path); bin 0 routes right, so pair with `CatCTRPool` when rare tails carry signal

#### max_bin_by_feature

default = `None`, type = multi-int

- max number of bins for each feature
- if not specified, will use `max_bin` for all features

#### min_data_in_bin

default = `3`, type = int, constraints: `min_data_in_bin > 0`

- minimal number of data inside one bin
- use this to avoid one-data-one-bin (potential over-fitting)

#### tail_bin_fraction

default = `0.0`, type = double, constraints: `0.0 <= tail_bin_fraction <= 0.5`

- fraction of `max_bin` budget dedicated to finer quantization of the extreme lower and upper 2% tails of each numerical feature (split evenly between both tails while keeping total bins <= `max_bin`)
- `0.0` disables tail-aware binning and preserves standard equal-frequency binning

#### bin_construct_sample_cnt

default = `200000`, type = int, aliases: `subsample_for_bin`, constraints: `bin_construct_sample_cnt > 0`

- number of data that sampled to construct feature discrete bins
- setting this to larger value will give better training result, but may increase data loading time
- set this to larger value if data is very sparse
- **Note**: don't set this to small values, otherwise, you may encounter unexpected errors and poor accuracy

#### data_random_seed

default = `1`, type = int, aliases: `data_seed`

- random seed for sampling data to construct histogram bins

#### is_enable_sparse

default = `true`, type = bool, aliases: `is_sparse`, `enable_sparse`, `sparse`

- used to enable/disable sparse optimization
- **CUDA**: sparse features are not supported with `device_type=cuda`; this is forced to `false` there

#### enable_bundle

default = `true`, type = bool, aliases: `is_enable_bundle`, `bundle`

- set this to `false` to disable Exclusive Feature Bundling (EFB), which is described in [LightGBM: A Highly Efficient Gradient Boosting Decision Tree](https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html)
- **Note**: disabling this may cause the slow training speed for sparse datasets

#### use_missing

default = `true`, type = bool

- set this to `false` to disable the special handle of missing value

#### missing_value_policy

default = `default_direction`, type = string, options: `default_direction`, `local_imputation`, `random_local_imputation`

- policy for routing missing values at numerical splits (inspired by TF-DF `missing_value_policy`)
- `default_direction` learns the gradient-optimal direction (left or right) for missing values at each split
- `local_imputation` imputes missing values using the node's Hessian-weighted observed mean bin (deterministic, robust to missingness shift; equals row frequency for unweighted L2)
- `random_local_imputation` imputes missing values by sampling from the node's Hessian-weighted observed bin distribution (adds diversity across trees/ensembles)

#### missing_imputation_seed

default = `29`, type = int

- random seed used for `missing_value_policy = random_local_imputation`

#### zero_as_missing

default = `false`, type = bool

- set this to `true` to treat all zero as missing values (including the unshown values in LibSVM / sparse matrices)
- set this to `false` to use `na` for representing missing values
- **Note on sparse inputs (CSR/CSC, AnnData, dgCMatrix)**: with the default `zero_as_missing=false`, both explicitly stored zeros and structurally absent entries mean numeric zero (`0.0`), never missing values (unlike XGBoost, which treats absent entries as missing)

#### missing_sentinel

default = `""`, type = string

- raw feature value to treat as missing in dense matrix inputs, e.g. `missing_sentinel=-1`; the value is rewritten to NaN before bin boundaries are found and before rows are binned, exactly as if the caller had converted it to NaN in a float matrix
- for integer-coded matrices (`int8`/`int16`/`uint8`/`uint16`) and `float16` matrices, which either cannot represent NaN at all or should not pay a widening conversion just to mark missing values
- must be a nonzero finite number and requires `use_missing=true`; not supported together with `linear_tree` or for `float32`/`float64` inputs (convert the sentinel to NaN yourself there)
- honored only by the dense matrix construction paths (`Dataset` from a numpy array / array list / CUDA device matrix, i.e. `FLC_DatasetCreateFromMat[s]`, `FLC_DatasetCreateFromMat[s]Device` and the device dataset builder); every other input format raises an error when it is set
- prediction inputs are NOT rewritten: convert the sentinel to NaN in the raw features you predict on

#### feature_pre_filter

default = `true`, type = bool

- set this to `true` (the default) to tell Falcata to ignore the features that are unsplittable based on `min_data_in_leaf`
- as dataset object is initialized only once and cannot be changed after that, you may need to set this to `false` when searching parameters with `min_data_in_leaf`, otherwise features are filtered by `min_data_in_leaf` firstly if you don't reconstruct dataset object
- **Note**: setting this to `false` may slow down the training

#### pre_partition

default = `false`, type = bool, aliases: `is_pre_partition`

- used for distributed learning (excluding the `feature_parallel` mode)
- `true` if training data are pre-partitioned, and different machines use different partitions

#### two_round

default = `false`, type = bool, aliases: `two_round_loading`, `use_two_round_loading`

- set this to `true` if data file is too big to fit in memory
- by default, Falcata will map data file to memory and load features from memory. This will provide faster data loading speed, but may cause run out of memory error when the data file is very big
- **Note**: works only in case of loading data directly from text file

#### header

default = `false`, type = bool, aliases: `has_header`

- set this to `true` if input data has header
- **Note**: works only in case of loading data directly from text file

#### label_column

default = `""`, type = int or string, aliases: `label`

- used to specify the label column
- use number for index, e.g. `label=0` means column\_0 is the label
- add a prefix `name:` for column name, e.g. `label=name:is_click`
- if omitted, the first column in the training data is used as the label
- **Note**: works only in case of loading data directly from text file

#### weight_column

default = `""`, type = int or string, aliases: `weight`

- used to specify the weight column
- use number for index, e.g. `weight=0` means column\_0 is the weight
- add a prefix `name:` for column name, e.g. `weight=name:weight`
- **Note**: works only in case of loading data directly from text file
- **Note**: index starts from `0` and it doesn't count the label column when passing type is `int`, e.g. when label is column\_0, and weight is column\_1, the correct parameter is `weight=0`
- **Note**: weights should be non-negative

#### group_column

default = `""`, type = int or string, aliases: `group`, `group_id`, `query_column`, `query`, `query_id`

- used to specify the query/group id column
- use number for index, e.g. `query=0` means column\_0 is the query id
- add a prefix `name:` for column name, e.g. `query=name:query_id`
- **Note**: works only in case of loading data directly from text file
- **Note**: data should be grouped by query\_id, for more information, see [Query Data](#query-data)
- **Note**: index starts from `0` and it doesn't count the label column when passing type is `int`, e.g. when label is column\_0 and query\_id is column\_1, the correct parameter is `query=0`

#### ignore_column

default = `""`, type = multi-int or string, aliases: `ignore_feature`, `blacklist`

- used to specify some ignoring columns in training
- use number for index, e.g. `ignore_column=0,1,2` means column\_0, column\_1 and column\_2 will be ignored
- add a prefix `name:` for column name, e.g. `ignore_column=name:c1,c2,c3` means c1, c2 and c3 will be ignored
- **Note**: works only in case of loading data directly from text file
- **Note**: index starts from `0` and it doesn't count the label column when passing type is `int`
- **Note**: despite the fact that specified columns will be completely ignored during the training, they still should have a valid format allowing Falcata to load file successfully

#### categorical_feature

default = `""`, type = multi-int or string, aliases: `cat_feature`, `categorical_column`, `cat_column`, `categorical_features`

- used to specify categorical features
- use number for index, e.g. `categorical_feature=0,1,2` means column\_0, column\_1 and column\_2 are categorical features
- add a prefix `name:` for column name, e.g. `categorical_feature=name:c1,c2,c3` means c1, c2 and c3 are categorical features
- **Note**: all values will be cast to `int32` (integer codes will be extracted from pandas categoricals in the Python-package)
- **Note**: index starts from `0` and it doesn't count the label column when passing type is `int`
- **Note**: all values should be less than `Int32.MaxValue` (2147483647)
- **Note**: using large values could be memory consuming. Tree decision rule works best when categorical features are presented by consecutive integers starting from zero
- **Note**: all negative values will be treated as **missing values**
- **Note**: the output cannot be monotonically constrained with respect to a categorical feature
- **Note**: floating point numbers in categorical features will be rounded towards 0

#### forcedbins_filename

default = `""`, type = string

- path to a `.json` file that specifies bin upper bounds for some or all features
- `.json` file should contain an array of objects, each containing the word `feature` (integer feature index) and `bin_upper_bound` (array of thresholds for binning)
- see [this file](https://github.com/MechaFauna-ai/Falcata/blob/master/examples/regression/forced_bins.json) as an example

#### save_binary

default = `false`, type = bool, aliases: `is_save_binary`, `is_save_binary_file`

- if `true`, Falcata will save the dataset (including validation data) to a binary file. This speed ups the data loading for the next time
- **Note**: `init_score` is not saved in binary file
- **Note**: can be used only in CLI version; for language-specific packages you can use the correspondent function

#### precise_float_parser

default = `false`, type = bool

- use precise floating point number parsing for text parser (e.g. CSV, TSV, LibSVM input)
- **Note**: setting this to `true` may lead to much slower text parsing

#### parser_config_file

default = `""`, type = string

- path to a `.json` file that specifies customized parser initialized configuration
- *New in version 4.0.0*

### Predict Parameters

#### start_iteration_predict

default = `0`, type = int

- used only in `prediction` task
- used to specify from which iteration to start the prediction
- `<= 0` means from the first iteration

#### num_iteration_predict

default = `-1`, type = int

- used only in `prediction` task
- used to specify how many trained iterations will be used in prediction
- `<= 0` means no limit

#### predict_raw_score

default = `false`, type = bool, aliases: `is_predict_raw_score`, `predict_rawscore`, `raw_score`

- used only in `prediction` task
- set this to `true` to predict only the raw scores
- set this to `false` to predict transformed scores

#### predict_leaf_index

default = `false`, type = bool, aliases: `is_predict_leaf_index`, `leaf_index`

- used only in `prediction` task
- set this to `true` to predict with leaf index of all trees

#### predict_contrib

default = `false`, type = bool, aliases: `is_predict_contrib`, `contrib`

- used only in `prediction` task
- set this to `true` to estimate [SHAP values](https://arxiv.org/abs/1706.06060), which represent how each feature contributes to each prediction
- produces `#features + 1` values where the last value is the expected value of the model output over the training data
- **Note**: if you want to get more explanation for your model's predictions using SHAP values like SHAP interaction values, you can install [shap package](https://github.com/shap)
- **Note**: unlike the shap package, with `predict_contrib` we return a matrix with an extra column, where the last column is the expected value
- **Note**: this feature is not implemented for linear trees

#### predict_disable_shape_check

default = `false`, type = bool

- used only in `prediction` task
- control whether or not Falcata raises an error when you try to predict on data with a different number of features than the training data
- if `false` (the default), a fatal error will be raised if the number of features in the dataset you predict on differs from the number seen during training
- if `true`, Falcata will attempt to predict on whatever data you provide. This is dangerous because you might get incorrect predictions, but you could use it in situations where it is difficult or expensive to generate some features and you are very confident that they were never chosen for splits in the model
- **Note**: be very careful setting this parameter to `true`

#### pred_early_stop

default = `false`, type = bool

- used only in `prediction` task
- used only in `classification` and `ranking` applications
- used only for predicting normal or raw scores
- if `true`, will use early-stopping to speed up the prediction. May affect the accuracy
- **Note**: cannot be used with `rf` boosting type or custom objective function

#### pred_early_stop_freq

default = `10`, type = int

- used only in `prediction` task and if `pred_early_stop=true`
- the frequency of checking early-stopping prediction

#### pred_early_stop_margin

default = `10.0`, type = double

- used only in `prediction` task and if `pred_early_stop=true`
- the threshold of margin in early-stopping prediction

#### output_result

default = `Falcata_predict_result.txt`, type = string, aliases: `predict_result`, `prediction_result`, `predict_name`, `prediction_name`, `pred_name`, `name_pred`

- used only in `prediction` task
- filename of prediction result
- **Note**: can be used only in CLI version

### Convert Parameters

#### convert_model_language

default = `""`, type = string

- used only in `convert_model` task
- only `cpp` is supported yet; for conversion model to other languages consider using [m2cgen](https://github.com/BayesWitnesses/m2cgen) utility
- if `convert_model_language` is set and `task=train`, the model will be also converted
- **Note**: can be used only in CLI version

#### convert_model

default = `gbdt_prediction.cpp`, type = string, aliases: `convert_model_file`

- used only in `convert_model` task
- output filename of converted model
- **Note**: can be used only in CLI version

## Objective Parameters

#### objective_seed

default = `5`, type = int

- used only in `rank_xendcg` and `yetirank` objectives
- random seed for objectives, if random process is needed

#### num_class

default = `1`, type = int, aliases: `num_classes`, constraints: `num_class > 0`

- used only in `multi-class` classification application

#### is_unbalance

default = `false`, type = bool, aliases: `unbalance`, `unbalanced_sets`

- used only in `binary` and `multiclassova` applications
- set this to `true` if training data are unbalanced
- **Note**: while enabling this should increase the overall performance metric of your model, it will also result in poor estimates of the individual class probabilities
- **Note**: this parameter cannot be used at the same time with `scale_pos_weight`, choose only **one** of them

#### scale_pos_weight

default = `1.0`, type = double, constraints: `scale_pos_weight > 0.0`

- used only in `binary` and `multiclassova` applications
- weight of labels with positive class
- **Note**: while enabling this should increase the overall performance metric of your model, it will also result in poor estimates of the individual class probabilities
- **Note**: this parameter cannot be used at the same time with `is_unbalance`, choose only **one** of them

#### sigmoid

default = `1.0`, type = double, constraints: `sigmoid > 0.0`

- used only in `binary` and `multiclassova` classification and in `lambdarank` and `yetirank` applications
- parameter for the sigmoid function

#### focal_gamma

default = `0.0`, type = double, constraints: `focal_gamma >= 0.0`

- used only in `binary`, `focal`, and `multiclassova` applications
- focusing parameter gamma for Focal Loss (0.0 reduces to standard binary logloss; `objective=focal` / `binary_focal` / `focal_loss` defaults this to 2.0)

#### focal_alpha

default = `-1.0`, type = double, constraints: `focal_alpha < 1.0`

- used only in `binary`, `focal`, and `multiclassova` applications
- optional class-balancing factor alpha in (0, 1) for Focal Loss (positive weight alpha, negative weight 1 - alpha; negative disables)
- **Note**: this parameter cannot be used at the same time with `is_unbalance` or `scale_pos_weight`

#### asl_gamma_neg

default = `0.0`, type = double, constraints: `0.0 <= asl_gamma_neg <= 50.0`

- used only in `binary`, `focal`, and `multiclassova` applications
- Asymmetric Loss (ASL) negative-class focusing exponent gamma_neg in [0, 50] (0.0 uses `focal_gamma` for both classes; >0.0 suppresses easy majority negatives while preserving full unweighted positive gradients when `focal_gamma=0.0`)

#### binary_pos_margin

default = `0.0`, type = double, constraints: `0.0 <= binary_pos_margin <= 50.0`

- used only in `binary`, `focal`, and `multiclassova` applications
- LDAM positive-class margin shift delta_pos in [0, 50] (shifts the positive decision margin to `sigmoid * score - binary_pos_margin`, preserving strict convexity when `focal_gamma=0.0` and `asl_gamma_neg=0.0`)

#### fairness_constraint

default = `equalized_odds`, type = string, options: `equalized_odds`, `fpr_parity`, `fnr_parity`, `demographic_parity`

- used only in `fairgbm` binary fairness-constrained boosting
- group fairness constraint enforced via Proxy-Lagrangian dual ascent: `equalized_odds` (FPR + FNR parity), `fpr_parity` (alias `predictive_equality`), `fnr_parity` (alias `equal_opportunity`), or `demographic_parity` (alias `statistical_parity`)

#### fairness_multiplier_lr

default = `0.1`, type = double, aliases: `multiplier_learning_rate`, constraints: `fairness_multiplier_lr >= 0.0`

- used only in `fairgbm` application
- dual ascent learning rate for Proxy-Lagrangian group fairness multipliers

#### fairness_threshold

default = `0.5`, type = double, aliases: `fairness_decision_threshold`, constraints: `0.0 < fairness_threshold < 1.0`

- used in `fairgbm` application (hard dual mode) and fairness disparity metrics (`fpr_diff`, `fnr_diff`, `equalized_odds_diff`, `demographic_parity_diff`)
- classification probability threshold in `(0, 1)` used to evaluate positive predictions

#### fairness_slack

default = `0.0`, type = double, aliases: `fairness_tolerance`, constraints: `fairness_slack >= 0.0`

- used only in `fairgbm` application
- allowed group disparity tolerance slack before dual multipliers increase

#### fairness_multiplier_max

default = `100.0`, type = double, constraints: `fairness_multiplier_max > 0.0`

- used only in `fairgbm` application
- upper bound on each group Lagrange multiplier to keep primal Hessians well-conditioned

#### fairness_dual_mode

default = `hard`, type = string, options: `hard`, `soft`

- used only in `fairgbm` application
- how the dual player evaluates group rates: `hard` uses thresholded decisions `I[p >= fairness_threshold]` (Proxy-Lagrangian), while `soft` uses expected probabilities `p`

#### era_corr_eps

default = `1e-2`, type = double, constraints: `era_corr_eps > 0.0`

- used only in `era_corr` and `era_sharpe` applications
- variance-smoothing floor `eps` (supported range `[1e-12, 1e6]`) in `sqrt(var_e(score) + eps^2)` for per-era Pearson correlation gradients; from a zero start this also sets the output prediction scale (and gain-based thresholds such as `min_gain_to_split` scale with `eps^2`)

#### era_sharpe_eps

default = `1e-2`, type = double, constraints: `era_sharpe_eps > 0.0`

- used only in `era_sharpe` application
- variance-smoothing floor `eps` in `sqrt(var_e(r_e) + eps^2)` for the cross-era correlation Sharpe ratio

#### era_sharpe_min_weight

default = `0.1`, type = double, constraints: `era_sharpe_min_weight >= 0.0`

- used only in `era_sharpe` application
- minimum per-era weight floor applied to the Sharpe chain-rule weights before renormalizing to mean 1.0

#### feature_neutral_lambda

default = `0.0`, type = double, constraints: `feature_neutral_lambda >= 0.0`

- in-training feature-neutral boosting penalty strength `lambda` (>= 0); `0.0` disables neutralization
- adds a spectrally normalized quadratic exposure penalty over standardized numerical features to every boosting round (shrinking linear feature exposure by roughly `1 / (1 + lambda)` while preserving nonlinear interaction signal)

#### feature_neutral_per_era

default = `false`, type = bool

- used only when `feature_neutral_lambda > 0`
- if `true`, computes feature standardization and exposure neutralization independently within each `Dataset.era` stratum

#### feature_neutral_max_features

default = `0`, type = int, constraints: `feature_neutral_max_features >= 0`

- used only when `feature_neutral_lambda > 0`
- maximum number of non-constant numerical features included in the in-training neutralization basis (`0` uses all numerical features; positive values select a deterministic evenly-spaced subset)

#### boost_from_average

default = `true`, type = bool

- used only in `regression`, `binary`, `fairgbm`, `multiclassova` and `cross-entropy` applications
- adjusts initial score to the mean of labels for faster convergence

#### reg_sqrt

default = `false`, type = bool

- used only in `regression` application
- used to fit `sqrt(label)` instead of original values and prediction result will be also automatically converted to `prediction^2`
- might be useful in case of large-range labels

#### alpha

default = `0.9`, type = double, constraints: `alpha > 0.0`

- used only in `huber` and `quantile` `regression` applications
- parameter for [Huber loss](https://en.wikipedia.org/wiki/Huber_loss) and [Quantile regression](https://en.wikipedia.org/wiki/Quantile_regression)

#### quantile_alpha

default = `None`, type = multi-double, aliases: `quantile_alphas`

- used only in `multi_quantile` application and `multi_quantile` metric
- list of quantile levels in `(0, 1)` to fit jointly (at least 2 values, e.g. `0.1,0.5,0.9`)

#### quantile_non_crossing

default = `false`, type = bool

- used only in `multi_quantile` application
- if `true`, enforce non-crossing quantile predictions by sorting each row's quantile outputs in ascending order (requires ascending `quantile_alpha`)

#### ordinal_thresholds

default = `None`, type = multi-double

- used only in `ordinal_cdf` application
- strictly ascending label thresholds. Output `k` models `P(y >= t)` for a threshold `t > 0` and `P(y <= t)` for `t <= 0`
- if not specified, the thresholds are chosen from the training labels, see `ordinal_threshold_method`. The model stores them

#### ordinal_num_thresholds

default = `16`, type = int, constraints: `ordinal_num_thresholds >= 2`

- used only in `ordinal_cdf` application without `ordinal_thresholds`
- largest number of thresholds to choose

#### ordinal_threshold_method

default = `auto`, type = enum, options: `auto`, `quantile`, `tick`

- used only in `ordinal_cdf` application without `ordinal_thresholds`
- `tick`: one threshold midway between every two adjacent distinct labels
- `quantile`: thresholds at equal steps of the label weight on each side of zero, the innermost ones separating zero from the smallest non-zero labels
- `auto`: `tick` if that needs at most `ordinal_num_thresholds` thresholds, otherwise `quantile`

#### fair_c

default = `1.0`, type = double, constraints: `fair_c > 0.0`

- used only in `fair` `regression` application
- parameter for [Fair loss](https://www.kaggle.com/c/allstate-claims-severity/discussion/24520)

#### poisson_max_delta_step

default = `0.7`, type = double, constraints: `poisson_max_delta_step > 0.0`

- used only in `poisson` `regression` application
- parameter for [Poisson regression](https://en.wikipedia.org/wiki/Poisson_regression) to safeguard optimization

#### tweedie_variance_power

default = `1.5`, type = double, constraints: `1.0 <= tweedie_variance_power < 2.0`

- used only in `tweedie` `regression` application
- used to control the variance of the tweedie distribution
- set this closer to `2` to shift towards a **Gamma** distribution
- set this closer to `1` to shift towards a **Poisson** distribution

#### negbin_dispersion

default = `1.0`, type = double, aliases: `negbin_theta`, `negbin_size`, `nb_dispersion`, constraints: `negbin_dispersion > 0.0`

- used only in `negative_binomial` application and `negbin` / `negbin_deviance` metrics
- size / shape parameter `r > 0` of the Negative Binomial distribution (`Var(Y) = mu + mu^2 / r`; larger values approach Poisson)

#### negbin_estimate_dispersion

default = `false`, type = bool, aliases: `estimate_negbin_dispersion`, `auto_negbin_dispersion`

- used only in `negative_binomial` application
- if `true`, initialize `negbin_dispersion` by method of moments and refine it via profile MLE during training

#### aft_loss_distribution

default = `normal`, type = string, options: `normal`, `logistic`, `extreme`

- used only in `survival_aft` application
- probability distribution for Accelerated Failure Time survival loss: `normal`, `logistic`, or `extreme`

#### aft_loss_distribution_scale

default = `1.0`, type = double, constraints: `aft_loss_distribution_scale > 0.0`

- used only in `survival_aft` application
- scale parameter `sigma` of the AFT error distribution

#### dist_family

default = `normal`, type = string, options: `normal`, `student_t`, `laplace`, `lognormal`, `gamma`, `negbin`, aliases: `distribution`, `dist_type`

- used only in `distributional` application and `dist_nll` / `dist_crps` metrics
- parametric probability distribution family: `normal` (`[loc, scale]`), `student_t` (`[loc, scale, df]` with `df > 2`), `laplace` (`[loc, scale]`), `lognormal` (`[loc, scale]` of `log(y)`), `gamma` (`[mean, shape]`), or `negbin` (`[mean, dispersion]`)

#### dist_scoring_rule

default = `nll`, type = string, options: `nll`, `crps`, aliases: `scoring_rule`

- used only in `distributional` application
- proper scoring rule to minimize: `nll` (negative log-likelihood, all families) or `crps` (closed-form Continuous Ranked Probability Score, supported for `normal` and `laplace`)

#### dist_natural_gradient

default = `true`, type = bool, aliases: `natural_gradient`

- used only in `distributional` application
- if `true`, use Fisher-information natural-gradient Hessians (NGBoost style); if `false`, use observed second-derivative Hessians with positive floor (XGBoostLSS style)

#### lambdarank_truncation_level

default = `30`, type = int, constraints: `lambdarank_truncation_level > 0`

- used only in `lambdarank` application
- controls the number of top-results to focus on during training, refer to "truncation level" in the Sec. 3 of [LambdaMART paper](https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/)
- this parameter is closely related to the desirable cutoff `k` in the metric **NDCG@k** that we aim at optimizing the ranker for. The optimal setting for this parameter is likely to be slightly higher than `k` (e.g., `k + 3`) to include more pairs of documents to train on, but perhaps not too high to avoid deviating too much from the desired target metric **NDCG@k**

#### lambdarank_norm

default = `true`, type = bool

- used only in `lambdarank` application
- set this to `true` to normalize the lambdas for different queries, and improve the performance for unbalanced data
- set this to `false` to enforce the original lambdarank algorithm

#### label_gain

default = `0,1,3,7,15,31,63,...,2^30-1`, type = multi-double

- used only in `lambdarank` application
- relevant gain for labels. For example, the gain of label `2` is `3` in case of default label gains
- separate by `,`

#### lambdarank_position_bias_regularization

default = `0.0`, type = double, constraints: `lambdarank_position_bias_regularization >= 0.0`

- used only in `lambdarank` application when positional information is provided and position bias is modeled
- larger values reduce the inferred position bias factors
- *New in version 4.1.0*

#### query_softmax_beta

default = `1.0`, type = double, constraints: `query_softmax_beta > 0.0`

- used only in `query_softmax` application
- inverse-temperature scale beta applied to query scores inside the listwise softmax

#### yetirank_permutations

default = `10`, type = int, constraints: `yetirank_permutations > 0`

- used only in `yetirank` application
- number of stochastic score-perturbed permutations averaged per query at each boosting round

#### yetirank_decay

default = `0.85`, type = double, constraints: `0.0 < yetirank_decay <= 1.0`

- used only in `yetirank` application
- geometric rank-position decay factor in `(0, 1]` applied to adjacent pairs `(r, r + 1)` as `yetirank_decay^r`

## Metric Parameters

#### metric

default = `""`, type = multi-enum, aliases: `metrics`, `metric_types`

- metric(s) to be evaluated on the evaluation set(s)
    - `""` (empty string or not specified) means that metric corresponding to specified `objective` will be used (this is possible only for pre-defined objective functions, otherwise no evaluation metric will be added)
    - `"None"` (string, **not** a `None` value) means that no metric will be registered, aliases: `na`, `null`, `custom`
    - `l1`, absolute loss, aliases: `mean_absolute_error`, `mae`, `regression_l1`
    - `l2`, square loss, aliases: `mean_squared_error`, `mse`, `regression_l2`, `regression`
    - `rmse`, root square loss, aliases: `root_mean_squared_error`, `l2_root`
    - `quantile`, [Quantile regression](https://en.wikipedia.org/wiki/Quantile_regression)
    - `multi_quantile`, mean pinball loss across all `quantile_alpha` levels on raw (pre-rearrangement) quantile scores for `multi_quantile` regression (aliases: `multiquantile`, `quantile_multi`, `multi_pinball`)
    - `ordinal_cdf`, mean binary log loss across all thresholds of `ordinal_cdf` regression (aliases: `ordinal`, `ordinal_regression`)
    - `ordinal_rmse`, root square loss of the expected value of `ordinal_cdf` regression
    - `mape`, [MAPE loss](https://en.wikipedia.org/wiki/Mean_absolute_percentage_error), aliases: `mean_absolute_percentage_error`
    - `huber`, [Huber loss](https://en.wikipedia.org/wiki/Huber_loss)
    - `fair`, [Fair loss](https://www.kaggle.com/c/allstate-claims-severity/discussion/24520)
    - `poisson`, negative log-likelihood for [Poisson regression](https://en.wikipedia.org/wiki/Poisson_regression)
    - `poisson_deviance`, mean residual deviance for Poisson regression (aliases: `poisson-deviance`, `mean_poisson_deviance`)
    - `gamma`, negative log-likelihood for **Gamma** regression
    - `gamma_deviance`, residual deviance for **Gamma** regression
    - `mean_gamma_deviance`, mean residual deviance for **Gamma** regression
    - `tweedie`, negative log-likelihood for **Tweedie** regression
    - `tweedie_deviance`, mean residual deviance for **Tweedie** regression (aliases: `tweedie-deviance`, `mean_tweedie_deviance`)
    - `negbin`, negative log-likelihood for **Negative Binomial** regression (aliases: `negative_binomial`, `nb`, `negbin_nll`, `negative_binomial_nll`)
    - `negbin_deviance`, mean residual deviance for **Negative Binomial** regression (aliases: `negative_binomial_deviance`, `nb_deviance`, `mean_negbin_deviance`)
    - `aft_nll`, negative log-likelihood for **survival_aft** regression (aliases: `aft-nloglik`, `aft_nloglik`)
    - `cox_nll`, Breslow negative partial log-likelihood for **survival_cox** (aliases: `cox-nloglik`, `cox_nloglik`)
    - `c_index`, Harrell's concordance index for survival models (aliases: `concordance_index`, `harrell_c`)
    - `rmse_with_uncertainty`, Gaussian negative log-likelihood for `rmse_with_uncertainty` regression (aliases: `rmsewithuncertainty`, `gaussian_nll`)
    - `dist_nll`, negative log-likelihood for `distributional` regression (aliases: `distributional`, `dist`, `ngboost`, `lss`)
    - `dist_crps`, closed-form Continuous Ranked Probability Score for `distributional` regression with `normal` or `laplace` family (alias: `crps`)
    - `pearson`, weighted Pearson correlation between predictions and labels over all rows pooled (higher is better; aliases: `pearsonr`, `pearson_corr`). `0` for constant predictions. Only for single-output objectives, and not with `num_machines > 1`
    - `era_corr`, mean per-era Pearson correlation across `Dataset.era` strata (higher is better, alias: `era_correlation`)
    - `era_sharpe`, per-era Pearson correlation Sharpe ratio `mean(r_e) / std(r_e)` across `Dataset.era` strata (higher is better); with several targets (`multi_regression`, `era_corr` or `era_sharpe` with `num_class > 1`) `era_corr` and `era_sharpe` are the mean over the targets
    - `ndcg`, [NDCG](https://en.wikipedia.org/wiki/Discounted_cumulative_gain#Normalized_DCG), aliases: `lambdarank`, `rank_xendcg`, `xendcg`, `xe_ndcg`, `xe_ndcg_mart`, `xendcg_mart`, `query_softmax`, `querysmax`, `query_smax`, `listnet`, `yetirank`, `yeti_rank`
    - `map`, [MAP](https://makarandtapaswi.wordpress.com/2012/07/02/intuition-behind-average-precision-and-map/), aliases: `mean_average_precision`
    - `auc`, [AUC](https://en.wikipedia.org/wiki/Receiver_operating_characteristic#Area_under_the_curve)
    - `average_precision`, [average precision score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html)
    - `r2`, [R-squared](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.r2_score.html)
    - `binary_logloss`, [log loss](https://en.wikipedia.org/wiki/Cross_entropy), aliases: `binary`, `fairgbm`, `fair_binary`
    - `binary_error`, for one sample: `0` for correct classification, `1` for error classification
    - `fpr_diff`, max-minus-min group False Positive Rate disparity across `Dataset.constraint_group` at `fairness_threshold` (aliases: `fpr_parity`, `predictive_equality`)
    - `fnr_diff`, max-minus-min group False Negative Rate disparity across `Dataset.constraint_group` at `fairness_threshold` (aliases: `fnr_parity`, `equal_opportunity`)
    - `equalized_odds_diff`, `max(fpr_diff, fnr_diff)` across `Dataset.constraint_group` at `fairness_threshold` (alias: `equalized_odds`)
    - `demographic_parity_diff`, max-minus-min group Positive Prediction Rate disparity across `Dataset.constraint_group` at `fairness_threshold` (aliases: `demographic_parity`, `statistical_parity`)
    - `auc_mu`, [AUC-mu](https://proceedings.mlr.press/v97/kleiman19a.html)
    - `multi_logloss`, log loss for multi-class classification, aliases: `multiclass`, `softmax`, `multiclassova`, `multiclass_ova`, `ova`, `ovr`
    - `multi_binary_logloss`, mean binary log loss across all `[num_data, num_class]` targets for `multi_label` classification, aliases: `multi_label`, `multilabel`, `multi_binary`, `binary_multi`, `multilabel_logloss`
    - `multi_error`, error rate for multi-class classification
    - `cross_entropy`, cross-entropy (with optional linear weights), aliases: `xentropy`
    - `cross_entropy_lambda`, "intensity-weighted" cross-entropy, aliases: `xentlambda`
    - `kullback_leibler`, [Kullback-Leibler divergence](https://en.wikipedia.org/wiki/Kullback%E2%80%93Leibler_divergence), aliases: `kldiv`
- support multiple metrics, separated by `,`

#### metric_freq

default = `1`, type = int, aliases: `output_freq`, constraints: `metric_freq > 0`

- frequency for metric output
- **Note**: can be used only in CLI version

#### is_provide_training_metric

default = `false`, type = bool, aliases: `training_metric`, `is_training_metric`, `train_metric`

- set this to `true` to output metric result over training dataset
- **Note**: can be used only in CLI version

#### eval_at

default = `1,2,3,4,5`, type = multi-int, aliases: `ndcg_eval_at`, `ndcg_at`, `map_eval_at`, `map_at`

- used only with `ndcg` and `map` metrics
- [NDCG](https://en.wikipedia.org/wiki/Discounted_cumulative_gain#Normalized_DCG) and [MAP](https://makarandtapaswi.wordpress.com/2012/07/02/intuition-behind-average-precision-and-map/) evaluation positions, separated by `,`

#### multi_error_top_k

default = `1`, type = int, constraints: `multi_error_top_k > 0`

- used only with `multi_error` metric
- threshold for top-k multi-error metric
- the error on each sample is `0` if the true class is among the top `multi_error_top_k` predictions, and `1` otherwise
    - more precisely, the error on a sample is `0` if there are at least `num_classes - multi_error_top_k` predictions strictly less than the prediction on the true class
- when `multi_error_top_k=1` this is equivalent to the usual multi-error metric

#### auc_mu_weights

default = `None`, type = multi-double

- used only with `auc_mu` metric
- list representing flattened matrix (in row-major order) giving loss weights for classification errors
- list should have `n * n` elements, where `n` is the number of classes
- the matrix co-ordinate `[i, j]` should correspond to the `i * n + j`-th element of the list
- if not specified, will use equal weights for all classes

## Network Parameters

#### num_machines

default = `1`, type = int, aliases: `num_machine`, constraints: `num_machines > 0`

- the number of machines for distributed learning application
- this parameter is needed to be set in both **socket** and **MPI** versions

#### local_listen_port

default = `12400 (random for Dask-package)`, type = int, aliases: `local_port`, `port`, constraints: `local_listen_port > 0`

- TCP listen port for local machines
- **Note**: don't forget to allow this port in firewall settings before training

#### time_out

default = `120`, type = int, constraints: `time_out > 0`

- socket time-out in minutes

#### machine_list_filename

default = `""`, type = string, aliases: `machine_list_file`, `machine_list`, `mlist`

- path of file that lists machines for this distributed learning application
- each line contains one IP and one port for one machine. The format is `ip port` (space as a separator)
- **Note**: can be used only in CLI version

#### machines

default = `""`, type = string, aliases: `workers`, `nodes`

- list of machines in the following format: `ip1:port1,ip2:port2`

## GPU Parameters

#### gpu_platform_id

default = `-1`, type = int

- OpenCL platform ID of the removed legacy OpenCL backend (`device_type=gpu`)
- **Note**: has no effect; it is still accepted so that LightGBM parameter files and models that set it keep loading

#### gpu_device_id

default = `-1`, type = int

- CUDA device ID
- `-1` means the default device
- in multi-GPU case (`num_gpu>1`) means ID of the master GPU

#### gpu_device_id_list

default = `""`, type = string

- list of CUDA device IDs
- **Note**: can be used only in CUDA implementation (`device_type="cuda"`) and when `num_gpu>1`
- if empty, the devices with the smallest IDs will be used

#### gpu_use_dp

default = `false`, type = bool

- set this to `true` to force double-precision histograms with `device_type=cuda`, even if `cuda_precision=fp32`
- **Note**: otherwise histogram/gain precision is controlled by `cuda_precision`

#### num_gpu

default = `1`, type = int, constraints: `num_gpu > 0`

- number of GPUs used for training on this node (must be `>= 1`)
- **Note**: `num_gpu>1` is supported on **Linux only** in single-machine CUDA builds (`device_type="cuda"`; Windows CUDA builds are single-GPU only because NCCL has no official Windows distribution, macOS uses single-GPU Apple Silicon Metal, multi-machine CUDA distributed training is not supported, and `num_threads` must be unset or `>= num_gpu`)
- **Note**: with `device_type="cuda"`, `num_gpu>1` has near-complete single-GPU CUDA feature parity across both row-partitioned data-parallel NCCL (`tree_learner="serial"`) and single-node feature-parallel (`tree_learner="feature"`): `boosting=gbdt`, `rf` (including `rf_breiman_leaves=true` and CLI continuation), and `dart`; all sampling strategies (Philox row bagging, balanced bagging, `bagging_by_query=true` when each row-partitioned rank has at least one nonempty query, `goss`, `mvs`, `row_mult`); quantized and non-quantized gradients everywhere single-GPU supports quantization (hybrid level flow and classic leaf-wise per-split flow, `feature_fraction_bynode`, `forcedsplits_filename`, CEGB including `cegb_penalty_feature_lazy`); all tree structures (`tree_growth="oblivious"`, `split_axis="sparse_oblique"`, `linear_tree=true` / `linear_split_gain=true`, `honest=true`, `tree_mode="vector_leaf"` with SketchBoost); all built-in CUDA objectives (including `regression_l1`, `quantile`, `mape`, `multi_quantile`, `survival_cox`, `distributional`, `fairgbm`, `era_corr`, `era_sharpe`), custom `fobj`, `langevin`, `model_shrink_rate`, `nesterov`, `trees_per_gradient > 1`, `pgbm_leaf_variance=true`, `era_split_mode`, `feature_neutral_lambda`, and rotating `feature_views`. Exceptions requiring `num_gpu=1`: `oob_early_stopping_window > 0`, missing (NaN) labels in `multi_regression` / `multi_label` / `multi_quantile`, custom per-node feature controls (`split_select_weights`, `always_split_variables`, `feature_groups`, `feature_group_weights`), multi-target `tree_mode="vector_leaf"` with `boosting=rf` or `dart`, `tree_mode="vector_leaf"` with `tree_growth="oblivious"` or `era_split_mode`, and `era_corr` / `era_sharpe` with `num_class > 1`
- **Note**: `num_gpu>1` loads `libnccl.so.2` at runtime; install it with the `multigpu` extra (`pip install "falcata[multigpu]"`, which pins `nvidia-nccl-cu12`), or an NCCL 2.x wheel that installs into `nvidia/nccl/lib` (e.g. `nvidia-nccl-cu13`), or a system `libnccl.so.2` on the loader path; both wheels verified on the CUDA 13 wheel
- **Note**: for supported `boosting=gbdt`, `rf`, and `dart` configurations, if `libnccl.so.2` is not found, training logs a warning and continues on one GPU; it does not stop
- **Note**: in row-partitioned data-parallel training (`tree_learner="serial"`), ranks exchange histograms via NCCL (ReduceScatter plus split AllGather when eligible, falling back to AllReduce) using NCCL's default transport unless you explicitly export `NCCL_P2P_DISABLE=1`; in single-node feature-parallel training (`tree_learner="feature"`), each GPU holds all rows for its feature stripe and merges split winners on the host. Multi-GPU scaling is strongest on very large datasets (e.g., 50M–200M rows) or batched multi-model ensembles/CV; on small datasets or very fast single-GPU workloads, collective launch overhead dominates
- **Note**: with quantized gradients (`quant_mode="fixedpoint"`) and constant-Hessian objectives (e.g., L2 regression), `num_gpu>1` matched `num_gpu=1` closely or bit-for-bit on measured runs because integer histogram sums are order-invariant; per-chunk root-sum FP64 reduction, `quant_train_renew_leaf=true` (supported under multi-GPU via cross-rank leaf-stat all-reduce), and non-quantized floating-point reductions can differ slightly across rank counts due to cross-rank summation order (see `deterministic`)

#### cuda_precision

default = `fp64`, type = string

- floating-point precision of CUDA histogram accumulation and split-gain math (Falcata)
- `fp64`: double-precision accumulation (bit-stable reference)
- `fp32`: single-precision split-gain math. During non-quantized training on supported dense numeric data, the float-atomic construct also uses single-precision histogram storage and atomics. The `nonquant_hist_cost` planner rule counts that smaller histogram layout when selecting the construct. The fixed-point construct uses fp64 histograms and fp32 gain math. Multi-target vector leaves (`tree_mode=vector_leaf`) keep double-precision gain math; with missing labels, `missing_value_policy`, `monotone_constraints`, `era_split_mode` or several GPUs they also keep double-precision histograms, with a warning; and `tree_growth=oblivious` ignores `fp32` with a warning
- **Note**: can be used only in CUDA implementation (`device_type="cuda"`)

#### cuda_plan

default = `auto`, type = string

- CUDA execution-plan override string (Falcata)
- `auto` resolves every shape-conditional kernel choice from the data/params via the built-in planner; the resolved plan is logged at startup
- experts can pin individual decisions with comma-separated `key:on|off` overrides after `auto`, e.g. `auto,device_tree:off,row_batch:off`
- nearly all plan decisions preserve the trained model bit for bit. `robust_scale` changes the model when it fires for `quant_mode=fixedpoint` on extreme label imbalance; on `objective=binary` when the rarer class has at most 10% of training rows with weight > 0 it is automatically turned off unless set explicitly (`robust_scale:on` or `robust_scale:off`). For non-quantized training, `nonquant_deterministic:on` requests deterministic histograms. With determinism off, `nonquant_hist_cost` chooses between float atomics and fixed point based on tree work and histogram footprint. Set `nonquant_hist_cost:off` with determinism off to use float atomics. The two constructs can give different model bits.
- **Note**: can be used only in CUDA implementation (`device_type="cuda"`)

<!-- end params list -->

## Query Data

For learning-to-rank objectives (`lambdarank`, `rank_xendcg`), Falcata requires query/group boundaries describing how many consecutive rows belong to each query.

- In **Python**, pass `group=` (an array of query sizes summing to `num_data`) to `falcata.Dataset(..., group=groups)` or `FalcataRanker.fit(X, y, group=groups)`.
- In the **CLI**, provide a companion file named `<data_file>.query` containing one integer (query size) per line, matching the row order of `<data_file>`.
