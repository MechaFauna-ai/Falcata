# Changelog

A short summary of each Falcata release. The full notes, including which models
change, upgrade notes and measurements, are on the
[releases page](https://github.com/MechaFauna-ai/Falcata/releases). Dates are
the dates each version was published on [PyPI](https://pypi.org/project/falcata/#history).

## [1.5.1] - not released

- **Models change:** plain binary random forests (`boosting=rf`, `objective=binary`, `data_sample_strategy=bagging`,
  without `honest`, `linear_tree`, `monotone_constraints`, focal/ASL/margin terms, or explicit leaf regularizers
  `lambda_l1`/`lambda_l2`/`path_smooth`/positive `max_delta_step`) now enable `rf_breiman_leaves=true` by default
  (#1594). Previously, 1-step Newton leaves scaled as `(q - p) / (p (1 - p))`, saturating probabilities to `1.0` / `0.0`
  on rare classes and losing their ranking order (PR-AUC). Pass `rf_breiman_leaves=false` to keep 1-step Newton leaves;
  existing saved models and pickles keep their original leaf type across `refit` / `refit_many` / CLI continuation.
  CUDA and Metal wide learners (`wide_bynode_histograms` and custom per-node sampling) now support `rf_breiman_leaves`
  natively on device.
- Fixed: rebuilding a Python `Dataset` with `free_raw_data=False` keeps the labels it was built with even if the caller
  edits the original array. Only 1.5.0 was affected (#1612).
- Fixed: multiclass `Ensemble` on CUDA applied only half of `trees_per_gradient` above 1: members had the lower
  learning rate but took new gradients in every round. A member now shares gradients between rounds as it does alone,
  so such ensembles give different models. Only 1.5.0 was affected (#1606).
- Fixed: `Booster.update(train_set=...)` and `Booster.add_valid(...)` with data built without `reference=` could crash
  (a numeric column in one dataset and categorical in the other) or take data that uses other columns; both now refuse
  such data with "different bin mappers". On CPU, data it rightly takes whose columns have another most frequent bin could
  overflow memory or silently train a different model. On the card, data built without `reference=` can be refused even
  if its bins are the same, because the order of the feature groups depends on the number of rows. 1.4.0 took such data
  on the card and trained a different model without a message.
- Fixed: after `Booster.update(train_set=...)`, `tree_learner=data` and `tree_learner=voting` kept buffers and feature
  metadata of the old data, which could overflow memory or train a wrong model.
- Fixed: after training data is released, `reset_parameter` keeps the model's other settings. Copies and saved
  models retain their objective and boosting type, and refitting a binary forest keeps its leaf type (#1609, #1610).
- Fixed: Python `Dataset.get_label()` and `Dataset.label` reflect replacements made with `set_field("label", ...)`.
  Python copies the labels from the native dataset on first access (#1583). Editing the array returned by
  `get_label()` leaves the dataset's labels unchanged, even on a rebuild. In 1.4.0 a rebuild used those edits.
  Use `set_label()` to replace the labels.
- Changed: a rebuilt subset keeps its own labels even if its parent received new labels through `set_label` (#1612).
- Changed: rebuilding a Python `Dataset` that was read from a text file with another `label_column` raises an error and
  asks for a new `Dataset`. Before, the old labels stayed and the original label column became a feature (#1619).
- Fixed: Python accepts a single-column PyArrow table or Polars frame as a label.
- CUDA `Ensemble` on one card now refuses a member whose `gpu_device_id` or `gpu_device_id_list` names another card
  than the ensemble's. A conflicting `gpu_device_id` put that member's learner on another card than the data; a list
  alone never moved a learner and is refused as a contradiction.
- Added: distributed training (several machines, with Dask, the C API or the command line) logs one warning when the
  machines' samples of a feature differ strongly, as with rows sorted or grouped by a feature. It names the features
  and asks for shuffled rows: the bins of a feature come from the rows of one machine only, so sorted data can cost
  much accuracy (RMSE 0.52 instead of 0.13 in a test, GitHub issue 1441). Bins and models do not change. The check
  runs once per dataset. In socket tests on a loaded machine, the time spent in it was 0.6 to 44 ms (median time of its
  computation plus median time of its exchange): 0.2% to 1.3% of the construction of the dataset with 2 machines, and
  0.4% to 11.5% with 3 machines, the most with 20,000 rows per machine.
- Changed: building from source with CUDA 13.0 is refused, and CUDA 13.1 and 13.2 give a warning that they are untested
  (#1584).

## [1.5.0] - 2027-01-01

- Added: native **Apple Silicon Metal GPU backend** (`device_type="metal"` / `device="metal"`, M1–M5+ UMA) enabled by
  default on macOS `arm64` with AppleClang (`USE_METAL=ON`), covering training, batched ensembles/CV, standalone
  estimators, Metal TreeSHAP, and zero-copy `MTLBuffer` inference (#837, #1354, #1358, #1368, #1374, #1376).
- Added: **single-node multi-GPU scaling (Linux only)** across 2–8 NVIDIA GPUs (`num_gpu > 1`, row-split NCCL
  or feature-split) with near-complete single-GPU CUDA feature parity (#1076, #1156, #1167, #1172, #1180, #1195; see
  `MULTI_GPU.md` for the remaining single-GPU-only exceptions; Windows CUDA builds remain single-GPU for single-booster
  training).
- Added: new modules for many outputs and bioinformatics on CPU, CUDA, and Apple Silicon Metal (`fit_many`,
  `falcata.grn`, `falcata.select`, `falcata.irf`, `falcata.impute`, `falcata.multilabel`), readers for PLINK and
  packed-bit files, ultra-wide $p \gg n$ training, `objective=negative_binomial`, `objective=ordinal_cdf`,
  `feature_fraction_bylevel`, `gbm_step`, `strict_params`, and `get_version_info()`. Retained `FitManyModelSet` objects
  and fitted estimators serialize cleanly via `pickle` and `copy.deepcopy` (`FLFM v1`, #1492, #1516).
- Added: `Dataset` and `predict` take AnnData objects and SciPy's sparse arrays directly in Python, and the R package takes
  `SummarizedExperiment`. On CUDA, `cuda_compressed_sparse_columns=true` keeps sparse columns compressed on the GPU; it is
  off by default (#1112).
- Added: `falcata.xgbtrain` and `falcata.use_in_scDblFinder()` in the R package run scDblFinder on Falcata (#1114).
- Added: `RandomSurvivalForest` has the split rules `cindex` and `maxstat` and feature blocks as in blockForest, on CPU and
  CUDA, and there are `uno_concordance_index` and Breslow survival curves for boosted Cox models (#1113).
- Added: `Ensemble` trains ranking objectives on the CPU, and `predict_many` works without a GPU (#1242).
- Added: batched `cv` and `Ensemble` on CUDA spread folds and members over several GPUs with `num_gpu > 1` (#1085).
- Added: the CUDA predictor takes models with sparse oblique splits (#1258), and the standalone functions that fit ensemble
  weights and group-balanced blends can run on CUDA (#1481).
- Added: `l2_eval_mode="nested"` of `DiverseEnsemble` decides whether to keep the residual stacker
  (`meta_learner="gbdt_residual"` or `"auto"`) on folds that its first level has not seen. The default is still `"fast"`
  (#1144).
- Added: portable ARM64 source builds include code for Jetson Thor (`sm_110`) if the compiler supports it (#1189, #1212). On
  integrated GPUs that can read ordinary host memory, such as Thor, dense data is binned in place (#1187), and GPU memory
  limits follow the free memory of the machine (#1236). CPU histograms on ARM64 use NEON (#1193, #1231).
- Faster: default (non-quantized) CUDA training on dense matrices with many zeros uses dense rows up to an average bin
  sparsity of 65% (25% before) if they fit in a quarter of the GPU memory, and validation matrices with sparse columns are
  binned on the GPU too. On 2.4 million rows with 366 features, a round took 4.1 ms instead of 7.1 ms (#1161).
- Faster: CPU prediction with `compress("auto")` models on float64 input, NumPy's default, was 4.7 times as fast as before in
  a test with 1,000 trees. Predictions are unchanged (#1223).
- Fixed (**models change**): with missing values, `monotone_constraints_method=intermediate` and `advanced` could break a
  constraint on the CPU. In a test, 40 of 80 models of 1.4.0 did, and none do now (#1526).
- Fixed: training in a forked process (the default start method of `multiprocessing` on Linux up to Python 3.13) hung if the
  parent had trained with several threads before and GNU OpenMP is used, as in the Linux wheels (#1541).
- Fixed: continuing `gbdt` or `dart` training from a random forest (`init_model`) added up the forest's trees instead of
  averaging them: with labels around 50, a model predicted 611 on average. `task=refit` of a random forest on the
  command line treated it as a boosted model (#1482).
- Fixed: trainings in several threads of one process shared `num_threads`, which could crash with different values (#1539),
  the label gains of ranking objectives and NDCG (#1242), and `cuda_precision` (#1540). Each now has its own. Concurrent
  CUDA trainings could also stop with stream capture errors (#1542).
- Changed: `linear_tree=true` with several machines is an error. Each machine trained alone on its own rows before, in some
  cases without a warning (#1504).
- Fixed: `refit` of models trained with `bagging_by_query=true` and active bagging (`bagging_fraction < 1` and
  `bagging_freq > 0`) failed or used the gradients of a part of the rows (#1498).
- Fixed: a text model cut off in its header loaded as a model without trees; it is now an error (#1541).
- Fixed: `Dataset` takes a list of arrays of type float16, int8, uint8, int16 or uint16 (#1225).
- Fixed: running out of memory in an aligned allocation on the CPU raises an error instead of crashing (#1297).
- Changed: training on several GPUs without a depth limit now grows a whole level of the tree at a time, as one GPU
  already does, with the same trees as before. On 2 L40S GPUs, 100 trees on 3 million rows take 0.56 s instead of
  3.87 s, and on 21 million rows 2.6 s instead of 29 s. One GPU is still faster than two up to a few million rows.
  With `extra_trees` the trees change. With `tree_learner=feature` and `quant_mode=none` the last bits can now change
  from run to run; `deterministic=true` prevents it.
- Fixed: CUDA training kept a histogram per leaf in host memory that nothing read, which took gigabytes on data with
  many features and leaves. They are no longer allocated.
- Fixed: with monotone constraints and `monotone_constraints_method=intermediate` or `advanced`, a small
  `histogram_pool_size` could give models that break the constraints. The limit is now ignored there, with a warning.
  The same could happen on wide data with `split_select_weights`, `always_split_variables`, `feature_groups` or
  `feature_group_weights`; these now use the `basic` method, as `feature_fraction_bynode` does.
- Fixed: `poisson`, `gamma`, `tweedie` and `negative_binomial` refused to train with "sum of labels is zero" when the
  rows of one GPU or one machine had only zero labels, for example with sorted labels, and `cross_entropy` did the
  same for zero weights.
- **Models change:** `objective=negative_binomial` with `negbin_estimate_dispersion=true` on several GPUs or machines:
  each of them estimated the dispersion from its own rows and trained on a different loss, with predictions up to
  34% away from one GPU's in a test on 8,000 rows. The estimate now uses all rows. The saved model and the metrics on
  several GPUs also use the refined dispersion instead of the first estimate, and `boosting=dart` on several GPUs
  refines it at all.
- **Models change:** `poisson`, `gamma`, `tweedie` and `negative_binomial` with an `offset` or `exposure` on several
  machines started from the average of the machines' own starting scores instead of the score of all rows.
- **Models change:** when two leaves have exactly the same gain, leaf-wise growth on CUDA splits the one with the lower
  index first, as the CPU does. It could take the other one, which changes the tree if `num_leaves` is reached first.
- **Models change:** with row weights or a non-constant Hessian (binary, multiclass, ranking), the number of rows in each child
  of a candidate split is an estimate from the Hessians. `min_data_in_leaf` is compared with it. The estimate is now rounded
  once instead of once per bin, on all devices (#1557). With uneven weights this avoids the smallest leaves: in a test with
  Poisson(1) weights and `min_data_in_leaf=20`, the smallest leaf had 9 rows instead of 1. It is still an estimate, so leaves
  can have fewer rows than `min_data_in_leaf`.
- Fixed: CUDA training with more than 4,096 leaves could stop with "a device level left the gated regime", depending on
  the data, and with 65,536 leaves or more it stopped with "invalid argument".
- Added: `CatCTRPool.transform` and `FeaturePool.transform` accept `device="cuda"`
  (`device_mode=1` of `FLC_CatCTRTransformEx` and `FLC_FeaturePoolTransformEx`) (#1544).
- Fixed: `linear_tree=true` could diverge and emit extreme or non-finite predictions on `survival_cox` at default settings and on small-Hessian objectives (`binary`, `cross_entropy`, `ordinal_cdf`) with bagging, GOSS, quantized gradients, or missing values. Leaf linear solves for non-fixed-Hessian objectives now use a scale-invariant centered Schur-complement unit-Hessian prior, complete-row `min_sum_hessian_in_leaf` fallback, and `max_delta_step` intercept/slope-norm damping across CPU, CUDA, and Metal, and `survival_cox` now participates in automatic `max_delta_step` stabilization (#1489, #1490).
- Fixed: `boosting=rf` on several GPUs kept growing trees for the old labels after `Dataset.set_label` during training.
- Fixed: `boosting=rf` with `row_mult` gave rows outside the previous bag the gradient of another row after `Dataset.set_label` during training, on all devices.
- Changed: `linear_tree=true` with `objective=quantile`, `mape` or `multi_quantile` is now an error, as with
  `regression_l1`. Linear leaves did not use the leaf outputs these objectives renew, so the models predicted
  clearly worse without saying so (#1555). `refit` of linear trees with these objectives is refused too, also
  after continued training; existing models still load and predict.
- Fixed: `linear_tree=true` could diverge with row weights or other varying Hessians, mostly with quantized gradients: a
  leaf can hold fewer rows than `min_data_in_leaf`, because the split search only estimates the counts. A leaf with fewer
  complete rows than that now keeps its constant output, on the CPU, CUDA and Metal (#1548).
- Fixed: `refit` of `linear_tree=true` models started from zero instead of the average of the labels, so that a refit on
  the training data moved the predictions far away, and applied the learning rate twice to leaves without a linear model
  when the data has missing values. Merged models with linear trees are fixed too.
- Fixed: `refit` with an `init_score` ignored the learning rate in the first tree; `refit` on data without a usable
  feature started from the average for models trained with `boost_from_average=false`; and `refit` of merged models used
  the average and the last learning rate of `boosting=dart` members instead of their own start.
- Fixed: `refit` gave NaN when all weights are 0; it ignored that training starts from the average on top of an
  `exposure`; and it did not set a first tree without splits to the average with `boost_from_average=false`.
- Fixed: CUDA learner, trainer, objective, and container destructors
  (`CUDAHistogramConstructor`, `CUDABestSplitFinder`, `CUDADataPartition`,
  `PrefillMetaBatch`, `CUDAMulticlassTrainer`, `CUDAEnsembleTrainer`,
  `CUDAColumnData::ScoreNodeStaging`, `CUDASurvivalCoxLoss`,
  `CUDADenseBinnerCtx`, `CUDATree`, `CUDASplitInfo`, `CUDAVector`,
  `CUDALazyVector`, and `CHAllocator`) could throw via `gpuAssert` /
  `CUDASUCCESS_OR_FATAL` during stack unwinding after a CUDA error such as
  out-of-memory, aborting the process with `std::terminate()`. Destructor
  cleanup is now no-throw (and quarantines pinned buffers whose async drain
  failed), and stream/event creation in `CUDAHistogramConstructor`,
  `CUDABestSplitFinder`, `CUDADataPartition`, `PrefillMetaBatch`, `CUDATree`,
  and `CUDADenseBinnerCtx` assigns member handles only after `cudaSuccess`
  (#1513).
- Fixed: `gbm_step` returned the worst number of trees for metrics where a
  higher value is better, such as `auc`. It now follows the direction of the
  metric; results for losses do not change. `FalcataIsolationForest.fit` now
  warns that it ignores `sample_weight`, like `IsolationForest` (#1522).
- Fixed: text models of LightGBM 2.1, which have no `end of trees` line, load again.
- Fixed: `read_plink_bed` and `read_plink_pgen` dropped the last part of a file prefix
  with a dot, so `study.v1` loaded the files of `study` (#1537). `read_plink_pgen`
  named every variant `0` with a `.bim` file, and refused files whose first family ID
  starts with `FID` or `IID` or whose first chromosome starts with `CHROM`.
- Fixed: `to_treelite()`, `export_treelite_json()` and `export_pmml()` refused models with a split that only separates
  missing values ("cannot serialize non-finite floating-point value"), which is common for data with NaN. For
  Treelite such a threshold is the largest double, so only an input of `+inf` can go another way there.
- Fixed: PMML files of models with an embedded `FeaturePool` treated a missing interaction feature as a very large
  value, and ONNX files sent an input of `+inf` left at splits with a very large finite threshold.
- Fixed: `compress("born-again")` returned a tree with wrong predictions without a word when it reached `max_leaves`
  (1,000,000 by default). It now warns, and `compress("auto")` falls back to another method.
- Fixed: models with sparse oblique splits saved as text now load exactly; weights could be off by the last bit. Binary
  `.falb` files were always exact.
- Fixed: `Falcata/c_api_compat.h` (the old `LGBM_*` names) did not link from C code built without optimization.
- Fixed: labels of rows with `weight == 0` could still affect `regression_l1`,
  `quantile`, `mape`, and distributed/honest `multi_quantile` initial scores
  and renewed leaf outputs on CPU, CUDA, multi-GPU NCCL, and Metal. Weighted
  percentile calculations and honest-tree estimation bucketing now exclude
  non-positive weight rows before sorting and interpolation (#1495).
- Fixed: `DiverseEnsemble` with `multiclassova` families (or mixed multiclass
  families where only `multiclassova` members receive weight) scored and selected
  weights for a softmax, while the merged booster kept `objective=multiclassova`
  and predicted independent per-class sigmoids (rows did not sum to 1 and held-out
  log loss diverged from `selection_.oof_metric`). The merged booster now uses
  `objective=multiclass` (softmax) matching the selector, and mixed `multiclass` /
  `multiclassova` / forest blends merge natively via
  `FLC_EnsembleMergeBoostersWithClassInterceptsEx2` /
  `merge_boosters(..., softmax_output=True)` (#1462).
- Changed: `DiverseEnsemble.predict`, `transform_features` and `shap_explanation` put the columns of a DataFrame in
  training order. Before, trees read them by
  position and RFF and neural members by name, so reordered columns gave wrong predictions without an error.
- Added: `DiverseEnsemble.expand_datetimes(X)`. The `Booster` of `to_booster()` expects date columns that
  `parse_datetimes` found replaced by their numeric features; `to_booster()` now warns about it.
- Fixed: `CatCTRPool.save` and `to_string` lost the pandas categories, so a loaded pool could encode data with another
  category list wrongly. `FeaturePool.save` now takes date categories.
- Fixed: `fit_many(tasks="binary")`, `MultiOutputFalcataClassifier`, `FalcataClassifierChain` and
  `IterativeRandomForest` accepted binary labels other than 0 and 1 and predicted one class for every row. They are now
  an error.
- **Models change:** oblivious trees on the CPU with weights or a non-constant Hessian (binary, multiclass, ranking) use
  exact row counts, so `min_data_in_leaf` holds for every leaf that has rows (#1435).
  The rows are counted only for the features that can still win a level, which keeps training close to the 1.4.0 speed,
  except with `path_smooth > 0`, where every feature is still counted (#1520).
- Changed: multiclass training on CUDA grows up to 16 class trees at the same time, now also with default settings and
  with bagging. It is faster, with the same models, but
  uses 2 to 6 times the GPU memory if that is free. `cuda_plan="auto,multiclass_concurrent:off"` turns it off (#1087).
- Changed: NaN labels are an error for single-target objectives. They were trained as 0 (#1347).
- **Models change:** GOSS (#1145), `pos_bagging_fraction`/`neg_bagging_fraction` and `bagging_by_query` (#1159) draw their rows
  on the GPU with `device_type=cuda`, so other rows are drawn. If a falling learning rate brings training
  back into the full-data phase of GOSS, all rows are used now, also on the CPU.
- Fixed: on CUDA, forced splits with `feature_fraction < 1` were skipped or wrong (#1167), `quant_mode=fixedpoint` ignored
  `feature_fraction` together with `interaction_constraints` (#1084), and `rank_xendcg` ignored row weights (#920).
- Fixed: on the CPU, `cegb_penalty_feature_coupled` could miss the best split, and
  `cegb_penalty_feature_lazy` charged the wrong rows with bagging or GOSS (#1011).
- Fixed: advanced monotone constraints on the CPU, and forced splits that violate a constraint, which are now dropped (#1260).
- Fixed: early stopping on `metric=r2` in Python used the wrong direction (#1082), and `cv` and `Dataset.subset` dropped
  ranking positions (#920).
- Fixed: `rollback_one_iter` with `boosting=dart` did not restore the earlier model (#1436).
- **Refitted probabilities change:** `refit` of an ordinary binary random forest starts from the positive rate in the
  refit data when `boost_from_average=true`. In 1.4.0 it started from 50%, so the difference can be large for rare
  classes (#1406). Loading a saved model without refitting it gives the same probabilities.
- Fixed: `refit` replaced the leaves of `rf_breiman_leaves` forests by ordinary leaves (#1435). `refit` of a boosted model
  whose first tree holds no average (for example trained on exactly 50% positives) can change too (#1468).
- Fixed: `refit` of a `linear_tree` model on data in which a feature of the model is constant could leave coefficients on
  the wrong features in leaves with few rows. Predictions were wrong and changed after saving and loading. 1.4.0 has the
  same defect.
- Changed: `random_local_imputation` can choose other splits on data with NaN, on CPU and CUDA (#1460).
- Changed: text models with `split_axis=sparse_oblique` do not load in Falcata 1.4.0 (#1213).
- Changed: stock LightGBM now refuses text models of multiclass random forests. It loaded them and predicted wrong
  probabilities. Falcata 1.4.0 refuses the new text too, but still reads `.falb` files; 1.5.0 still
  reads the old text (#1575).
- **Models change:** `boosting=dart` no longer drops the starting score together with the first tree, which gave poor models
  for labels far from 0 (#1574).
- Fixed: `refit` with `quantile`, `mape` and `regression_l1` renews the leaf values as training does (#1574).
- Fixed: binary Dataset files keep every target of a 2-D label, and `DiverseEnsemble.fit` takes sparse data with missing
  values (#1574).
- Fixed: `sklearn.base.clone` works with the forest, imputation, multi-label, EBM, causal and categorical-set estimators
  (#1574).
- Changed: `DiverseEnsemble(device_type=)` is unset by default: the GPU if there is one, otherwise the CPU (#1214).
- Fixed: labels of rows masked out with `set_row_mult` (`row_mult == 0`) could
  still affect `is_unbalance` class weights (binary and one-vs-all), Nesterov
  adaptive gradient restarts, divergence gradient-norm checks, stochastic
  quantization imbalance detection, and absent-class constant trees in random
  forests on CPU and CUDA. Masked rows are now excluded from those calculations.
- Fixed: with `monotone_constraints_method=intermediate` or `advanced` and missing
  values, `init_model`, `reset_parameter` (such as a learning-rate schedule) and
  `refit` stopped with "Existing tree violates monotone_constraints" although the
  constraints had not changed. Only changed or added constraints are now checked
  against the existing trees; if a continued or refitted model breaks an unchanged
  one, a warning says so. Only development versions after 1.4.0 were affected.
- Fixed: on CUDA with `boosting=rf`, updating `Dataset` labels or weights mid-training
  reused stale `forest_count_hist` gradient codes from the old labels, producing wrong
  trees. The count-histogram cache is now invalidated whenever training fields or RF
  gradients are recomputed.
- Fixed: an ensemble fit on the CPU kept every member's histograms at the same
  time and could need tens of GiB (`DiverseEnsemble` on 12,000 rows: over
  48 GiB). The members now share one set of buffers, one per histogram slot,
  each as large as the widest member using it needs (a wide member with few
  leaves beside a narrow one with many can need more than either alone). Models
  are unchanged.
- Fixed: identical `FeaturePool` fits on CUDA could store different pools. The
  scores of multiclass interactions with folds (or with more than 32 classes) and
  the group-by statistics were summed in varying order, so one of two equal
  operators, for example `a / (|b| + eps)` and `a / (b + eps)` with positive `b`,
  was chosen at random, and predictions for new rows with negative `b` could differ
  widely. Fits are now byte-identical from run to run. On every device, scores that
  agree to about 1e-12 now count as equal and go to the first candidate. New pools
  can store another of two equal operators or group-by columns, and CUDA group-by
  statistics can change in the last digits. Saved pools and models are unaffected.
- Fixed: CPU training on 2-bit packed columns with fewer than 4 used bins, such as genotypes without missing values,
  accessed memory past the end of the histogram. Models do not change. Only development versions after 1.4.0 were affected.
- Fixed: with `device_type=cuda` and `deterministic=true`, an explicit
  `use_quantized_grad=false` was ignored and the model was trained with
  `quant_mode=fixedpoint`. It now trains without quantization, on the deterministic
  histograms. Models change for runs on CUDA that set `deterministic=true` and
  `use_quantized_grad=false` and leave `quant_mode` unset or `auto`; leave
  `use_quantized_grad` unset too to keep the fixed-point model. This includes
  `DiverseEnsemble`, which then also leaves oblivious members (including
  `oblivious_sparse_pruned`) out of its automatic catalogue on CUDA, while Metal
  keeps oblivious members when `missing_value_policy` is default. An oblivious tree
  that you ask for yourself on CUDA now stops such a run with an error. Resetting
  `use_quantized_grad` to the opposite value via `reset_parameter` now raises an
  error on CPU and CUDA instead of being ignored, LightGBM model files without
  `quant_mode` no longer expose their default `use_quantized_grad=0` in
  `Booster.params`, and a warning is logged when `use_quantized_grad` contradicts
  `quant_mode`, which still wins.
- **Models change:** on single-machine `objective=binary` when both classes
  are present and the rarer class has at most 10% of training rows with
  weight > 0 (counted once per dataset across all rows, not per bag),
  `quant_mode=fixedpoint` now automatically turns `robust_scale` off, raises
  auto `quant_bins` from `64` to `256` (capped on CUDA by
  `floor(2^31 / rows) - 1` from `8,355,968` rows upward; CPU stays at `256`),
  and enables `quant_train_renew_leaf`, on both CPU and CUDA. Previously the
  outlier cut clipped rare-class gradients and produced models worse than
  predicting the base rate (on releases up to 1.4.0 this affected CUDA only;
  CPU quantized training joins in 1.5.0). Explicit `robust_scale`,
  `quant_bins`, or `quant_train_renew_leaf` values always win (including across
  partial `reset_parameter` schedules). Exclusions: one-class data, balanced
  binary (`> 10%`), multiclass, regression, ranking, `quant_mode=stochastic`,
  and distributed training (`num_machines > 1` or multi-GPU NCCL, which logs a
  message when a local shard is rare). Saved model parameters record the
  configured values (e.g. `num_grad_quant_bins: 64`,
  `quant_train_renew_leaf: 0`), not the auto-resolved effective values;
  predictions use the saved leaves. Leaf renewal is skipped under
  intermediate/advanced/oblivious monotone constraints or monotone constraints
  with `post_prune_gamma > 0` (retaining strictly monotone quantized leaves).
  Known limits: weights that vary per row within a class are not covered by
  row counts, and very unequal class weights with similar row counts can still
  produce an empty model.
- Fixed: `quant_mode=fixedpoint` (also chosen by `deterministic=true` on CUDA) could
  return a binary model without a single split under very unequal class weights
  (`scale_pos_weight`, `is_unbalance`), on CPU and CUDA. Such a model is now grown
  without the mode's per-split safety term and with the automatic `max_delta_step`
  of non-quantized training; it is about as good as a non-quantized model, not
  better. This also applies to random forests (without the step limit), DART and
  rotating feature views. What changes: models with one output per row (binary,
  `cross_entropy`, `poisson` and others) that had no split, and random forests whose
  first tree had none while a later tree did (they can now be grown without the term
  from the first tree on). With a constant label and `boost_from_average=false`, such a
  model returned the exact average before; it can now split and predict less exactly, as
  non-quantized training can.
  A `binary` member of batched ensemble training on CUDA (`Ensemble`, batched `cv`)
  without a split is trained once more without the term, with the same rows,
  features and seeds, except when mean early stopping is active.
  Not repaired: multiclass, alone or in an ensemble, `cross_entropy` ensemble members
  and binary ones when mean early stopping is active: a warning names the cause and
  `quant_mode=none`. A model whose first three trees find no split
  without the term either is not tried again (a random forest warns once). A model
  loaded from a file starts with the term.
- Soft labels for binary classification: `soft_labels=True` in `FalcataClassifier`,
  `DiverseEnsemble` and `ModelSpec` trains `cross_entropy` on labels in `[0, 1]`.
  `Ensemble` and the batched ensemble C API now accept `objective="cross_entropy"`.
  `objective="binary"` trains as before, without using such labels as probabilities,
  but now warns when labels lie strictly between 0 and 1.
- `feature_fraction_bylevel` (alias `colsample_bylevel`) samples features once per
  tree depth on CPU, CUDA, and Apple Silicon Metal. The samples nest as in XGBoost:
  by tree, by level, by node. The default of 1.0 leaves the trees of a model
  unchanged.
- Fixed: `Ensemble` on CUDA with `trees_per_gradient` above 1 and a constant Hessian (for example unweighted
  `regression`) could now and then give a member wrong trees on a busy card, also in 1.4.0. The first tree could read
  the Hessians before they were written.
- Fixed: `Ensemble` on CUDA with `time_limit` returned NaN for all out-of-fold rows of a fold when one of its members
  had not started yet, although others had trained. The rows are now those of the fold's last member with trees.
- Fixed: two identical CUDA ensemble fits could give different models. The
  validation loss was summed in varying order, so an unchanged model could count
  as improved and restart the early-stopping patience. Folds with rounds that
  find no split can now stop earlier than in 1.4.0.
- Fixed: CUDA ensemble fits with non-integer row weights could differ in the last
  bits of the initial score, the multiclass class weights and Breiman forest leaves.
  Weighted ensemble fits can change in the last digits, and so can Breiman forest
  leaves with unit weights when the class weight factors are fractional.
- Fixed: weighted initial scores (`boost_from_average=true`) now use an exact,
  order-independent sum across batched CUDA ensembles, standalone CUDA and CPU
  `regression`, `binary`, `cross_entropy`, `multi_regression`, and `multi_label`
  objectives (including folds), so batched ensembles match `falcata.train` to the
  last bit. Weighted initial scores can change in the last digits.
- Fixed: batched CUDA ensembles and `DiverseEnsemble` rounded the L2 gradients of
  weighted rows differently from `falcata.train` and the CPU, so near-equal splits
  could be chosen differently. Weighted L2 ensembles on CUDA can change; others do not.
- Fixed: CUDA `quant_mode=fixedpoint` training of a multiclass model with an empty
  class carried one class's rounding residuals into another class's trees. Such
  models can change; data with rows in every class is not affected.
- Fixed: CUDA quantized training (`quant_mode="fixedpoint"` or `"stochastic"`)
  overstated split gains below many-vs-many categorical splits because the stored
  child leaf gain kept `cat_l2` (and kept monotone clamping on categorical splits,
  or used the categorical baseline for smoothed numerical children), causing
  premature splits and divergence from the CPU. Quantized CUDA models with
  categorical features (including `cat_l2 > 0` or monotone constraints) or
  `path_smooth > 0` can change.
- Fixed: `refit` and `refit_many` of merged random forests (`merge_boosters`,
  `DiverseEnsemble.to_booster()`) divided the predictions by the number of rounds
  again, for example 0.594 instead of 5.941. This includes forests merged with other
  families, if a forest came first. Refit of merged forests now equals merging the
  refitted forests. Also in 1.4.0; predictions of merged models were correct (#1463).
- Fixed: `refit` of merged boosted models saved by 1.4.0 was poor if the labels have a
  large mean, for example RMSE 0.47 before and 2.5 after refit at mean 50, and NaN for
  Poisson with large counts. The loss now stays close to that of the merged model.
- Fixed: `refit` and `refit_many` on the CPU ignored the score of trees without
  splits. A class without rows in the original training but with rows in the refit
  data could be predicted with a wrong share, for example 0. Such refitted models
  can change.
- Fixed: `Booster.refit` and `refit_many` on CUDA with row bagging (`bagging_fraction`
  or `pos_`/`neg_bagging_fraction`) could abort the process or overwrite other GPU data,
  because the refitted model used a bag that had not been drawn yet. Only development
  versions after 1.4.0 were affected.
- Fixed: refitting a random forest added the initial score a second time to
  `internal_value` in `dump_model`, `trees_to_dataframe` and plots. Predictions were
  correct. Only development versions after 1.4.0 were affected.
- `DiverseEnsemble` refuses `tree_mode=vector_leaf` with several classes before
  training. It used to train every member and then fail while merging them.
- New objective `ordinal_cdf` for zero-inflated, heavy-tailed or censored
  targets: one binary loss per label threshold, monotone tail probabilities and
  an expected value (`Booster.predict_ordinal_mean`), on CPU, CUDA, and Metal.
- Fixed: CUDA fits with `quant_train_renew_leaf=True` and `deterministic=True`
  could produce different models across identical runs because the leaf-renewal
  block partial sums were added with floating-point `atomicAdd`. With
  `deterministic=True`, the partial sums are now added in a fixed order, so
  those models can change once in their last bits; runs without
  `deterministic=True` are unchanged.
- Fixed: CUDA `refit` (`FitByExistingTree`) and multi-GPU weighted L1, quantile,
  MAPE, and multi-quantile leaf renewal (`WeightedRadixHistKernel` and
  `WeightedInitTotalsKernel`) summed floating-point values with `atomicAdd` or
  row-order reductions even with `deterministic=True`, so identical runs could
  give different models. With `deterministic=True`, both now use
  order-independent exact sums within each GPU, so those models can change once
  in their last bits; runs without `deterministic=True` are unchanged.
- Fixed: using a `Dataset` again after its construction failed, for example because
  of an invalid parameter, crashed the process. It can now be constructed again.
- Fixed: random forests with ranger's rules (`falcata.ranger`, `rules="ranger"`)
  could draw some split-candidate features up to 24% more often than others on
  small feature counts, and scikit-learn-style forests had smaller pair-selection
  bias above 16 features. Both paths now use exact Fisher-Yates draws up to 32
  features and a 12-round rotated Feistel permutation above 32. Models change
  with ranger's rules when `mtry` is below the number of features (without
  `split_select_weights`), and otherwise (`FalcataRandomForest*`,
  `FalcataExtraTrees*`) when there are more than 16 features.
- Fixed: on the CPU, `deterministic=True` still ran a timing test to choose between
  column-wise and row-wise histograms unless `force_col_wise` or `force_row_wise` was
  set, so identical runs (and ensemble members) could pick different layouts and
  produce different models. With `deterministic=True` and neither setting given, CPU
  training now selects column-wise histograms directly without timing (an explicit
  choice still wins, and runs without `deterministic=True` keep the timing test).
  CPU models trained with `deterministic=True` and no explicit layout can change once.
- Fixed: `DiverseEnsemble.predict` added `offset` or `exposure` once per member when linear
  trees or other extra members were blended in. It now adds it once, on the link scale of
  the ensemble, and refuses it for members with different links and for rank blends.
  After `compress()`, `offset` and `exposure` had no effect; they are now applied too.
- Fixed: `FalcataClassifier.predict` and `predict_proba` (and the Dask classifier) ignored
  `offset` and `exposure`; `Booster.predict` failed with them on device arrays, and for
  random forests it converted the sum of the trees instead of their average.
- C API: `FLC_BoosterApplyOffset` adds an offset or exposure to raw scores and converts
  them, in host or CUDA memory.
- `fit_group_balanced_blend` (`FLC_EnsembleFitGroupBalancedBlend`): a fixed
  regression blend with equal mass per group of candidates and an explicit
  choice of where predictions are standardized.
- `ModelSpec(target_transform="asinh")` and `"clip"` add regression candidates
  trained on a compressed copy of a signed heavy-tailed target and calibrated
  back to target units (`FLC_EnsembleTrainGroupEx`). No preset adds them.
- `ModelSpec(signed_magnitude=True)` adds a two-model regression candidate for
  signed targets: an L2 model of the size times a cross-entropy model of the
  direction (`FLC_EnsembleTrainSignedMagnitude`). No preset adds it. Models that
  contain one are saved as `FLCC` v3.
- `ModelSpec(target_transform="clip_excess")` adds a regression candidate that is
  the sum of two L2 models, one of the target clipped to `[-c, c]` and one of the
  excess (`FLC_EnsembleTrainGroupEx`). No preset adds it, and the merged model is an
  ordinary booster.
- Fixed: `Dataset.set_weight(None)`, and weights that are all 1, had no effect on a
  Dataset that was already constructed: training kept the old weights. Removing the
  weights now also removes the query weights that ranking metrics use.
- Fixed: `FalcataClassifier.fit` did not encode the labels in `eval_y` as it encodes `y`.
  With labels other than `0..K-1` the validation metrics were wrong, or `fit` failed.
- New: `metric="pearson"`, the weighted Pearson correlation over all rows, on CPU,
  CUDA, and Metal (evaluated on the CPU on Metal), and the regression ensemble
  selectors `"pearson_best"`, `"pearson_top_k"` and `"pearson_blend"`
  (`FLC_EnsembleSelectPearson`), which do not depend on the scale of the candidates
  (#1057, #1330).
- Fixed: a `DiverseEnsemble` DART family drew different dropped trees when trained
  alone or with `batch_mode="by_family"` than next to other families. It now gets the
  seeds of the latter, so DART families trained alone give different models, unless
  `drop_seed` is set.
- Fixed: on CUDA with `cuda_precision=fp32` and `missing_value_policy` set to
  `local_imputation` or `random_local_imputation`, weighted scalar trees could split
  observed from missing rows due to single-precision histogram rounding in empty bins
  (#1448). Scalar CUDA trees now keep `fp64` histograms under imputation policies and
  scale the non-quantized empty-bin floor with the node Hessian sum.
- Fixed: a family's or member's own `bagging_seed` had no effect on the rows drawn by
  `BalancedRUS()`, `BalancedROS()`, `Bootstrap()`, and `Subsample()` in `DiverseEnsemble`
  and `Ensemble` on CPU, CUDA, and Metal (#1442). `Subsample()` now uses its own Philox
  domain tag so combining `Subsample()` with per-iteration `bagging_fraction` on CUDA no
  longer collides with round-0 bagging when seeds coincide (#1447). Direct C API calls with
  `member_seeds=nullptr` now fall back to `bagging_seed` consistently on CPU, Metal, and
  CUDA, and an explicit `member_seeds[k] = 0` is no longer treated as unset for dynamic
  `BalancedRUS`.
- Fixed: `DiverseEnsemble` with `task="multiclass"` silently ignored `rows=Bootstrap()`
  and `rows=Subsample(...)` on CPU and CUDA (#1446).
- Fixed: on CUDA, a family's or member's own `bagging_seed` had no effect with
  `BalancedRUS(dynamic=True)`. On the CPU, `Ensemble.fit(member_seeds=...)` had no effect
  there, and on both devices an `Ensemble` ignored a member's seeds under an alias such as
  `bagging_fraction_seed`. For direct callers of the C API, `member_seeds` now select these
  rows on the CPU and Metal too, unless the member's overrides set `bagging_seed`.
- Fixed: `bagging_seed`, `feature_fraction_seed` and `extra_seed` of a `ModelSpec` had
  no effect when its family was trained alone or with `batch_mode="by_family"`.
- Fixed: `early_stopping_min_delta` was ignored for `DiverseEnsemble` families that are
  trained one fold at a time, such as `linear_tree`, and for multiclass.
- Fixed: `DaskFalcataClassifier` numbered the classes separately on every worker, so a
  worker that lacks a class trained on wrong labels, and `eval_y` was not encoded.
- Dask estimators: `predict(pred_interactions=True)` works for a Dask Array, where computing the
  result failed before, and the regressor's `fit` refuses `offset` and `exposure` clearly. The
  constructors and methods have the same arguments as those of the scikit-learn estimators again.
- Dask: a worker without training rows is refused before training for every estimator. After a
  failed `fit`, the workers free their network, so the next `fit` on the same cluster works, and
  the error of the worker that failed first is reported instead of a lost connection.
- Faster CPU training of deep trees on small data: two sibling nodes that together
  have at most about twice as many rows as a feature has bins are searched from
  their rows instead of through full histograms. Models do not change.
- Fixed: with `model_shrink_rate` or `nesterov` and early stopping, the fold models of
  `DiverseEnsemble` and `Ensemble` did not match their out-of-fold predictions.
- Fixed: on CPU, a booster reset to a smaller `num_leaves` together with a change of
  `extra_trees` or a regularization parameter, and then to a larger `num_leaves`,
  searched some leaves with the old setting.
- Fixed: on CUDA, resetting `max_cat_to_onehot` during training had no effect.
- Fixed: a multiclass `DiverseEnsemble` with random forests next to other families raised
  an error in `fit`. `merge_boosters` has the option `forest_shares_as_margins`.
- Fixed (**predictions change**): a multiclass `DiverseEnsemble` of random forests only
  fitted its weights and out-of-fold metric for a softmax, but predicted normalized
  class shares. It now fits both formulas, and scores and predicts with the one that is
  better out of fold (`multiclass_output_`). Saved models predict as before (#1413).
- Faster CPU training with `tree_mode="vector_leaf"`, with byte-identical models.
- New `oob_early_stopping_window`: stop training on the rows bagging leaves out,
  without a validation set; `multi_regression` and `multi_label` stop each target
  on its own (CPU, CUDA, and Metal).
- New: `paired_group_bootstrap()` (`FLC_PairedGroupBootstrap`) estimates the
  uncertainty of the difference in RMSE or pooled Pearson correlation between two
  sets of predictions, resampling whole groups of rows, on CPU, CUDA, and Metal (#1058).
- `shap_explanation(X)` on `Booster`, the scikit-learn estimators and
  `DiverseEnsemble` returns a `shap.Explanation` for shap's plots, with one value
  per input column. `pred_contrib` also works for composites of plain tree models.
- `FalcataExtraTreesClassifier` and `FalcataExtraTreesRegressor`: extra-trees with
  scikit-learn's parameters and defaults on CPU, CUDA, and Metal. The random forest
  estimators now follow scikit-learn too (`falcata.ranger` keeps ranger's rules), can
  be pickled and keep category codes between `fit` and `predict`.
- Changed: a feature with one value in many rows, such as a mostly-zero column, keeps
  more bins in `falcata.ranger` and `FalcataRandomForest*`. That value gets its own
  bin; before, most bins of such a feature were lost. Models on such data change.
- Changed: `falcata.ranger` with `splitrule="maxstat"` on CUDA uses the CPU's lower
  bound for the variance of a node. Only nodes with almost constant targets change.
- Fixed: with `DaskFalcataClassifier`, `class_weight="balanced"` and
  `eval_class_weight=["balanced"]` were computed per worker. They now use the class
  counts of all workers, which changes models if the classes are spread unevenly.
- Fixed: Dask estimators with `compression="quickscorer"` and other compressed models that
  are rebuilt after loading could not predict or be pickled.
- `boosting=rf` accepts `extra_trees=true` or `feature_fraction_bynode < 1` as the
  only source of randomness.
- Multi-target training takes missing labels: a NaN label in `multi_regression`,
  `multi_label` or `multi_quantile` is left out of training and metrics (it was
  trained as 0). New `target_weights` weights the shared splits of vector-leaf
  trees, and `FalcataRegressor` accepts a 2-D `y`. Early stopping in `cv` is an error if
  a fold has no label for the metric.
- `era_split_mode`, `objective=era_corr` and `objective=era_sharpe` support several
  targets and vector-leaf trees, and the era metrics work with `multi_regression`.
- Changed: `era_split_mode` with `split_select_weights`, `always_split_variables`,
  `feature_groups` or `feature_group_weights` is an error. CPU training ignored them.
- Changed: vector-leaf `multi_regression` honours `boost_from_average` and starts
  from the target means by default. Set `boost_from_average=false` for the old models.
- Full binary, multiclass, regression, and imbalanced GPU AutoML in
  `DiverseEnsemble`: 2-stage GPU successive halving (`preset="max"` /
  `"tabarena"`), native zero-dependency C++/CUDA TabM-mini neural tabular zoo
  (`NeuralTabularModel`), multi-scale `RFFKernelModel` v2, embedded
  `FeaturePool` v4 (CV screening, interactions, group-by aggs, datetime parser,
  sparse Truncated SVD), `CatCTRPool` v3 (multiclass, k-way Random Subset
  Feature Compression, nested fold-clean CTR), `ObliquePool` v2 (RankGauss),
  Asymmetric Loss (`asl_gamma_neg`) & LDAM positive-margin (`binary_pos_margin`)
  modifiers on `binary`/focal/multiclass-OVA objectives, exact CPU/CUDA PR-AUC
  early stopping, exact 11-bit LSD radix ranking selectors, hybrid L2 residual
  stacking, and soft native C++/CUDA wall-clock `time_limit` budgeting.
- Added `cross_fit_teacher` (`FLC_CrossFitTeacherTrain`), on CPU, CUDA, and Metal: regression students on `X` from labels mixed
  with a teacher that also sees features measured for training rows only. The teachers are cross-fitted inside each outer
  fold, so the out-of-fold predictions of a fold do not depend on its own labels or training-only features.
- `cross_fit_teacher` also takes extra examples without a label (`FLC_CrossFitTeacherTrainEx`). Each belongs to the fold
  of its parent rows or group, gets its label from a teacher without that fold and the outer fold, and is used for
  training only: never for validation, out-of-fold predictions or selection.
- First-class FPGA Verilog exporter (`export_fpga`: pipelined `II=1` zero-BRAM
  / zero-DSP RTL for axis-aligned scalar-leaf trees, AXI4-Stream wrapper,
  self-checking testbench, and Vivado / Quartus / Yosys scripts) and native
  model export: zero-dependency ONNX, Treelite v4/v5 JSON
  (`export_treelite_json`), and PMML 4.4 (plus `to_treelite()` with optional
  `treelite>=4.0`).
- `Booster.to_lightgbm()` returns a stock `lightgbm.Booster` for tools that accept
  only those (SHAP, onnxmltools, dtreeviz, MLflow), and refuses every model that
  LightGBM would predict differently. `sys.modules["lightgbm"] = falcata` now works
  for tools that train models themselves, such as Optuna's `LightGBMTuner`.
- Complete probabilistic & uncertainty suite: distributional gradient boosting
  (NGBoost / XGBoostLSS-style), PGBM leaf variance propagation, `IBUGRegressor`,
  GPU multi-quantile regression with non-crossing rearrangement,
  `rmse_with_uncertainty` + virtual ensembles, and native C++ Conformal
  Prediction (`ConformalRegressor`, `ConformalClassifier`: Split, CQR, CV+,
  NexCP, LAC/APS/RAPS).
- `flc.reconcile_hurdle` (`FLC_HurdleReconcile` on CPU/CUDA, `FLC_HurdleReconcileEx`
  with `device_mode=2` for Metal): combines separate models for the sign and size of
  a target into three coherent probabilities, optionally without changing the predicted
  mean. Opt-in.
- Broad native Apple Silicon Metal GPU backend (`device_type="metal"` / `device="metal"`,
  Apple7+ / Metal 3–4): GPU training and inference across leaf-wise/oblivious/wide/
  vector-leaf GBDT, `feature_fraction_bylevel`, `DiverseEnsemble`, `NeuralTabularModel`
  (TabM-mini via `FLC_NeuralTabularFitCVEx2`/`PredictEx2`), standalone Metal transforms
  for `CatCTRPool`/`FeaturePool`/`ObliquePool` (plus zero-host-copy Metal expansion on
  eligible embedded `CatCTRPool`/`FeaturePool` normal/raw predictions), Metal training
  (with CPU prediction) for `FalcataRandomForest*`/`FalcataExtraTrees*`/`falcata.ranger`,
  `IsolationForest` (arbitrary `max_samples`), `RandomSurvivalForest`, `CausalForest`/
  `UpliftForest`, `CatSetForest`, `EBMRegressor`/`EBMClassifier`, GPU-accelerated
  `IBUGRegressor`, `reconcile_hurdle`, `paired_group_bootstrap`, hybrid Metal-traversal
  `predict_virtual_ensemble`/`predict_pgbm`, `partial_dependence`, and exact Tomek links.
- New interpretable, domain, and advanced tree families on CPU & CUDA:
  Explainable Boosting Machines (`EBMRegressor` / `EBMClassifier`), FairGBM
  fairness-constrained boosting, GPU Survival (`survival_aft`, `survival_cox`,
  NCCL Cox risk sets) and `RandomSurvivalForest`, GPU `IsolationForest` (with
  `.flif` serialization), `CausalForest` & `UpliftForest`, `CatSetForest`,
  Split-Time Piecewise-Linear Trees (GBDT-PL), supervised MHLD sparse oblique
  splits, Era Splitting / `era_corr` / `era_sharpe` & feature-neutral boosting,
  GPU Ordered Target Statistics, MVS & SGLB, Nesterov AGB, QuerySoftMax &
  YetiRank, `multi_label` / GPU SketchBoost, and Gauss-Legendre
  Quadrature-TreeSHAP + GPU pairwise SHAP interactions.
- `Booster.feature_importance(per_output=True)` returns the importances of every
  target or class separately, vector-leaf models included (gain only).
- `Booster.refit_many` refits one model to several targets on the same data and
  computes the bins and the leaf assignments once.
- Fixed: with `reg_sqrt=true` and the `regression_l1`, `fair` or `quantile`
  objective, CUDA training computed metrics from scores that were not converted
  back. Reported values were wrong and early stopping could pick another iteration
  (#1342). `predict()` was correct for a given number of trees.
- Faster `FeaturePool` fits with the sparse SVD (`svd_rank > 0`), on every device:
  its CPU orthonormalization reads contiguous columns. Pools and models are
  byte-identical.
- Whole-device zero-sync execution for eligible CUDA oblivious trees, 16-bit
  multi-chunk (>256-bin) CUDA fast/quantized split finders, multi-GPU NCCL
  RF/DART, adaptive L2 QuickScorer tiling (`block_size=0`) with small-batch
  auto CPU calibration, and CPU parity for previously CUDA-only Ensemble flags,
  `vector_leaf`, and quantized gradients (`flc.cv(batched=True)` needs
  CUDA or Metal).
- `tree_mode=vector_leaf` multi-target training supports `lambda_l1`,
  `max_delta_step`, `path_smooth`, `extra_trees`, `feature_fraction_bynode` and
  `post_prune_gamma` on CPU and CUDA (part of #1075). On CPU it now
  applies `cat_random_search`, `feature_group_weights`,
  `split_select_weights`, `always_split_variables` and `feature_groups`; these
  were ignored without a message. With `lambda_l1` or `max_delta_step` set,
  `sketch_method=auto` uses `top_k` and `sketch_method=random_proj` is an error.
- `tree_mode=vector_leaf` multi-target training supports `boosting=dart` and
  `boosting=rf` on the CPU and CUDA (one GPU). A forest starts from the targets'
  averages, and `sketch_method=auto` does not use `top_k` for it.
- CUDA `tree_mode=vector_leaf` multi-target training supports quantized
  gradients with categorical features and `quant_train_renew_leaf`.
- CUDA `tree_mode=vector_leaf` multi-target training supports `cuda_precision=fp32`.
  Where single precision could change the splits (missing labels, `missing_value_policy`,
  monotone constraints, several GPUs), it keeps double precision and warns.
- `tree_mode=vector_leaf` multi-target training supports `cat_random_search` and
  `missing_value_policy` on the CPU and CUDA.
- `tree_mode=vector_leaf` multi-target training supports `monotone_constraints`
  (method `basic`, with `monotone_penalty`) and `interaction_constraints` on
  CPU and CUDA (part of #1075). A constraint holds for every target.
- `tree_mode=vector_leaf` multi-target training supports `tree_growth=oblivious` on
  the CPU and CUDA (one GPU). It sorts categories as leaf-wise vector leaves do,
  along the first principal direction of their gradients (#1329).
- **Models that change & upgrade notes:** existing `DiverseEnsemble` calls can
  select different candidates, transforms, and weights due to new on-by-default
  AutoML policies; explicit `quant_mode="auto", deterministic=True` on eligible
  CUDA leaf-wise configs now promotes to `fixedpoint` (#942; pass
  `quant_mode="none"` for the previous mode); secondary multi-slot CUDA
  RF/multiclass trainers now enforce allowed-feature masks (#965); `num_gpu > 1`
  now runs RF/DART via NCCL, enables NCCL P2P by default, activates previously
  ignored NCCL GBDT row bagging, fixes NCCL validation double bias (#964), and
  expands to near-complete single-GPU CUDA feature parity across data-parallel NCCL and
  single-node feature-parallel modes (including `goss`, `mvs`,
  `rf_breiman_leaves`, `bagging_by_query`, `mape`/leaf renewal, `oblivious`,
  `honest`, `distributional`, `fairgbm`, `era_*`, `feature_neutral_lambda`,
  `pgbm_leaf_variance`, `linear_tree`/`linear_split_gain`, `sparse_oblique`,
  `vector_leaf`, and rotating `feature_views`; #1076, #1156, #1167, #1172,
  #1180, #1195); oblivious trees with `local_imputation` /
  `random_local_imputation` (#962) and negative/non-finite CEGB penalties
  (#1011) now fail validation; GPU `mape`/`gamma`/`tweedie`/`cross_entropy`/
  `cross_entropy_lambda` moved gradients to CUDA and updated weighted
  `mape`/`cross_entropy_lambda` Hessians (#920); sampled `fixedpoint`
  robust-scale histograms, multi-GPU quantized scaling, `honest=true,
  deterministic=true` ordered leaf reduction, and `boost_from_average=false`
  constant-first-tree bias changed (#957). Of 148 committed CUDA golden MD5
  fingerprints (152 lattice cells total; 4 metric-only), 108 are unchanged. The
  release notes list the other 40 by cause.
  Non-quantized CUDA training above 256 bins with missing
  values can choose another split among equal-gain ones (threshold, missing
  direction, occasionally the feature) and so predict unseen rows differently; depth-limited non-quantized
  training above 256 bins can number nodes and leaves differently, which changes
  `pred_leaf` output (#972).
  Linear-tree pickles now default to FALB (use
  `falcata.set_pickle_format("text")` for 1.4.0 readers); models with
  `feature_pool`, `CompositeBoosting` (`FLCC`), new FALB capability flags, or
  `cat_ctr_pool` v2/v3 / `oblique_pool` v2 require Falcata 1.5.0+.
- Fixed: a parameter reset of a CUDA random forest that grows several trees at once no longer reads the freed old
  configuration. If such a reset fails part-way, the booster still predicts and saves but refuses further
  training and model changes.
- Known problems: copies and saved files of a model after `reset_parameter` have default parameters, which `refit` of them
  follows (#1609); binary random forests can predict exactly 1.0 with rare positives unless `rf_breiman_leaves=true` is
  set (#1594); deep training with the default `quant_mode="none"` was 5.5% slower than in
  1.4.0 on covtype (#1608).

## [1.4.0] - 2026-12-19

- Native single-GPU diverse-tree ensembling and AutoML (`DiverseEnsemble`,
  `CUDAEnsembleTrainer`, `FLC_EnsembleSelectAndMerge`) with CatBoost-style
  1-way/2-way `CatCTRPool`, supervised ridge oblique projections + embedded
  missingness summaries, 8-bit tail-aware binning (`tail_bin_fraction`),
  imbalance-aware presets (`imbalance="auto"`), and CV-gated L2 residual
  stacking (`meta_learner="auto"`).
- Broader NVIDIA GPU architecture tuning across Turing (`sm_75`), Ampere
  (`sm_80`), Hopper (`sm_90`), Blackwell (`sm_100`/`sm_120`), and 1/64-rate
  FP64 consumer GPUs; non-quantized sparse batched GPU histograms; multi-GPU
  NCCL worker-pool and packed-collective overhaul; default
  `CUDA_MODULE_LOADING=LAZY`; native Linux ARM64 CPU + CUDA CI.
- New tree algorithms and objectives: oblivious (symmetric) trees, per-node
  sparse oblique splits, Honest Trees, GPU-native fast DART, TF-DF local
  missing-value imputation, bottom-up post-pruning (`post_prune_gamma`),
  `trees_per_gradient`, Focal Loss, unified `uint8` `row_mult` resampling +
  CPU/GPU Tomek Links, and opt-in Breiman log-odds binary RF leaves.
- Unified C++ lossless and dynamic forest compression (`falcata.compress`),
  embedded `ObliquePool` / `CatCTRPool` inside C++ `Booster` (`.txt`/`.falb`),
  native GPU `pred_early_stop`, C-ABI auto predict routing, cached `FastConfig`,
  and an adaptive OpenMP barrier-wake threshold for small-batch CPU prediction.
- NumPy-only Python runtime dependency (lazy `scipy`, dropped `narwhals` and
  `nanoarrow`), C++ core consolidation for training/CV/importers/DataFrames,
  and the new documentation site at `docs.mechafauna.ai/Falcata`.
- **Models that change:** CUDA `extra_trees=true` and `cat_random_search` now
  use stateless Philox RNG on batched-level and `device_tree` routes.

## [1.3.0.post1] - 2026-12-08

Package metadata only; the code is 1.3.0. The PyPI summary and README now
describe Falcata as CUDA accelerated gradient boosted decision trees and random
forests for NVIDIA GPUs. The wheel's `lib_falcata.so` is byte for byte the one
in 1.3.0.

## [1.3.0] - 2026-12-08

- Faster CUDA training: multiclass trees of one round grow concurrently,
  leaf-wise growth with 16 or more leaves runs on the device, and more data
  shapes take the complete device tree.
- Faster prediction on the GPU and the CPU, and faster Dataset construction and
  model I/O.
- Removed the fmt, fast_double_parser and Eigen dependencies, the legacy OpenCL
  backend (with Boost and Boost.Compute) and the HIP/ROCm path.
  `device_type=gpu` now logs a warning and runs the CUDA learner.
- Multiclass random forests store each leaf's class share, and their
  predictions sum to 1. **This changes multiclass forest models.**
- Fixes for `bagging_by_query`, CUDA vector-leaf training and CUDA categorical
  splits.

## [1.2.0] - 2026-11-25

- Most eligible single-GPU CUDA trees grow level by level entirely on the GPU.
- GPU prediction uses Falcata's own CUDA predictor; cuML, Treelite and FIL are
  no longer used. Adds `falcata.predict_many`.
- Fixes, some of which change models, among them exclusive feature bundling
  storing some rows in the wrong bin.

## [1.1.0] - 2026-10-21

- Faster quantized CUDA training on wide and low-cardinality data.
- Non-quantized CUDA training is deterministic by default.
- Random forests run on the device.
- Removed the construct JIT (and the `libnvrtc` dependency), the runtime tuner
  and host quantized training.
- Several fixes change model outputs.

## [1.0.5] - 2026-09-02

A correctness release for defects that shipped in 1.0.4.

- Fixed: FALB (and so `pickle`) round trips silently corrupted tree
  statistics, models with a constant tree could not be pickled, quantized CUDA
  training could produce much worse models, and model text containing a NUL
  byte hung the loader.
- New: multi-target training with vector leaves on CUDA, `ObliquePool` and
  `cat_random_search`.

## [1.0.4] - 2026-08-20

Published on PyPI without a GitHub release; see tag
[v1.0.4](https://github.com/MechaFauna-ai/Falcata/tree/v1.0.4). Its defects are
fixed in 1.0.5.

## [1.0.3] - 2026-08-15

- Multi-GPU (`num_gpu > 1`) works from the prebuilt wheel: NCCL is loaded at
  runtime (`pip install 'falcata[multigpu]'`).
- `gpu_device_id=-1` (the default) no longer warns that it is invalid.

## [1.0.2] - 2026-08-14

- Source builds work on Kaggle and Colab images and fail early with a clear
  message on CUDA 13 toolkits for pre-sm_75 GPUs.
- Saved models no longer record an automatically chosen device.
- An unset `device_type` means auto: a usable GPU is used, otherwise the CPU.
- The prebuilt wheel covers the P100 (sm_60).

## [1.0.0] - 2026-08-12

First stable release.

[1.5.0]: https://github.com/MechaFauna-ai/Falcata/releases/tag/v1.5.0
[1.4.0]: https://github.com/MechaFauna-ai/Falcata/releases/tag/v1.4.0
[1.3.0.post1]: https://github.com/MechaFauna-ai/Falcata/releases/tag/v1.3.0.post1
[1.3.0]: https://github.com/MechaFauna-ai/Falcata/releases/tag/v1.3.0
[1.2.0]: https://github.com/MechaFauna-ai/Falcata/releases/tag/v1.2.0
[1.1.0]: https://github.com/MechaFauna-ai/Falcata/releases/tag/v1.1.0
[1.0.5]: https://github.com/MechaFauna-ai/Falcata/releases/tag/v1.0.5
[1.0.4]: https://github.com/MechaFauna-ai/Falcata/tree/v1.0.4
[1.0.3]: https://github.com/MechaFauna-ai/Falcata/releases/tag/v1.0.3
[1.0.2]: https://github.com/MechaFauna-ai/Falcata/releases/tag/v1.0.2
[1.0.0]: https://github.com/MechaFauna-ai/Falcata/releases/tag/v1.0.0
