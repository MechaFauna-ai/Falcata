# Python API Reference

This page summarizes all public classes, functions, and methods exported by `falcata`.

```python
import falcata as flc
```

---

## Core Data & Model Classes

### `falcata.Dataset`

Represents a binned training or validation dataset (backed by native C++/CUDA memory).

```python
Dataset(
    data,
    label=None,
    reference=None,
    weight=None,
    group=None,
    init_score=None,
    feature_name="auto",
    categorical_feature="auto",
    params=None,
    free_raw_data=True,
    position=None,
    label_upper_bound=None,
)
```

- **Supported `data` types**: NumPy 2-D arrays, GPU device arrays (`__cuda_array_interface__`: CuPy, PyTorch CUDA tensors), pandas DataFrames, Polars DataFrames, PyArrow Tables/RecordBatchReaders, SciPy CSR/CSC sparse matrices, text/binary file paths (`str`/`Path`), lists of arrays/files, or `falcata.Sequence` objects.
- **Validation sets**: Always pass `reference=dtrain` (or call `dtrain.create_valid(...)`) so validation data shares the training bin boundaries.

| Method | Description |
| --- | --- |
| `construct()` | Materialize bin mappers and binned columns immediately (otherwise constructed lazily on first `train()`). |
| `create_valid(data, label=None, weight=None, group=None, init_score=None, params=None, position=None, label_upper_bound=None)` | Create a validation `Dataset` aligned to `self`'s bins. |
| `subset(used_indices, params=None)` | Return a row subset `Dataset` referencing `self`. |
| `add_features_from(other)` | Append features from another `Dataset` with matching row count. |
| `save_binary(filename)` | Save binned dataset to a LightGBM-compatible binary `.dataset` cache. |
| `free_device_data()` | Release cached CUDA device-side bin buffers owned by this `Dataset`. |
| `set_label(label)` / `get_label()` | Set or retrieve target labels (1-D or 2-D for `multi_regression`). |
| `set_label_upper_bound(label_upper_bound)` / `get_label_upper_bound()` | Set or retrieve upper survival bounds (float32, preserving `+inf`) for censored `survival_aft`. Pass `None` to clear. |
| `set_weight(weight)` / `get_weight()` | Set or retrieve per-row sample weights. |
| `set_init_score(init_score)` / `get_init_score()` | Set or retrieve base margin scores. |
| `set_group(group)` / `get_group()` | Set or retrieve query group sizes (for ranking). |
| `set_position(position)` / `get_position()` | Set or retrieve item positions (for position-debiased ranking). |
| `set_field(field_name, data)` / `get_field(field_name)` | Generic getter/setter for dataset metadata fields. |
| `set_feature_name(feature_name)` / `get_feature_name()` | Set or retrieve feature names. |
| `set_categorical_feature(categorical_feature)` | Declare categorical feature indices or names before construction. |
| `set_reference(reference)` / `get_ref_chain(ref_limit=100)` | Set or inspect reference `Dataset` chain. |
| `get_params()` / `get_data()` | Inspect dataset parameters or raw data reference. |
| `num_data()` / `num_feature()` / `feature_num_bin(feature)` | Query row count, feature count, and bin count for a feature. |

---

### `falcata.Booster`

Represents a trained (or in-training) ensemble of decision trees.

```python
Booster(
    params=None,
    train_set=None,
    model_file=None,
    model_str=None,
    model_bin=None,
)
```

- Loading from `model_file` auto-detects `.falb` binary vs LightGBM text by magic bytes regardless of extension.
- Key attributes: `best_iteration` (`int`), `best_score` (`dict`), `params` (`dict`), `cuda_predict_stats` (`Optional[Dict[str, int]]`).

#### Training & Inspection Methods

| Method | Description |
| --- | --- |
| `update(train_set=None, fobj=None)` | Advance training by one boosting iteration (supports custom objective `fobj(preds, train_set) -> (grad, hess)`). |
| `rollback_one_iter()` | Roll back the last boosting iteration. |
| `add_valid(data, name)` | Attach a validation `Dataset` under `name`. |
| `set_train_data_name(name)` | Rename the training dataset label in evaluation logs. |
| `reset_parameter(params)` | Dynamically update supported parameters mid-training. |
| `set_row_mult(row_mult)` | Activate, replace, or clear (`None`) a 1-byte-per-row `uint8` sample multiplicity vector on this booster. |
| `set_oblique_pool(pool, *, num_raw_features=None, raw_col_indices=None, zero_terms=False, na_summary_blocks=0, na_raw_limit=0)` | Embed a fitted `ObliquePool` (and/or row-missingness summary) natively inside the C++ `Booster`. |
| `clear_oblique_pool()` / `has_oblique_pool` / `oblique_pool_info()` | Remove or query (`(num_raw_features, num_projections)` or `None`) an embedded `ObliquePool`. |
| `set_cat_ctr_pool(pool)` / `clear_cat_ctr_pool()` / `has_cat_ctr_pool` / `cat_ctr_pool_info()` | Embed, remove, or query (`(num_raw_features, num_ctr_features)` or `None`) a fitted `CatCTRPool`. |
| `set_feature_pool(pool)` / `clear_feature_pool()` / `has_feature_pool` / `feature_pool_info()` | Embed, remove, or query (`(num_input_features, num_generated_features)` or `None`) a fitted `FeaturePool`. |
| `eval(data, name, feval=None)` / `eval_train(feval=None)` / `eval_valid(feval=None)` | Evaluate built-in and/or custom metrics. |
| `refit(data, label, decay_rate=0.9, ...)` | Update leaf values of existing tree structures on new data. |
| `shuffle_models(start_iteration=0, end_iteration=-1)` | Shuffle tree order within the specified iteration range. |
| `current_iteration()` / `num_trees()` / `num_model_per_iteration()` | Query iteration count, total trees, and trees per iteration. |
| `num_feature()` / `feature_name()` | Query feature count and names. |
| `feature_importance(importance_type="split", iteration=None)` | Return `"split"` or `"gain"` feature importance array. |
| `get_split_value_histogram(feature, bins=None, xgboost_style=False)` | Histogram of split thresholds used for a feature. |
| `get_leaf_output(tree_id, leaf_id)` / `set_leaf_output(tree_id, leaf_id, value)` | Inspect or modify a leaf value. |
| `upper_bound()` / `lower_bound()` | Maximum and minimum prediction bounds across trees. |
| `trees_to_dataframe()` | Export tree structure to a `pandas.DataFrame`. |
| `dump_model(num_iteration=None, start_iteration=0, importance_type="split", object_hook=None)` | Export model structure as a nested Python `dict`. |
| `free_dataset()` | Release training and validation dataset references held by the booster. |
| `set_network(machines, local_listen_port=12400, listen_time_out=120, num_machines=1)` / `free_network()` | Configure or tear down socket distributed learning network. |

#### Prediction Methods

```python
booster.predict(
    data,
    start_iteration=0,
    num_iteration=None,
    raw_score=False,
    pred_leaf=False,
    pred_contrib=False,
    data_has_header=False,
    validate_features=False,
    device=None,          # None (auto) | "cuda" | "cpu"
    deterministic=None,   # None | True (tree order) | False (pairwise GPU)
    **kwargs,
)
```

See [GPU Inference & `predict_many`](../guides/gpu-inference.md) for full details on `device`, `deterministic`, device arrays, and `Booster.cuda_predict_stats`.

#### Serialization Methods

| Method | Description |
| --- | --- |
| `save_model(filename, num_iteration=None, start_iteration=0, importance_type="split", format="auto", **binary_kwargs)` | Save to `.falb` or LightGBM text (`format="auto"|"falb"|"txt"`). |
| `model_to_binary(num_iteration=None, start_iteration=0, importance_type="split", with_stats=False, with_diagnostics=False, f32_leaves=False, compress_level=6)` | Serialize to FALB `bytes` (or `FLCC` for composite boosters; natively supports pure and mixed `linear_tree` models). |
| `model_from_binary(model_bin)` | Load booster in-place from FALB or `FLCC` `bytes`. |
| `model_to_string(num_iteration=None, start_iteration=0, importance_type="split")` | Serialize to LightGBM `version=v4` (or `composite`) text string. |
| `model_from_string(model_str)` | Load booster in-place from a LightGBM or `composite` text string. |
| `is_composite` / `composite_kind` | Properties indicating whether the booster is a native C++ `CompositeBoosting` (`"additive_residual"` or `"l2_residual_stack"`). |
| `Booster.create_composite_additive(primary, secondary, *, clip_bounds=None, fallback_intercept=0.0, objective=None)` | Compile an additive-residual (optionally clipped) `CompositeBoosting` booster in C++ with single-pass `ConvertOutput`. |
| `Booster.create_composite_l2_stack(l1_strided, l2_residual, *, weights, intercept=0.0, sig_scale=1.0, top_col_indices=(), objective=None)` | Compile an L2 residual stacked `CompositeBoosting` booster in C++ with native L2 meta-feature assembly and single-pass `ConvertOutput`. |

---

## Training, CV & Batched Inference Functions

### `falcata.train`

```python
falcata.train(
    params,
    train_set,
    num_boost_round=100,
    valid_sets=None,
    valid_names=None,
    feval=None,
    init_model=None,
    keep_training_booster=False,
    callbacks=None,
    eval_freq=1,
    row_mult=None,
    compression=None,
    compression_kwargs=None,
) -> Union[Booster, CompressedModel]
```

- `eval_freq`: Evaluate validation sets every `eval_freq` iterations (default `1`).
- `init_model`: Path or `Booster` to continue training from.
- `row_mult`: Optional 1-D `uint8` sample multiplicity vector (`0` = excluded, `1` = 1×, `2..255` = zero-copy multiplicity).
- `compression` / `compression_kwargs`: Optional lossless compressor name (e.g. `"dynamic"`, `"optimal"`, `"v-quickscorer"`, `"lossless-encoding"`) and keyword arguments; when set, returns the `CompressedModel` directly (automatically sampling `X_sample` from `train_set` for `"dynamic"`/`"auto"`).

### `falcata.cv` & `falcata.CVBooster`

```python
falcata.cv(
    params,
    train_set,
    num_boost_round=100,
    folds=None,
    nfold=5,
    stratified=True,
    shuffle=True,
    metrics=None,
    feval=None,
    init_model=None,
    fpreproc=None,
    seed=0,
    callbacks=None,
    eval_train_metric=False,
    return_cvbooster=False,
    *,
    batched="auto",            # "auto" | True | False
    early_stopping_mode="mean",# "mean" | "per_fold"
    return_oof=False,
    seeds="shared",            # "shared" | "per_member"
) -> Dict[str, Any]
```

Uses native C++ `KFold`/`StratifiedKFold`/`GroupKFold` (`FLC_BuildFoldIds`) and `TimeSeriesSplit` without requiring `scikit-learn`. Under `batched="auto"` / `batched=True` on CUDA, supports regression L2 (`l2`/`rmse`), binary (`binary_logloss`), focal (`binary_focal`), multiclass (`multi_logloss`/`multi_error`), and ranking (`lambdarank`/`rank_xendcg` with a single `eval_at` cutoff) across both complete fold partitions and chronological contiguous training ranges (`TimeSeriesSplit`). Returns a dictionary mapping `"<valid|train> <metric>-mean"` and `"<valid|train> <metric>-stdv"` to per-iteration lists, plus `"cvbooster"` (`CVBooster`) when `return_cvbooster=True`, `"oof_predictions"` (`(N,)` or `(N, C)` for multiclass, with `NaN` on unvalidated burn-in/gap rows) when `return_oof=True`, and `"best_iterations"` when `early_stopping_mode="per_fold"`. `CVBooster` exposes `.boosters`, `save_model()`, `model_to_string()`, `model_from_string()`, and proxies `Booster` methods across all fold boosters.

### `falcata.predict_many`

```python
falcata.predict_many(
    boosters,
    data,
    start_iteration=0,
    num_iteration=None,
    raw_score=False,
    deterministic=False,
    **kwargs,
) -> List[Any]
```

Batches multiple `(booster, data)` prediction jobs on the GPU, copying any shared host input matrix to VRAM only once. See [GPU Inference & `predict_many`](../guides/gpu-inference.md).

---

## Scikit-Learn Estimators

All estimators are lazily imported when accessed on `falcata` (requires `falcata[scikit-learn]`):

- `FalcataModel` (alias `LGBMModel`) — Base estimator
- `FalcataRegressor` (alias `LGBMRegressor`) — Regression estimator
- `FalcataClassifier` (alias `LGBMClassifier`) — Binary & multiclass classification (`predict`, `predict_proba`, `decision_function`, `classes_`, `n_classes_`)
- `FalcataRanker` (alias `LGBMRanker`) — Learning-to-rank (`fit(..., group=..., eval_at=(1, 2, 3, 4, 5))`)

### Shared Constructor Parameters

```python
FalcataRegressor(
    *,
    boosting_type="gbdt",
    num_leaves=31,
    max_depth=-1,
    learning_rate=0.1,
    n_estimators=100,
    subsample_for_bin=200000,
    objective=None,
    class_weight=None,
    min_split_gain=0.0,
    min_child_weight=0.001,
    min_child_samples=20,
    subsample=1.0,
    subsample_freq=0,
    colsample_bytree=1.0,
    reg_alpha=0.0,
    reg_lambda=0.0,
    random_state=None,
    n_jobs=None,
    importance_type="split",
    **kwargs,  # any Falcata parameter: quant_mode, quant_bins, cuda_precision, cuda_plan, num_gpu, ...
)
```

Key fitted properties: `booster_`, `best_iteration_`, `best_score_`, `evals_result_`, `feature_importances_`, `feature_name_`, `feature_names_in_`, `n_features_`, `n_features_in_`, `n_estimators_`, `n_iter_`, `objective_`.

---

## Dask Estimators

Lazily imported when accessed (requires `falcata[dask]`):

- `DaskFalcataRegressor` (alias `DaskLGBMRegressor`)
- `DaskFalcataClassifier` (alias `DaskLGBMClassifier`)
- `DaskFalcataRanker` (alias `DaskLGBMRanker`)

Accept `client: distributed.Client` in `__init__` and expose `fit()`, `predict()`, `predict_proba()` (classifier), and `to_local()` to convert to a local `Falcata*` estimator.

---

## Diverse Ensembles, Pure-Tree AutoML & Batched Ensembles

### `falcata.DiverseEnsemble`, `ModelSpec` & `SelectionResult`

```python
falcata.DiverseEnsemble(
    *,
    task="binary",                         # "binary" | "regression" | "multiclass"
    num_class=None,                        # inferred from y for multiclass when omitted
    specs=None,                            # Optional[Sequence[ModelSpec]]
    preset="standard",                     # "fast" | "standard" | "automl" | "max" | "tabarena"
    base_params=None,
    nfold=5,                               # int >= 2 or "auto"
    num_boost_round=500,
    early_stopping_rounds=50,
    selector="nn_logistic",                # auto-switches to "nn_ridge" for regression
    include_oblique=True,
    oblique_projections=128,
    oblique_density=(2.0, 3.0, 5.0),
    oblique_supervised_fraction="auto",
    oblique_ridge_lambda=10.0,
    missing_summary="auto",                # "auto" | True | False
    include_linear_trees="auto",           # "auto" | True | False
    meta_learner=None,                     # None ("auto" on max/tabarena when compression=None, "linear" otherwise) | "linear" | "gbdt_residual" | "auto"
    batch_mode="all_at_once",              # "all_at_once" | "by_family"
    device_type="cuda",
    seed=42,
    compression=None,
    compression_kwargs=None,
    imbalance="auto",                      # "auto" | True | False
    imbalance_threshold=0.15,
    tomek_max_pairs=500_000_000,
    threshold_metric="f1",
    threshold_beta=1.0,
    cat_ctr="auto",                        # "auto" | True | False
    cat_ctr_max_order="auto",              # "auto" | 1 | 2
    cat_ctr_max_pairs="auto",              # "auto" or int >= 0
    cat_ctr_priors="auto",                 # "auto" or Sequence[float]
    cat_ctr_nested="auto",                 # "auto" | True | False (schema-aligned nested fold-clean CatCTR)
    cat_high_card_threshold=256,
    small_n_scaling=True,
    auto_max_bin=True,
    skewed_target="auto",                  # "auto" | True | False (regression)
    promote_binary_cats=True,
    feature_interactions="auto",           # "auto" | True | False
    groupby_aggs="auto",                   # "auto" | True | False
    freq_encoding="auto",                  # "auto" | True | False
    row_stats="auto",                      # "auto" | True | False
    parse_datetimes="auto",                # "auto" | True | False
    sparse_svd="auto",                     # "auto" | True | False (FeaturePool v4 embedded Sparse SVD)
    sparse_svd_rank=16,
    cat_ctr_rsfc=None,                     # None (False) | False | "auto" | True (CatCTRPool v3 RSFC)
    oblique_rank_gauss=None,               # None ("auto" on max/tabarena, False otherwise) | "auto" | True | False
    n_repeats=None,                        # None ("auto" on max/tabarena, 1 otherwise) | "auto" | int
    sparse_pruning="auto",                 # "auto" | True | False
    sparse_missing_threshold=0.95,
    sparse_gain_threshold=0.25,
    sparse_min_oof_gain=1e-4,
    rff_kernel=None,                       # None ("auto" on max/tabarena when compression=None, False otherwise) | "auto" | True | False
    rff_n_features=256,
    neural_tabular=None,                   # None ("auto" up to 3-config TabM-mini zoo on max/tabarena when compression=None, False otherwise) | "auto" | True | False
    neural_k=8,
    neural_hidden_dim=0,
    neural_max_epochs=120,
    multiclass_temperature="auto",         # "auto" | True | False
    successive_halving="auto",             # "auto" | True | False
    stage1_nfold=3,
    stage1_rounds=200,
    stage1_early_stopping=30,
    stage2_top_k=18,
    time_limit=None,                       # Optional soft wall-clock budget in seconds
    include_sparse_oblique=None,           # None ("auto" on max/tabarena when compression=None, False otherwise) | "auto" | True | False
)
```

Key methods on `DiverseEnsemble`: `fit(X, y, *, fold_ids=None, alphas=None)`, `select(method="nn_ridge", *, alphas=None, top_k=5, caruana_steps=50)`, `optimize_threshold(metric="f1", *, beta=1.0)`, `predict(X, *, raw_score=False, **kwargs)`, `predict_proba(X, **kwargs)`, `predict_classes(X, *, threshold=None, **kwargs)`, `to_booster()`, `compress(method, **kwargs)`, `transform_features(X)`, and `selected_summary()`.

| Symbol | Signature / Fields | Description |
| --- | --- | --- |
| `ModelSpec` | `ModelSpec(name, params={}, num_boost_round=None, oblique=False, early_stopping_rounds=None, rows=None, tomek=False, target_transform=None, sparse_pruned=False, archetype=None, mask_interactions=False)` | Candidate family specification for `DiverseEnsemble`. |
| `SelectionResult` | `method`, `weights`, `intercept`, `alpha`, `oof_metric`, `prediction_space`, `n_selected`, `fit_time_s` | Dataclass returned by `select_ensemble_weights()` and `DiverseEnsemble.select()`. |
| `default_diverse_specs` | `default_diverse_specs(task="binary", *, has_categoricals=False, include_oblique=True, include_imbalanced=False, preset="standard", na_rate=0.0, n_rows=0, nfold=5, min_class_count=0, num_boost_round=500, early_stopping_rounds=50, selector=None) -> List[ModelSpec]` | Built-in C++ adaptive diverse tree family catalog (`FLC_EnsembleDiverseFamiliesAdaptiveEx`). |
| `imbalanced_diverse_specs` | `imbalanced_diverse_specs(preset="standard") -> List[ModelSpec]` | Built-in C++ imbalance-aware tree family catalog (`FLC_EnsembleImbalancedFamilies`, presets `"fast"`, `"standard"`, `"automl"`, `"max"`, `"tabarena"`). |
| `select_ensemble_weights` | `select_ensemble_weights(oof_raw, y, *, task="binary", method="nn_ridge", fold_ids=None, alphas=None, top_k=5, caruana_steps=50, fit_intercept=True, sample_weight=None, num_threads=0) -> SelectionResult` | Fit sparse non-negative ensemble weights and optional intercept from an `(N, M)` OOF matrix. |

See [Diverse Ensembles & AutoML](../guides/diverse-ensembles-automl.md).

### `falcata.Ensemble`, `Bags`, `LogUniform`, `GroupKFold`, `TimeSeriesSplit` & Selection Helpers

| Symbol | Signature | Description |
| --- | --- | --- |
| `Ensemble` | `Ensemble(params, members=4, overrides=None, feature_sampling="per_member", pack="lockstep", num_boost_round=None)` | Batched single-GPU / CPU multi-member ensemble trainer (`fit`, `predict`, `to_booster`, `cost_report`). |
| `Bags` | `Bags(k, rows=None, seeds="per_member", base_seed=42, tomek_links=False, tomek_remove="majority", tomek_standardize=True)` | Member generator for `Ensemble`. |
| `LogUniform` | `LogUniform(low, high)` (`.sample(k, rng)`) | Log-uniform continuous hyperparameter sampler for `Ensemble(overrides=...)`. |
| `GroupKFold` | `GroupKFold(groups, k=5)` (`.fold_ids()`, `.split(...)`) | Native C++ balanced group cross-validation splitter (`FLC_BuildFoldIds`). |
| `TimeSeriesSplit` | `TimeSeriesSplit(n_splits=5, *, max_train_size=None, test_size=None, gap=0)` (`.split(...)`, `.fold_ranges(n_samples)`) | Native chronological expanding/rolling-window cross-validation splitter matching `sklearn.model_selection.TimeSeriesSplit` without requiring `scikit-learn`. |
| `merge_boosters` | `merge_boosters(boosters, *, weights=None, num_iterations=None, use_best_iteration=True, strided_members=False, intercept=0.0, class_intercepts=None) -> Booster` | Merge compatible single-output or multiclass Boosters into one native `Booster` with optional leaf scaling, strided multi-member output, and scalar or per-class intercept folding. |
| `fit_non_negative_ridge` | `fit_non_negative_ridge(X, y, *, alpha=1.0, fit_intercept=True, simplex=False, sample_weight=None, max_iter=2000, tol=1e-10, num_threads=0)` | Native C++ non-negative L2 ridge solver. |
| `fit_non_negative_logistic` | `fit_non_negative_logistic(X, y, *, alpha=0.01, fit_intercept=True, simplex=False, sample_weight=None, max_iter=500, tol=1e-8, num_threads=0)` | Native C++ Projected-Newton non-negative L2 logistic solver. |
| `fit_caruana_greedy` | `fit_caruana_greedy(X, y, *, metric="mse", max_steps=50, init_top_k=0, sample_weight=None, num_threads=0)` | Native C++ Caruana greedy forward ensemble selection (`"mse"`, `"logloss"`, `"roc_auc"`, `"pr_auc"`). |
| `fit_multiclass_temperature_cv` | `fit_multiclass_temperature_cv(logits, y, *, sample_weight=None, fold_ids=None, min_temperature=0.25, max_temperature=4.0, min_rel_improve=1e-4, max_iter=50, tol=1e-8, num_threads=0) -> Dict[str, Any]` | Native C++ CV-gated scalar temperature scaling for multiclass logits (`FLC_FitMulticlassTemperatureCV`). |
| `optimize_binary_threshold` | `optimize_binary_threshold(scores, y, *, metric="f1", beta=1.0, sample_weight=None) -> Dict[str, float]` | Exact $O(N \log N)$ C++ binary decision threshold optimizer (`"f1"`, `"fbeta"`, `"youden"`, `"mcc"`). |

See [Batched GPU Ensembles & All-Folds-at-Once CV](../guides/batched-ensembles.md).

---

## Imbalanced Learning & Unified Row Multiplicities

| Symbol | Signature | Description |
| --- | --- | --- |
| `Subsample` | `Subsample(fraction=0.8)` | Bernoulli row subsampling policy (`{0, 1}`). |
| `Bootstrap` | `Bootstrap()` | Poisson(1) bootstrap bagging policy (`0..255`). |
| `FoldMask` | `FoldMask(fold_ids, holdout_fold)` | Cross-validation holdout mask (`{0, 1}`). |
| `BalancedRUS` | `BalancedRUS(ratio=1.0, dynamic=False)` (`.resolve_ratio(y)`) | Random Undersampling policy (`ratio` float or `"auto"`; `dynamic=True` draws per-tree balanced subsets). |
| `BalancedROS` | `BalancedROS(ratio=1.0, stochastic=True)` (`.resolve_ratio(y)`) | Zero-copy Random Oversampling policy (`1..255` integer multiplicities). |
| `ImbalanceProfile` | `NamedTuple(minority_rate, minority_label, auto_ratio, is_imbalanced)` | Summary returned by `imbalance_profile()`. |
| `imbalance_profile` | `imbalance_profile(y, *, sample_weight=None, threshold=0.15) -> ImbalanceProfile` | Summarize binary class imbalance natively (`FLC_EnsembleImbalanceProfile`). |
| `build_row_mult` | `build_row_mult(y=None, *, num_data=None, rows=None, fold_ids=None, holdout_fold=None, base_mask=None, seed=42, stream_id=0, device="cpu") -> np.ndarray` | Build a unified `uint8` `row_mult` vector using stateless Philox4x32-10 RNG. |
| `compose_row_mult` | `compose_row_mult(*mults) -> np.ndarray` | Saturating elementwise product ($\min(255, \prod_k m_k[i])$) of `uint8` multiplicity vectors. |
| `find_tomek_links` | `find_tomek_links(X, y, *, standardize=True, remove="majority", device="auto") -> Tuple[np.ndarray, int, float]` | Exact 2-pass GPU/CPU Tomek-link detector returning `(keep_mult, num_links, elapsed_ms)`. |
| `find_tomek_links_cv` | `find_tomek_links_cv(X, y, fold_ids, *, standardize=True, remove="majority", device="auto") -> Tuple[np.ndarray, np.ndarray, int, float]` | CV-clean single-pass Tomek-link detector returning `(keep_mult, exempt_fold, num_links, elapsed_ms)`. |
| `prior_odds_shift` | `prior_odds_shift(true_prior, train_prior) -> float` | Exact Elkan (2001) log-odds shift $\log(\text{odds}(\pi_{\text{true}}) / \text{odds}(\pi_{\text{train}}))$. |
| `recalibrate_prior` | `recalibrate_prior(preds, *, true_prior, train_prior, is_raw_score=False) -> np.ndarray` | Recalibrate resampled binary predictions back to `true_prior`. |

See [Imbalanced Learning & Unified Row Multiplicities](../guides/imbalanced-learning.md).

---

## Lossless Forest Compression

| Symbol | Signature / Role | Description |
| --- | --- | --- |
| `compress` | `compress(model, method, **kwargs) -> CompressedModel` | Compress a `Booster`, `DiverseEnsemble`, or fitted `FalcataModel` using any registered method. |
| `available_compressors` | `available_compressors() -> Tuple[str, ...]` | Return sorted tuple of all registered compression method names and aliases. |
| `inspect_booster_structure` | `inspect_booster_structure(booster) -> EnsembleProfile` | Sub-millisecond C++ structural profile (`FLC_BoosterInspectStructure`). |
| `CompressedModel` | Base class (`.predict(...)`, `.stats`, `.method`, `.to_booster()`, `.save(path)`, `.load(path)`) | Common interface returned by all compressors. |
| `CompressorStats` | Dataclass (`method`, `compress_time_s`, `original_num_trees`, `original_num_nodes`, `original_num_leaves`, `original_size_bytes`, `compressed_size_bytes`, `extra`, `.compression_ratio`) | Compression summary metrics. |
| `EnsembleProfile` | Dataclass (`num_trees`, `total_nodes`, `total_leaves`, `min_leaves`, `max_leaves`, `max_depth`, `num_features`, `has_cat`, `has_oblique`, `is_linear`, `per_tree_leaves`, `is_single_output_axis_aligned`, `threshold_dedup_ratio`, `is_heterogeneous_for_hybrid`, ...) | Structural summary returned by `inspect_booster_structure()`. |
| `AutoCompressedModel` | Returned by `"auto"`, `"dynamic"`, `"optimal"`, `"hybrid"` (`.cpu_method`, `.gpu_method`, `.crossover_rows`, `.last_device_`, `.plan`, `.to_booster()`, `.to_bytes()`, `.from_bytes()`, `.save()`, `.load()`) | Unified C++ auto-compressed model with calibrated CPU↔CUDA router and `.flca` persistence. |
| `LosslessEncodedModel` | Returned by `"lossless-encoding"` (`.payload`, `.to_booster()`, `.clear_cache()`, `.to_bytes()`, `.from_bytes()`, `.save()`, `.load()`) | Painsky & Rosset entropy-coded `FENC` model (with `POOL` trailer for embedded pools). |
| `QuickScorerModel` | Returned by `"quickscorer"`, `"v-quickscorer"`, `"rapidscorer"` (`.variant`) | Threshold-sorted bitvector / AVX2 SIMD CPU model (supports embedded pools natively). |
| `AddModel` | Returned by `"add"` / `"algebraic-decision-diagram"` (`.mode`, `.to_bytes()`, `.from_bytes()`, `.save()`, `.load()`) | Reduced Ordered Algebraic Decision Diagram (`FADD`) model. |
| `BornAgainModel` | Returned by `"born-again"` (`.booster`, `.mode`, `.to_booster()`, `.num_trees()`, `.trees_to_dataframe()`, `.dump_model()`, `.save()`, `.load()`) | Single functionally identical Born-Again tree backed by a 1-tree `Booster`. |
| `CompiledFilGpuModel` | Returned by `"compiler-fil"` / `"fil"` (`.benchmark_device_kernel_ms(data, raw_score=False, repeats=30)`) | cuML FIL-style CUDA forest engine (supports embedded pools natively). |
| `CompiledCModel` | Returned by `"compiler-c"` / `"tl2cgen"` | GCC/Clang-compiled native C shared-library model. |
| `CompiledLlvmModel` | Returned by `"compiler-llvm"` / `"lleaves"` | Clang-compiled direct SSA LLVM IR model. |
| `CompiledTensorModel` | Returned by `"compiler-tensor"` / `"hummingbird"` | BLAS GEMM tensor-ops model. |

See [Lossless Forest Compression](../guides/forest-compression.md).

---

## Foreign Importers & Embedded Feature Pools

### `falcata.from_xgboost` & `falcata.from_catboost`

```python
falcata.from_xgboost(model, feature_names=None) -> Booster
falcata.from_catboost(model, feature_names=None) -> Booster
```

Exact conversion of XGBoost (`gbtree`/`dart`) and CatBoost (oblivious numeric) models into native Falcata `Booster`s. See [Model Formats & Importers](../guides/formats-and-compatibility.md).

### `falcata.ObliquePool`

```python
pool = falcata.ObliquePool(
    num_projections=256,
    density=3.0,              # scalar or sequence of densities e.g. (2.0, 3.0, 5.0)
    seed=0,
    sample_rows=100_000,
    rank_gauss=False,         # False | "auto" | True (v2 RankGauss view)
)
pool.fit(X, y=None, *, supervised_fraction=0.0, ridge_lambda=10.0)
X_aug = pool.fit_transform(X, dtype=None, *, y=None, supervised_fraction=0.0, ridge_lambda=10.0)
X_new_aug = pool.transform(X_new, dtype=None, *, check_schema=True)
pool.save(path)
pool = falcata.ObliquePool.load(path)
names = pool.feature_names(base_names=None)
```

Embed directly inside a `Booster` via `booster.set_oblique_pool(pool)`. See [Sparse Oblique Projections](../guides/advanced-features.md#sparse-oblique-projections-obliquepool).

### `falcata.CatCTRPool`

```python
ctr = falcata.CatCTRPool(
    max_order=2,                    # "auto", 0 (RSFC-only), 1 (1-way), or 2 (1-way + 2-way pairs)
    max_pairs="auto",               # "auto" or int >= 0
    pair_selection="supervised",    # "supervised" (target variance) or "unsupervised" (MI/joint-entropy)
    priors=(1.0, 10.0),             # "auto" or sequence of positive floats
    n_perms=1,
    seed=0,
    num_threads=0,
    max_rsfc_specs=0,               # > 0 enables v3 k-way Random Subset Feature Compression
    rsfc_min_gain=0.015,
)
X_tr_ctr = ctr.fit_transform(
    X_train,
    y_train,
    categorical_cols=None,
    numeric_cols=None,
    num_classes=1,
    sample_weight=None,
    fold_ids=None,
    copy_orig=True,
    dtype=np.float32,
)
X_te_ctr = ctr.transform(X_test, copy_orig=True, dtype=np.float32)
X_fold_ctr = ctr.transform_nested_fold(  # strictly nested fold-clean CTR aligned to pool schema
    X_train,
    y_train,
    fold_ids=fold_ids,
    target_fold=0,
    inner_nfold=8,                # explicit override (default: 4)
    copy_orig=False,
    dtype=np.float32,
)
ctr.save(path)                # or ctr.to_string()
ctr = falcata.CatCTRPool.load(path)  # or falcata.CatCTRPool.from_string(text)
```

Embed directly inside a `Booster` via `booster.set_cat_ctr_pool(ctr)`. See [CatBoost-Style Categorical CTR Pools](../guides/advanced-features.md#catboost-style-categorical-ctr-pools-catctrpool).

### `falcata.FeaturePool`

```python
fp = falcata.FeaturePool(
    max_interactions=24,
    max_groupby_pairs=8,
    groupby_prior=5.0,
    min_interaction_gain=0.015,
    max_freq_cols=0,               # > 0 enables v3 fold-clean frequency encoding
    min_freq_cardinality=2,
    enable_row_stats=False,        # True or bitmask enables v3 row-wise summaries
    enable_low_card_int_groupby=False,
    svd_rank=0,                    # > 0 enables v4 embedded Sparse Truncated SVD
    svd_max_terms=4096,
    svd_seed=42,
    num_threads=0,
)
X_tr_fe = fp.fit_transform(
    X_train,
    y_train,
    numeric_cols=None,
    categorical_cols=None,
    num_classes=1,
    fold_ids=None,
    copy_orig=True,
    dtype=np.float32,
)
if fp.is_fitted_:
    X_te_fe = fp.transform(X_test, copy_orig=True, dtype=np.float32)
    fp.save(path)             # or fp.to_string()
    fp = falcata.FeaturePool.load(path)  # or falcata.FeaturePool.from_string(text)
```

Embed directly inside a `Booster` via `booster.set_feature_pool(fp)` (when `fp.is_fitted_` is `True`). See [Native Feature Engineering Pool](../guides/advanced-features.md#native-feature-engineering-pool-featurepool-and-multi-scale-rff-kernel-rffkernelmodel).

### `falcata.RFFKernelModel`

```python
rff = falcata.RFFKernelModel(
    task="regression",        # "regression" | "binary" | "multiclass"
    num_class=1,              # 2..64 when task="multiclass"
    n_rff=256,                # 8..2048
    seed=42,
    lambdas=None,             # optional L2 grid
    max_iter=None,
    num_threads=0,
)
rff.fit_cv(X_train, y_train, fold_ids, sample_weight=None)
preds = rff.predict(X_test, raw_score=False, num_threads=None)
```

Native C++ multi-scale Random Fourier Feature Kernel Ridge / Kernel Logistic / Multiclass MM model (`FLC_RFFKernelFitCV` / `FLC_RFFKernelFitCVMulticlass` / `FLC_RFFKernelPredict` / `FLC_RFFKernelPredictMulticlass`).

### `falcata.NeuralTabularModel`

```python
nn = falcata.NeuralTabularModel(
    task="regression",        # "regression" | "binary" | "multiclass"
    num_class=1,              # 2..64 when task="multiclass"
    k_members=8,              # 1..16 BatchEnsemble sub-networks
    hidden_dim=0,             # 0 = auto
    max_epochs=120,
    patience=16,
    learning_rate=2e-3,
    weight_decay=1e-3,
    dropout=0.10,
    device_type="cuda",       # "cuda" | "cpu"
    seed=42,
    num_threads=0,
    time_limit=None,          # optional wall-clock budget in seconds
)
nn.fit_cv(X_num_train, X_cat_train, y_train, fold_ids)
preds = nn.predict(X_num_test, X_cat_test)
```

Zero-dependency native C++/CUDA TabM-mini BatchEnsemble MLP with per-fold 64-knot RankGauss numeric preprocessing, Periodic Sinusoidal Embeddings (PLR), and learned categorical embeddings (`FLC_NeuralTabularFitCVEx` / `FLC_NeuralTabularPredictEx`). See [Diverse Ensembles & AutoML](../guides/diverse-ensembles-automl.md).

---

## Anomaly Detection

### `falcata.IsolationForest`

```python
clf = falcata.IsolationForest(
    n_estimators=300,
    max_samples=256,
    max_depth=None,
    min_samples_leaf=1,
    split_axis="axis_aligned",  # "axis_aligned" | "sparse_oblique"
    oblique_num_features=None,
    contamination="auto",       # "auto" | float in (0, 0.5]
    device_type="cuda",         # "cuda" | "cpu"
    gpu_device_id=0,
    seed=42,
    num_threads=0,
)
clf.fit(X)
scores = clf.score_anomaly(X, device_type=None)      # (0, 1], higher = more anomalous
neg = clf.score_samples(X, device_type=None)         # -score_anomaly (scikit-learn convention)
dec = clf.decision_function(X, device_type=None)     # score_samples - offset_
preds = clf.predict(X, device_type=None)             # +1 inlier, -1 outlier
clf.save_model("detector.flif")                      # native FLIF binary file
clf2 = falcata.IsolationForest.load_model("detector.flif", device_type="cuda")
blob = clf.model_to_bytes()                          # in-memory FLIF bytes (also powers pickle & deepcopy)
clf3 = falcata.IsolationForest.from_bytes(blob, device_type="cpu")
clf.close()
```

See [GPU-Native Isolation Forests](../guides/advanced-features.md#7-gpu-native-isolation-forests-isolationforest).

---

## Callbacks

| Callback / Class | Signature | Purpose |
| --- | --- | --- |
| `early_stopping` | `early_stopping(stopping_rounds, first_metric_only=False, verbose=True, min_delta=0.0, min_iterations=0)` | Stop training when validation metric stops improving for `stopping_rounds`. |
| `log_evaluation` | `log_evaluation(period=1, show_stdv=True)` | Log evaluation metrics every `period` iterations. |
| `record_evaluation` | `record_evaluation(eval_result)` | Record evaluation history into the provided `dict`. |
| `reset_parameter` | `reset_parameter(**kwargs)` | Update parameters per iteration via a list or `callable(iteration) -> value` (e.g., learning-rate decay). |
| `EarlyStopException` | `EarlyStopException(best_iteration, best_score)` | Exception raised internally by custom early-stopping callbacks. |
| `CallbackEnv` *(in `falcata.callback`)* | — | Dataclass passed into callbacks (`model`, `params`, `iteration`, `begin_iteration`, `end_iteration`, `evaluation_result_list`). |

---

## Plotting Helpers

Requires `falcata[plotting]` (`matplotlib` and, for tree graphs, `graphviz`):

- `plot_importance(booster, ax=None, importance_type="auto", max_num_features=None, ...)`
- `plot_metric(booster, metric=None, dataset_names=None, ax=None, ...)` — accepts an `evals_result` dict (from `record_evaluation`) or a fitted `FalcataModel` estimator (not a raw `Booster`)
- `plot_split_value_histogram(booster, feature, bins=None, ax=None, ...)`
- `plot_tree(booster, ax=None, tree_index=0, show_info=None, orientation="horizontal", example_case=None, ...)`
- `create_tree_digraph(booster, tree_index=0, show_info=None, orientation="horizontal", example_case=None, ...)`

---

## Utilities, Pickle Control & Exceptions

| Symbol | Description |
| --- | --- |
| `set_pickle_format(fmt)` / `get_pickle_format()` | Select `"falb"` (default) or `"text"` payload format for `pickle` serialization of `Booster`s. |
| `register_logger(logger, info_method_name="info", warning_method_name="warning")` | Route Falcata C++ log messages into a Python logger (such as `logging.getLogger(...)`). |
| `Sequence` | Abstract base class (`__getitem__`, `__len__`, `batch_size`) for streaming chunked data into `Dataset`. |
| `FalcataError` *(in `falcata.basic`)* | Base exception raised for native library errors. |
| `FalcataDeprecationWarning` *(in `falcata.basic`)* | `FutureWarning` subclass for deprecated APIs. |
