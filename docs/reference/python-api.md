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
    era=None,
    constraint_group=None,
)
```

- **Supported `data` types**: NumPy 2-D arrays, GPU device arrays (`__cuda_array_interface__`: CuPy, PyTorch CUDA tensors), pandas DataFrames, Polars DataFrames, PyArrow Tables/RecordBatchReaders, SciPy CSR/CSC sparse matrices, text/binary file paths (`str`/`Path`), lists of arrays/files, or `falcata.Sequence` objects.
- **Validation sets**: Always pass `reference=dtrain` (or call `dtrain.create_valid(...)`) so validation data shares the training bin boundaries.

| Method | Description |
| --- | --- |
| `construct()` | Materialize bin mappers and binned columns immediately (otherwise constructed lazily on first `train()`). |
| `create_valid(data, label=None, weight=None, group=None, init_score=None, params=None, position=None, label_upper_bound=None, era=None, constraint_group=None)` | Create a validation `Dataset` aligned to `self`'s bins. |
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
| `set_era(era)` / `get_era()` | Set or retrieve integer era IDs (for era splitting, `era_corr` / `era_sharpe`, and per-era feature-neutral boosting). |
| `set_constraint_group(constraint_group)` / `get_constraint_group()` | Set or retrieve binary protected-group indicators (for `fairgbm` fairness-constrained boosting and disparity metrics). |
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
| `set_feature_views(datasets)` | Attach rotating per-tree `Dataset` feature views (for CatBoost-style ordered/per-tree views). |
| `eval(data, name, feval=None)` / `eval_train(feval=None)` / `eval_valid(feval=None)` | Evaluate built-in and/or custom metrics. |
| `refit(data, label, decay_rate=0.9, ...)` | Update leaf values of existing tree structures on new data. |
| `refit_many(data, targets, decay_rate=0.9, ...)` | `refit` to several targets on the same data, binning it and computing the leaves once. Returns one `Booster` per target, without training data. |
| `shuffle_models(start_iteration=0, end_iteration=-1)` | Shuffle tree order within the specified iteration range. |
| `current_iteration()` / `num_trees()` / `num_model_per_iteration()` | Query iteration count, total trees, and trees per iteration. |
| `num_feature()` / `feature_name()` | Query feature count and names. |
| `feature_importance(importance_type="split", iteration=None, per_output=False)` | Return `"split"` or `"gain"` feature importance array; with `per_output=True`, one row per target or class (`"gain"` only for `tree_mode="vector_leaf"`). |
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
    pred_interactions=False,  # pairwise TreeSHAP interaction tensor (N, F+1, F+1)
    data_has_header=False,
    validate_features=False,
    device=None,              # None (auto) | "cuda" | "metal" | "cpu"
    deterministic=None,       # None | True (tree order) | False (pairwise GPU)
    **kwargs,
)
```

Additional uncertainty prediction methods on `Booster`:

| Method | Description |
| --- | --- |
| `predict_virtual_ensemble(data, virtual_ensembles_count=10, predict_type="total_uncertainty", ...)` | Single-pass virtual-ensemble uncertainty or member predictions: `predict_type="total_uncertainty"` (aliases `"TotalUncertainty"`, `"uncertainty"`) returns aggregated uncertainty summaries (e.g., `[mean, knowledge_var, data_var]` for `rmse_with_uncertainty` or `[mean, knowledge_var]` for scalar regression), and `"virt_ensembles"` (aliases `"VirtEnsembles"`, `"members"`) returns per-member predictions. |
| `predict_pgbm(data, *, start_iteration=0, num_iteration=None, tree_correlation=None, init_var=None, ...)` | Return `(mean, variance)` via PGBM leaf variance propagation (`pgbm_leaf_variance=True`). |
| `predict_pgbm_interval(data, *, alpha=0.1, ...)` | Return `(mean, lower, upper)` Gaussian prediction intervals from PGBM `(mean, variance)`. |
| `calibrate_pgbm(data, label, *, sample_weight=None, ..., update_booster=True, ...)` | Optimize PGBM `tree_correlation` on a validation set by minimizing NLL. |
| `predict_dist_interval(data, *, alpha=0.1, family=None, ...)` | Return `(point, lower, upper)` analytical prediction intervals for `objective="distributional"` models. |

See [GPU Inference & `predict_many`](../guides/gpu-inference.md) and [Apple Silicon & Metal Backend](../guides/apple-silicon-metal.md) for full details on `device`, `deterministic`, device arrays, zero-copy `MTLBuffer` inference, and `Booster.cuda_predict_stats`.

#### Serialization & Native Export Methods

| Method | Description |
| --- | --- |
| `save_model(filename, num_iteration=None, start_iteration=0, importance_type="split", format="auto", **binary_kwargs)` | Save to `.falb` or LightGBM text (`format="auto"|"falb"|"txt"`). |
| `model_to_binary(num_iteration=None, start_iteration=0, importance_type="split", with_stats=False, with_diagnostics=False, f32_leaves=False, compress_level=6)` | Serialize to FALB `bytes` (or `FLCC` for composite boosters; natively supports pure and mixed `linear_tree` models). |
| `model_from_binary(model_bin)` | Load booster in-place from FALB or `FLCC` `bytes`. |
| `model_to_string(num_iteration=None, start_iteration=0, importance_type="split")` | Serialize to LightGBM `version=v4` (or `composite`) text string. |
| `model_from_string(model_str)` | Load booster in-place from a LightGBM or `composite` text string. |
| `shap_explanation(data, start_iteration=0, num_iteration=None, *, output_names=None, **predict_kwargs)` | TreeSHAP contributions as a `shap.Explanation` over the input columns (requires optional `shap`). Exact, except that a model with embedded pools has the exact values of its computed features divided over their source columns by a fixed rule. Also on the scikit-learn estimators and `DiverseEnsemble`. |
| `export_onnx(filename=None, start_iteration=0, num_iteration=None, model_name="falcata_model", raw_score=False)` | Zero-dependency native C++ ONNX-ML `TreeEnsemble` export (returns `bytes` and optionally writes `filename`). |
| `export_treelite_json(filename=None, start_iteration=0, num_iteration=None, expand_pools=True, raw_score=False)` | Zero-dependency native C++ Treelite v4/v5 JSON export (returns `str` and optionally writes `filename`). |
| `to_treelite(start_iteration=0, num_iteration=None, expand_pools=True, raw_score=False)` | Return a live `treelite.Model` constructed from `export_treelite_json()` (requires optional `treelite` package). |
| `to_lightgbm(num_iteration=None, start_iteration=0, importance_type="split")` | Return a stock `lightgbm.Booster` that predicts the same values, or raise `FalcataError` when LightGBM cannot represent the model (requires optional `lightgbm`). Also on the scikit-learn estimators. See [Using Falcata with Other Tools](../guides/other-tools.md). |
| `export_pmml(filename=None, start_iteration=0, num_iteration=None, model_name="falcata_model", raw_score=False)` | Zero-dependency native C++ PMML 4.4 XML export (returns `str` and optionally writes `filename`). |
| `export_fpga(out_dir, *, target="generic", clock_ns=4.0, input="float32", frac_bits="auto", tolerance=1e-6, reload="none", share_comparators=True, axi_stream=False, emit_argmax=False, **kwargs)` | Compile to synthesisable Verilog-2001 FPGA RTL, golden testbench, and `report.json` (`FLC_BoosterExportFpga`). Also available as `falcata.export_fpga(booster, out_dir, ...)`. |
| `is_composite` / `composite_kind` | Properties indicating whether the booster is a native C++ `CompositeBoosting` (`"additive_residual"`, `"l2_residual_stack"`, or `"hybrid_additive"`). |
| `Booster.create_composite_additive(primary, secondary, *, clip_bounds=None, fallback_intercept=0.0, objective=None)` | Compile an additive-residual (optionally clipped) `CompositeBoosting` booster in C++ with single-pass `ConvertOutput`. |
| `Booster.create_composite_l2_stack(l1_strided, l2_residual, *, weights, intercept=0.0, sig_scale=1.0, top_col_indices=(), objective=None)` | Compile an L2 residual stacked `CompositeBoosting` booster in C++ with native L2 meta-feature assembly and single-pass `ConvertOutput`. |
| `Booster.create_signed_magnitude(size, direction, *, magnitude_cap=None)` | Combine an L2 size booster and a `cross_entropy` direction booster into one signed booster, `min(max(0, size), cap) * (2 * q - 1)`, combined per output before averaging (`FLCC` v3). |
| `Booster.create_composite_hybrid(*, num_raw_features=0, primary=None, linear=None, linear_weight=1.0, linear_clip_bounds=None, log1p_terms=(), rff_model=None, rff_weight=1.0, rff_col_indices=None, neural_terms=(), neural_group_ids=None, signed_magnitude_terms=(), scalar_intercept=0.0, class_intercepts=None, temperature=1.0, is_binary=False, num_classes=1, objective=None, pandas_categorical=None)` | Compile a hybrid additive `CompositeBoosting` (`FLCC` v2) booster combining optional GBDT, clipped/weighted linear trees, `log1p` Duan-smearing GBDTs, `RFFKernelModel`, `NeuralTabularModel` terms, intercepts, and temperature scaling in C++. |
| `RFFKernelModel.to_bytes(*, col_indices=None, intercept=0.0)` / `RFFKernelModel.from_bytes(data)` | Deterministic native `FLRF` binary serialization and deserialization for fitted regression, binary, and multiclass `RFFKernelModel` instances. |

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
    feature_views=None,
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
    device=None,
    **kwargs,
) -> List[Any]
```

Runs multiple `(booster, data)` prediction jobs in one call. On the GPU, jobs share launches and a shared host input matrix is copied to VRAM only once; on the CPU (`device="cpu"`, or `device=None` without a usable GPU), small jobs run side by side across threads. See [GPU Inference & `predict_many`](../guides/gpu-inference.md).

---

## Scikit-Learn Estimators

All estimators are lazily imported when accessed on `falcata` (requires `falcata[scikit-learn]`):

- `FalcataModel` (alias `LGBMModel`) — Base estimator
- `FalcataRegressor` (alias `LGBMRegressor`) — Regression estimator
- `FalcataClassifier` (alias `LGBMClassifier`) — Binary & multiclass classification (`predict`, `predict_proba`, `decision_function`, `classes_`, `n_classes_`)
- `FalcataRanker` (alias `LGBMRanker`) — Learning-to-rank (`fit(..., group=..., eval_at=(1, 2, 3, 4, 5))`)
- `FalcataIsolationForest` — Outlier detection, see [Anomaly Detection](#falcatafalcataisolationforest)

### Shared Constructor Parameters

These apply to all estimators above except `FalcataIsolationForest`.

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
    compression=None,
    compression_kwargs=None,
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
    l2_eval_mode="fast",                   # "fast" (shared-L1 OOF gate) | "nested" (strictly outer-label-isolated nested CV gate, ~(nfold+1)x cost)
    batch_mode="all_at_once",              # "all_at_once" | "by_family"
    device_type=None,                      # None (picks a usable GPU, else the CPU) | "cuda" | "metal" | "cpu"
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
    cat_high_card_threshold=255,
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
| `ModelSpec` | `ModelSpec(name, params={}, num_boost_round=None, oblique=False, early_stopping_rounds=None, rows=None, tomek=False, target_transform=None, sparse_pruned=False, archetype=None, mask_interactions=False, target_transform_params=None, signed_magnitude=None)` | Candidate family specification for `DiverseEnsemble`. `target_transform` is `"log1p"`, `"asinh"` (`{"scale": s}`), `"clip"` (`{"lo": a, "hi": b}`) or `"clip_excess"` (`{"threshold": c}`); see [Robust Target Transforms](../guides/diverse-ensembles-automl.md#robust-target-transforms) and [Clipped Target Plus Excess](../guides/diverse-ensembles-automl.md#clipped-target-plus-excess). |
| `SignedMagnitude` | `SignedMagnitude(cap=None, positive=None, negative=None)` | Options of a two-model signed candidate (`ModelSpec.signed_magnitude`): magnitude bound and optional separate upward and downward magnitudes. |
| `build_signed_magnitude_targets` | `build_signed_magnitude_targets(y=None, *, positive=None, negative=None, weight=None, cap=None) -> (size, direction, direction_weight)` | Training targets of the size and direction models (`FLC_BuildSignedMagnitudeTargets`). |
| `SelectionResult` | `method`, `weights`, `intercept`, `alpha`, `oof_metric`, `prediction_space`, `n_selected`, `fit_time_s` | Dataclass returned by `select_ensemble_weights()` and `DiverseEnsemble.select()`. |
| `default_diverse_specs` | `default_diverse_specs(task="binary", *, has_categoricals=False, include_oblique=True, include_imbalanced=False, preset="standard", na_rate=0.0, n_rows=0, nfold=5, min_class_count=0, num_boost_round=500, early_stopping_rounds=50, selector=None) -> List[ModelSpec]` | Built-in C++ adaptive diverse tree family catalog (`FLC_EnsembleDiverseFamiliesAdaptiveEx`). |
| `imbalanced_diverse_specs` | `imbalanced_diverse_specs(preset="standard") -> List[ModelSpec]` | Built-in C++ imbalance-aware tree family catalog (`FLC_EnsembleImbalancedFamilies`, presets `"fast"`, `"standard"`, `"automl"`, `"max"`, `"tabarena"`). |
| `select_ensemble_weights` | `select_ensemble_weights(oof_raw, y, *, task="binary", method="nn_ridge", fold_ids=None, alphas=None, top_k=5, caruana_steps=50, fit_intercept=True, sample_weight=None, num_threads=0) -> SelectionResult` | Fit sparse non-negative ensemble weights and optional intercept from an `(N, M)` OOF matrix. With the `"pearson_*"` methods, `alphas` holds shrinkage values and `oof_metric` is a correlation (higher is better). |

See [Diverse Ensembles & AutoML](../guides/diverse-ensembles-automl.md).

### `falcata.cross_fit_teacher` & `CrossFitTeacherResult`

```python
falcata.cross_fit_teacher(
    X, y, Z,
    *,
    alpha,                          # share of the teacher in the targets, 0 to 1 (no default)
    student_params=None,
    teacher_params=None,
    num_boost_round=100,
    teacher_num_boost_round=100,
    z_available=None,               # rows where Z was measured; None: all
    weight=None,
    groups=None,
    fold_ids=None,                  # at least three folds
    nfold=None,                     # None: 5
    seed=0,
    final_student=True,
    extra_X=None, extra_Z=None,     # training examples without a label
    extra_parents=None,             # rows of X they were made from, or
    extra_groups=None,              # their groups
    extra_weight=None,
) -> CrossFitTeacherResult
```

Trains squared-loss students on `X` from labels mixed with a cross-fitted teacher on `[X, Z]`, where `Z` exists for
training rows only (`FLC_CrossFitTeacherTrain`). The result holds `student` (trained on all rows), `fold_students`,
`oof_predictions` in input row order, `fold_ids`, `outer_targets`, `final_targets` and `stats`. Early stopping, sparse
matrices and other objectives are refused. `extra_X` and `extra_Z` add examples that only the teacher labels
(`FLC_CrossFitTeacherTrainEx`); the result then also holds `extra_fold_ids`, `outer_extra_targets` and
`final_extra_targets`. See
[Cross-fitted teachers](../guides/diverse-ensembles-automl.md#cross-fitted-teachers-with-training-only-features).

### `falcata.Ensemble`, `Bags`, `LogUniform`, `GroupKFold`, `TimeSeriesSplit` & Selection Helpers

| Symbol | Signature | Description |
| --- | --- | --- |
| `Ensemble` | `Ensemble(params, members=4, overrides=None, feature_sampling="per_member", pack="lockstep", num_boost_round=None)` | Batched single-GPU / CPU multi-member ensemble trainer (`fit`, `predict`, `to_booster`, `cost_report`). |
| `Bags` | `Bags(k, rows=None, seeds="per_member", base_seed=42, tomek_links=False, tomek_remove="majority", tomek_standardize=True)` | Member generator for `Ensemble`. |
| `LogUniform` | `LogUniform(low, high)` (`.sample(k, rng)`) | Log-uniform continuous hyperparameter sampler for `Ensemble(overrides=...)`. |
| `GroupKFold` | `GroupKFold(groups, k=5)` (`.fold_ids()`, `.split(...)`) | Native C++ balanced group cross-validation splitter (`FLC_BuildFoldIds`). |
| `TimeSeriesSplit` | `TimeSeriesSplit(n_splits=5, *, max_train_size=None, test_size=None, gap=0)` (`.split(...)`, `.fold_ranges(n_samples)`) | Native chronological expanding/rolling-window cross-validation splitter matching `sklearn.model_selection.TimeSeriesSplit` without requiring `scikit-learn`. |
| `merge_boosters` | `merge_boosters(boosters, *, weights=None, num_iterations=None, use_best_iteration=True, strided_members=False, intercept=0.0, class_intercepts=None) -> Booster` | Merge compatible single-output or multiclass Boosters into one native `Booster` with optional leaf scaling, strided multi-member output, and scalar or per-class intercept folding. |
| `fit_group_balanced_blend` | `fit_group_balanced_blend(oof_raw, groups, *, candidate_ids=None, exclude=(), standardize_members=False, standardize_groups=False, group_weights=None, member_weights=None, y=None, fold_ids=None, sample_weight=None, num_threads=0) -> GroupBlendResult` | Fixed regression blend with equal mass per group of candidates, optional standardization at either level, flattened to `weights` and one `intercept`. |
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

## Foreign Importers, Native Export & Embedded Feature Pools

### `falcata.from_xgboost`, `falcata.from_catboost` & `falcata.export_fpga`

```python
falcata.from_xgboost(model, feature_names=None) -> Booster
falcata.from_catboost(model, feature_names=None) -> Booster
falcata.export_fpga(
    model,
    out_dir,
    *,
    target="generic",          # "generic" | "xilinx_xc7" | "ecp5" | "gowin"
    clock_ns=4.0,
    input="float32",           # "float32" | "binned"
    frac_bits="auto",
    tolerance=1e-6,
    reload="none",             # "none" | "leaves"
    share_comparators=True,
    calibration_data=None,
    max_calib_rows=256,
    num_synthetic_rows=256,
    start_iteration=0,
    num_iteration=None,
    adder_levels_per_stage=1,
    axi_stream=False,
    emit_argmax=False,
    seed=42,
    write_test_vectors=True,
) -> Dict[str, Any]
```

Exact import of XGBoost (`gbtree`/`dart`) and CatBoost (oblivious numeric) models into native Falcata `Booster`s, plus first-class synthesisable Verilog-2001 FPGA RTL export (`FLC_BoosterExportFpga`). See [Model Formats, Importers & Native Export](../guides/formats-and-compatibility.md).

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
    device="cpu",                   # "cpu" | "cuda"
    gpu_device_id=0,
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
    device=None,
    gpu_device_id=None,
)
X_te_ctr = ctr.transform(X_test, copy_orig=True, dtype=np.float32)
X_fold_ctr = ctr.transform_nested_fold(  # strictly nested fold-clean CTR aligned to pool schema
    X_train,
    y_train,
    fold_ids=fold_ids,
    target_fold=0,
    inner_nfold=8,                # explicit override (default: 4)
    sample_weight=None,
    seed=None,
    copy_orig=False,
    dtype=np.float32,
)
ctr.save(path)                # or ctr.to_string()
ctr = falcata.CatCTRPool.load(path)  # or falcata.CatCTRPool.from_string(text)
```

`transform` also takes `device="cpu"`, `"cuda"`, `"metal"` or `"auto"`, and `gpu_device_id`. By default a pool fitted with `device="cuda"` transforms on the CPU, so that it also works on a machine without a GPU; pass `device="cuda"` to use the GPU. `"auto"` chooses between CPU and Metal. On an RTX 5090, CUDA was faster than a 24-thread CPU from about 100,000 rows.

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

`transform` also takes `device="cpu"`, `"cuda"`, `"metal"` or `"auto"`, and `gpu_device_id`. By default a pool fitted with `device="cuda"` transforms on the CPU, so that it also works on a machine without a GPU; pass `device="cuda"` to use the GPU. `"auto"` chooses between CPU and Metal. On an RTX 5090, CUDA was about as fast as a 24-thread CPU for large tables, and slower for small ones.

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
    device_type="auto",       # "auto" | "cuda" | "metal" | "cpu"
    seed=42,
    num_threads=0,
    time_limit=None,          # optional wall-clock budget in seconds
)
nn.fit_cv(X_num_train, X_cat_train, y_train, fold_ids)
preds = nn.predict(X_num_test, X_cat_test)
```

Zero-dependency native C++/CUDA/Metal TabM-mini BatchEnsemble MLP with per-fold 64-knot RankGauss numeric preprocessing, Periodic Sinusoidal Embeddings (PLR), and learned categorical embeddings (`FLC_NeuralTabularFitCVEx2` / `FLC_NeuralTabularPredictEx2`). See [Diverse Ensembles & AutoML](../guides/diverse-ensembles-automl.md).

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
    device_type="cuda",         # "cuda" | "metal" | "cpu" | "auto"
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

### `falcata.FalcataIsolationForest`

The same forest as a scikit-learn estimator, for use in a `Pipeline` or `GridSearchCV` (requires `falcata[scikit-learn]`). It takes the parameters of `sklearn.ensemble.IsolationForest` plus `max_depth`, `min_samples_leaf`, `split_axis`, `oblique_num_features`, `device_type` (default `"cpu"`) and `gpu_device_id`. `fit` accepts `sample_weight` but ignores it, with a warning.

```python
import numpy as np
import falcata
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X = np.random.default_rng(0).normal(size=(500, 4))
X[:5] += 8.0  # five outliers

model = make_pipeline(StandardScaler(), falcata.FalcataIsolationForest(contamination=0.01, random_state=0))
labels = model.fit(X).predict(X)     # +1 inlier, -1 outlier
scores = model.decision_function(X)  # negative for outliers
```

---

## Specialized Native Models & Uncertainty Quantification

### Random Forests & Extra Trees (`FalcataRandomForestClassifier`, `FalcataExtraTreesClassifier` & `ranger`)

`FalcataRandomForestClassifier`, `FalcataRandomForestRegressor`, `FalcataExtraTreesClassifier` and `FalcataExtraTreesRegressor` replace the scikit-learn classes `RandomForest*` and `ExtraTrees*`, with the same defaults for the size and shape of the trees. They take one target, and `criterion`, `oob_score`, `warm_start` and some others are not available. `n_jobs=None` uses all threads. Features are binned first (`max_bin=254`), and `random_state=None` is a fixed seed. The docstrings list more differences. Training runs on CPU, CUDA and Metal; models trained with Metal predict on the CPU.

`falcata.ranger(X, y, *, num_trees=500, mtry=None, ...)` follows the function `ranger()` of the R package ranger, with its parameter names and split rules. It returns a fitted `FalcataRandomForestRegressor`, or a `FalcataRandomForestClassifier` for text or boolean labels. For numeric class labels, set `classification=True` or `probability=True`. With `replace=False`, set `sample_fraction` yourself: it stays 1.0, while R uses 0.632.

```python
import numpy as np
import falcata

rng = np.random.default_rng(0)
X = rng.normal(size=(500, 5))
y = (X[:, 0] + X[:, 1] > 0).astype(int)
forest = falcata.FalcataRandomForestClassifier(n_estimators=200, random_state=0).fit(X, y)
proba = forest.predict_proba(X)
rf = falcata.ranger(X, X[:, 0] + X[:, 1], num_trees=200, importance="permutation")
print(rf.oob_prediction_error_, rf.feature_importances_)
```

### Glass-Box Explainable Boosting (`EBMRegressor` & `EBMClassifier`)

```python
ebm = falcata.EBMRegressor(  # or falcata.EBMClassifier(...)
    *,
    max_bins=256,
    max_interaction_bins=32,
    outer_bags=8,
    validation_size=0.15,
    max_rounds=2000,
    max_interaction_rounds=500,
    early_stopping_rounds=50,
    learning_rate=0.01,
    interaction_learning_rate=None,
    max_leaves=3,
    max_interaction_leaves=4,
    min_samples_leaf=2,
    min_hessian_leaf=0.001,
    l2_reg=1.0,
    interactions=10,
    shuffle_features=True,
    purify=True,
    categorical_features=None,
    monotone_constraints=None,
    device="auto",            # "auto" | "cuda" | "metal" | "cpu"
    gpu_device_id=0,
    random_state=42,
    n_jobs=0,
)
```

Key methods/properties: `fit()`, `predict()`, `score()`, `predict_proba()` / `decision_function()` / `classes_` (`EBMClassifier`), `explain_global()`, `explain_local()`, `save_model()`, `load_model()`, `close()`, `intercept_`, `term_names_`, `term_features_`, `term_importances_`.

### Random Survival Forests (`RandomSurvivalForest`)

```python
rsf = falcata.RandomSurvivalForest(
    n_estimators=100,
    max_depth=10,
    max_leaves=64,
    max_bins=255,
    max_time_grid=256,
    min_samples_leaf=10,
    min_events_leaf=3,
    criterion="logrank",      # "logrank" | "logrank_score" | "breslow" | "c_index" | "maxstat"
    bootstrap=True,
    subsample_fraction=0.632,
    colsample_fraction=None,
    honest=False,
    honest_fraction=0.5,
    oob_score=False,
    device="cpu",             # "cpu" | "cuda" | "metal" | "auto"
    gpu_device_id=0,
    random_state=42,
    n_jobs=0,
    maxstat_minprop=0.1,      # criterion="maxstat" only
    maxstat_alpha=0.5,        # criterion="maxstat" only
    feature_blocks=None,      # block id of each feature
    block_weights=None,
    block_mtry=None,
)
```

Key methods/helpers: `fit(X, time, event)`, `predict(X)` (risk), `predict_cumulative_hazard_function(X)`, `predict_survival_function(X)`, `score(X, time, event)`, `save_model()`, `load_model()`, plus metrics `concordance_index(time, event, risk_score, sample_weight=None)` and `integrated_brier_score(train_time, train_event, test_time, test_event, survival_probs, time_grid)`.

Two more helpers work with the risk scores of any model:

- `uno_concordance_index(train_time, train_event, test_time, test_event, risk_score, tau=None)` — Uno's concordance index, which corrects for censoring with the training data. With a positive `tau`, only events before that time count.
- `cox_predict_survival_function(train_time, train_event, train_log_risk, test_log_risk=None, sample_weight=None, max_time_grid=0)` — Turns the raw scores of a Cox model into survival curves. It returns `(time_grid, chf, survival_probs)`; the last two have one row per test row and one column per time.

```python
import numpy as np
import falcata

rng = np.random.default_rng(0)
X = rng.normal(size=(600, 5))
time = rng.exponential(np.exp(-X[:, 0]))
event = rng.random(600) < 0.7
label = np.where(event, time, -time)  # survival_cox: a negative label is a censored time

params = {"objective": "survival_cox", "verbosity": -1}
booster = falcata.train(params, falcata.Dataset(X[:400], label=label[:400]), num_boost_round=50)
train_risk = booster.predict(X[:400], raw_score=True)
test_risk = booster.predict(X[400:], raw_score=True)

c_index = falcata.uno_concordance_index(time[:400], event[:400], time[400:], event[400:], test_risk)
time_grid, chf, survival = falcata.cox_predict_survival_function(time[:400], event[:400], train_risk, test_risk)
```

### Causal & Uplift Forests (`CausalForest` & `UpliftForest`)

```python
cf = falcata.CausalForest(
    *,
    n_estimators=200,
    max_depth=8,
    max_leaves=64,
    max_bins=255,
    min_samples_leaf=10,
    min_treatment_leaf=5,
    criterion="grf",          # UpliftForest defaults to criterion="kl", aggregation="tree_mean"
    honest=True,
    honest_fraction=0.5,
    subsample_fraction=0.5,
    colsample_fraction=1.0,
    alpha_imbalance=0.05,
    stabilize_splits=True,
    normalization_penalty=False,
    ci_group_size=2,
    aggregation="grf",        # "grf" | "tree_mean"
    orthogonalize=True,
    nuisance_folds=5,
    nuisance_params=None,
    device_type="auto",       # "auto" | "cuda" | "metal" | "cpu"
    gpu_device_id=0,
    seed=42,
    num_threads=0,
)
```

Key methods/helpers: `fit(X, y, treatment, *, sample_weight=None, y_hat=None, w_hat=None)`, `predict(X, *, return_std=False, aggregation=None, device=None)` (CATE / uplift), `predict_interval(X, *, alpha=0.05, aggregation=None, device=None)`, `ate(X, *, alpha=0.05, aggregation=None, device=None)`, `save()` / `load()` / `to_bytes()` / `from_bytes()`, plus uplift metrics `qini_auc_score(y_true, uplift_pred, treatment, *, normalize=True)`, `auuc_score(y_true, uplift_pred, treatment, *, normalize=True)`, and `uplift_at_k(y_true, uplift_pred, treatment, *, k=0.3)`.

### Categorical-Set Decision Forests (`CatSetForest`)

```python
csf = falcata.CatSetForest(
    *,
    objective="regression",   # "regression" | "binary" | "multiclass"
    boosting_type="gbdt",     # "gbdt" | "rf"
    num_class=None,
    n_estimators=100,
    max_depth=6,
    max_leaves=31,
    max_bins=255,
    min_samples_leaf=5,
    min_sum_hessian_leaf=0.001,
    min_gain_to_split=0.0,
    learning_rate=0.1,
    lambda_l1=0.0,
    lambda_l2=1.0,
    subsample=1.0,
    colsample_bytree=1.0,
    min_token_count=2,
    max_selected_items=0,
    item_sampling_ratio=1.0,
    min_item_frequency=0.0,
    device="auto",            # "auto" | "cuda" | "metal" | "cpu"
    gpu_device_id=0,
    random_state=42,
    n_jobs=0,
)
```

Key methods: `fit(X_sets, y, *, X_num=None, sample_weight=None, vocab_sizes=None)`, `predict(X_sets, *, X_num=None, raw_score=False, device=None)`, `predict_proba(X_sets, *, X_num=None, device=None)`, `save_model()`, `load_model()`, `to_bytes()`, `from_bytes()`.

### Conformal Prediction (`ConformalRegressor`, `ConformalClassifier`), IBUG (`IBUGRegressor`) & Hurdle Reconciliation (`reconcile_hurdle`)

| Symbol | Signature | Description |
| --- | --- | --- |
| `ConformalRegressor` | `ConformalRegressor(model=None, *, method="split", eps=1e-6, sigma_source="auto", virtual_ensembles_count=10, quantile_columns=None, num_threads=0)` | Distribution-free regression intervals (`method`: `"split"`, `"normalized"`, `"cqr"`, `"cqr_r"`, `"cv_plus"`, `"normalized_cv_plus"`, `"cqr_cv_plus"`, `"cqr_r_cv_plus"`; NexCP exponential decay / weighted calibration is enabled via `decay` or `sample_weight` on `calibrate*` / `fit_cv`); methods: `calibrate`, `calibrate_predictions`, `calibrate_cv`, `fit_cv`, `quantile`, `predict_interval`, `predict_interval_from_predictions`. |
| `ConformalClassifier` | `ConformalClassifier(model=None, *, method="aps", lambda_reg=0.01, k_reg=1, randomized=True, allow_empty_sets=True, seed=42, num_threads=0)` | Conformal prediction sets (`method`: `"lac"` / `"score"`, `"aps"`, `"raps"`; NexCP weighting via `decay` or `sample_weight` on `calibrate` / `calibrate_probs`); methods: `calibrate`, `calibrate_probs`, `quantile`, `predict_sets`, `predict_sets_from_probs`. |
| `conformal_quantile` | `conformal_quantile(scores, alpha=0.1, *, sample_weight=None, decay=None, test_weight=1.0)` | Finite-sample weighted / exponentially-decayed conformal quantile (`FLC_ConformalQuantile`). |
| `conformal_regression_metrics` | `conformal_regression_metrics(y_true, intervals, alpha=0.1)` | Empirical coverage, mean/median width, and Winkler interval score. |
| `conformal_classification_metrics` | `conformal_classification_metrics(y_true, pred_sets)` | Empirical coverage, average set size, empty-set rate, and singleton rate. |
| `conformal_group_coverage` | `conformal_group_coverage(y_true, intervals_or_sets, groups, *, alpha=0.1, task="auto")` | Per-group coverage diagnostics for regression intervals or classification sets. |
| `reconcile_hurdle` | `reconcile_hurdle(p_pos, p_neg, mag_pos, mag_neg, *, policy="report", num_threads=0)` | Pool the heads of a signed hurdle model over seeds and make the sign probabilities coherent (`policy`: `"report"`, `"mean_preserving"`, `"proportional"`). Returns `HurdleReconciliation(masses, cond_means, signed_mean, excess_count, max_excess)`; CuPy / PyTorch CUDA inputs are processed on the GPU and give device outputs (`FLC_HurdleReconcile`). |
| `IBUGRegressor` | `IBUGRegressor(booster, *, k=11, affinity="count", weighted=False, use_point_preds=True, gamma=1.0, delta=0.0, device=None, gpu_device_id=0, start_iteration=0, num_iteration=None)` | Instance-Based Uncertainty for GBDTs (`fit`, `calibrate`, `predict`, `predict_interval`, `close`). |

See [Random Forests, Advanced Trees & Feature Pools](../guides/advanced-features.md).

### Comparing Predictions (`paired_group_bootstrap`)

| Symbol | Signature | Description |
| --- | --- | --- |
| `paired_group_bootstrap` | `paired_group_bootstrap(y, pred_a, pred_b, groups=None, *, sample_weight=None, metric="rmse", num_replicates=2000, confidence_level=0.95, seed=0, device="auto", gpu_device_id=0, num_threads=0, return_replicates=False)` | Paired bootstrap over whole groups for the difference in RMSE or pooled Pearson correlation between two fixed sets of predictions, on CPU, CUDA, or Apple Silicon Metal (`FLC_PairedGroupBootstrap`). |
| `PairedBootstrapResult` | — | Frozen dataclass: `score_a`, `score_b`, `difference` (B - A), `standard_error`, `lower`, `upper`, group counts, and the numbers of valid and excluded replicates. |

See [Comparing Two Sets of Predictions](../guides/advanced-features.md#28-comparing-two-sets-of-predictions-paired_group_bootstrap).

---

## Many Small Models and Bioinformatics

### `falcata.fit_many`, `FitManyBinnedMatrix` & `FitManyResult`

`fit_many(X, Y, *, learner="gbdt", ...)` trains one model per column of `Y` on the same features, in one call. `learner` is `"gbdt"`, `"rf"` or `"extra_trees"`; `device` is `"auto"` (default), `"cpu"`, `"cuda"` or `"metal"`.

- `FitManyBinnedMatrix(X, max_bin=254, num_threads=0)` bins the features once. Pass it as `X` to reuse the bins in several calls. `close()` frees it.
- `FitManyResult` holds `importances_gain` (normalized), `importances_gain_raw` and `importances_split`, each with one row per model and one column per feature, and `n_iters`, the number of iterations of each model. `oob_predictions`, `train_predictions` and `test_predictions` are `None` unless you asked for them. With `keep_models=True`, `predict(X)` returns one column per model; `close()` frees the models.

```python
import numpy as np
import falcata

rng = np.random.default_rng(0)
X = rng.normal(size=(300, 10)).astype(np.float32)
Y = np.column_stack([X[:, 0], X[:, 1] * X[:, 2], X[:, 3] ** 2])

binned = falcata.FitManyBinnedMatrix(X)
result = falcata.fit_many(binned, Y, n_estimators=50, keep_models=True)
top_feature = result.importances_gain.argmax(axis=1)
pred = result.predict(X)  # shape (300, 3)
result.close()
binned.close()
```

### Importances for Many Targets (`many_target_importance`)

`many_target_importance(X, Y, params=None, self_feature=None)` fits small models for each column of `Y` and returns only `(importance, n_trees)`. `importance` holds split gains, with one row per target and one column per feature: each row sums to 1 for `"rf"` and to the number of trees for `"gbdt"`, averaged over the repeats (a target without any split, such as a constant one, has zeros). `n_trees` is the number of trees of each target, summed over the repeats. `params` takes, among others, `boosting` (`"gbdt"` or `"rf"`), `device_type`, `num_iterations` and `num_repeats`; unknown names are rejected. If targets are also columns of `X`, give `self_feature`, one column index per target (-1 for none), so that no target explains itself. For gene networks, `falcata.grn` below is easier to use.

### Imputation (`falcata.impute`)

`impute.missforest(X, *, mode="jacobi", pmm_k=0, n_imputations=1, device="auto", ...)` predicts the missing values of each column from the other columns with random forests, like the R packages missForest and missRanger. It returns a `MissForestResult` with `X_imputed`, the out-of-bag errors `oob_nrmse` (numeric columns) and `oob_pfc` (categorical columns), `n_iter` and the fitted `imputer`. With `n_imputations` above 1 it returns a list of results. `impute.MissForestImputer` is the estimator form; its `transform` fills new rows. A column without missing values in `fit` gets no forest, so `transform` fills it with its mean or most frequent value.

```python
import numpy as np
import falcata

rng = np.random.default_rng(0)
X = rng.normal(size=(300, 4))
X[:, 3] = X[:, 0] + X[:, 1]
X[rng.random(X.shape) < 0.1] = np.nan
result = falcata.impute.missforest(X, n_estimators=50)
print(result.oob_nrmse, np.isnan(result.X_imputed).sum())
```

### Multi-Label & Multi-Output Models (`falcata.multilabel`)

- `MultiOutputFalcataClassifier` and `MultiOutputFalcataRegressor` train one independent model per output, all in one `fit_many` call.
- `FalcataClassifierChain` lets each label use the labels before it as features; `FalcataClassifierChainEnsemble` averages `n_chains` chains with random label orders.
- `VectorLeafMultiLabelClassifier` trains one model whose leaves hold a value for every label.

```python
import numpy as np
from falcata.multilabel import MultiOutputFalcataClassifier

rng = np.random.default_rng(0)
X = rng.normal(size=(400, 6))
Y = np.column_stack([X[:, 0] > 0, X[:, 1] + X[:, 2] > 0]).astype(int)
model = MultiOutputFalcataClassifier(n_estimators=50).fit(X, Y)
labels = model.predict(X)  # shape (400, 2)
```

### Feature Selection (`falcata.select`)

Each function trains random forests with `fit_many` and compares the importance of the features with that of noise. `task` is `"auto"`, or name it yourself.

- `select.boruta(X, y, ...)` compares each feature with shuffled copies of the features. The `BorutaResult` has `support_` (confirmed features), `support_weak_`, `ranking_` and `decision`. It needs `scipy`.
- `select.altmann(X, y, *, n_permutations=100, ...)` repeats the fit with shuffled labels, and `select.vita(X, y, *, n_folds=2, ...)` uses the features with an importance of zero or less as noise. Both return a `SelectionPValuesResult` with `importance`, `pvalue` and `pvalue_bh` (adjusted for the number of features).

```python
import numpy as np
import falcata

rng = np.random.default_rng(0)
X = rng.normal(size=(500, 8))
y = X[:, 0] + X[:, 1] + 0.5 * rng.normal(size=500)
found = falcata.select.boruta(X, y, max_runs=20, n_estimators=100)
print(np.flatnonzero(found.support_))
```

### `falcata.gbm_step` & `GbmStepResult`

`gbm_step(X, y, params=None, *, n_folds=10, init_trees=50, step_size=50, max_trees=10000, ...)` chooses the number of trees by cross-validation, like `gbm.step` of the R package dismo, and trains a final model on all rows. The default objective is `binary`. It takes the best value of the metric: the highest for metrics such as `auc`, the lowest for losses.

`GbmStepResult` holds the final `booster`, its `best_iteration`, `best_cv_score` and `best_cv_se`, and `one_se_iteration`, the first evaluated step within one standard error of the best score. `cv_trees`, `cv_mean`, `cv_std` and `cv_se` hold the evaluated steps: `init_trees`, then every `step_size` trees, and the last iteration (only that one if early stopping leaves fewer than `init_trees`).

```python
import numpy as np
import falcata

rng = np.random.default_rng(0)
X = rng.normal(size=(500, 5))
y = (X[:, 0] + rng.normal(size=500) > 0).astype(int)

result = falcata.gbm_step(X, y, {"learning_rate": 0.05}, n_folds=5, max_trees=300)
print(result.best_iteration, result.best_cv_score)
pred = result.booster.predict(X)
```

### Gene Networks (`falcata.grn`) & Feature Interactions (`falcata.irf`)

Both modules train with `fit_many`.

`falcata.grn` infers which regulators drive which genes. `grnboost2(expression_data, ...)`, `genie3(expression_data, ...)` and `diy(expression_data, regressor_type=..., ...)` take the arguments of arboreto and return a `pandas.DataFrame` with the columns `TF`, `target` and `importance`. `region_to_gene(region_data, gene_data, ...)` scores regions for each gene, as SCENIC+ does. Give `region_coords` and `gene_coords` to use only the regions near a gene, or `region_masks` to choose them yourself; without them every region is a candidate for every gene.

`falcata.irf` finds features that act together, with iterative random forests. `irf.irf(X, y, *, task="binary", ...)` returns an `IRFResult` with `interactions` (a list of `InteractionResult`), `feature_importances_`, `predict(X)` and `to_records()`. `irf.IterativeRandomForest` is the estimator form, and `irf.export_decision_paths` (returning `DecisionPaths`) and `irf.generalized_rit` are the single steps.

```python
import numpy as np
import falcata

rng = np.random.default_rng(0)
genes = rng.normal(size=(200, 6)).astype(np.float32)
genes[:, 5] = genes[:, 0] + 0.1 * rng.normal(size=200)
names = [f"g{i}" for i in range(6)]
edges = falcata.grn.grnboost2(genes, gene_names=names, tf_names=["g0", "g1", "g2"], n_estimators=100)
print(edges.head())

X = rng.random((500, 8))
y = ((X[:, 0] > 0.5) & (X[:, 1] > 0.5)).astype(int)
found = falcata.irf.irf(X, y, n_iter=3, n_estimators=50, n_bootstrap=5)
print(found.interactions[0].features, found.interactions[0].stability)
```

### Genotype & Packed-Bit Datasets

These functions build a `Dataset` from 1-bit or 2-bit values without expanding them to bytes on the host:

- `read_plink_bed(prefix_or_bed, *, bim_path=None, fam_path=None, n_samples=0, n_variants=0, a1_dosage=False, load_fam_label=True, label=None, weight=None, params=None)` reads a PLINK 1 `.bed` file. The `.bim` and `.fam` files with the same prefix are found by themselves.
- `read_plink_pgen(prefix_or_pgen, *, pvar_path=None, psam_path=None, n_samples=0, n_variants=0, label=None, weight=None, params=None)` reads a PLINK 2 `.pgen` file (unphased biallelic hardcall modes `0x02`, `0x10`, and `0x11`). A `.pvar` or `.bim` and a `.psam` or `.fam` file with the same prefix are found by themselves.
- `dataset_from_packed_bits(packed, *, n_rows, n_cols, bits_per_value=1, ...)` takes the output of `np.packbits` for 0/1 values. With `bits_per_value=2`, pack four values (0 to 3) per byte yourself, the first one in the highest bits: `v0 << 6 | v1 << 4 | v2 << 2 | v3`.
- `dataset_bit_widths(dataset)` returns `(bit_widths, host_bin_bytes)`: the bits per bin of each feature (0 for sparse or unused features) and the host memory of the bins.

```python
import numpy as np
import falcata

rng = np.random.default_rng(0)
bits = rng.integers(0, 2, size=(1000, 16), dtype=np.uint8)
y = bits[:, 0] ^ bits[:, 1]

train_set = falcata.dataset_from_packed_bits(np.packbits(bits, axis=1), n_rows=1000, n_cols=16, label=y)
bit_widths, host_bytes = falcata.dataset_bit_widths(train_set)  # 1 bit per feature
booster = falcata.train({"objective": "binary", "verbosity": -1}, train_set, num_boost_round=10)
```

With the files `study.bed`, `study.bim` and `study.fam` and one label per sample in `y`:

```python
train_set = falcata.read_plink_bed("study", label=y)
```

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

## Partial Dependence

### `falcata.partial_dependence`

`partial_dependence(model, features, X=None, *, grid_values=None, method="auto", raw_score=None, device="auto", ...)` shows how the prediction depends on 1 to 8 features. It returns a dictionary with `grid_values` and `average`, as scikit-learn does.

- `method="recursion"` uses only the trees and returns raw scores. It needs `X` only to build the grid.
- `method="brute"` averages the predictions over the rows of `X`, by default after the output transform (probabilities, for example).
- `method="auto"` is `"recursion"`, or `"brute"` with `raw_score=False`.

Raw scores of a random forest (`boosting="rf"`) differ between the methods: `"recursion"` returns the average over the trees, and `"brute"` with `raw_score=True` their sum, as `predict(raw_score=True)` does.

```python
import numpy as np
import falcata

rng = np.random.default_rng(0)
X = rng.normal(size=(1000, 3))
booster = falcata.train({"objective": "regression", "verbosity": -1}, falcata.Dataset(X, X[:, 0] ** 2), 50)
result = falcata.partial_dependence(booster, 0, X, grid_resolution=20)
curve = result["average"][0]  # one value per grid point in result["grid_values"][0]
```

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
| `get_version_info()` | Return a provenance dict (`version`, `version_source`, `version_file`, `library_path`) for the imported package (`__version__` falls back to `"unknown"` when no version file is available). |
| `strict_params` *(config parameter)* | Pass `"strict_params": True` in `params` (or estimator kwargs) to turn unrecognized parameter names into an error instead of a warning. |
| `register_logger(logger, info_method_name="info", warning_method_name="warning")` | Route Falcata C++ log messages into a Python logger (such as `logging.getLogger(...)`). |
| `Sequence` | Abstract base class (`__getitem__`, `__len__`, `batch_size`) for streaming chunked data into `Dataset`. |
| `FalcataError` *(in `falcata.basic`)* | Base exception raised for native library errors. |
| `FalcataDeprecationWarning` *(in `falcata.basic`)* | `FutureWarning` subclass for deprecated APIs. |
