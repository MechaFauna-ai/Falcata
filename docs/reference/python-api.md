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
)
```

- **Supported `data` types**: NumPy 2-D arrays, GPU device arrays (`__cuda_array_interface__`: CuPy, PyTorch CUDA tensors), pandas DataFrames, Polars DataFrames, PyArrow Tables/RecordBatchReaders, SciPy CSR/CSC sparse matrices, text/binary file paths (`str`/`Path`), lists of arrays/files, or `falcata.Sequence` objects.
- **Validation sets**: Always pass `reference=dtrain` (or call `dtrain.create_valid(...)`) so validation data shares the training bin boundaries.

| Method | Description |
| --- | --- |
| `construct()` | Materialize bin mappers and binned columns immediately (otherwise constructed lazily on first `train()`). |
| `create_valid(data, label=None, weight=None, group=None, init_score=None, params=None, position=None)` | Create a validation `Dataset` aligned to `self`'s bins. |
| `subset(used_indices, params=None)` | Return a row subset `Dataset` referencing `self`. |
| `add_features_from(other)` | Append features from another `Dataset` with matching row count. |
| `save_binary(filename)` | Save binned dataset to a LightGBM-compatible binary `.dataset` cache. |
| `free_device_data()` | Release cached CUDA device-side bin buffers owned by this `Dataset`. |
| `set_label(label)` / `get_label()` | Set or retrieve target labels (1-D or 2-D for `multi_regression`). |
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
| `model_to_binary(num_iteration=None, start_iteration=0, importance_type="split", with_stats=False, with_diagnostics=False, f32_leaves=False, compress_level=6)` | Serialize to FALB `bytes`. |
| `model_from_binary(model_bin)` | Load booster in-place from FALB `bytes`. |
| `model_to_string(num_iteration=None, start_iteration=0, importance_type="split")` | Serialize to LightGBM `version=v4` text string. |
| `model_from_string(model_str)` | Load booster in-place from a LightGBM text string. |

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
) -> Booster
```

- `eval_freq`: Evaluate validation sets every `eval_freq` iterations (default `1`).
- `init_model`: Path or `Booster` to continue training from.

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
) -> Dict[str, Any]
```

Returns a dictionary mapping `"<valid|train> <metric>-mean"` and `"<valid|train> <metric>-stdv"` to per-iteration lists, plus `"cvbooster"` (`CVBooster`) when `return_cvbooster=True`. `CVBooster` exposes `.boosters`, `save_model()`, `model_to_string()`, `model_from_string()`, and proxies `Booster` methods across all fold boosters.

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

## Foreign Importers & Oblique Projections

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
    density=3.0,
    seed=0,
    sample_rows=100_000,
)
X_aug = pool.fit_transform(X, dtype=None)
X_new_aug = pool.transform(X_new, dtype=None, check_schema=True)
pool.save(path)
pool = falcata.ObliquePool.load(path)
names = pool.feature_names(base_names=None)
```

See [Sparse Oblique Projections](../guides/advanced-features.md#sparse-oblique-projections-obliquepool).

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
