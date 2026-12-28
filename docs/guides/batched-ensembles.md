# Batched GPU Ensembles & All-Folds-at-Once CV

Falcata's batched ensemble engine (`CUDAEnsembleTrainer` via `FLC_EnsembleTrainCUDAEx3` / `FLC_EnsembleTrainCUDAEx2` / `FLC_EnsembleTrainCUDAEx`, its native Apple Silicon Metal counterpart `FLC_EnsembleTrainMetalEx3` / `FLC_EnsembleTrainMetal`, and its ABI-matched OpenMP CPU counterpart `FLC_EnsembleTrainCPUEx3` / `FLC_EnsembleTrainCPUEx2` / `FLC_EnsembleTrainCPUEx`) trains **K independent boosting or forest chains in parallel** while sharing one immutable binned `Dataset`, with native wall-clock `time_limit` support. On CUDA, every member reads the same quantized bin matrix in VRAM and executes concurrently on its own non-blocking CUDA stream (preserving `device_tree` and `device_level_graph`, with dynamic slot work-stealing and hot-slot tree-learner reuse across waves); on Apple Silicon Metal (`device_type="metal"`), compatible members share immutable UMA dataset buffers across concurrent Metal training waves for L2 regression, binary, focal, and multiclass objectives (ranking datasets run on CUDA or CPU) and fuse predictions via `FLC_BoosterPredictEnsembleAggMetal` (see the [Apple Silicon (Metal) Guide](apple-silicon-metal.md)); on CPU, `FLC_EnsembleTrainCPUEx3` provides full feature parity including `shared_feature_sampling`, explicit `TimeSeriesSplit` contiguous training ranges, multiclass batched training (`multi_logloss` / `multi_error`, `(G, N, C)` OOF), and ranking objectives (`ndcg@k`). You avoid K-fold dataset repacking, amortize host launch overhead, and saturate wide GPUs across:

- **Heterogeneous multi-family ensembles** mixing GBDT, Extra-Trees GBDT, GPU-native fast DART, Random Forests (RF), Extremely Randomized Forests (ERT), oblivious trees (`tree_growth="oblivious"`), and sparse/multi-scale oblique trees in a single GPU pass (see also [Diverse Ensembles & AutoML](diverse-ensembles-automl.md))
- **Seed / bagging ensembles** (`flc.Ensemble` with `flc.Bags`)
- **All-folds-at-once GPU cross-validation** (`flc.cv(..., batched="auto")`) covering regression L2, binary, focal, **multiclass**, and **ranking** (`lambdarank`, `rank_xendcg`, `query_softmax`, `yetirank`), with in-pass out-of-fold (OOF) predictions, native C++ `KFold`/`StratifiedKFold`/`GroupKFold` (`FLC_BuildFoldIds`), native chronological **`TimeSeriesSplit`** (requiring no `scikit-learn`), and per-fold or mean-across-folds early stopping
- **Batched hyperparameter sweeps** (varying free, shape, and work parameters across members in a single GPU run, including Focal Loss `focal_gamma` / `focal_alpha` sweeps)
- **Imbalanced ensembles** combining zero-copy `uint8` `row_mult` sampling (`BalancedRUS`, `BalancedROS`, `Bootstrap`, `Subsample`) with exact GPU Tomek Links cleaning and Elkan prior recalibration

---

## 1. Unified `uint8` `row_mult` Architecture

`Ensemble` and batched `cv()` are built directly on Falcata's unified 1-byte-per-row [`uint8` sample-multiplicity engine](imbalanced-learning.md):

- **Zero dataset duplication:** the quantized bin matrix is uploaded once and shared read-only across all K members.
- **1 byte per row per member:** each member generates its own `uint8` multiplicity vector `row_mult[0..N-1]` directly on device using stateless Philox4x32-10 (`0` = excluded / held-out fold / Tomek link / OOB, `1` = active 1×, `2..255` = integer replication for `Bootstrap` and `BalancedROS`).
- **Standalone parity:** across single-wave, wave-outer, and multi-wave lockstep scheduling (including `early_stopping_mode="mean"` under `quant_mode="fixedpoint"`, where per-member error-feedback residuals are saved and restored across wave switches), each member `k` produces the exact same trees as calling `flc.train()` standalone with the same config, seeds, and `row_mult` (including under `quant_mode="fixedpoint"`, `quant_mode="stochastic"`, `extra_trees=True`, `post_prune_gamma`, and `objective="focal"`). Note:
  - When `tomek_links=True` (or `base_row_mult`) is combined with `BalancedRUS`/`BalancedROS`, class counts are computed over post-Tomek active rows so the resulting minority-to-majority ratio matches the cleaned dataset; similarly, `is_unbalance=True` computes class weights over each member's active rows so held-out CV folds never leak into class weights.
- **Zero held-out leakage:** excluded rows (`row_mult[i] == 0`) are filled with an active row's gradient/hessian before quantization min/max reductions, so held-out CV folds never influence gradient quantization scales.
- **Automatic VRAM wave scheduling:** when K exceeds concurrent slot capacity (up to 16 concurrent slots on discrete GPUs, scaled to `clamp(sm_count / 4, 4, 16)` on integrated GPUs with the 16-slot ceiling retained for scalar `K <= 16` mean-ES CV, all bounded by available VRAM), Falcata splits K into balanced waves automatically.

---

## 2. Training a Batched Ensemble

```python
import falcata as flc

base_params = {
    "objective": "regression",
    "device_type": "cuda",
    "max_depth": 6,
    "num_leaves": 63,
    "learning_rate": 0.05,
    "feature_fraction": 0.7,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "verbose": -1,
}

ens = flc.Ensemble(
    params=base_params,
    members=flc.Bags(
        k=8,
        rows=flc.Bootstrap(),        # None | Subsample(0.7) | Bootstrap() | BalancedRUS(...) | BalancedROS(...)
        seeds="per_member",          # "per_member" (diversity) or "shared"
        base_seed=42,
    ),
    overrides={
        "learning_rate": flc.LogUniform(0.02, 0.08),
        "lambda_l2": [0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0],
        "max_depth": [5, 5, 6, 6, 6, 7, 7, 8],
    },
    feature_sampling="per_member",   # or "shared_per_iter"
    pack="lockstep",                 # or "bucketed" (groups members by tree shape; preserves caller order when time_limit is set)
    num_boost_round=300,
)
ens.fit(X_train, y_train, time_limit=60.0)  # optional soft wall-clock budget in seconds
# Check ens.time_limit_reached_ and ens.cost_report()["time_limit_reached"]
```

### Parameter override classes

Every key in `overrides` is validated and reported in `ens.cost_report()["override_classes"]`:

| Class | Parameters | Behavior |
| --- | --- | --- |
| **Free** | `boosting` (`gbdt`/`rf`/`dart`), `tree_growth` (`leaf_wise`/`oblivious`), `split_axis`, `honest`, `learning_rate`, `lambda_l1`, `lambda_l2`, `path_smooth`, `min_gain_to_split`, `min_data_in_leaf`, `min_sum_hessian_in_leaf`, `focal_gamma`, `focal_alpha`, `asl_gamma_neg`, `binary_pos_margin`, `scale_pos_weight`, `is_unbalance`, `post_prune_gamma`, `extra_trees`, `cat_random_search`, `missing_value_policy`, `rf_breiman_leaves`, `rf_leaf_smoothing`, DART drop parameters, seeds | Vary freely across members with zero structural overhead, enabling heterogeneous multi-family execution (GBDT, ET-GBDT, DART, RF/ERT, oblivious, oblique) in one shared-`Dataset` pass. (`LogUniform` produces continuous floats; pass explicit lists or callables for integer parameters.) |
| **Shape** | `max_depth`, `num_leaves`, `num_iterations` (and aliases `n_estimators`, `num_trees`, etc.) | Members with smaller round counts drop out when finished; use `pack="bucketed"` to group similar tree shapes into the same wave (when `time_limit` is set, `pack="bucketed"` preserves caller order so higher-priority members train first). |
| **Work** | `bagging_fraction`, `feature_fraction` | Validated and tracked. Under `feature_sampling="shared_per_iter"`, all members share the base `feature_fraction` mask per iteration (per-member `feature_fraction` overrides are rejected). |
| **Immutable** | `objective`, `use_quantized_grad`, `quant_mode`, `num_grad_quant_bins`, `stochastic_rounding`, `quant_train_renew_leaf`, `deterministic`, `cuda_precision`, `max_bin`, `device_type`, `data_random_seed`, `linear_tree`, `bagging_by_query`, `data_sample_strategy`, `reg_sqrt`, `pos_bagging_fraction`, `neg_bagging_fraction`, `forcedsplits_filename`, `num_gpu` | Must be shared across the ensemble (and supported by the single-GPU/CPU ensemble engine — features such as `tree_mode="vector_leaf"`, `era_split_mode`, `nesterov`, `pgbm_leaf_variance`, `langevin`, and `model_shrink_rate` are rejected by `CUDAEnsembleTrainer`); overriding raises `FalcataError`. |

### Diagnostics with `cost_report()`

```python
report = ens.cost_report()
# Keys include:
# - num_members, slots_allocated, num_waves_initial
# - completed_iterations, total_trees_trained, idle_member_steps
# - peak_vram_mb, slot_init_ms, train_ms, time_limit_reached
# - override_classes, feature_fraction, estimated_column_union_fraction
# - padding_trees_for_strided_predict
# - tomek_rows_removed, tomek_ms
```

---

## 3. All-Folds-at-Once GPU Cross-Validation

`flc.cv()` uses native C++ `KFold`, `StratifiedKFold`, and `GroupKFold` (`FLC_BuildFoldIds` / `FLC_BuildFoldIdsFromDataset`) plus native `flc.TimeSeriesSplit` without requiring `scikit-learn`, and selects the batched shared-dataset GPU engine when `device_type="cuda"` (or `batched=True`) is specified alongside a supported single-GPU GBDT configuration:

- **Supported objectives & metrics**:
  - **Regression L2**: `l2` / `rmse`
  - **Binary / Focal**: `binary_logloss`, `binary_focal`, or exact `average_precision` (PR-AUC; falls back to sequential CV if any validation fold has zero positive weight)
  - **Multiclass** (`multiclass` / `softmax`, `num_class >= 2`): `multi_logloss` / `multi_error` (`multi_error_top_k=1`). Uses GPU class-weight init, zero-spill single-`exp()` softmax gradients across all class counts, and class-parallel wave execution across up to `min(K * C, max_slots)` concurrent GPU slots (up to 16 on discrete GPUs; scaled to `clamp(sm_count / 4, 4, 16)` on integrated GPUs, with deferred valid-loss readback when early stopping is disabled). Returns `(N, C)` probability OOF arrays when `return_oof=True`.
  - **Ranking** (`lambdarank`, `rank_xendcg`, `query_softmax`, `yetirank` with `Dataset(..., group=...)`, no `position` debiasing, and a single `eval_at` cutoff such as `eval_at=[5]`): `ndcg@k` (evaluated natively on GPU via warp/shared-memory bitonic sort and iterative top-k kernels with exact ascending-index tie-breaking, and maximized during early stopping). Automatically uses query-preserving `GroupKFold` when `folds=None`, and validates query integrity on custom/time-series folds so no query spans train and validation. Note: for stochastic ranking objectives (`rank_xendcg`, `yetirank`), batched CV seeds per-query RNG streams by global query index (`objective_seed + global_q`), whereas sequential CV renumbers queries within each fold; for `Ensemble` without fold validation, `query_softmax` and `yetirank` also accept continuous labels directly. The CPU trainer (`Ensemble` with `device_type="cpu"`) numbers queries within each member's training rows, so its fold members equal ordinary CPU training on those queries. On both devices, `Subsample`, `Bootstrap` and `base_row_mult` only mask rows out of the trees: a query's gradients still use all of its rows.
- **Supported fold layouts**: complete disjoint fold partitions (`KFold`, `StratifiedKFold`, `GroupKFold`, or explicit `(train_idx, valid_idx)` tuples) **or** chronological contiguous training ranges with disjoint validation folds (`flc.TimeSeriesSplit` or `sklearn.model_selection.TimeSeriesSplit`).
- **Exclusions**: custom `fobj`/`feval`/`fpreproc`, `init_model`, `eval_train_metric`, `Dataset.init_score`, `early_stopping` with non-zero `min_delta` or `min_iterations`, and single-model-only modes (`langevin=True`, `model_shrink_rate > 0`, `tree_mode="vector_leaf"`, `era_split_mode`, `nesterov=True`, `pgbm_leaf_variance=True`, `feature_neutral_lambda > 0`) fall back to the legacy CV loop under `batched="auto"`.

- When `batched="auto"` and `device_type` is unset (or `"cpu"`), `flc.cv()` stays on the standard CV loop so CPU callers are never moved onto the GPU unexpectedly (`flc.cv(..., batched=True)` supports `device_type="cuda"` and Apple Silicon `device_type="metal"`; for shared-dataset CPU ensemble training with `shared_feature_sampling`, explicit `TimeSeriesSplit` ranges, or multiclass OOF, use `flc.Ensemble` / `flc.DiverseEnsemble(device_type="cpu")` or `FLC_EnsembleTrainCPUEx3` directly; for ranking objectives, `flc.Ensemble` or `FLC_EnsembleTrainCPUEx3`).
- When `batched=True`, or when batched-only options (`return_oof=True`, `early_stopping_mode="per_fold"`, or `seeds="per_member"`) are requested on an ineligible configuration, `flc.cv()` raises a `FalcataError` explaining why the batched path could not be used rather than silently discarding requested outputs.

```python
res = flc.cv(
    params={
        "objective": "binary",
        "metric": "binary_logloss",
        "device_type": "cuda",
        "max_depth": 6,
        "num_leaves": 63,
        "learning_rate": 0.05,
        "verbose": -1,
    },
    train_set=dtrain,
    num_boost_round=500,
    folds=flc.GroupKFold(groups=eras, k=5),
    callbacks=[flc.early_stopping(stopping_rounds=50, verbose=False)],
    early_stopping_mode="per_fold",   # "mean" (LightGBM default) or "per_fold"
    return_cvbooster=True,
    return_oof=True,
    seeds="shared",                   # "shared" (common random numbers across folds) or "per_member"
    batched="auto",                   # "auto" | True | False
)

oof_preds = res["oof_predictions"]    # exact best-iteration OOF predictions: (N,) or (N, C) for multiclass
best_iters = res["best_iterations"]   # per-fold best iterations (when early_stopping_mode="per_fold")
cvbooster = res["cvbooster"]          # standard CVBooster with K standalone Booster objects
```

### Chronological CV with `flc.TimeSeriesSplit`

`flc.TimeSeriesSplit(n_splits=5, *, max_train_size=None, test_size=None, gap=0)` matches `sklearn.model_selection.TimeSeriesSplit` split indices exactly without requiring `scikit-learn`, supports expanding windows (`max_train_size=None`), rolling windows (`max_train_size=W`), and forecast gaps (`gap > 0`), and executes all splits in parallel on one shared GPU `Dataset`:

```python
ts = flc.TimeSeriesSplit(n_splits=5, max_train_size=10_000, gap=24)
res = flc.cv(
    params={
        "objective": "multiclass",
        "num_class": 4,
        "device_type": "cuda",
        "learning_rate": 0.05,
        "verbose": -1,
    },
    train_set=dtrain,
    num_boost_round=300,
    folds=ts,
    callbacks=[flc.early_stopping(stopping_rounds=30, verbose=False)],
    return_oof=True,
)
# Burn-in and gap rows never appear in any validation window and are marked NaN in res["oof_predictions"]:
valid_mask = ~np.isnan(res["oof_predictions"][:, 0])
```

!!! tip "Exact best-iteration OOF snapshots"
    When `return_oof=True` and early stopping is active (`"mean"` or `"per_fold"`), Falcata snapshots each fold's held-out validation scores on GPU whenever the best metric improves (evaluating the exact requested metric: MSE for `l2`, RMSE for `rmse`, clamped logloss for `binary_logloss`, focal loss for `binary_focal`, exact PR-AUC for `average_precision`, softmax logloss for `multi_logloss`, top-1 error for `multi_error`, or `ndcg@k` for ranking). The returned `oof_predictions` match each fold booster evaluated at its `best_iteration` (with `NaN` on rows never assigned to any validation fold, such as `TimeSeriesSplit` burn-in or gap rows).

---

## 4. Imbalanced Ensembles: RUS/ROS + Tomek Links + Focal Loss

Because `Ensemble` composes `base_row_mult` with each member's `uint8` `row_mult` directly on device, you can clean Tomek links once and train K balanced members **without copying or re-binning the dataset**:

```python
ens = flc.Ensemble(
    params={
        "objective": "focal",
        "focal_gamma": 2.0,
        "device_type": "cuda",
        "max_depth": 6,
        "num_leaves": 31,
        "learning_rate": 0.05,
        "verbose": -1,
    },
    members=flc.Bags(
        k=8,
        rows=flc.BalancedRUS(ratio="auto"),  # or BalancedROS(ratio=1.0, stochastic=True)
        tomek_links=True,                    # zero-copy GPU Tomek mask composed via base_row_mult
        tomek_remove="majority",
        base_seed=42,
    ),
    overrides={
        "focal_gamma": [0.0, 0.5, 1.0, 1.5, 2.0, 2.0, 2.5, 3.0],
    },
    num_boost_round=200,
)
ens.fit(X_train, y_train)

# Calibrated probabilities mapped back from each member's balanced training prior to true_prior_:
probs_calibrated = ens.predict(X_test, aggregate="margin_mean", recalibrate_prior=True)
```

If you already constructed a `Dataset(free_raw_data=True)`, precompute the Tomek mask once and pass it directly via `base_row_mult`:

```python
keep_mult, num_links, elapsed_ms = flc.find_tomek_links(X_train, y_train)
dtrain = flc.Dataset(X_train, label=y_train, free_raw_data=True).construct()
ens.fit(dtrain, base_row_mult=keep_mult)
```

---

## 5. Inference, Aggregation & Single-Model Export

`Ensemble.predict()` respects per-member `best_iteration` by default (`use_best_iteration=True`) and supports four modes plus optional member weights:

| Call | Output shape | Description |
| --- | --- | --- |
| `ens.predict(X, aggregate="margin_mean")` | `(N,)` | Default. Concatenates all K members into one packed `Booster` with member `k` leaves pre-scaled by `weights[k]` (default `1/K`), then applies the link function once. Requires all binary/focal members to share the same `sigmoid`. |
| `ens.predict(X, aggregate="prob_mean")` | `(N,)` | Evaluates all K members in one strided predictor pass, converts each member's margin with its `sigmoid`, and computes the weighted average. |
| `ens.predict(X, aggregate="rank_mean")` | `(N,)` | Computes per-member normalized ranks in `[0, 1]` and averages across members (useful for correlation / ranking metrics). |
| `ens.predict(X, members=True)` | `(N, K)` | Returns individual member predictions in one strided GPU/CPU predictor pass (pass `raw_score=True` for raw margins). |

### Exporting a single model artefact

```python
# Single-model LightGBM-format Booster (num_class=1, pre-scaled leaves, no average_output):
merged = ens.to_booster(aggregate="margin_mean")
merged.save_model("ensemble_margin_mean.txt")

# Or merge any compatible list of single-output GBDT Boosters (CPU or CUDA):
combined = flc.merge_boosters(ens.boosters_, weights=[0.2, 0.3, 0.5])
```
