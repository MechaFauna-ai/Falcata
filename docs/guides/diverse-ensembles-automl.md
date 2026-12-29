# Diverse Ensembles & Pure-Tree AutoML

`falcata.DiverseEnsemble` is Falcata's GPU-native tabular AutoML engine. Rather than orchestrating separate Python frameworks (LightGBM, XGBoost, CatBoost, scikit-learn, PyTorch) across duplicated dataset copies and multi-layer serving graphs, `DiverseEnsemble` trains a structurally diverse zoo of tree families across $K$ cross-validation folds on **one shared immutable `Dataset`**, selects a sparse non-negative subset natively in C++, prunes zero-weight families away, and—for pure-tree raw-space selections (`fast`/`standard`/`automl` defaults, or `max` with hybrid components disabled or pruned)—compiles the surviving ensemble into **one self-contained native `Booster`** (with embedded `CatCTRPool`, `FeaturePool`, and `ObliquePool` transforms) ready for single-call CPU/CUDA prediction or [lossless forest compression](forest-compression.md). On `preset="max"` / `"tabarena"`, `DiverseEnsemble` can also blend native zero-dependency C++/CUDA TabM-mini neural and multi-scale RFF kernel candidates alongside trees.

---

## Quick Start

```python
import falcata as flc

# Binary classification (imbalance="auto", cat_ctr="auto", include_oblique=True by default)
ens = flc.DiverseEnsemble(
    task="binary",          # "binary" | "regression" | "multiclass"
    preset="standard",      # "fast" | "standard" | "automl" | "max" ("tabarena")
    nfold="auto",
    num_boost_round=500,
    early_stopping_rounds=50,
    selector="nn_logistic", # default; auto-switches to "nn_ridge" when task="regression"
    device_type="cuda",     # "cuda", "metal", or "cpu"; unset uses a usable GPU, otherwise the CPU
    seed=42,
)
ens.fit(X_train, y_train)

probs = ens.predict(X_test)           # calibrated probabilities on raw X_test
labels = ens.predict_classes(X_test)  # uses OOF-optimized optimal_threshold_

# Inspect which families survived sparse selection
for row in ens.selected_summary():
    if row["weight"] > 0:
        print(f"{row['name']:24s}  weight={row['weight']:.3f}  oof={row['oof_metric']:.5f}  imbalance={row['imbalance']}")

# Export as a single self-contained native Booster (with embedded ObliquePool/CatCTRPool)
booster = ens.to_booster()
booster.save_model("diverse_model.falb")
```

For regression:

```python
reg = flc.DiverseEnsemble(
    task="regression",
    preset="standard",
    nfold=5,
    num_boost_round=500,
    early_stopping_rounds=50,
)
reg.fit(X_train, y_train)
preds = reg.predict(X_test)
```

For multiclass classification (`task="multiclass"`), `DiverseEnsemble` trains a native C++/CUDA multiclass tree zoo (`FLC_EnsembleTrainFoldMembers`), selects weights and per-class intercepts natively in OpenMP C++ (`FLC_SelectMulticlassEnsembleWeightsCV`), and compiles the winning ensemble into **one flat native multiclass `Booster`** (`FLC_EnsembleMergeBoostersWithClassIntercepts`):

```python
mc = flc.DiverseEnsemble(
    task="multiclass",
    num_class=5,            # inferred from y if omitted
    preset="standard",
    nfold=5,
    selector="nn_logistic", # or "nn_logistic_simplex"
    device_type="cuda",
)
mc.fit(X_train, y_train)
proba = mc.predict_proba(X_test)     # (N, C) calibrated softmax probabilities
labels = mc.predict_classes(X_test)  # argmax class indices
booster = mc.to_booster()            # single native multiclass Booster
```

**Random forests in a multiclass ensemble** (`boosting="rf"`) output class shares, the other families output softmax margins:

- With both kinds as candidates, the selector fits `softmax(intercepts + sum(weight * raw output))` to the out-of-fold outputs, with the shares as raw outputs of the forests. `predict`, `to_booster()`, `compress()` and saved models use the same formula. It depends on the candidates: if the selection keeps only the forests, the softmax stays.
- With `selector="nn_logistic_simplex"` forests get little weight. Their shares lie between 0 and 1, and weights that sum to 1 cannot scale them up to softmax margins. Use `"nn_logistic"` if the forests should count.
- With forests as the only candidates, the selector fits two formulas and keeps the one with the lower cross-validated log loss: the softmax above, or the blended shares divided by their sum. `ens.multiclass_output_` says which one (`"softmax"` or `"class_shares"`). The out-of-fold metric, the weights and `predict_proba` always belong to the same formula, and the model stores it.
    - The softmax can sharpen the shares, and usually wins when the forests are underconfident. The shares usually win when they are good probabilities already, and with `"nn_logistic_simplex"`. The softmax must be better by 0.5%, so a near tie goes to the shares.
    - For the shares, the weights sum to 1, and small non-negative class intercepts keep a class without any share from getting probability 0. `multiclass_temperature` only applies to the softmax.
    - `predict(..., raw_score=True)` returns the blended shares plus intercepts in both cases. An `offset` that is the same for all classes cancels in the softmax. With `"class_shares"` it is added to every share before the division, so it changes the probabilities.
- **`multiclassova` families** are blended on their raw-margin scale with the same softmax formula (`ens.multiclass_output_ == "softmax"`), whether all candidates use `multiclassova` or they are mixed with `multiclass` or random-forest families. The merged model stores `objective=multiclass` (softmax) via `FLC_EnsembleMergeBoostersWithClassInterceptsEx2`, so `predict_proba` rows sum to 1 and match `selection_.oof_metric`.

!!! note "Supported tasks & backends"
    `DiverseEnsemble` supports `task="binary"`, `task="regression"`, and `task="multiclass"` on CUDA, Apple Silicon Metal (`device_type="metal"` — note that Tomek cleaning inside `DiverseEnsemble` runs on CPU on Metal; see the [Apple Silicon (Metal) Guide](apple-silicon-metal.md)), and CPU, exporting a single compiled native `Booster` via `to_booster()`.

---

## Candidate Zoo Presets & Custom `ModelSpec`

The built-in family catalogs live in the C++ core (`FLC_EnsembleDiverseFamilies` and `FLC_EnsembleImbalancedFamilies`) so Python and C API consumers train the same candidate families.

| Preset | Standard Zoo (`default_diverse_specs`) | Imbalanced Add-On (`imbalanced_diverse_specs`, binary only) | Best For |
| --- | --- | --- | --- |
| `"fast"` | 10 families (binary default) | +6 families (+7 with PR-AUC selectors) | Quick iteration and tight training budgets (15–45 s on a single GPU). |
| `"standard"` *(default)* | 18 families (binary default) | +12 families (+15 with PR-AUC selectors) | Strong default accuracy/latency balance across most tabular datasets. |
| `"automl"` | 28 families (binary default) | +15 families (+18 with PR-AUC selectors) | Maximum pure-tree structural diversity for AutoML-grade quality. |
| `"max"` / `"tabarena"` | 42 screened -> up to 18 diverse champions | +17 screened (+23 with PR-AUC selectors) | Maximum TabArena / AutoML accuracy via 2-stage GPU batched successive halving (`FLC_EnsembleScoreStage1OOF` + `FLC_EnsembleSelectDiverseTopK`), enabling an up to 3-config native C++/CUDA TabM-mini BatchEnsemble neural zoo (`neural_tabular="auto"`, `FLC_EnsembleNeuralConfigs`: `tabm_neural`, `tabm_regularized`, and `tabm_wide` where shape/CUDA gates pass), `rff_kernel="auto"` v2 (binary/regression/multiclass, up to 256 numeric columns), supervised MHLD per-node sparse-oblique families (`include_sparse_oblique="auto"`, `FLC_EnsembleSparseObliqueFamilies`, trained alongside `linear_tree`), and CV-gated pure-tree / hybrid `meta_learner="auto"` when `compression=None`, plus small-N 2-repeat CV (`N <= 2,000`, `true_repeated` when no fold-OOF encoders pin folds and `meta_learner != "gbdt_residual"`, else `seed_bagging`). |

### Two-Stage GPU Batched Successive Halving (`preset="max"` / `"tabarena"`)

On `"max"` (and its alias `"tabarena"`), `DiverseEnsemble` runs two native waves over the **same** GPU `Dataset` (feature pools and histogram bins are built once):

1. **Stage 1 (Fast GPU Screening Wave):** Screens all non-linear candidates for `stage1_rounds=200` (`stage1_early_stopping=30`, `stage1_nfold=3`, automatically reusing final CV folds whenever explicit `fold_ids` or fold-OOF encoders such as `CatCTRPool` / `FeaturePool` group-by are active; ASL families receive a higher `350`-round default screening cap) and evaluates each family natively in OpenMP C++ (`FLC_EnsembleScoreStage1OOF`) using RMSE (regression), multiclass logloss, `1 - PR-AUC` (for PR-AUC selectors), or `1 - ROC-AUC` (for binary selectors, invariant to margin shifts/scales).
2. **Stage 2 (Diverse Promotion & Full Convergence):** Native C++ `FLC_EnsembleSelectDiverseTopK` excludes non-finite failures, preserves the overall top `floor(stage2_top_k / 2)` finite families, makes best-effort archetype-champion passes (`min_per_archetype=1`, ordered by champion loss across GBDT, Extra-Trees GBDT, Oblivious, DART, RF/ERT, Oblique, Imbalanced LDAM/Focal/RUS/ROS, Sparse-pruned, ASL on PR-AUC selectors, and No-interaction, subject to remaining capacity), and promotes up to `stage2_top_k=18` champions to full convergence alongside `linear_tree`, supervised MHLD sparse-oblique (`include_sparse_oblique="auto"`), skewed-target, `rff_kernel="auto"`, the up to 3-config `neural_tabular="auto"` zoo, and CV-gated pure-tree / hybrid `meta_learner="auto"`.

### Native Wall-Clock Time Budgets (`time_limit`)

Pass `time_limit=<seconds>` (default `None`) to enforce a soft wall-clock budget natively across `DiverseEnsemble.fit()` (for example `time_limit=240` to match AutoGluon's 4-minute budget, or `time_limit=1800` on TabArena):

- Budgets are split dynamically across Stage-1 screening, Stage-2 full convergence (`FLC_EnsembleTrainCUDAEx3` / `FLC_EnsembleTrainCPUEx2` / `FLC_EnsembleTrainFoldMembersEx2`), neural zoo fits (`FLC_NeuralTabularFitCVEx`), and L2 residual stacking while reserving tail budget for CV selection and Booster compilation (`rff_kernel` checks that at least `0.5 s` remains before starting).
- When the remaining budget runs low, pending optional stages (repeated CV repeats beyond repeat 0, remaining neural configs, or L2 stacking) gracefully stop and the ensemble selects and compiles from all completed families (`ens.time_limit_reached_`). If no candidate family completes all CV folds before the deadline, `fit()` raises `FalcataError`.

```python
ens = flc.DiverseEnsemble(
    task="binary",
    preset="max",              # or preset="tabarena"
    nfold="auto",
    selector="auc_blend",      # or "pr_auc_blend" for rare-event tables
    device_type="cuda",
).fit(X_train, y_train)

print(ens.stage1_n_candidates_, "->", ens.stage2_n_promoted_, "promoted")
```

Set `successive_halving=False` to train every `"max"` family directly at full budget; to guarantee export to a single *flat* `GBDT` `Booster` via `to_booster()` (rather than a `CompositeBoosting` booster), use a raw-space selector and set `include_linear_trees=False, skewed_target=False, rff_kernel=False, neural_tabular=False, meta_learner="linear"`. (Mixed `linear_tree` ensembles and pure-tree L2-stacked ensembles also export via `to_booster()` as a single self-contained native `CompositeBoosting` `Booster`.)

The zoo spans genuinely distinct tree inductive biases natively inside Falcata:

- **Small-N adaptive leaf & round scaling (`small_n_scaling=True`) & repeated CV (`n_repeats=1`)**:
  - When the training fold has fewer than `5,000` rows, the C++ catalog (`FLC_EnsembleDiverseFamiliesAdaptive`) automatically scales `min_data_in_leaf` down proportionally (respecting minority-class caps on classification tasks), sets `min_sum_hessian_in_leaf=1e-4` when unset, raises default 500-round GBDT budgets to `1,000`, and appends a fine-leaf `gbdt_small_n_fine` family. Set `small_n_scaling=False` to disable.
  - Optional repeated CV bagging is controlled by `n_repeats` (default `None`, which resolves to `"auto"` on `"max"`/`"tabarena"` and `1` on other presets; pass `"auto"` to query C++ `FLC_EnsembleAutoNRepeats` — `3` repeats on `standard`/`automl` for `N <= 1,000`, `2` for `1,000 < N <= 3,000`, `2` on `max`/`tabarena` for `N <= 2,000`, and `1` on `fast`, larger `N`, or when explicit `fold_ids` are supplied — or pass an integer in `[1, 100]`). When `n_repeats > 1`, `fold_ids` is not pinned, no fold-OOF encoders (`CatCTRPool` or `FeaturePool` group-by) are active, and `meta_learner != "gbdt_residual"`, C++ `FLC_EnsembleRepeatedFoldIds` generates `R` distinct stratified/shuffled splits (`repeated_cv_mode_ == "true_repeated"`), averages OOF predictions across repeats (with per-repeat Duan smearing for `log1p` and the L2 residual stacker CV gate disabled), and merges all `R * K` fold boosters per surviving raw-space additive family into one native `Booster` (while `log1p` and `linear_tree` keep their standard hybrid prediction paths, preserving per-repeat `log1p` smearing parity). When explicit `fold_ids` are supplied with `n_repeats >= 2`, fold-OOF encoders are active, or `meta_learner="gbdt_residual"`, repeats run multi-seed bagging on the shared folds (`repeated_cv_mode_ == "seed_bagging"`). Note that training cost, model size, and inference cost scale proportionally with `R`, and supervised global feature screening (`FeaturePool` interactions, `CatCTR` pair ranking) remains conditional on the full training labels.
- **Family-masked sparse, constant & OOF-gain feature pruning (`sparse_pruning="auto"`, `sparse_missing_threshold=0.95`, `sparse_gain_threshold=0.25`, `sparse_min_oof_gain=1e-4`)**:
  - C++ (`FLC_EnsembleSparseFeatureMaskEx`) scans the constructed `Dataset` in one OpenMP pass to detect constant/trivial columns, columns whose missing rate is `>= sparse_missing_threshold` (supporting both `MissingType::NaN`—where categorical bin 0 counts missing and rare unbinned categories—and `MissingType::Zero` when `zero_as_missing=True`), and—on wide tables (`n_rows >= 500`, `n_raw_features >= 30`, `sparse_gain_threshold < sparse_missing_threshold`)—moderately sparse columns (`missing_rate in [sparse_gain_threshold, sparse_missing_threshold)`) whose 2-fold out-of-fold 1-feature histogram variance/Brier gain (with a dedicated missing-bin bucket) is `<= sparse_min_oof_gain`, always preserving at least `min_keep_features` columns.
  - When `sparse_pruning="auto"` detects `>= 15%` active ultra-sparse/constant/zero-gain raw columns (at least 2 active columns newly pruned) — or `sparse_pruning=True` with at least 1 newly pruned active column — C++ (`FLC_EnsembleSparsePrunedFamilies`) appends family-masked sparse-pruned GBDT candidates (`gbdt_sparse_pruned`, plus `gbdt_imb_sparse_reg` when binary imbalance handling is active). All other families keep the full feature set so rare-indicator columns are never lost, and the OOF selector keeps or prunes the sparse-masked families automatically (note: like `FeaturePool` pairwise interaction screening and `CatCTR` pair ranking, the optional 2-fold OOF histogram-gain screen inspects training labels globally to build the family mask for `sparse_pruned` candidates; pass `sparse_gain_threshold=1.0` to restrict pruning to strictly unsupervised missing-rate/constant checks). Inspect `ens.sparse_pruning_applied_`, `ens.sparse_features_pruned_`, and `ens.sparse_pruned_ratio_`, or mark any custom `ModelSpec(sparse_pruned=True)`.
- **Regression convergence & adaptive binning (`auto_max_bin=True`, `nfold="auto"`)**:
  - In `standard` and `automl` presets on `task="regression"`, the C++ catalog appends fine continuous regression families (`gbdt_fine_deep` and `gbdt_lr015_reg`) and expands the default 500-round GBDT ceiling to `2,500–3,000` rounds (`1,000` for oblivious trees) with early stopping (`60–80` patience) whenever `num_boost_round == 500` and `early_stopping_rounds > 0`. Explicit non-default `num_boost_round` budgets or `early_stopping_rounds=0` disable the GBDT round expansion (while RF/DART/oblivious keep their family-specific defaults), and an explicit `min_sum_hessian_in_leaf` in `base_params` always overrides catalog defaults.
  - When `auto_max_bin=True` (default) and `max_bin` is not pinned in `base_params`, C++ (`FLC_EnsembleAutoMaxBin`) automatically selects higher numerical histogram resolution: on CPU, `max_bin=1023` (`1 <= F <= 24`, `1,000 <= N <= 200,000`) and `max_bin=511` (`1 <= F <= 96`, `2,000 <= N <= 200,000`); on CUDA/GPU (powered by the multi-chunk 16-bit shared-memory split finders), `max_bin=1023` (`1 <= F <= 24`, `1,000 <= N <= 10,000`) and `max_bin=511` (`1 <= F <= 96`, `2,000 <= N <= 60,000`), falling back to `255` on larger/wider tables. This also applies with explicit `specs`: only `max_bin` in `base_params` (or `auto_max_bin=False`) switches it off, not a `max_bin` in a spec's own `params`. Inspect `ens.auto_max_bin_` after `fit()`.
  - Passing `nfold="auto"` queries C++ (`FLC_EnsembleAutoNFold`) to select 8-fold CV on `standard`/`automl`/`max`/`tabarena` presets when `40 <= N <= 250,000` (for regression, or classification with `min_class_count >= 250` so rare-minority classes keep sufficient positive examples per fold) and on `fast` regression when `40 <= N <= 3,000`, falling back to 5-fold (clamped by `min_class_count` and `n_rows`) otherwise. Inspect `ens.nfold_` after `fit()`.
- **Skewed-target regression families (`skewed_target="auto"`)**:
  - Controlled by `skewed_target="auto"` (default for `task="regression"`), `True`, or `False`. C++ (`FLC_RegressionTargetProfile`) profiles target skewness and non-negativity in one pass (`ens.target_skewness_`).
  - When `|skewness| > 1.5` (`n_rows >= 30`), C++ (`FLC_EnsembleSkewedRegressionFamilies`) appends a robust `gbdt_huber` (`objective="huber"`) family trained on the shared `Dataset` via `FLC_EnsembleTrainFoldMembers` and merged directly into the single flat `Booster`.
  - When `y_min >= 0` and `skewness > 1.0`, C++ appends `log1p`-target GBDT families (`gbdt_log1p`, plus `gbdt_log1p_deep` in `standard`/`automl` and `et_gbdt_log1p` in `automl`) whose out-of-fold predictions are inverted back to original scale via leak-free C++ CV-clean Duan's smearing (`FLC_ComputeDuanSmearing`: `exp(clip(z)) * smearing - 1`) before `nn_ridge` blending. If the selector assigns weight `0` to all `log1p` families, `to_booster()` exports one flat native `Booster`; if any `log1p` family survives selection, `to_booster()`, `predict()`, and `compress("auto")` compile and evaluate the hybrid natively in C++ `CompositeBoosting` (`FLCC` v2; set `skewed_target=False` to force a flat single-GBDT export).
- **Robust target transforms (`ModelSpec.target_transform="asinh"` / `"clip"`)**: opt-in regression candidates for signed heavy-tailed targets; no preset adds them. See [Robust Target Transforms](#robust-target-transforms).
- **Clipped target plus excess (`ModelSpec.target_transform="clip_excess"`)**: an opt-in regression candidate that sums a model of the clipped target and a model of the rest; no preset adds it. See [Clipped Target Plus Excess](#clipped-target-plus-excess).
- **Signed magnitude candidate (`ModelSpec.signed_magnitude`)**: an opt-in two-model regression candidate for signed targets; no preset adds it. See [Signed Magnitude Candidate](#signed-magnitude-candidate).
- **Core GBDT spectrum**: shallow stumps through deep/wide regularized trees and slow-learning-rate bagged GBDTs
- **Extra-Trees GBDT (`extra_trees=True`)**: stateless Philox randomized split thresholds
- **Path-smoothed & bottom-up post-pruned GBDT**: `path_smooth` + `post_prune_gamma`
- **Categorical random search (`cat_random_search`)**: automatically included when categorical columns are detected (`has_categoricals=True`)
- **Local-imputation missing-value trees (`missing_value_policy="local_imputation"`)**: automatically appended by the C++ catalog (`gbdt_local_imp`, plus `et_local_imp` in `standard`/`automl`) whenever the input missing rate is `>= 1%` and `missing_value_policy` is not pinned in `base_params`
- **Oblivious (symmetric) trees (`tree_growth="oblivious"`)**: automatically filtered out if `base_params` enables options oblivious trees disallow (such as `linear_tree`, `tree_mode="vector_leaf"`, `monotone_constraints`, `interaction_constraints`, `feature_contri`, `forcedsplits_filename`, `post_prune_gamma`, or CUDA `deterministic=True` with explicit `quant_mode="none"`; CEGB / CatBoost feature penalties are supported on both CPU and CUDA oblivious trees)
- **Vector leaves (`tree_mode="vector_leaf"`)**: not available with several classes, in `base_params` or in a `ModelSpec`. `fit` raises an error before training, because all members are merged into one model of scalar trees.
- **GPU-native fast DART (`boosting="dart"`)**: dropout-regularized trees
- **Random Forests & Extremely Randomized Forests (`boosting="rf"`)**: Breiman empirical log-odds binary leaves (`rf_breiman_leaves=True`) with depth capped to unlock batched level-wise GPU growth
- **Multi-scale sparse oblique trees (`oblique=True`) & native per-node MHLD sparse-oblique trees (`include_sparse_oblique`)**: GBDT, Extra-Trees GBDT, DART, and ERT variants trained on `ObliquePool`-augmented features (`include_oblique=True`), plus native C++ per-node supervised MHLD sparse-oblique split trees (`FLC_EnsembleSparseObliqueFamilies`, archetype `11`: `gbdt_sparse_oblique_mhld` and `gbdt_mhld_pure`, depth 5), trained on a dedicated `Dataset` outside Stage-1 screening and auto-enabled (`include_sparse_oblique="auto"`) on uncompressed `preset="max"` / `"tabarena"` when there are no remaining multi-level categoricals, `2 <= n_orig_num <= 64`, `100 <= n_rows <= 30,000`, and `<= 16` classes.
- **Interaction-masked families (`mask_interactions=True`)**: when `FeaturePool` adds synthetic pairwise numeric interactions, C++ (`FLC_EnsembleNoInteractionFamilies`, archetype `10`) appends interaction-masked companion families (`gbdt_no_fi_reg` and `et_gbdt_no_fi`) on the same shared GPU `Dataset` (masking only synthetic pairwise interactions while retaining raw, CTR, group-by, frequency, row-stat, and SVD columns) so the selector can keep or blend interaction-free trees whenever synthetic interactions add noise on clean tabular datasets.
- **Piecewise-linear leaf GBDT (`linear_tree=True` & split-time `gbdt_pl_d4`)**: controlled by `include_linear_trees="auto"` (default; auto-enabled by the C++ catalog `FLC_EnsembleLinearFamilies` in `standard`/`automl`/`max` when `2 <= n_orig_num <= 64`, `200 <= n_rows <= 250_000`, and `na_rate < 30%`, including GPU/CPU split-time piecewise-linear `gbdt_pl_d4` on `automl`/`max` regression, and trained natively via `FLC_EnsembleTrainFoldMembers`), `True`, or `False`. Built-in linear-tree families use strong regularization (`gbdt_linear_d4`: `linear_lambda=10.0`, `min_data_in_leaf=35`, `lambda_l2=5.0`; `gbdt_linear_d6` in `automl`: `linear_lambda=20.0`, `min_data_in_leaf=50`, `lambda_l2=10.0`, not shrunk by small-N scaling, with a `>= 25` floor in `ApplySmallNScaling`), mask out all `FeaturePool` pairwise interaction columns during leaf OLS training (while retaining raw features, `CatCTRPool`, group-by aggregations, and missing-summary columns), and on regression tasks are protected both by a native C++ OOF extrapolation guard in `FLC_EnsembleSelectAndMerge` (excluding any regression family whose positive-weight OOF predictions exceed `[y_min - 1.5*span, y_max + 1.5*span]` whenever at least one safe family remains; skipped for `mean`, single-family inputs, and constant targets) and a test-time prediction envelope on the weighted linear-tree contribution (`w_lin * [y_min - 0.5*span, y_max + 0.5*span] + intercept`, including linear-only selections). `DiverseEnsemble` merges linear and piecewise-constant trees cleanly and supports `compress()` via a picklable hybrid wrapper.

### Inspecting or Customizing `ModelSpec`

You can inspect the built-in catalogs or supply a custom list of `flc.ModelSpec` objects via `specs=`:

```python
specs = flc.default_diverse_specs(
    task="binary",
    has_categoricals=True,
    include_oblique=True,
    preset="fast",
) + [
    flc.ModelSpec(
        name="honest_gbdt",
        params={"num_leaves": 63, "max_depth": 6, "honest": True, "learning_rate": 0.04},
        num_boost_round=600,
        early_stopping_rounds=50,
    ),
    flc.ModelSpec(
        name="gbdt_rus_02",
        params={"num_leaves": 63, "max_depth": 6},
        rows=flc.BalancedRUS(ratio=0.2),
        tomek=True,
    ),
]

ens = flc.DiverseEnsemble(task="binary", specs=specs, nfold=5).fit(X_train, y_train)
```

`ModelSpec` fields:

| Field | Default | Description |
| --- | --- | --- |
| `name` | *(required)* | Family name reported in `selected_summary()` and `family_stats_`. |
| `params` | `{}` | Parameter overrides merged on top of `base_params` (may override `boosting`, `objective="focal"`, `tree_growth`, `extra_trees`, `honest`, etc.). |
| `num_boost_round` | `None` | Optional per-family boosting round override. |
| `oblique` | `False` | When `True`, exposes `ObliquePool` projection columns to this family. |
| `early_stopping_rounds` | `None` | Optional per-family early-stopping patience override (automatically `0` for `rf` and `dart`). |
| `rows` | `None` | Optional training-row policy (`BalancedRUS`, `BalancedROS`, `Subsample`, or `Bootstrap`) composed natively with each CV fold mask (binary only for RUS/ROS). |
| `tomek` | `False` | When `True`, removes majority-class Tomek-link endpoints from this family's training rows via CV-clean `find_tomek_links_cv` (binary only). |
| `sparse_pruned` | `False` | When `True`, applies the native C++ `FLC_EnsembleSparseFeatureMaskEx` to mask out constant, ultra-sparse (`>= sparse_missing_threshold` missing), and zero-gain sparse raw columns for this family only. |
| `soft_labels` | `None` | Train on probability labels with `objective="cross_entropy"`; `None` follows `DiverseEnsemble(soft_labels=...)`. All families must agree. See [Soft Labels](#soft-labels-soft_labelstrue). |
| `mask_interactions` | `False` | When `True`, masks out synthetic `FeaturePool` pairwise interaction columns for this family on the shared `Dataset` while retaining raw, CTR, group-by, frequency, row-summary, and Sparse SVD columns. |

**Seeds.** Every fold of every family gets its own `bagging_seed`, `feature_fraction_seed`, `extra_seed` and `drop_seed`,
derived from `seed`. To choose one, set it in the `params` of the `ModelSpec`: all folds of that family then use it, whether
it is trained alone or next to others. In `base_params` the first three are replaced by the derived ones, because one value
there would give every fold of every family the same random draws and make the members more alike; use `seed` to vary the
whole ensemble. The exceptions are multiclass ensembles and families that are trained one fold at a time (such as
`linear_tree`), which do use the seeds in `base_params`. A `drop_seed` in `base_params` is used by every DART family.

All families across all $K$ folds execute together in a single shared-`Dataset` native `Ensemble.fit()` call (`batch_mode="all_at_once"`, default; set `batch_mode="by_family"` to train one family at a time), using per-member feature masks so raw/CTR and oblique families share one binned GPU matrix without duplication.

---

### Robust Target Transforms

On a signed target with heavy tails, a few rows can dominate squared error. Two transforms train ordinary L2 trees on a
compressed copy of the target, next to the raw-target families:

| `target_transform` | `target_transform_params` | Trees are fitted to |
| --- | --- | --- |
| `"asinh"` | `{"scale": s}`, finite and `> 0` | `asinh(y / s)` |
| `"clip"` | `{"lo": a, "hi": b}`, finite and `a < b` | `min(max(y, a), b)` |

```python
specs = flc.default_diverse_specs(task="regression", preset="fast") + [
    flc.ModelSpec("gbdt_asinh", {"num_leaves": 31}, target_transform="asinh", target_transform_params={"scale": 2.0}),
    flc.ModelSpec("gbdt_clip", {"num_leaves": 31}, target_transform="clip", target_transform_params={"lo": -5.0, "hi": 5.0}),
]
ens = flc.DiverseEnsemble(task="regression", specs=specs).fit(X, y)
```

You choose the parameters; they are never estimated from the data. Choose them from domain knowledge or from training rows
only.

**Prediction space.** The trees predict the transformed target. That prediction is not inverted: `sinh` of a mean is not the
mean of `y`, and clipping has no inverse. It is used as a signal, and a line `slope * z + intercept`, fitted by weighted
least squares to the original `y`, maps it back to target units. The slope is never negative: a signal that does not rise with
`y` becomes the mean of `y`.

- The out-of-fold prediction of fold *f* uses a line fitted on the out-of-fold rows of the other folds, so no row's own target
  enters its calibration. As with `log1p` smearing, the models that scored those other rows did train on fold *f*.
- The final model uses one line per CV repeat, fitted on all of that repeat's out-of-fold rows and written into the leaf
  values of its fold boosters. These are ordinary regression boosters in target units, so merging, `to_booster()`, saving,
  `compress()`, export and single-row prediction need nothing extra, and nothing is estimated from the rows being predicted.

Read the fitted lines from `ens.family_stats_[i]["target_calibration"]` (one `(slope, intercept)` pair per repeat, for
family `ens.specs_[i]`). The transforms need the plain `regression`
objective and cannot be combined with `linear_tree`, sparse-oblique trees, `reg_sqrt`, `model_shrink_rate`, `nesterov`, or
row policies (`rows=`, `tomek=`);
`fit()` raises an error if they are.

**Backends**: CPU, CUDA, and Metal.

### Clipped Target Plus Excess

`"clip"` keeps the ordinary moves of a heavy-tailed target and gives up on the size of the large ones.
`"clip_excess"` learns the large moves too, with trees of their own:

| Model | Objective | Target |
| --- | --- | --- |
| Clipped | `regression` | `a = min(max(y, -c), c)` |
| Excess | `regression` | `y - a`, which is 0 for every row with `abs(y) <= c` |

```python
spec = flc.ModelSpec("clip_excess", {"num_leaves": 31}, target_transform="clip_excess", target_transform_params={"threshold": 3.0})
```

The candidate predicts the sum of the two models. Because `E[y | X] = E[a | X] + E[y - a | X]` for any fixed `c`, the sum is
already in target units and needs no calibration. It can beat one model when different features drive the small and the large
moves. In synthetic tests with early stopping it did so on such a target, and was no better than a plain family on a
Gaussian one. Use early stopping or enough rounds when you compare: with few rounds the pair looks better than it is, because
it has twice the trees of one model. Keep raw-target families next to it and let the selector decide.

- **Threshold.** `c` must be finite and `> 0`. It is never estimated from the data; choose it from domain knowledge or from
  training rows only.
- **Training.** Both models use the same folds, row weights, features, tree settings and seeds, and all rows, including those
  without excess. Each gets the full `num_boost_round` and stops early on its own target.
- **Scoring.** The out-of-fold prediction is the sum of both, scored on the original `y`.
- **Cost.** Training time and tree counts in `ens.family_stats_` cover both models. A time limit never leaves half a pair: a
  repeat counts only when both models are done.
- **Storage.** Each fold's pair is stored as one ordinary regression booster with the trees of both, so merging,
  `to_booster()`, saving, `compress()`, SHAP and single-row prediction need nothing extra.
- **Limits.** The same as for `"asinh"` and `"clip"`. `ens.family_stats_[i]["target_calibration"]` is always `(1.0, 0.0)`.

**Backends**: CPU, CUDA, and Metal.

### Signed Magnitude Candidate

When the size and the sign of a target depend on different features, one L2 model has to learn both at once.
`signed_magnitude` splits the task into two models with the same tree settings:

| Model | Objective | Target | Weight |
| --- | --- | --- | --- |
| Size | `regression` | `S = abs(y)` | row weight `w` |
| Direction | `cross_entropy` | `(1 + y / S) / 2`, so 0 or 1 | `w * S`; rows with weight 0 are left out |

The candidate predicts `min(max(0, size), cap) * (2 * q - 1)`, where `q` is the predicted probability of an upward move.

```python
specs = flc.default_diverse_specs(task="regression", preset="fast") + [
    flc.ModelSpec("signed", {"num_leaves": 31}, signed_magnitude=True),
    flc.ModelSpec("signed_cap", {"num_leaves": 31}, signed_magnitude=flc.SignedMagnitude(cap=5.0)),
]
ens = flc.DiverseEnsemble(task="regression", specs=specs).fit(X, y)
```

- **Separate magnitudes.** `SignedMagnitude(positive=A, negative=B)` takes non-negative upward and downward magnitudes, one
  per training row, and uses `S = A + B` and a fractional direction target `(1 + (A - B) / S) / 2`. `y` stays the target that
  candidates are scored on, so it should be `A - B`.
- **Cap.** `cap` bounds the training target `S` and the predicted size. `A - B` is clamped to `[-S, S]` after the cap and
  before the ratio.
- **Out-of-fold scoring.** Both models are trained inside every fold and combined before the candidate is scored and blended
  with the others.
- **Averaging.** The two models of each fold and repeat are combined first, and the products are averaged after that, also after
  saving and loading.
- **Weight scale.** The direction weights of each training fold are divided by their mean `S`. This does not change what the
  model aims for; it makes `min_sum_hessian_in_leaf` and `lambda_l2` independent of the unit of `y`.
- **Folds without a direction.** If all training targets of a fold are zero, its direction model is constant and predicts 0. If a
  held-out fold has only zeros, its direction model trains without early stopping.

The winning ensemble, unless it also contains a family with a link function such as `poisson` or `reg_sqrt`, compiles into one
`Booster` with an `FLCC` v3 or `composite` text v3 file, predicts on CPU, CUDA, and Metal, and
supports `compress("auto")` but no other compression method. A signed candidate needs the plain `regression` objective. `fit()`
raises an error for `linear_tree`, sparse-oblique trees, vector-leaf trees, `reg_sqrt`, `boosting="rf"`,
`monotone_constraints`, `model_shrink_rate`, `nesterov`, `target_transform`, and row policies (`rows=`, `tomek=`).

Outside `DiverseEnsemble`, `flc.build_signed_magnitude_targets(y)` returns the targets and weights for `flc.train`, and
`flc.Booster.create_signed_magnitude(size, direction)` combines the two Boosters.

Next to a family with a link function, `predict()` blends all members on the target scale and refuses `offset` and `exposure`.

**Offsets at prediction, for every ensemble**: `predict(X, offset=...)` or `exposure=...` adds one value, or one per row, once
to the prediction of the whole ensemble, however many members it has:

| Ensemble | Scale of the offset |
|---|---|
| Binary, multiclass | Margin (`raw_score=True`), before the sigmoid or softmax. A blend of probabilities uses the logit of the blend. An offset common to all classes cancels in the softmax |
| Multiclass random forests only, with `ens.multiclass_output_ == "class_shares"` | Blended class shares (`raw_score=True`), before they are normalized to a sum of 1. There is no softmax, so an offset common to all classes does change the probabilities |
| L2 regression, including `linear_tree`, `log1p` and signed magnitude members | The target |
| Only members with a log link (`poisson`, `gamma`, `tweedie`) | Logarithm of the prediction: it is multiplied by `exp(offset)` |
| Only members with one other link (such as `reg_sqrt`) | That link scale of the prediction; probabilities that a blend moves outside `[0, 1]` count as 0 or 1 |
| Members with different links, or a blend of ranks | Refused with an error |

**Backends**: CPU, CUDA, and Metal.

## Automatic Feature Engineering & Embedded Pools

`DiverseEnsemble` automatically fits and embeds native C++/CUDA feature transforms into the compiled `Booster`, so inference runs directly on raw inputs without external preprocessors or sidecar files:

1. **CatBoost-style 1-way & 2-way CTR pool (`CatCTRPool`) & high-cardinality bin capping**:
   - Controlled by `cat_ctr="auto"` (default; activates when categorical columns have `max_cardinality >= 16` or at least 2 categorical columns with combined cardinality `>= 32`), `cat_ctr=True`, or `cat_ctr=False`.
   - Tuned via `cat_ctr_max_order` (`"auto"`, `1`, or `2`, default `"auto"`), `cat_ctr_max_pairs` (`"auto"` or integer `>= 0`, default `"auto"`), and `cat_ctr_priors` (`"auto"` or positive sequence, default `"auto"`). In `"auto"` mode, C++ adapts the order, pair cap (`15` on mixed numeric+categorical tables vs `45` on pure categorical tables), and empirical-Bayes smoothing priors (using 1-way heavy priors `{20.0, a_imb}` on high-dimensional rare-positive mixed tables with `minority_rate < 5%` and `n_orig_num >= 10` to prevent rare-category overfitting, and multi-prior `{1.0, 10.0, 50.0}` on non-rare high-cardinality binary tables with `max_cat_card >= 128` and `n_rows >= 2,000`).
   - **Native multiclass `CatCTRPool`**: automatically enabled in `"auto"` mode on multiclass tables with `2 < num_class <= 12` (skipping wide low-cardinality tables with `> 25` categoricals and `max_card < 16` where native categorical splits are already optimal, or explicitly enabled via `cat_ctr=True` up to `64` classes). Computes fold-clean per-class smoothed posteriors `(cnt_c + prior * prior_c) / (cnt + prior)` for each class `c` (using complementary-fold priors during OOF training and full-data `global_priors[c]` at inference; note that when candidate 2-way pairs exceed `max_pairs`, pair ranking inspects training labels). In `"auto"` mode on multiclass tables, C++ uses a compact single prior (`{10.0}`), up to `10` multi-class-variance-scored 2-way pairs for `num_class <= 6`, and 1-way CTR for `num_class > 6`. Embedded natively inside `to_booster()` (text and `.falb`, using `cat_ctr_pool` format `version=2`, which requires Falcata >= 1.5) for both CPU and CUDA prediction.
   - When `CatCTRPool` is active, `cat_high_card_threshold=255` (forwarded natively to the C++ Dataset parameter `max_cat_bins`) caps categorical columns to at most `255` native categorical bins (the top `254` most frequent categories plus bin `0` for rare/missing values; raw sparse category IDs `> 131,072` fall back to numerical bins to bound split-bitset memory) instead of allocating giant per-level categorical histograms — eliminating multi-gigabyte VRAM bloat and keeping 8-bit CUDA row storage (`255 + 1 = 256` slots) and shared-memory categorical split finders while preserving exact Fisher categorical splits on frequent levels and full tail-category signal through `CatCTRPool`. Set `cat_high_card_threshold=0` (or `max_cat_bins=0` on `Dataset`) to retain native categorical bins of arbitrary cardinality.
   - Lookup statistics and RSFC numeric discrete/binned decisions and quantile edges are computed strictly out-of-fold using `fold_ids` during training (note that supervised 2-way pair ranking when candidate pairs exceed `max_pairs` and RSFC subset screening inspect positive-weight training labels globally before fold-complement statistics are materialized) and embedded natively inside `to_booster()` via `Booster.set_cat_ctr_pool()`.
   - **Schema-aligned strictly nested fold-clean CatCTR (`cat_ctr_nested="auto"`, `FLC_CatCTRFitNestedFold` / `CatCTRPool.transform_nested_fold`)**: on high-cardinality categorical tables (`max_card >= 64`, `400 <= n_rows <= 150_000`, `nfold <= 10`, and `>= 2.0 s` remaining time budget), standard single-level outer-fold CTR still allows training rows *outside* fold `f` to absorb fold-`f` labels through their complementary fold sums. When `cat_ctr_nested` activates (`ens.cat_ctr_nested_applied_ == True`), Falcata invokes native C++ `FLC_CatCTRFitNestedFold` per outer fold `f`: outer training rows (`outer_fold_ids != f`) receive strictly nested stratified inner-K-fold (`inner_nfold = min(8, max(2, min_tr_n // 2))`) OOF CTRs and validation rows (`outer_fold_ids == f`) receive outer-training CTR lookups — never reading `y` or `sample_weight` on `target_fold` — while preserving the **exact 1-way/2-way/RSFC spec schema and priors of `pool_full`** for bit-aligned `to_booster()` export and `compress()` support. Pure-categorical `ObliquePool` projections are also recomputed per fold from the nested CTR columns cleanly. Set `cat_ctr_nested=False` to disable or `True` to force on any active `CatCTRPool`.
   - **Random Subset Feature Compression (`cat_ctr_rsfc`, `CatCTRPool` v3, default `False`)**: opt-in (`cat_ctr_rsfc=True` or `"auto"`) k-way feature compression that screens up to `96` deterministic seeded `k`-way (`k = 3..5`) subsets over moderate-cardinality categoricals, small discrete integer flags (such as binary `0/1` indicators), and (when `cat_ctr_rsfc=True` or calling `CatCTRPool` directly) 4-bin equal-frequency quantile-discretized numeric columns using 2-fold out-of-sample CTR validation gain (`>= max(0.025, 0.75 / sqrt(n_rows))` above the super-additive independent baseline $\sqrt{1 - \prod_m (1 - s_m^2)}$ and validation key support `>= 25%`), retaining up to `6` (`standard`/`automl`) or `4` (`fast`) highest-gaining subsets folded into the same embedded `CatCTRPool` v3 lookup tables (persisted in text and `.falb` models using `cat_ctr_pool` format `version=3`, which requires Falcata >= 1.5, and evaluated natively on CPU and CUDA via 64-bit SplitMix64 joint hashing; finite values beyond float32 range map to missing code `0`). Requiring super-additive gain prevents redundant additive combinations from bloating the feature matrix while retaining genuine higher-order interactions and multi-way combinatorial conjunctions. In `"auto"` mode, RSFC activates on tables with at least `3` categorical/promoted-binary columns (skipping all-continuous tables so their saved models remain v1/v2-free, and skipping rare-positive high-dimensional mixed tables with `minority_rate < 5%` and `>= 10` numeric features); set `cat_ctr_rsfc=True` to include continuous quantile-binned numeric columns as well. Defaulting to `False` preserves backward-compatible v1/v2 model formats and avoids global subset-screening optimism on standard tables unless opted in. If zero subsets clear the gain threshold and standard categorical CTR is inactive, no pool is attached (`cat_ctr_applied_ == False`).
   - **Binary-cardinality categorical promotion (`promote_binary_cats=True`)**: unordered 2-level pandas `category` columns (declared category count `== 2`) and explicit NumPy/integer categorical columns whose finite values are strictly in `{0, 1}` (no negative missing sentinels) are promoted to numeric `0/1` features for `ObliquePool`, `linear_tree`, and tree binning. On pure-binary or wide (`> 12` categoricals) tables they are excluded from `CatCTRPool` so 2-level indicators do not add noisy 1-way CTR or crowd out multi-level pair slots, while compact mixed tables keep them in `CatCTRPool` for 2-way interactions. For pandas DataFrames, `Booster.pandas_categorical` retains every `category` column's exact vocabulary (and missing/unseen levels map to `NaN`) so `to_booster().predict(X_test)` remains invariant to category ordering. Inspect `ens.promoted_binary_cat_indices_` or set `promote_binary_cats=False` to disable.
2. **Native C++/CUDA embedded `FeaturePool` v4 ("Falcata-Prep v3/v4", `feature_interactions="auto"`, `groupby_aggs="auto"`, `freq_encoding="auto"`, `row_stats="auto"`, `parse_datetimes="auto"`, `sparse_svd="auto"`, `sparse_svd_rank=16`)**:
   - `FeaturePool` runs natively in C++ between `CatCTRPool` and `ObliquePool` (`raw -> CatCTRPool -> FeaturePool -> ObliquePool -> Trees`) and embeds directly inside `to_booster()` via `Booster.set_feature_pool()` (persisted in both text and `.falb` models with backward-compatible v1/v2/v3/v4 parsing and evaluated on CPU and CUDA without external sidecars).
   - **Native C++ datetime-string parser (`parse_datetimes="auto"`)**: during `DiverseEnsemble.fit()` / `predict()` / `transform_features()`, automatically detects string/categorical columns where `>= 85%` of non-empty values parse cleanly in a single consistent format (`YYYY-MM-DD`, `DD-MM-YYYY`, or `MM/DD/YYYY`, years in `[1900, 2150]`, with optional `HH:MM[:SS]` and `Z`/`±HH:MM`/`±HHMM` UTC offset via `FLC_ParseDatetimeStrings`; ambiguous `DD-MM` vs `MM-DD` ties default to day-first) and replaces each detected column with 6 numeric features (`epoch_days`, `year`, `month`, `day`, `day_of_week`, `day_of_year`) plus pairwise `epoch_days` differences in float64 precision. Note: datetime string parsing runs in `DiverseEnsemble` before the numeric/categorical `Booster` pipeline (and for `category` columns, is skipped in `"auto"` mode when `compression` is set, while raw string columns are still parsed so fitting succeeds); if calling an exported `to_booster().predict()` on a DataFrame with raw string dates, either call `ens.transform_features(X)` or fit with `parse_datetimes=False`.
   - **2-stage non-linear pairwise numeric interactions (`feature_interactions`)**: screens up to `48` candidate numeric columns (including promoted binary indicators) via a fast 2-stage univariate + pairwise shortlist using `max(linear |r|/ANOVA, 2-fold out-of-sample 16-bin histogram split-gain)` (using binary logloss reduction on `{0, 1}` targets, MSE variance reduction on regression, and Brier reduction on multiclass up to `1024` classes) on float32-canonicalized candidate values, and retains up to `32` (`max`/`tabarena`), `24` (`standard`/`automl`), or `16` (`fast`; also capped at `16` on small tables `n_rows < 2500` in `"auto"` mode) pairwise operations across `a - b`, `a + b`, `a * b`, safe ratio `a / (|b| + 1e-3)`, signed ratio `a / (b + (b < 0 ? -1e-3 : 1e-3))`, bounded normalized diff `(a - b) / (|a| + |b| + 1e-3)`, and `signed_log1p(a) - signed_log1p(b)` (clamped to `[-1e15, 1e15]` with `NaN` propagation) that improve signal over their stronger constituent by at least `max(0.02, 0.5 / sqrt(n_rows))` in `"auto"` mode.
   - **Empirical-Bayes relative group-by aggregations, low-cardinality integer dual-view & pseudo-categorical quantile binning (`groupby_aggs`)**: ranks `(cat_col, num_col)` pairs using strictly target-independent candidate shortlists and unsupervised between-group variance `R^2` (`0.02 <= R^2 <= 0.98`, or `0.08 <= R^2 <= 0.96` for pseudo-categoricals), additionally exposing low-cardinality non-negative discrete integer columns (`3..32` distinct values) as discrete group-by keys on `standard`/`automl`/`max`/`tabarena`, and automatically synthesizing up to `3` equal-frequency 8-bin quantile pseudo-categorical keys on compact all-numeric tables (`n_rows >= 1500`, `3 <= n_num <= 32` in `"auto"` mode; `n_rows >= 100` and up to `64` numeric columns when calling `FeaturePool` directly, with fold-complement quantile edges during CV training). Emits `5` relative features per surviving pair — shrunk `mean`, `std`, `z_score`, `x - mean`, and `x / (|mean| + std + 1e-3)` (`prior = 5.0`, capped at `4` pairs on small tables `n_rows < 2500` in `"auto"` mode) — computed out-of-fold during CV training (or leave-one-out when `fold_ids` is omitted) and evaluated from compact sorted CSR lookup tables at inference. Unseen numeric category codes fall back to the global mean/std; for pandas `category` columns, unseen labels map to `NaN` (missing category key `0`), matching the trained missing-category group if missing values were present during training or the global mean/std otherwise.
   - **Native fold-clean frequency encoding (`freq_encoding="auto"`)**: computes out-of-fold (or LOO) normalized category frequency tables natively in C++ and evaluates them identically on CPU and CUDA via sorted CSR tables. In `"auto"` mode, activates on `standard`/`automl`/`max`/`tabarena` when `n_rows >= 250` and encodes only columns whose cardinality is `>= 16` (`min_freq_cardinality=16`), avoiding noisy frequency columns on low-cardinality fields of mixed tables; set `freq_encoding=True` (`min_freq_cardinality=2`) to enable unconditionally.
   - **Native embedded Sparse Truncated SVD (`sparse_svd="auto"`, `sparse_svd_rank=16`)**: fits a deterministic OpenMP C++ Halko-Martinsson-Tropp Randomized Truncated SVD (`q=2` power iterations, exact Jacobi eigendecomposition, zero external dependencies) over a TF-IDF row-L2-normalized sparse indicator matrix of missingness flags (`2%–98%`), binary `0/1` flags (`1%–99%`), and top-frequency categorical one-hot levels (up to `4,096` terms), projecting rows onto the top `k <= 32` right singular vectors identically on CPU and CUDA inside `EmbeddedFeaturePool` (`version=4`). In `"auto"` mode, activates on `standard`/`automl`/`max`/`tabarena` for binary and regression rich multi-categorical tables (`>= 12` categorical columns, `n_rows >= 2,500`, `n_raw_features <= 500`); set `sparse_svd=True` to enable on any sparse/binary/categorical/multiclass table or `sparse_svd=False` to disable. Inspect `ens.sparse_svd_rank_` after `fit()`.
   - **Unsupervised row-wise summaries (`row_stats="auto"`)**: emits standardized continuous row-wise statistics (`z_mean`, `z_std`, `z_min`, `z_max`, `z_l2`, `nonzero_frac`, computed out-of-fold during CV training) and, when `row_stats=True`, binary-indicator IDF summaries (`active_sum`, `active_frac`, `idf_sum`, `idf_max`). In `"auto"` mode, activates the continuous z-score summary block on wide continuous tables (`n_rows >= 2500`, `>= 20` non-binary numeric features, `preset` in `standard`/`automl`/`max`/`tabarena`). Saved models emit backward-compatible `version=2` when only interactions/group-by are active, `version=3` when frequency/row-stats are active without SVD, and `version=4` only when embedded Sparse SVD is active.
   - Automatically activated in `"auto"` mode for dense preset/AutoML ensembles (`specs=None`, non-SciPy-sparse inputs, `n_rows >= 100`, `n_raw_features <= 250`, `num_class <= 1024`). If no candidate passes the screening thresholds, no `FeaturePool` is attached (`ens.feature_pool_applied_ == False`) and inference incurs zero overhead. When supplying custom `specs=[...]`, pass `feature_interactions=True`, `groupby_aggs=True`, `freq_encoding=True`, and/or `row_stats=True` explicitly to enable; pass `False` to disable.
3. **Multi-scale, supervised ridge & RankGauss `ObliquePool` v2**:
   - Controlled by `include_oblique=True`, `oblique_projections=128`, `oblique_density=(2.0, 3.0, 5.0)`, `oblique_supervised_fraction="auto"` (`0.5` when `n_rows >= 4000`, else `0.0`), `oblique_ridge_lambda=10.0`, and `oblique_rank_gauss=None` (defaults to `"auto"` on `preset="max"`/`"tabarena"`, `False` on `fast`/`standard`/`automl`).
   - **Embedded RankGauss view (`oblique_rank_gauss`, `ObliquePool` v2, default `None`)**: automatically `"auto"` on `max`/`tabarena` and `False` on `fast`/`standard`/`automl`; monotone piecewise-linear quantile-normal view fitting up to `64` knots per column mapping values smoothly into $\Phi^{-1}(u) \in [-3, +3]$ (`NaN` maps to `0`, extreme test outliers clamp smoothly at each column's learned endpoint z-values within $[-3, +3]$) before evaluating both sparse random oblique hyperplanes and supervised Ridge projections. Columns require at least `32` finite sampled values, at least `8` distinct float32 values, and at least `4` distinct merged knots to activate RankGauss (otherwise falling back to median/IQR). In `"auto"` mode, RankGauss activates only on extreme heavy-tailed (`> 15 * IQR`) or zero-inflated spiky continuous columns (leaving clean symmetric columns on linear median/IQR scaling); set `oblique_rank_gauss=True` to normalize all qualifying continuous columns. Defaulting to `False` on `fast`/`standard`/`automl` preserves backward-compatible `version=1` model formats and linear oblique geometry on smooth physics tables unless opted in.
   - Embedded natively inside `to_booster()` via `Booster.set_oblique_pool()` (persisted in text and `.falb` models as `oblique_pool` format `version=2` when RankGauss knots are active, requiring Falcata >= 1.5, or backward-compatible `version=1` when no RankGauss knots are present) and evaluated natively on CPU and CUDA. If the selector prunes every oblique family to zero weight, the embedded pool stores zero projection terms (`zero_terms=True`) so inference pays no projection cost while keeping feature widths consistent.
4. **Row-missingness summaries (`missing_summary`)**:
   - Controlled by `missing_summary="auto"` (default; activates when missing rate `>= 1%` and `n_raw_features >= 4`), `True`, or `False`.
   - Appends `[total_na, blk_0_na, ..., blk_{B-1}_na]` (up to 4 column blocks) computed natively via `FLC_ComputeMissingSummary` and embedded directly into the `Booster`'s `EmbeddedObliquePool` (`na_summary_blocks_`).

You can inspect `ens.cat_ctr_applied_`, `ens.cat_ctr_pool_`, `ens.oblique_pool_`, `ens.selected_uses_oblique_`, `ens.na_rate_`, and `ens.na_summary_blocks_`, or call `ens.transform_features(X)` to materialize the unified feature space explicitly.

---

## Automatic Imbalance Handling (`imbalance="auto"`)

For `task="binary"`, setting `imbalance="auto"` (default) profiles the training labels via `flc.imbalance_profile(y, threshold=imbalance_threshold)` (default `imbalance_threshold=0.15`):

- When `minority_rate < imbalance_threshold` (or when `imbalance=True`), `DiverseEnsemble`:
  1. Extends the zoo with `imbalanced_diverse_specs(preset)` (RUS, dynamic per-tree Balanced RF/ERT, zero-copy ROS, CV-clean Tomek Links, Focal Loss, and `is_unbalance` families).
  2. Automatically enables **8-bit tail-aware binning** (`tail_bin_fraction=0.2`) unless `tail_bin_fraction` was explicitly set in `base_params`.
  3. Applies calibrated prior-odds offsets during held-out fold validation loss evaluation so shifted families early-stop on true-distribution loss.
  4. Fits the sparse selector on unresampled out-of-fold predictions so output probabilities remain calibrated to the true prior, and prunes any imbalance remedy that does not help on your dataset.
- Automatic Tomek-link cleaning is guarded by `tomek_max_pairs=500_000_000` (`n_min * n_rows`); if exceeded, Tomek cleaning is skipped with a warning (`ens.tomek_skipped_ = True`).

See [Imbalanced Learning & Unified Row Multiplicities](imbalanced-learning.md) for full details on `row_mult`, Tomek Links, Focal Loss, and `tail_bin_fraction`.

---

## Soft Labels (`soft_labels=True`)

`objective="binary"` needs hard labels. The CPU and the batched ensemble trainers take every label above 0 as a positive, so a label of 0.1 counts as much as 1.0; a single model on CUDA gives labels strictly between 0 and 1 the gradient of a negative. Falcata warns when it sees labels strictly between 0 and 1. If your labels are probabilities, such as teacher predictions or averaged annotator votes, pass `soft_labels=True` to train `objective="cross_entropy"` on them instead:

```python
clf = flc.FalcataClassifier(soft_labels=True).fit(X_train, p_train, sample_weight=confidence)
p_test = clf.predict_proba(X_test)[:, 1]

ens = flc.DiverseEnsemble(task="binary", soft_labels=True, nfold=5).fit(X_train, p_train)
p_test = ens.predict(X_test)
```

Labels must be in `[0, 1]`; hard 0/1 labels may be mixed in. The option is off by default, and `objective="binary"` trains the same models as before.

| Part | With `soft_labels=True` |
| --- | --- |
| Objective, early stopping, stage-1 screening, selector, L2 stacker | Cross-entropy against the soft labels |
| CV folds | Not stratified (there are no classes); pass `fold_ids` or `groups` for your own folds |
| Selectors | `best`, `mean`, `prob_mean`, `top_k`, `caruana`, `nn_ridge`, `nn_ridge_simplex`, `nn_logistic`, `nn_logistic_simplex`. The AUC, PR-AUC and rank selectors are refused |
| Class weights, `is_unbalance`, `scale_pos_weight`, focal, `asl_gamma_neg`, `binary_pos_margin`, `rf_breiman_leaves`, class-wise bagging, `sigmoid` | Refused. Use sample weights where a method takes them |
| `BalancedRUS`, `BalancedROS`, Tomek links, `imbalance=True` | Refused; `imbalance="auto"` is off. `Subsample` and `Bootstrap` work |
| Linear trees, RFF and neural members | Off under `"auto"`. `include_linear_trees=True` works, `rff_kernel=True` and `neural_tabular=True` are refused |
| Decision threshold | `predict` / `predict_classes` use 0.5; `optimize_threshold()` is refused. Use `flc.optimize_binary_threshold` on hard-labelled data |
| `FalcataClassifier` metrics | `cross_entropy` by default. `auc`, `binary_error` and other class metrics, and `score()`, need evaluation data with hard 0/1 labels |

scikit-learn's `cross_val_score` and `GridSearchCV` use unstratified `KFold` for continuous labels, and need a scorer that accepts them, for example one built on the cross-entropy or the Brier score.

### Leaf size limits with weighted soft labels

A row adds `weight * p * (1 - p)` to the Hessian of its leaf, where `p` is the current prediction, so at most a quarter of its weight. The two leaf limits use this differently:

- `min_data_in_leaf` is not a row count when weights differ. Split search estimates a child's rows as `rows in node * child Hessian / node Hessian`. With `min_data_in_leaf=100`, a 40-row leaf is allowed in a 1,000-row node once its rows weigh 10 times as much as the others, and refused at equal weights. Multiplying all weights by a constant changes nothing.
- `min_sum_hessian_in_leaf` is an absolute limit on the weighted Hessian, so it does move with the scale of the weights. Its default of 1e-3 restricts almost nothing when weights average 1. When weights are normalized to sum to 1, the Hessian of the whole dataset is at most 0.25, so the default already asks for at least 0.4% of the total weight in every leaf.

For confidence weights, scale them to average 1 and use `min_sum_hessian_in_leaf` to demand evidence. Near `p = 0.5`, `min_sum_hessian_in_leaf=5` asks for a total weight of about 20 per leaf. Confident predictions have smaller Hessians, so the same limit then asks for more weight.

---

## Native C++ Selection, Merging & Threshold Optimization

After training, `DiverseEnsemble` runs `FLC_EnsembleSelectAndMerge` — a single C++ entry point that performs cross-validated regularization tuning, sparse weight selection, exact $O(N \log N)$ binary threshold optimization, and parallel pruned single-`Booster` merging.

You can also switch selectors after `fit()` without retraining by calling `ens.select(method=...)`, or invoke `flc.select_ensemble_weights(oof_raw, y, ...)` directly on any `(N, M)` OOF matrix (returning a `SelectionResult`).

### Available Selectors

| `selector` / `method` | Tasks | Space | Single-`Booster` Export (`to_booster`) | Notes |
| --- | --- | --- | --- | --- |
| `"nn_logistic"` *(binary default)* | Binary | Raw margin | Yes | Native C++ Projected-Newton non-negative L2 logistic regression with intercept (free Platt-style calibration). |
| `"nn_logistic_simplex"` | Binary | Raw margin | Yes | Simplex-constrained non-negative L2 logistic regression. |
| `"nn_ridge"` *(regression default)* | Regression, Binary | Raw (reg) / Prob (bin) | Regression only | Native C++ non-negative L2 ridge regression (minimizes Brier score in probability space for binary). |
| `"nn_ridge_simplex"` | Regression, Binary | Raw (reg) / Prob (bin) | Regression only | Simplex-constrained non-negative ridge. |
| `"caruana"` | Binary, Regression | Raw margin | Yes | Caruana et al. (2004) greedy forward selection optimizing binary logloss or MSE. |
| `"caruana_auc"` | Binary | Raw margin | Yes | Caruana greedy forward selection optimizing ROC-AUC (accelerated by exact 6-pass 11-bit LSD radix sorting in C++ for `N >= 2,048`). |
| `"caruana_auc_calibrated"` | Binary | Raw margin | Yes | Caruana ROC-AUC selection + native Newton-Raphson Platt calibration folded directly into weights and intercept (preserves exact ROC-AUC while calibrating LogLoss). |
| `"caruana_pr_auc"` | Binary | Raw margin | Yes | Caruana greedy forward selection optimizing PR-AUC / Average Precision (exact 6-pass 11-bit LSD radix sort in C++ for `N >= 2,048`). |
| `"caruana_pr_auc_calibrated"` | Binary | Raw margin | Yes | Caruana PR-AUC selection + native Platt calibration folded directly into weights and intercept (preserves exact PR-AUC while calibrating LogLoss). |
| `"pr_auc_blend"` | Binary | Raw margin | Yes | Nested-CV, fold-bagged LogLoss-guarded convex blend (7-point $\beta$ grid, `<= +0.5%` CV LogLoss, with large-N candidate shortlisting for `N >= 100,000`) of `nn_logistic` with raw and centered/scaled per-family Platt-aligned `caruana_pr_auc`, compiled into one flat native `Booster`. |
| `"auc_blend"` | Binary | Raw margin | Yes | Nested-CV, fold-bagged LogLoss-guarded convex blend (`<= +1.5%` CV LogLoss, with large-N candidate shortlisting for `N >= 100,000`) of `nn_logistic` with raw and Platt-aligned `caruana_auc`, compiled into one flat native `Booster`. |
| `"roc_auc_optimal"` | Binary | Raw margin | Yes | Nested-CV, fold-bagged blend of `nn_logistic` with raw and Platt-aligned `caruana_auc` maximizing nested-CV ROC-AUC directly (no LogLoss veto), with final Platt probability calibration folded into one flat native `Booster`. |
| `"best"` | Binary, Regression | Raw margin | Yes | Keeps only the single best family by OOF loss. |
| `"top_k"` | Binary, Regression | Raw margin | Yes | Uniform margin average of the top `top_k` families. |
| `"pearson_best"`, `"pearson_top_k"` | Regression | Raw | Yes | The best family, or equal weights for the `top_k` best, by weighted Pearson correlation over all rows. |
| `"pearson_blend"` | Regression | Raw | Yes | Non-negative blend with the highest weighted Pearson correlation. `alphas` holds optional shrinkage values towards equal weights, chosen by held-out correlation. |
| `"mean"` | Binary, Regression | Raw margin | Yes | Uniform margin average of all families. |
| `"prob_mean"` | Binary | Probability | No | Uniform average in probability space. |
| `"rank_mean"` | Binary | Batch rank | No | Tie-aware batch-normalized rank average (ranking diagnostic only; not calibrated for single-row inference). |

### Fixed Blends With Equal Mass per Group

`"mean"` gives every column the same weight, so a model with five replicate fits counts five times. `flc.fit_group_balanced_blend` averages within each group of candidates first and then over the groups. The target never affects the weights.

```python
groups = {"gbdt": ["gbdt_s0", "gbdt_s1", "gbdt_s2"], "linear": ["linear"]}
blend = flc.fit_group_balanced_blend(
    P_calib, groups, candidate_ids=["gbdt_s0", "gbdt_s1", "gbdt_s2", "linear"],
    standardize_members=False,  # average raw predictions within a group
    standardize_groups=True,    # then standardize each group mean
    fold_ids=folds, sample_weight=w,
)
blend.oof_prediction                       # each fold uses moments of the other folds only
P_new @ blend.weights + blend.intercept    # moments frozen on all calibration rows
model = flc.merge_boosters(boosters, weights=blend.weights, intercept=blend.intercept)
```

- The two switches are independent. Standardizing members before or after the average within a group gives different blends when members differ in scale.
- A standardized blend is in units of standard deviations, not in units of the target. Its weights do not sum to 1; do not normalize them again.
- `merge_boosters` combines raw scores, so the merged model matches the blend only for objectives whose prediction is the raw score (`regression`, `huber`, `quantile`, ...), not for log-link ones such as `poisson`. For random forests, fit the blend on `predict(X)`, not on `raw_score=True`, which is the sum over trees.
- A constant column or group mean contributes 0 where it would be standardized. Its mass is not given to the others, and a warning is logged.
- An empty group, or a candidate that is missing, listed twice or unknown, is an error. Leave a candidate out with `exclude=[...]`. `group_weights` and `member_weights` replace the equal masses.
- For a single train/validation split, such as a time split, give the validation rows a `sample_weight` of 0: they do not affect the moments.
- The C function is `FLC_EnsembleFitGroupBalancedBlend`. Like the other selectors, it fits on the CPU from a matrix in host memory. The merged `Booster` predicts on the CPU or CUDA.

### Selecting by Pearson Correlation

Use the `"pearson_*"` methods when the goal is correlation with the target and not squared error. They compare and average families as standardized columns, so a family on a different scale is neither preferred nor penalized. The result is then put on the target's scale by least squares and stored as ordinary weights and an intercept: the merged `Booster` standardizes nothing at prediction time, and one row gets the same prediction alone as in a batch. Families with a link function (such as `poisson`, or `reg_sqrt`) are compared by their converted predictions and blended on the target's scale, which keeps them as separate boosters.

```python
res = flc.select_ensemble_weights(
    oof, y, task="regression", method="pearson_blend",
    sample_weight=w, fold_ids=folds,
    alphas=[0.0, 0.25, 0.5, 1.0],   # shrinkage towards equal weights; 0 is the plain blend
)
res.alpha        # the shrinkage with the highest held-out correlation
res.oof_metric   # that correlation; higher is better
```

- With `fold_ids`, selection, scaling and calibration are repeated without each fold, and `oof_metric` is the correlation of the pooled held-out predictions. Without them it is the correlation on the rows used for the fit, which is optimistic.
- The rows are read twice, for the covariance matrix of the families in each fold. Shrinkage and cross-validation then work on those matrices.
- A constant family gets weight 0. A constant target is an error. If no family correlates positively with the target, the blend is the best single family, with a warning.
- An L2 residual stacker, if enabled, is still accepted by squared error.
- Selection runs on the CPU for every `device_type`, like the other selectors ([#1277](https://github.com/MechaFauna-ai/Falcata/issues/1277) tracks the CUDA version).

### Binary Decision Threshold Optimization

For binary classification, `DiverseEnsemble` automatically optimizes `optimal_threshold_` on calibrated OOF predictions via `FLC_OptimizeBinaryThreshold` (configured with `threshold_metric="f1"` and `threshold_beta=1.0`; supported metrics: `"f1"`, `"fbeta"`, `"youden"`, `"mcc"`):

```python
# Re-optimize threshold for recall-weighted F2 or MCC without retraining
stats = ens.optimize_threshold(metric="fbeta", beta=2.0)
print(stats)  # {"threshold": ..., "score": ..., "precision": ..., "recall": ..., "f1": ..., "mcc": ..., ...}

y_hat = ens.predict_classes(X_test)                  # uses ens.optimal_threshold_
y_hat_custom = ens.predict_classes(X_test, threshold=0.35)
```

You can also call `flc.optimize_binary_threshold(scores, y, metric="f1", beta=1.0, sample_weight=None)` standalone.

---

## Pure-Tree & Hybrid L2 Residual Stacking (`meta_learner`)

On `"fast"`, `"standard"`, and `"automl"` presets (or whenever `compression` is set), `meta_learner` defaults to `"linear"`, folding all selected pure-tree family weights and the selector intercept into one flat native `Booster`. On `"max"` / `"tabarena"` with `compression=None`, `meta_learner` defaults to `"auto"`.

To control the optional second-level residual GBDT stacker over the surviving Level-1 family margins (plus summary statistics `z_l1`, `std`, `min`, `max`, `spread`, and up to 12 top raw numeric features by L1 gain importance), set `meta_learner`:

| `meta_learner` | Behavior |
| --- | --- |
| `"linear"` | Linear margin/probability combination only; preserves single-`Booster` export (`to_booster()`) for pure-tree raw-space selections. |
| `"auto"` | Fits a CV-clean shallow residual GBDT (`max_depth=3`, `num_leaves=7`, `lambda_l2=25.0`) initialized from `z_l1` and activates it **only if** OOF loss improves by at least `0.05%` relative (`rel_improve >= 5e-4`). Whenever surviving non-pure-tree candidates (`neural_tabular`, `rff_kernel`, `linear_tree`, or `log1p`) carry positive weight, supports **hybrid L2 residual stacking** over the combined Level-1 margins (while keeping pure-tree single-`Booster` composite export when only pure-tree families survive). Automatically skipped when `compression` is set. |
| `"gbdt_residual"` | Same CV-clean residual GBDT stacker with a lower activation gate (`rel_improve >= 1e-4`), even when `compression` is set (producing a hybrid compressed wrapper). |

When activated (`ens.l2_applied_ == True`), `ens.predict(X)` evaluates Level-1 predictions followed by `ens.l2_booster_` automatically; pure-tree L2-stacked ensembles compile into a single native C++ `CompositeBoosting` `Booster` via `to_booster()` (supporting CPU inference, `FLCC`/`.falb` and text persistence, and native `compress("auto")`).

### L2 Acceptance Gate Evaluation (`l2_eval_mode`)

By default (`l2_eval_mode="fast"`), the L2 acceptance check fits L1 survival, weights, intercept, and gain-ranked columns once on the full outer OOF matrix before running the L2 fold loop (using an inner 15% holdout for L2 early stopping, group-aware when `groups=` is passed to `fit()`). This fast approximation is well suited for time-budgeted AutoML runs, but outer-fold labels still influence the shared L1 blend and meta-features evaluated on that fold.

For strict outer-label isolation (e.g. comparing small stacking improvements on correlated or grouped observations), set `l2_eval_mode="nested"`:

| `l2_eval_mode` | Behavior & Cost | Diagnostics |
| --- | --- | --- |
| `"fast"` *(default)* | Single outer L1 pass + K-fold L2 fit over the shared L1 blend (`~1x` cost). | `ens.l2_eval_mode_ == "fast"`, `ens.l2_oof_metric_` reports the fast shared-L1 OOF loss (`l2_nested_*` attributes are `None`). |
| `"nested"` | For each outer fold `F`, fits an isolated inner `DiverseEnsemble` strictly on `fold_ids != F` (supervised transforms, L1 families, weights, intercept, gain selection, stopping, and L2 residual boosters), predicts both pre-gate L1 and L2 margins on `F`, compares them on identical outer rows, and refits deployment L2 separately if accepted. **Additional cost:** roughly `(nfold + 1)x` L1+L2 training time. | `ens.l2_eval_mode_ == "nested"`, `ens.l2_nested_l1_oof_` / `ens.l2_nested_l2_oof_` (pre-gate outer predictions), `ens.l2_nested_l1_metric_` / `ens.l2_nested_l2_metric_`, and `ens.l2_oof_metric_ == ens.l2_nested_l2_metric_`. |

Supplying `groups=` to `ens.fit(X, y, groups=groups)` (with or without explicit `fold_ids=`) builds group-clean outer folds via `GroupKFold` when `fold_ids` is omitted and keeps inner CV folds and L2 early-stopping holdouts group-isolated in both modes. When `time_limit` is set, nested evaluation is skipped upfront if remaining budget is below the estimated outer L1 duration and checks the deadline between outer folds (each inner fold runs untruncated so outer-fold labels cannot affect inner stopping or screening via wall-clock timing; a tight budget can therefore overrun by up to one inner fold).

---

## Native TabM-mini Neural Tabular Model, RFF Kernel v2 & Multiclass Temperature Calibration

### Native C++/CUDA TabM-mini BatchEnsemble MLP (`neural_tabular` / `NeuralTabularModel`)

Smooth tabular problems and high-order continuous/categorical interactions benefit from blending trees with a genuinely neural inductive bias. Falcata includes a zero-dependency native C++/CUDA **TabM-mini Periodic-Embedding BatchEnsemble MLP** (`FLC_NeuralTabularFitCVEx` / `FLC_NeuralTabularFitCV` / `FLC_NeuralTabularPredictEx` / `FLC_NeuralTabularToBytes`, wrapped by `flc.NeuralTabularModel` with optional wall-clock `time_limit=` and `time_limit_reached_`) — **no PyTorch, no cuBLAS, no external runtime dependencies**:

- **Architecture:** Leak-free per-fold 64-knot RankGauss numeric preprocessing + missingness indicators + learnable Periodic Sinusoidal Embeddings (PLR) + learned categorical embeddings (vocab `<= 128`, with code `0` reserved for missing/rare/OOV levels) feeding a `K`-member BatchEnsemble MLP (`K=8` default; shared hidden weights with per-member rank-1 scaling vectors, RMSNorm + SiLU + Dropout in `[0.0, 0.5]` + 2 residual blocks, independent per-member output heads, and independent per-member TabM losses trained with AdamW + cosine decay + early stopping on the held-out fold validation loss).
- **Pure CUDA + OpenMP CPU inference parity:** Trains natively on GPU via custom shared-memory tiled FP32 SGEMM and fused TabM-mini CUDA kernels on an isolated non-blocking stream (typically 1–3 s per 5–8-fold CV fit on RTX-class GPUs). On identical fitted weights, CPU and CUDA forward inference match closely (verified within `1e-4` in tests; typically `< 1e-6` on standard scales; under `device_type="auto"`, tiny batches `< 256` rows route to CPU to avoid per-fold GPU transfer overhead, while explicit `device_type="cuda"` always runs on CUDA and raises a `[CUDA]` error if no GPU is available). Note that GPU backward passes use floating-point `atomicAdd` reductions, so repeated CUDA fits can differ slightly in low-order bits, and per-fold early stopping inspects the held-out fold labels to pick the best epoch (analogous to early-stopped GBDTs).
- **Multi-config TabM-mini Zoo (`FLC_EnsembleNeuralConfigs`) & `DiverseEnsemble` integration:** Supports `regression`, `binary`, and `multiclass` (up to `32` classes in `"auto"` mode, `64` explicit). Defaults to `False` on `"fast"`/`"standard"`/`"automl"` (and whenever `compression` is set) to preserve pure-tree `to_booster()` export, and defaults to `"auto"` on `"max"`/`"tabarena"` when `compression=None` (excluding `preset="fast"` and custom `specs=`, gated to `1 <= n_features <= 500`, `40 <= n_rows <= 100_000` on CUDA/GPU and `1 <= n_features <= 40`, `40 <= n_rows <= 3_000` on CPU). On `"max"` / `"tabarena"` with default `neural_k`/`neural_hidden_dim`/`neural_max_epochs`, native C++ `FLC_EnsembleNeuralConfigs` expands the neural candidate into **up to 3 TabM-mini configs**: `tabm_neural` (balanced baseline), `tabm_regularized` (`k=16`, stronger dropout/weight-decay), and `tabm_wide` (`k=16`, `hidden_dim=256`, enabled on CUDA for `n_rows <= 50_000, n_features <= 250` on regression or `n_rows <= 25_000, n_features <= 120` on classification; CPU `max` runs up to 2 configs for `n_rows <= 2,000` and 1 above that), with isolated per-config `time_limit` slices. Pass `neural_tabular=True` to opt in unconditionally on any preset or custom `specs=` (tuned via `neural_k=8`, `neural_hidden_dim=0` auto, `neural_max_epochs=120`; averages across repeats under `true_repeated` CV); the CV selector blends surviving neural configs alongside tree families and prunes them (`ens.neural_weight_ == 0.0`) whenever trees dominate.

```python
# Standalone C++/CUDA TabM-mini neural model
nn = flc.NeuralTabularModel(
    task="multiclass",
    num_class=4,
    k_members=8,
    device_type="cuda",
).fit_cv(X_num_train, X_cat_train, y_train, fold_ids)
probs = nn.predict(X_num_test, X_cat_test)

# Or blended natively inside DiverseEnsemble
ens = flc.DiverseEnsemble(
    task="binary",
    preset="standard",
    neural_tabular=True,      # or "auto" (default on preset="max" / "tabarena")
    neural_k=8,
    device_type="cuda",
).fit(X_train, y_train)
```

### Multi-Scale Random Fourier Feature Kernel v2 (`rff_kernel` / `RFFKernelModel`)

Axis-aligned trees can struggle on smooth continuous physics or engineering functions where kernel methods excel. Falcata provides a native OpenMP C++ multi-scale Random Fourier Feature kernel model (`FLC_RFFKernelFitCV` / `FLC_RFFKernelFitCVMulticlass` / `FLC_RFFKernelPredict` / `FLC_RFFKernelPredictMulticlass`, wrapped by `flc.RFFKernelModel`) that standardizes numeric features (clipping test-time outliers to `[-6, +6]` and mapping non-finite values to `0`) and builds `[1, x_std, sqrt(2 / K) * cos(W x_std + b)]` across three RBF bandwidth scales `{0.25, 1.0, 4.0} / D_active`:

- **Regression (`task="regression"`):** Exact fold-complement Cholesky Kernel Ridge over an 8-point log-spaced L2 grid.
- **Binary (`task="binary"`):** Damped Newton-Cholesky (IRLS) Kernel Logistic Regression with warm-start continuation across L2 strengths.
- **Multiclass (`task="multiclass"`):** Böhning's (1992) Quadratic Majorization-Minimization multiclass multinomial logistic regression (using the exact `0.5` spectral upper bound on the zero-sum centered class subspace with one shared `P x P` Cholesky factorization per L2 strength for monotonically non-increasing regularized multiclass cross-entropy, warm-started across the L2 grid, supporting up to `16` classes in `"auto"` mode and `64` explicit).
- **`DiverseEnsemble` integration:** Defaults to `False` on `"fast"`/`"standard"`/`"automl"` (and when `compression` is set) to preserve pure-tree `to_booster()` export, and defaults to `"auto"` on `"max"`/`"tabarena"` for uncompressed binary, regression, and multiclass (`<= 16` classes) tables (excluding `preset="fast"` and custom `specs=`, gated to `2 <= D_num <= 256`, `na_rate < 0.30`, `50 <= n_rows <= 25_000` for classification or `50_000` for regression; automatically capping `rff_n_features` at `128` on wide `D_num > 64` or `n_rows > 10_000` classification tables). Pass `rff_kernel=True` to opt in unconditionally on any preset or custom `specs=`; the CV selector blends `rff_kernel` alongside tree families and prunes it (`ens.rff_weight_ == 0.0`) whenever trees dominate.

```python
ens = flc.DiverseEnsemble(
    task="regression",
    preset="standard",
    rff_kernel=True,          # or "auto"
    rff_n_features=256,
).fit(X_train, y_train)
```

### CV-Gated Multiclass Temperature Calibration (`multiclass_temperature`)

For `task="multiclass"`, `DiverseEnsemble` defaults to `multiclass_temperature="auto"` (native C++ `FLC_SelectMulticlassEnsembleWeightsCVCalibrated` / `FLC_FitMulticlassTemperatureCV`). After selecting non-negative family weights and centered class intercepts, Falcata evaluates the out-of-fold ensemble logits from the per-fold selector weights at the chosen `alpha` and fits a strictly convex 1-D Newton scalar temperature `T in [0.25, 4.0]` (`z_cal = z / T`) across the same CV fold partition.

- Only activates (`ens.multiclass_temperature_applied_ == True`) when CV multiclass logloss improves over `T = 1.0` (`>= 1e-4` relative for `"auto"`, `> 0` for `True`).
- Folds `1 / T` directly into the compiled family weights and class intercepts — **zero format change**, so pure-tree selections still export **one flat native multiclass `Booster`** via `to_booster()` (and hybrid `rff_kernel`/`neural_tabular` selections apply the exact same calibrated weights without double-scaling; note that for `nn_logistic_simplex`, the compiled weights sum to `1 / T`). Set `multiclass_temperature=False` to disable.
- Ensembles of random forests only that predict normalized class shares (`ens.multiclass_output_ == "class_shares"`) have no temperature.

---

## Cross-fitted teachers with training-only features

Some training rows have measurements that will never exist at prediction time. `flc.cross_fit_teacher` trains a teacher
on `[X, Z]`, where `Z` holds those measurements, and a student on `X` whose targets are
`(1 - alpha) * y + alpha * teacher`. Rows without `Z` keep their label. The teacher is thrown away, so the student is an
ordinary `Booster` that needs `X` only.

```python
params = {"objective": "regression", "num_leaves": 31, "learning_rate": 0.05}
common = {"student_params": params, "teacher_params": params, "num_boost_round": 300, "groups": groups}

plain = flc.cross_fit_teacher(X, y, Z, alpha=0.0, **common)    # no teacher: ordinary labels, the baseline
taught = flc.cross_fit_teacher(X, y, Z, alpha=0.7, z_available=measured, **common)

for name, result in {"plain": plain, "taught": taught}.items():
    print(name, np.mean((result.oof_predictions - y) ** 2))

taught.student.save_model("student.txt")                       # predicts from X alone
```

A biased teacher makes the student worse, so always compare with `alpha=0` on the same folds.

**What the folds guarantee.** The student of outer fold F never sees teacher labels that depend on F. For every other
fold K, the teacher that labels K is trained without F and without K. This takes `nfold * (nfold - 1) / 2` teachers,
since the one without F and K also serves K as the outer fold. The final student has `nfold` teachers of its own, each
without one fold. Their labels do depend on every fold, so they are used for nothing else.

Every model is trained on a dataset built from its own training rows, so its bin boundaries come from those rows as well.
Changing the labels, `Z` or `z_available` of fold F leaves the predictions for F bit-identical once training itself is
repeatable: on the CPU with `deterministic=true` (which picks column-wise without timing; or `force_col_wise=true` / `force_row_wise=true`), on
CUDA with `cuda_plan="auto,nonquant_deterministic:on"`, and on Metal without extra settings. This says nothing about leaks that are already in the inputs, such as a
column of `X` computed from the labels of all rows, or related rows in different folds. Pass `groups` for the latter.

**Limits.** Squared loss only, dense input, one teacher, and a fixed number of rounds: early stopping is refused, because
stopping on F would let its labels choose the model. At least three folds are needed, and each teacher needs twice its
`min_data_in_leaf` rows with `Z`.

**Blending.** `DiverseEnsemble.fit` does not take training-only features or extra rows. It profiles the labels and fits supervised
transforms before it splits the rows, and it stops early on the held-out fold, so it could not keep the guarantee above.
Its final model is also a blend of fold models rather than one student. To blend, pass the out-of-fold predictions as a
candidate column to the ensemble selector:

```python
candidates = np.column_stack([plain.oof_predictions, taught.oof_predictions])
chosen = flc.select_ensemble_weights(candidates, y, task="regression", method="nn_ridge", fold_ids=taught.fold_ids)
prediction = (
    chosen.weights[0] * plain.student.predict(X_new) + chosen.weights[1] * taught.student.predict(X_new) + chosen.intercept
)
```

**Cost and benefit.** 200,000 training rows, 5 folds, 200 rounds, 31 leaves, RTX 5090; median of 5 seeds, range in
brackets. The machine was busy with other CPU work, so read the times as rough.

| Data | Teacher | Time | Teacher fits | Held-out MSE, change from `alpha=0` |
|---|---|---:|---:|---:|
| Synthetic, `Z` contains the signal with little noise | none | 2.7 s (2.5 to 3.6) | 0 | |
| | `alpha=0.7` | 9.9 s (9.7 to 11.5) | 15 | -1.2% (-1.5 to -1.0) |
| YearPredictionMSD, `Z` is a random half of the columns | none | 3.6 s (2.8 to 4.5) | 0 | |
| | `alpha=0.7` | 16.4 s (11.7 to 17.7) | 15 | +1.6% (+1.1 to +1.8) |

The teacher helped where `Z` removes noise from the label and hurt where it is just more columns.

### Extra training examples without a label

Often there are more feature rows than labels: a sensor is read four times per interval, but the response is recorded
once. Pass such rows as `extra_X` and `extra_Z`. The teacher labels them, so only the student trains on them:

```python
result = flc.cross_fit_teacher(
    X, y, Z,
    alpha=0.0,                     # labeled rows keep their labels; the extra rows always get the teacher's
    student_params=params, teacher_params=params, num_boost_round=300,
    groups=recording,
    extra_X=X_windows, extra_Z=Z_windows, extra_groups=recording_of_window,
    extra_weight=np.full(len(X_windows), 0.25),
)
```

- Each extra row belongs to the fold of its group, or of the rows given in `extra_parents` (several per row are allowed if
  they share a group and a fold). Its fold must be known, so a group without a labeled row is refused.
- The student of fold F trains on the labeled rows and then the extra rows outside F. A row of fold K gets its label from
  the teacher without F and K. Extra rows of F itself are left out.
- Extra rows never train a teacher and are never predicted, scored or returned as out-of-fold predictions, so they cannot
  reach a selector or a calibration that uses `oof_predictions`.
- The final student uses extra labels from its own teachers, each without one fold.

More rows also mean more weight on the groups they come from. To see whether the new inputs help, compare with a run that
adds the same weight on the original rows of these groups: `extra_X=X[parents]`, `extra_Z=Z[parents]`.

Extra rows need not help. On synthetic recordings (10,200 labels, about 9,900 extra rows averaged from neighboring
windows at weight 0.25, 5 seeds, RTX 5090) the held-out MSE changed by a median of +0.4% (-0.5% to +1.6%) against no
extra rows, and by -0.9% (-1.8% to +1.1%) against the same weight on the original rows. The time rose from 1.1 s to
3.8 s, for 15 teacher fits and the larger students.

---

## Exporting & Lossless Compression Handoff

Any raw-space `DiverseEnsemble` (including mixed `linear_tree`, pure-tree L2-stacked ensembles, and `log1p` / `rff_kernel` / `neural_tabular` hybrids via native C++ `CompositeBoosting` / `FLCC` v2, excluding hybrid L2 stackers) exports directly to a single native `Booster` via `to_booster()` and plugs straight into `falcata.compress(..., "auto")` (a *flat* single `GBDT` `Booster` requires `meta_learner="linear"` and no clipped `linear_tree`, `log1p`, RFF, or neural components):

```python
# Option 1: Compress automatically at the end of fit()
ens = flc.DiverseEnsemble(
    task="binary",
    preset="standard",
    compression="dynamic",                 # C++ empirical micro-tuner + CPU/CUDA router
    compression_kwargs={"device": "auto"}, # X_sample defaults to X automatically
).fit(X_train, y_train)

preds = ens.predict(X_test)                # dispatches through ens.compressed_model_
ens.compressed_model_.save("model.flca")

# Option 2: Compress an already-fitted DiverseEnsemble or its exported Booster
booster = ens.to_booster()
cm = flc.compress(booster, "dynamic", X_sample=X_val)
cm.save("model.flca")
```

Because `to_booster()` embeds `CatCTRPool`, `FeaturePool`, and `ObliquePool` natively inside the C++ `Booster`, all direct compressors (`lossless-encoding`, `quickscorer`, `v-quickscorer`, `rapidscorer`, CUDA `fil`) as well as the unified `auto`/`dynamic`/`optimal`/`hybrid` compressors transparently accept raw `X_test` without manual preprocessing. See [Lossless Forest Compression](forest-compression.md) for the complete guide.

---

## Measured Benchmarks (NVIDIA RTX 5090)

### TabArena-Lite (All 51 Datasets, Split `r0f0`, 0% Imputed, `time_limit=1800` s)

| System | Rank of 134 | Elo | Median Train (s/1K) | Median Predict (s/1K) |
|---|---:|---:|---:|---:|
| CAUSILO-1.5 (default), highest | 1 | 2138 | 1.10 | 0.274 |
| AutoGluon 1.6 (extreme, 4h) | 26 | 1744 | 12.35 | 0.647 |
| LightGBM-Prep-FTE200 | 38 | 1543 | 1,606.92 | 9.196 |
| AutoGluon 1.4 (best, 4h) | 40 | 1520 | 1,754.94 | 1.766 |
| RealMLP (tuned + ensembled) | 44 | 1487 | 2,791.97 | 13.886 |
| TabM-A (tuned + ensembled) | 45 | 1478 | 6,015.85 | 2.814 |
| **Falcata (`preset="max"`)** | **46** | **1458** | **50.50** | **0.107** |
| RealMLP (tuned) | 48 | 1425 | 2,791.97 | 0.373 |
| TabM-A (tuned) | 52 | 1408 | 6,015.85 | 0.176 |
| **Falcata (`preset="standard"`, pure-tree)** | **53** | **1403** | **13.89** | **0.035** |
| TabM (tuned + ensembled) | 54 | 1398 | 2,462.02 | 1.988 |
| CatBoost (tuned) | 56 | 1391 | 1,347.32 | 0.037 |
| LightGBM (tuned + ensembled) | 58 | 1383 | 416.63 | 2.236 |
| CatBoost (tuned + ensembled) | 60 | 1382 | 1,347.32 | 0.364 |
| **Falcata (`preset="fast"`, pure-tree)** | **62** | **1367** | **4.70** | **0.019** |
| XGBoost (tuned + ensembled) | 67 | 1344 | 700.96 | 1.438 |

Read these as development results:

- **Falcata is not the leader.** 45 of the 133 published methods rank above `preset="max"`, including every AutoGluon
  entry. The table shows selected methods.
- **The presets were tuned on these same 51 datasets**, with one split each. The other methods' results are the published ones.
- Each Falcata preset was ranked separately against the published methods. The times come from different machines, so
  compare them only roughly.

On single datasets, `preset="max"` scores higher than XGBoost (tuned + ensembled) on 39 of 51, CatBoost (tuned +
ensembled) on 37 and LightGBM (tuned + ensembled) on 34. It is level with TabM (tuned + ensembled, 27 of 51), and
`preset="standard"` is level with CatBoost (tuned + ensembled, 30 of 51).

### Imbalanced datasets

There is no published result for imbalanced datasets at the moment. An earlier version claimed a win over AutoGluon and
FLAML, but Falcata had optimised PR-AUC while they had optimised log loss, so it was withdrawn. The comparison is being
rerun under the [comparison rules](https://github.com/MechaFauna-ai/Falcata/blob/master/benchmarks/README.md#comparing-against-other-automl-systems).
