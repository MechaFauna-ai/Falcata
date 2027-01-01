# Random Forests, Advanced Trees & Feature Pools

Beyond standard scalar GBDT, Falcata ships CPU, CUDA, and [Apple Silicon Metal](apple-silicon-metal.md) GPU-native engines for **Random Forests** (including Breiman empirical log-odds binary leaves), **oblivious (symmetric) trees** (zero-sync CUDA, Metal & CEGB), **per-node MHLD sparse oblique splits**, **Honest Trees**, **multi-target / `multi_label` / `multi_quantile` / `distributional` vector-leaf trees & SketchBoost**, **piecewise-linear trees** (`linear_tree=True` with INT8 Tensor Core Gram matrices & split-time **GBDT-PL** `linear_split_gain=True`), **native embedded feature pools** (`FeaturePool` v4 with Sparse SVD, `CatCTRPool` v3 with nested CV & RSFC, `ObliquePool` v2 with RankGauss), **multi-scale RFF kernels (`RFFKernelModel` v2)**, **GPU Isolation Forests**, **survival analysis (`survival_aft`, `survival_cox`, `RandomSurvivalForest`)**, **probabilistic & conformal uncertainty** (`rmse_with_uncertainty` / virtual ensembles, PGBM, `distributional`, `IBUGRegressor`, `ConformalRegressor` / `ConformalClassifier`), **Causal & Uplift Forests**, **Gauss-Legendre Quadrature-TreeSHAP**, **Nesterov AGB**, **FairGBM**, **Explainable Boosting Machines (`EBMRegressor` / `EBMClassifier`)**, **Categorical-Set Decision Forests (`CatSetForest`)**, **Ranger Forests**, **Many-Target GRNBoost2 / GENIE3 & Partial Dependence**, **1-bit/2-bit packed & ultra-wide $p \gg n$ omics trees**, **era splitting / era objectives & feature-neutral boosting**, **CatBoost CEGB penalty aliases**, and **zero-dependency native export (ONNX, Treelite, PMML & FPGA Verilog RTL)**.

---

## Random Forests on CUDA (`boosting="rf"`)

Falcata executes Random Forests natively on the GPU, avoiding host round-trips and growing multiple trees concurrently.

### Usage

```python
import falcata as flc

params = {
    "boosting": "rf",
    "objective": "binary",            # or "regression", "multiclass", "multiclassova"
    "num_leaves": 1023,
    "max_depth": 10,
    "bagging_fraction": 0.632,        # RF requires bagging or feature_fraction < 1
    "bagging_freq": 1,                # required when using bagging_fraction < 1
    "feature_fraction_bynode": 0.15,  # e.g. ~sqrt(p)/p per node
    "quant_mode": "fixedpoint",       # or "none" (uses exact count histograms!)
}
rf_booster = flc.train(params, dtrain, num_boost_round=500)
```

### How Falcata Accelerates Random Forests on GPU

- **Device-resident constant objective (`rf_device_objective`)**: Gradients and hessians are computed once on the GPU from the initial score and stay in device memory. Training scores are updated lazily (`rf_lazy_train_score`) only when a reader (such as training metrics or rollback) asks for them.
- **Batched concurrent forest trainer (`forest_batched`)**: On a single GPU, multiple trees (and all classes of a round) grow concurrently across parallel learner slots over shared read-only bin data. The group size auto-tunes by doubling while per-tree wall time drops by ≥15% (up to 32 trees, capped by `num_iterations` and free VRAM), or can be pinned with `cuda_plan="auto,forest_group:N"`. Every tree receives the exact same bag, feature sample, and RNG keys as sequential training — **bit-identical** at any group size.
- **Exact count histograms (`forest_count_hist`)**: In non-quantized RF (`quant_mode="none"`, unweighted, `binary`/`multiclass`/`multiclassova`/`regression`), gradients take at most a few distinct constant values per class. Falcata encodes each row's gradient in a single byte, accumulates integer counts and code sums in shared memory, and converts back to exact FP64 `(grad, hess)` pairs — bit-identical to deterministic FP64 histograms while running much faster.
- **Keyed per-node feature sampling (`level_bynode_masks`, `device_bynode_masks`)**: Random Forest `feature_fraction_bynode < 1.0` runs inside level-batched and complete-device-tree flows (drawing each node's mask on the GPU keyed by `(seed, tree_id, node_path)`), rather than falling back to the slow per-split host loop.

### Breiman Empirical Log-Odds Binary RF Leaves (`rf_breiman_leaves`, Falcata 1.4.0+)

Standard LightGBM-style binary Random Forests compute 1-step Newton leaf values `(q - p) / (p (1 - p))` on top of the training prior's log-odds `logit(p)`, then average raw scores across trees and apply the sigmoid once. That fails in both class-balance regimes: on balanced classes (`p ≈ 0.5`), leaf values saturate near `±2` in log-odds space and compress extreme probabilities; on imbalanced classes (`p ≪ 0.5` or `p ≫ 0.5`), rare-class leaves scale by `1 / (p (1 - p))` (e.g., `+580` for a pure positive leaf at `p = 0.0017`), causing predicted probabilities to round to `1.0` (or `0.0`) for many rows and destroying their ranking order (PR-AUC).

`rf_breiman_leaves=True` replaces 1-step Newton leaves with prior-smoothed Breiman empirical log-odds:

$$\text{leaf} = \frac{1}{\text{sigmoid}} \log\!\left(\frac{\hat{p}}{1 - \hat{p}}\right), \qquad \hat{p} = \frac{n_+ + \alpha \cdot \bar{p}}{n + \alpha}$$

where $\alpha$ is controlled by `rf_leaf_smoothing` (default `1.0`, a prior-centered Beta pseudo-count that shrinks small leaves smoothly toward the training positive rate $\bar{p}$). This is **enabled by default** for plain binary Random Forests (`boosting="rf"`, `objective="binary"`, `data_sample_strategy="bagging"`, when `honest=False`, `linear_tree=False`, `monotone_constraints` is unset, focal/ASL/margin terms are unset, and leaf regularizers `lambda_l1`/`lambda_l2`/`path_smooth`/positive `max_delta_step` are unset), improving both binary RF probability calibration (Brier/log-loss) and rare-positive ranking. Pass `rf_breiman_leaves=False` to opt back into 1-step Newton leaves (for example, to match stock LightGBM).

### Multiclass Random Forests (`class_share`, Falcata 1.3.0+)

Starting in Falcata 1.3.0, multiclass Random Forests (`boosting="rf"`, `objective="multiclass"`) use **unit hessians** so every leaf stores the smoothed empirical class share of its rows instead of `1 / (p_k (1 - p_k))`-scaled softmax Newton steps (which previously let rare classes outweigh common ones by >100×). Predictions are clipped at `0` and normalized to sum to `1` on the GPU.

- Saved models have `objective=multiclass_class_share` in their text. Stock LightGBM and Falcata 1.4.0 and earlier refuse this text; Falcata 1.5.0 also reads the older form.
- `DiverseEnsemble` with multiclass forests only compares normalized shares with a softmax of the shares out of fold, and its model predicts the better one. See [the ensemble guide](diverse-ensembles-automl.md).
- `merge_boosters` merges these forests only with each other, unless `forest_shares_as_margins=True`. The class shares are then added to the raw scores of the other members, and the merged model applies a softmax to the sum.
- `refit` of merged forests, of any objective, equals merging the refitted forests. If the merge also has other families, `refit` treats the model as a boosted one. Forests that an earlier version merged with weights or an intercept can only be refitted with `decay_rate=1`: merge them again.
- Models saved by Falcata 1.2.0 or earlier continue to load and predict with their original softmax semantics, though continuing training or merging across modes is rejected.

### Scikit-Learn Forests (`FalcataExtraTrees*`, `FalcataRandomForest*`, Falcata 1.5.0+)

`FalcataExtraTreesClassifier` and `FalcataExtraTreesRegressor` replace `sklearn.ensemble.ExtraTrees*`, with the same parameters and defaults, on CPU, CUDA, and Apple Silicon Metal:

```python
from falcata import FalcataExtraTreesClassifier

model = FalcataExtraTreesClassifier(n_estimators=300, max_features="sqrt", device="cuda")
model.fit(X_train, y_train, sample_weight=w)
model.predict_proba(X_test)
```

They do not use `boosting="rf"`. They run on the same forest engine as `FalcataRandomForest*` and `falcata.ranger`, with the split rule `geurts`: at each node, every one of `max_features` random features gets one threshold, uniform between its smallest and largest value in the node, and the best of these splits is taken. The CPU, CUDA, and Metal engines draw the same random numbers and give the same model.

Differences from scikit-learn's extra-trees:

- **Bins.** Features are binned first (`max_bin`, at most 254). A threshold that falls inside a bin moves to the bin's nearer edge. A feature with at most `max_bin` distinct values loses nothing. Otherwise, a value that fills a bin by itself, such as the zeros of a mostly-zero column, gets its own bin and the other values share the rest; rows in one bin are never separated on that feature, and a bin counts as the middle of the training values in it. An extreme outlier therefore also affects nodes that hold only its bin neighbours.
- **Missing values.** Both directions are tried at each split and the better one is kept; scikit-learn picks one at random.
- **Sample weights** always weight the split score and the leaves. With `bootstrap=True`, scikit-learn 1.9 and later use them as drawing probabilities instead. A weight below roughly 1e-9 of the largest counts as that much.
- **`random_state=None`** is a fixed seed, as in the other Falcata estimators.
- **Not available:** `criterion` (Gini and squared error only), `max_leaf_nodes`, `min_impurity_decrease`, `ccp_alpha`, `monotonic_cst`, `oob_score`, `warm_start`, `class_weight="balanced_subsample"` and targets with several outputs. With `bootstrap=True`, `oob_predictions_` and `oob_prediction_error_` are always set.
- With `device="cuda"`, row sampling, tree growth, out-of-bag predictions and permutation/local importances, and prediction (`predict`, `predict_proba`, `apply`, `predict_quantiles`, and jackknife/infjack SEs) all run natively on the GPU. On Apple Silicon, `device="metal"` trains `geurts` extra-trees natively on the GPU (up to 512 classes), and `device="auto"` routes to Metal above the GPU crossover (`n_classes <= 8` and `n * n_trees >= 15M` for `n >= 65536` or `>= 20M`).

`FalcataRandomForestClassifier` and `FalcataRandomForestRegressor` replace `sklearn.ensemble.RandomForest*` in the same way. They differ from scikit-learn's in this:

- **Bins** and **missing values**, as above. A threshold lies halfway between the neighbouring bins that hold rows of the node. Values closer than 1e-7 are separated; scikit-learn treats them as equal.
- **Sample weights** set the probability of drawing a row into a tree, as in scikit-learn since 1.9. They do nothing with `bootstrap=False`, except that 0 leaves a row out.
- **Class weights** weight the split score and the leaves, and 0 leaves a class out. With `bootstrap=True`, scikit-learn 1.9 and later multiply them into the drawing probabilities instead.
- **`max_samples`** is at most the number of rows; scikit-learn accepts a larger integer. A fraction is one of the rows with a positive weight; with weights, scikit-learn takes it of their sum.
- **CPU, CUDA, and Metal** draw the same rows and features. With the default split rules or `extratrees` they grow the same trees, if both compute every sum that decides a split exactly, as in classification without class weights or with whole-number ones (Metal also accumulates exact integer class counts and multiplies by FP64 class weights). In regression (and on CUDA with fractional class weights), fixed-point accumulation can round and decide between splits that are equally good; from there on, that part of the tree differs.
- **Speed.** Trees grow until their leaves are pure, which leaves many small nodes. There the CPU can be faster than CUDA ([#1355](https://github.com/MechaFauna-ai/Falcata/issues/1355)). For 100 trees on an RTX 5090 and 12 CPU threads, covtype (100,000 rows) took 5.4 s on CUDA and 1.3 s on the CPU. Try `device="cpu"` first for deep trees on up to about 100,000 rows and for one-hot columns; with `max_depth=10`, CUDA took 0.6 s. On 8,000 rows with 1,000 and 5,000 one-hot columns, scikit-learn was faster than both.
- **Extra options** of `falcata.ranger`: other split rules, permutation and corrected impurity importances, quantile forests, standard errors and categorical splits.
- **Not available:** `criterion` (see `split_rule`), `max_leaf_nodes`, `min_impurity_decrease`, `ccp_alpha`, `monotonic_cst`, `oob_score`, `warm_start`, `class_weight="balanced_subsample"` and targets with several outputs. `oob_predictions_` and `oob_prediction_error_` are always set.

`falcata.ranger(...)` keeps the parameters, defaults and rules of R's `ranger`. It returns the same classes with `rules="ranger"`, which changes the following:

| | `rules="sklearn"` (default) | `rules="ranger"` |
| --- | --- | --- |
| `min_samples_split` | smallest number of distinct rows that is split | ranger's `min.node.size`, counting repeated draws |
| `min_samples_leaf`, `min_weight_fraction_leaf` | smallest leaf | not available; a leaf can hold one row |
| every drawn feature is constant in the node | draws more features | leaf |
| no split has a gain | splits anyway (not for `beta`, `poisson` and `maxstat`) | leaf |
| threshold | halfway to the next bin with rows of the node | at the edge of the lower bin |
| a missing value or new category, where the node had no missing values in training | goes to the child with more rows | goes right |
| class weight of 0 | leaves the class out | the rows are drawn, but weigh nothing |
| `max_depth=None` | no limit | 32 |
| `max_samples` | needs `bootstrap=True` | also used without a bootstrap; can be one fraction per class |
| `feature_importances_` | averaged over the trees | from the sum over all trees |
| Metal | available | available |

On data with many sparse or one-hot columns, ranger's trees stop early and can be clearly less accurate; a larger `mtry` helps.

---

## Multi-Output Objectives, Vector-Leaf Trees & SketchBoost

Falcata supports multi-output training across `multi_regression`, `multi_quantile`, `multiclass`, `multiclassova`, and **`multi_label`** (independent binary logloss over 2-D `[n_rows, T]` labels in `[0, 1]`, with default metric `multi_binary_logloss`). For 2-D target objectives (`multi_regression` and `multi_label`), pass labels to `Dataset(X, label=Y)` either as a **2-D array of shape `(n_rows, T)`** (transposed internally by `Dataset.set_label`) or as a **1-D array flattened in target-major order** (`Y.ravel(order="F")`, where target `t`, row `i` sits at `t * n_rows + i`). Do **not** pass a row-major flattened 1-D array (`Y.ravel(order="C")`), as 1-D arrays are forwarded unchanged and would associate targets with the wrong rows.

| Mode | Configuration | Tree Structure | Best For |
| --- | --- | --- | --- |
| **Round-robin scalar** | `tree_mode="scalar"` *(default)* | `T` independent trees per iteration (one per target/class). | Independent targets; strict stock-LightGBM text format compatibility. |
| **Shared vector-leaf** | `tree_mode="vector_leaf"` (CUDA & CPU) | **One** shared-structure tree per iteration; every leaf holds a `T`-element output vector. | Correlated multi-task regression, multi-quantile, distributional, multiclass, and multi-label problems — acts as structural regularization and trains dramatically faster. |
| **Vector-leaf + SketchBoost** | `tree_mode="vector_leaf"`, `sketch_method="auto" \| "random_proj" \| "top_k" \| "random_sample"`, `sketch_outputs=K` | Scores splits on `K <= 16` sketched gradient dimensions (Rademacher projection, top-K gradient L2 energy, or random subset), then refits **exact full-`T` Newton leaf vectors** (on GPU or CPU) using exact per-target gradients and Hessians. | High-output problems with **`T > 16` outputs** (e.g., 20–1,000+ classes/targets such as MoA or CAFA5), or faster training on medium-`T` tasks. |

### Vector-Leaf & SketchBoost Example

```python
import falcata as flc
import numpy as np

X = np.random.randn(50_000, 64).astype(np.float32)
Y = (np.random.rand(50_000, 64) < 0.2).astype(np.float32)  # 64 binary labels

dtrain = flc.Dataset(X, label=Y)
params = {
    "objective": "multi_label",
    "metric": "multi_binary_logloss",
    "num_class": 64,
    "tree_mode": "vector_leaf",
    "sketch_method": "random_proj",  # "auto" automatically engages random_proj for T > 16
    "sketch_outputs": 8,             # 2 <= K <= min(T, 16)
    "num_leaves": 63,
    "max_depth": 6,
    "learning_rate": 0.1,
    "quant_mode": "fixedpoint",
}
booster = flc.train(params, dtrain, num_boost_round=100)

# Shape: (n_rows, 64) sigmoid probabilities
preds = booster.predict(X[:1_000], device="cuda")
```

### Vector-Leaf Capabilities and Limits

- **Supported objectives**: `multi_regression`, `multi_quantile`, `ordinal_cdf`, `distributional`, `multiclass`, `multiclassova`, and `multi_label` on both **CUDA (single- and multi-GPU) and CPU** (`SerialTreeLearner::TrainVectorLeaf`) — with **arbitrary `T > 1`** via SketchBoost (`sketch_method="auto"` uses exact unsketched split scoring for `T <= 16` and Rademacher `random_proj` with `K = 16` when `T > 16`, or `top_k` when `lambda_l1`, `max_delta_step` or `monotone_constraints` is set or targets have missing labels (`random_sample` for `boosting="rf"`); set `sketch_method="none"` to force exact unsketched scoring for `T <= 16`).
- **Exact full-`T` leaf refit**: For varying-Hessian objectives (`multiclass`, `multiclassova`, `multi_label`, `ordinal_cdf`, `distributional`) and all sketched runs, split scoring uses a shared per-row mean Hessian across targets, followed by a deterministic FP64 refit pass (GPU kernel or CPU `RefitFullVectorLeavesCPU`) that computes exact per-leaf, per-target Newton leaf vectors for all `T` outputs.
- **Shared-hessian optimization**: On CUDA, gradient planes `1 .. K-1` construct **gradients only**, cutting histogram traffic from `2K` to `K + 1` per row. Both CUDA and CPU support numerical and categorical features, missing values, plain per-row bagging (`bagging_fraction`), quantized (`fixedpoint` / `stochastic`, also with categorical features and `quant_train_renew_leaf`) and non-quantized training, and native GPU/CPU prediction (CUDA also supports exact depth-limited and selective grow-then-prune hybrid level flows).
- **Regularization and sampling** (CPU and CUDA): `lambda_l1`, `max_delta_step`, and `path_smooth` apply to each target separately, with the target's own gradient sum and parent output; a split's gain is the sum over the targets. The automatic `max_delta_step` of classification objectives (the default) limits only the refitted leaves; set a value to use it in the split search too. These two limits are in each target's own units, so they cannot be combined with `sketch_method="random_proj"`, which mixes the targets: that raises an error, and `sketch_method="auto"` uses `top_k` instead. `extra_trees` draws one threshold per node and feature, shared by all targets, and `feature_fraction_bynode` draws one feature set per node; both draws depend only on the seed and the node's position in the tree, so CPU and CUDA use the same ones. `post_prune_gamma` compares the summed gain, so scale it with the number of targets, or with the sum of `target_weights`. When leaves are refitted (see above), pruning runs first, and `path_smooth` is applied again from the root down with each target's own Hessian. A target far from its scores is at the `max_delta_step` cap on both sides of every split and stops contributing, so with `boost_from_average=false` and a small cap center the targets first. If the first tree cannot split with one of these options set, training starts from the targets' averages even then, as scalar trees do. `multi_quantile` replaces the leaf outputs by quantiles after growing the tree, as scalar `quantile` does, so there these options shape only the splits.
- **`top_k` ties**: `sketch_method="top_k"` keeps the targets with the largest gradient energy. When energies are equal up to rounding, for example for symmetric quantiles or classes of equal size, the CPU and CUDA can keep different targets.
- **Monotone and interaction constraints** (CPU and CUDA): `monotone_constraints` holds for the raw score of every target, with `monotone_constraints_method="basic"` and `monotone_penalty`. A split on a constrained feature serves all targets, but some of them may move the wrong way: such a target keeps the node's output on both sides, adds nothing to the gain, and the other targets still use the split. A target that is held at a bound from a split above does not count against a split either. With one target these are the usual rules, which reject the split. The bounds are applied again when the leaves are refitted. With missing labels, a target without a label on one side of a constrained split does not restrict the other side, and its leaves on the empty side take the nearest output of the other side that keeps the order. With `zero_as_missing`, values of exactly 0 follow the missing-value side of each split, so predictions are not monotone across 0. Give `0` to a feature that only some targets follow, or train those targets separately. Like `lambda_l1`, the constraints cannot be combined with `sketch_method="random_proj"`, and objectives that replace the leaf outputs (`multi_quantile`) refuse them, as `quantile` does. `interaction_constraints` limits the features of a branch as for scalar trees. On CUDA, both constraints grow the tree one split at a time instead of level by level, which is slower.
- **Boosting modes**: `boosting="gbdt"`, `"dart"` and `"rf"` on the CPU and CUDA. A dropped or averaged tree counts for all targets at once. `dart` and `rf` need `num_gpu=1` and are not available on Metal. The trees of a forest are independent, so each one starts from the targets' averages (set `boost_from_average=False` to start from zero), and `lambda_l2`, `lambda_l1` and `max_delta_step` pull its leaves toward those averages. A forest's gradients do not change between trees, so `sketch_method="top_k"` would pick nearly the same targets for every tree and gives a warning. `auto` uses `random_proj`, or `random_sample` when `lambda_l1`, `max_delta_step` or `monotone_constraints` is set or targets have missing labels.
- **Precision on CUDA**: with `cuda_precision="fp32"`, non-quantized training stores the histograms in single precision under the same conditions as scalar training (dense numerical data); the split gains stay in double precision. The option has no effect, and gives a warning, with missing labels, `missing_value_policy`, `monotone_constraints`, `era_split_mode`, `objective="era_corr"` or `"era_sharpe"`, several GPUs, categorical features, sparse data, `gpu_use_dp`, deterministic histograms, quantized gradients or `tree_growth="oblivious"`, and when `reset_parameter` turns it on during training.
- **Current constraints**: On CUDA: `max_bin <= 256`, and no `split_select_weights`, `always_split_variables`, `feature_groups` or `feature_group_weights` (the CPU supports these four); across both backends: no GOSS, query/balanced bagging, `linear_tree`, `monotone_constraints_method` other than `"basic"`, forced splits, `feature_fraction_bylevel`, or CEGB.
- **Initial scores**: `boost_from_average=true` (the default) starts every objective above, now including `multi_regression`, from its per-target initial score: the target means for `multi_regression`.
- **Per-target feature importance**: `booster.feature_importance("gain", per_output=True)` returns one row per target or class. A vector-leaf split serves every target, so its gain is divided between them in proportion to the squared difference the split makes to each target's output: each target's own gain for `multi_regression` without leaf regularization (`lambda_l2`, or `cat_l2` on categorical splits), quantized gradients, sketching, missing labels or `target_weights`, an approximation otherwise. The default multi-output mode has one tree per target, whose gains are counted as they are.
- **Model format note**: Vector-leaf text models add `leaf_value_dim=T` to each tree and store `num_leaves * T` leaf values. Both Falcata text and `.falb` support vector-leaf models seamlessly, but **stock LightGBM cannot load vector-leaf models**. See [Model Formats & Compatibility](formats-and-compatibility.md).

### Missing Labels, Target Weights & 2-D `y`

- **Missing labels**: in `multi_regression` and `multi_label` a NaN in the label matrix means that this target is unknown for this row, for example because its horizon has not resolved yet. The pair gets no gradient and no Hessian, and the initial scores and the metrics (`multi_rmse`, `multi_binary_logloss`) leave it out. The row still trains its other targets. `multi_quantile` has one label per row, so a NaN there leaves out the whole row. The split search of vector leaves ignores rows without any label, also in `min_data_in_leaf`, as if they had been dropped (once some label is missing, rows of weight 0 do not count there either). The model can still differ from one trained without these rows: bagging and quantized training (`quant_mode`) draw or round per row, and with missing labels `multi_regression` computes its leaf values from the exact sums and row counts, which matters with `cat_l2` and with `path_smooth`. Scalar trees count such a row like any row of weight 0 in `min_data_in_leaf`. This works with `tree_mode="scalar"` and `"vector_leaf"` and with `boosting="gbdt"`, `"dart"` and `"rf"`, on CPU and on one CUDA GPU (`num_gpu > 1` is refused). Only NaN is missing; an infinite label is not. Objectives and metrics with a single target have no missing labels: a NaN label is an error there.
- **Splits of vector leaves**: when targets miss their labels in different rows, a split's gain uses each target's own Hessian, from its labelled rows alone, so separating labelled from unlabelled rows gains nothing by itself. That takes one more histogram per scored target; targets of `multi_regression` that miss the same rows share one, and data without missing labels costs nothing. If every target misses different rows, training on CUDA takes about twice as long as without missing labels. A lower `sketch_outputs` scores fewer targets per tree and reduces that. Sketching then has to keep whole targets: `sketch_method="auto"` uses `top_k` (`random_sample` with `boosting="rf"`) instead of `random_proj`, and an explicit `random_proj` still averages the Hessians, with a warning. The leaves are refitted as with sketching, by a Newton step that uses `lambda_l2` but not `cat_l2`.
- **Leaf limits**: `min_sum_hessian_in_leaf` compares against the labelled Hessian, which vector leaves average over all `T` targets. With `multi_regression` and no weights, `min_sum_hessian_in_leaf=m` therefore asks for `m * T` labels per leaf. `min_data_in_leaf` uses LightGBM's estimate of a child's row count, `leaf rows * child Hessian / leaf Hessian`. Vector leaves count only rows with at least one label there, but a target may have fewer, so it does not guarantee a number of labels per target; use `min_sum_hessian_in_leaf` for that.
- **`path_smooth`**: in the final leaf values, each target is smoothed by its own number of labelled rows in the leaf, and a target without a label there takes its parent's output. The split search smooths all targets by the row estimate that `min_data_in_leaf` uses.
- **Targets without any label** predict an initial score of 0 (with a warning). If every label is missing, training stops with an error. A validation set without labels has the metric value NaN, which early stopping ignores. In `cv`, one fold without labels makes the mean over the folds NaN: `cv` warns, and early stopping on that metric is an error.
- **`target_weights`** sets how much each target counts when vector-leaf trees choose their splits: `target_weights=[1.0, 0.3, 0.3]` multiplies the second and third targets' part of the split gain by 0.3, and the gradients of a target with weight 0 have no say in the tree structure (with quantized training, its missing labels can still change how the shared Hessian is rounded). Leaf values do not use the weights: every target still gets its own exact Newton value, so an auxiliary target is not shrunk towards 0. (As with sketching, that Newton step uses `lambda_l2` but not `cat_l2`.) The metrics are not weighted either: early stopping on `multi_rmse` counts every target alike, so to stop on the main target use a custom metric. `lambda_l1` and `max_delta_step` keep their meaning for each target whatever its weight. It has no meaning for `tree_mode="scalar"`, where the targets do not share trees, and is rejected there.
- **scikit-learn**: `FalcataRegressor.fit(X, Y)` with a 2-D `Y` (array, DataFrame or list of rows) selects `objective="multi_regression"` and `num_class=Y.shape[1]`. `eval_X`/`eval_y` take matrices too, and `score` averages R² over the targets, each on its labelled rows.

```python
model = flc.FalcataRegressor(tree_mode="vector_leaf", target_weights=[1.0, 0.3, 0.3])
model.fit(X, Y)  # Y: [n_rows, 3], NaN = not known yet
```

---

## Era Splitting & Directional Era Splitting (`era_split_mode`)

For temporally shifted and multi-era tabular datasets (such as Numerai or TabReD), standard pooled GBDT splits can overfit to spurious features that work strongly in a few eras while reversing sign in others. Falcata implements **Era Splitting** and **Directional Era Splitting** (DeLise, arXiv:2309.14496) natively on both CPU and CUDA:

- Pass per-row integer era identifiers via `flc.Dataset(X, label=y, era=eras)` (or `dataset.set_era(eras)`). Arbitrary integer era codes (`int32` range) are remapped in sorted ascending chronological order to dense `0 .. num_eras - 1`, persisted in binary `.bin` Datasets, and grouped chronologically into up to `era_split_buckets` (`E <= 256`, default `16`) contiguous era blocks.
- On CUDA, each row updates **only its own era bucket** (zero `E`-fold atomic amplification compared to standard pooled histograms) with histogram subtraction for larger children, evaluating per-era split gains and directions in registers across eras and emitting standard LightGBM/Falcata trees (compatible with `.falb`, `compress`, QuickScorer, TreeSHAP, `honest`, `post_prune_gamma`, and `basic` `monotone_constraints`).

| Mode (`era_split_mode`) | Split Criterion | Key Parameters |
| --- | --- | --- |
| `"none"` *(default)* | Standard pooled GBDT gain | — |
| `"mean"` | Equal-weighted mean of normalized per-era split gains | `era_split_buckets`, `era_split_min_eras` |
| `"boltzmann"` | Scale-invariant Boltzmann / soft-min operator over per-era gains (penalizes splits that fail in any era) | `era_split_beta` (`< 0` soft-min, default `-1.0`) |
| `"directional"` | DeLise Directional Era Splitting: maximizes cross-era split-direction agreement `\|sum(sign_e)\| / E_act` (tie-broken by mean era gain; requires pooled split direction to agree with the majority era direction) | `era_split_buckets`, `era_split_min_eras` |
| `"directional_gain"` | Hybrid criterion `mean_era_gain * agreement ** p` combining gain magnitude and directional consistency (also requires pooled direction to agree with majority era direction) | `era_split_directional_power` (default `2.0`) |

- **Current constraints**: numerical features only, single-machine CUDA (single- or multi-GPU) or CPU, `monotone_constraints_method="basic"` only (with `monotone_penalty=0`), `missing_value_policy="default_direction"`, and not compatible with `tree_growth="oblivious"`, `split_axis="sparse_oblique"`, `linear_tree=True`, `extra_trees=True`, `interaction_constraints`, `forcedsplits_filename`, `split_select_weights`, `always_split_variables`, `feature_groups`, `feature_group_weights`, CEGB penalties, or batched CUDA CV (`flc.cv(..., batched="auto")` falls back to sequential CV). Supports CUDA `deterministic=True` (both quantized and fixed-point non-quantized) and `quant_mode="fixedpoint"`/`"stochastic"`.
- **Several targets (`tree_mode="vector_leaf"`, `num_class > 1`)**: one tree structure is chosen for all targets, on CPU or a single CUDA GPU. The gain of an era is the sum over the targets, so the four criteria work as above. Each target uses its own Hessian where the targets' Hessians differ (missing labels, `era_corr`, `era_sharpe`), and an era counts for a target only if both children have labels of it there. For the directional modes each target has its own agreement (the net fraction of its eras that split it in the pooled direction, `0` if most disagree, taken over at least `era_split_min_eras` eras), and the split's agreement is their mean, weighted by each target's pooled gain. `target_weights` and SketchBoost apply to the gains as in ordinary vector-leaf training. Leaf values are every target's exact Newton values over all eras, also under quantized training. The CUDA histograms hold one plane per (sketched) target, and one more where it uses its own Hessian, so memory grows with the number of targets. Not supported with it: `lambda_l1`, `path_smooth`, a user-set `max_delta_step`, `feature_fraction_bynode`, `feature_fraction_bylevel`, `post_prune_gamma`, `monotone_constraints`, `cat_random_search`.

```python
import falcata as flc
import numpy as np

# eras: 1-D integer array of era/time-period IDs aligned with X, y
dtrain = flc.Dataset(X_train, label=y_train, era=eras_train)
params = {
    "objective": "regression",
    "device_type": "cuda",
    "era_split_mode": "directional_gain",  # or "directional", "boltzmann", "mean"
    "era_split_buckets": 16,               # chronological era buckets (<= 256)
    "era_split_directional_power": 2.0,
    "era_split_min_eras": 2,
    "num_leaves": 31,
    "max_depth": 5,
    "learning_rate": 0.05,
}
booster = flc.train(params, dtrain, num_boost_round=200)
```

---

## Piecewise-Linear Trees (`linear_tree=True`)

With `linear_tree=True`, splits partition the feature space as usual, while each leaf fits an L2-regularized linear model over the numerical features appearing on the path from the root to that leaf (`linear_lambda`, default `0.0`).

```python
params = {
    "objective": "regression",
    "linear_tree": True,
    "linear_lambda": 0.01,
    "num_leaves": 31,
    "max_depth": 6,
    "learning_rate": 0.05,
}
booster = flc.train(params, dtrain, num_boost_round=200)
```

### Key Details & GPU Tensor Core Acceleration

- **Ozaki Scheme II INT8 Tensor Core Gram matrices (CUDA, `sm_80`+)**: On Ampere and newer GPUs, wide leaves (at least 15 linear features & 1,024 rows, or at least 31 features & 256 rows) compute their Gram matrices using exact-integer Ozaki II emulation on INT8 Tensor Cores — deterministic, chunk-independent, and dramatically faster than FP64 Gram kernels on consumer GPUs.
  - Controlled by the environment variable `FALCATA_LINEAR_GRAM_OZAKI2=auto|0|force` (default `auto`). Rows with non-finite values, wide exponent spans (>29 bits), or insufficient workspace fall back automatically to the FP64 kernel.
- **Built-in LU solver (1.3.0+)**: Falcata uses an internal LU solver (Eigen dependency removed).
- **Important caveats**:
  - Works with `cpu`, `cuda` and `metal` and `tree_learner="serial"`, or `tree_learner="feature"` with `device_type="cuda"` and `num_gpu > 1`.
  - The `regression_l1`, `quantile`, `mape` and `multi_quantile` objectives and `zero_as_missing=True` are not supported with `linear_tree=True` (fatal error).
  - Encode missing values as `np.nan` (never `0`), and consider standardizing features so linear coefficients are well-conditioned.
  - Significantly increases memory usage compared to constant-leaf trees.
  - `monotone_constraints` are enforced on tree splits, not on leaf linear coefficients.
  - **Split-time piecewise-linear gain (`linear_split_gain=True`)**: For GBDT-PL split-time linear gain scoring on CPU and CUDA, see Section 24 below.
  - **Serialization, merging & `CompositeBoosting`**: `.falb` v1 binary serialization natively stores pure and mixed `linear_tree` models (with FP64 leaf linear coefficients), `merge_boosters` / `FLC_EnsembleSelectAndMerge` merge mixed piecewise-constant and `linear_tree` boosters into a single flat `GBDT`, and `compress(..., method="auto")` partitions mixed models into a native `hybrid` backend (QuickScorer for constant shallow trees + native evaluator for linear/deep trees). Clipped residual hybrids and L2 residual stacked ensembles compile into a single native C++ `CompositeBoosting` (`FLCC` binary / `composite` text / `.flca` compressed) booster via `Booster.create_composite_additive(...)` and `Booster.create_composite_l2_stack(...)` (inspectable via `booster.is_composite` and `booster.composite_kind`).

---

## Sparse Oblique Projections (`ObliquePool`)

Axis-aligned decision trees struggle to approximate diagonal linear interactions (`y ≈ f(w1*x1 + w2*x2)`) without deep staircasing. `falcata.ObliquePool` implements dataset-level **Sparse Projection Oblique Randomer** features (Tomita et al., JMLR 2020) that append `K` sparse linear combinations of robust-scaled numerical features before binning — natively accelerated on CPU (`FLC_ObliquePoolFit` / `FLC_ObliqueTransform`) and CUDA (`FLC_ObliqueTransformCUDA` for CuPy and PyTorch CUDA tensors).

`ObliquePool` supports:

- **Multi-scale sparsity (`density`)**: pass a scalar (e.g. `3.0`) or a sequence of densities (e.g. `(2.0, 3.0, 5.0)`) to partition `num_projections` evenly across sparsity scales.
- **Supervised ridge projections**: pass `y` and `supervised_fraction > 0` (with `ridge_lambda=10.0`) to `fit()` / `fit_transform()` (`FLC_ObliquePoolFitSupervised`) so that fraction of projections uses deterministic Cholesky regularized Ridge hyperplanes on sparse feature subsets.
- **Opt-in RankGauss normalization (`rank_gauss`, v2)**: pass `rank_gauss="auto"` (applies monotone piecewise-linear quantile-normal mapping into $[-3, +3]$ on heavy-tailed or zero-inflated continuous columns) or `rank_gauss=True` (all qualifying continuous columns) to stabilize linear combinations on skewed/spiky distributions (persisted in text and `.falb` via `oblique_pool` format `version=2`, requiring Falcata ≥ 1.5; default `False` keeps backward-compatible `version=1`).
- **Native `Booster` embedding (`Booster.set_oblique_pool()`)**: embed the fitted pool — and optional per-row missingness summaries (`na_summary_blocks`, `na_raw_limit`, computed via `FLC_ComputeMissingSummary`) — directly inside the C++ `Booster`. Embedded pools execute fused inside CPU and CUDA `booster.predict(X_raw)` calls, persist directly in `.txt` and `.falb` files without external sidecar JSON files, and work transparently across direct forest compressors (`lossless-encoding`, `quickscorer`, `v-quickscorer`, `rapidscorer`, CUDA `fil`, and `auto`/`dynamic`).

```python
import falcata as flc

pool = flc.ObliquePool(
    num_projections=256,
    density=(2.0, 3.0, 5.0),  # multi-scale sparsity (or scalar e.g. 3.0)
    seed=17,
    sample_rows=100_000,      # row sample for median/IQR robust scaling
)

# Supervised + random sparse projections on NumPy, pandas DataFrame, CuPy, or PyTorch CUDA
X_train_aug = pool.fit_transform(X_train, y=y_train, supervised_fraction=0.5, ridge_lambda=10.0)
dtrain = flc.Dataset(X_train_aug, label=y_train)
booster = flc.train(
    {"objective": "regression", "num_leaves": 63, "feature_fraction": 0.5},
    dtrain,
    num_boost_round=300,
)

# Embed natively inside the C++ Booster — no sidecar file needed at inference time!
booster.set_oblique_pool(pool)
booster.save_model("model_with_oblique.falb")

# Reload and predict directly on raw X_test (CPU or CUDA)
loaded = flc.Booster(model_file="model_with_oblique.falb")
preds = loaded.predict(X_test)
```

*(Sidecar persistence via `pool.save("model.oblique.json")` / `flc.ObliquePool.load(...)` also remains supported.)*

### `ObliquePool` Numerical & Schema Behavior

- **Bit-identical CPU/CUDA fitting**: `FLC_ObliquePoolFit` and `FLC_ObliquePoolFitSupervised` run natively in C++ (with GPU sample gathering for CUDA arrays) so host and device matrices produce bit-identical pools.
- **Scaling & missing values**: Each feature is centered by its sample median and scaled by its sample IQR (falling back to `1.0` for zero-IQR columns). NaNs are imputed with the feature median *only inside the projection terms* — original feature columns retain their NaNs untouched.
- **Weights**: Unsupervised projections draw continuous uniform weights in `[-1, 1]` across `density` distinct features on average (minimum 2); supervised projections solve regularized Ridge over each sparse subset.
- **pandas DataFrame schema enforcement**: Fitting on a pandas DataFrame records exact typed column labels and order. Subsequent `transform()` calls validate that DataFrame columns match in name, type, and order (pass `check_schema=False` if explicitly transforming raw arrays with a DataFrame-fitted pool). Output columns are named `<original_names> + ["oblique_0", ..., "oblique_{K-1}"]`.

---

## Per-Node Sparse Oblique Splits (`split_axis="sparse_oblique"`)

Whereas `ObliquePool` draws a fixed dataset-level projection pool once before binning, `split_axis="sparse_oblique"` draws fresh sparse random linear projections **at every split node** during tree growth (following TF-DF/YDF `SPARSE_OBLIQUE` and Tomita et al., JMLR 2020) — natively supported on CPU, CUDA, `.falb`, and batched ensembles.

```python
params = {
    "objective": "binary",
    "split_axis": "sparse_oblique",
    "sparse_oblique_num_projections_exponent": 1.0,  # ceil(P ** exponent), capped by max_num_projections
    "sparse_oblique_max_num_projections": 256,
    "sparse_oblique_projection_density_factor": 2.0, # avg features per projection (min 2)
    "sparse_oblique_normalization": "min_max",       # "min_max" | "standard_deviation" | "none"
    "sparse_oblique_weights": "continuous",          # "continuous" ([-1, 1]) | "binary" ({-1, +1}) | "mhld"
    "sparse_oblique_split_mode": "adaptive",         # "histogram" | "adaptive" | "exact"
    "sparse_oblique_exact_threshold": 256,           # exact sort when count <= threshold in "adaptive" mode
    "sparse_oblique_mhld": True,                     # augment with supervised MHLD projections per node
    "sparse_oblique_mhld_max_features": 16,          # top-K active features in each MHLD solve (<= 32)
    "sparse_oblique_mhld_reg": 1e-3,                 # ridge regularization on MHLD covariance
    "sparse_oblique_seed": 17,
    "max_depth": 6,
    "num_leaves": 63,
    "learning_rate": 0.05,
}
booster = flc.train(params, dtrain, num_boost_round=300)
```

- **Per-Node Adaptive Exact / Histogram Switching (`sparse_oblique_split_mode="adaptive"`)**: Following [arXiv:2603.00326](https://arxiv.org/abs/2603.00326), nodes with `count <= sparse_oblique_exact_threshold` switch to exact sorted split evaluation (single-pass shared-memory bitonic sort on CUDA for `count <= 512`, batched across newly split child leaves; CUB segmented radix sort + block-parallel prefix scan for larger exact nodes), while larger nodes use 128-bin shared-memory histograms — eliminating histogram quantization error on deep small leaves and improving throughput.
- **Supervised MHLD Oblique Splits (`sparse_oblique_mhld=True` or `sparse_oblique_weights="mhld"`)**: Inspired by YDF 1.5.0's MHLD oblique splits and adapted to second-order GBDT gradients, computes gradient-stratum Hellinger-weighted LDA (using clipped Newton pseudo-residual strata with stratum-mass Hellinger weights) and gradient-weighted ridge-Fisher discriminant projections natively on CPU and GPU from each node's centered covariance over up to `sparse_oblique_mhld_max_features` top gradient-correlated non-constant features. Setting `sparse_oblique_weights="mhld"` automatically enables MHLD (even when `sparse_oblique_mhld=False`), omits random sparse projections, and retains axis-aligned candidates as fallback.

Per-node oblique splits store `oblique_boundaries`, `oblique_features`, `oblique_weights`, and `oblique_imputes` directly inside each tree and serialize in both Falcata `.txt` and `.falb` formats (see [Model Formats & Compatibility](formats-and-compatibility.md)).

---

## Oblivious (Symmetric) Trees (`tree_growth="oblivious"`)

Setting `tree_growth="oblivious"` (alias `growing_strategy="oblivious"`) grows CatBoost / TF-DF-style **symmetric trees** where every node at depth $d$ shares a single split feature and threshold. Oblivious trees act as strong structural regularizers and provide diversity against leaf-wise trees in ensembles.

```python
params = {
    "objective": "binary",
    "tree_growth": "oblivious",
    "max_depth": 6,          # symmetric tree with 2^6 = 64 leaves
    "learning_rate": 0.05,
}
booster = flc.train(params, dtrain, num_boost_round=500)
```

- Supported natively on both **CPU** and **CUDA** (including **whole-device zero-sync oblivious trees** and **`multiclass_concurrent`** multi-stream execution on CUDA), and across `Ensemble` / `DiverseEnsemble`.
- **CEGB & CatBoost penalty aliases**: Oblivious trees support CPU and CUDA Cost-Effective Gradient Boosting (`first_feature_use_penalties`, `per_object_feature_penalties`, `penalties_coefficient`; see Section 25 below).
- **Quantized gradients & determinism on CUDA**: Fully supports `quant_mode="stochastic"` (`use_quantized_grad=True`), `quant_mode="fixedpoint"`, `quant_train_renew_leaf=True`, and `deterministic=True` (which automatically promotes unset or `"auto"` `quant_mode` to `quant_mode="fixedpoint"` for exact integer histograms, keyed per-level `feature_fraction_bynode`, deterministic exact leaf renewal, and bit-identical run-to-run reproducibility; with `honest=True`, `deterministic=True` selects ordered leaf reduction instead of FP64 atomics on CUDA). Setting `deterministic=True` with explicit `quant_mode="none"` is rejected because the non-quantized oblivious histogram kernel uses floating-point atomics.
- Saved oblivious trees use standard binary tree representation so they load cleanly in `.txt` and `.falb` (as well as stock LightGBM for standard scalar oblivious trees).
- **Multi-target vector leaves**: with `tree_mode="vector_leaf"` one symmetric tree per round serves all targets, on the CPU and CUDA with one GPU. A level's split has the largest gain summed over its nodes and the searched targets. Regularization, `extra_trees`, `feature_fraction_bynode`, sketching, `target_weights`, bagging, `dart` and `rf` work as in leaf-wise vector-leaf trees. As in scalar oblivious trees, `extra_trees` draws the thresholds of numerical features only. The categories of a level are sorted along the first principal direction of their gradients per hessian, as in leaf-wise vector-leaf trees. `min_data_in_leaf`, `min_data_per_group` and `path_smooth` use the real number of rows, also with row weights; leaf-wise vector-leaf trees estimate it from the hessians. CEGB penalties, `cat_random_search`, missing labels (`NaN`), `era_corr` and `era_sharpe` raise an error. On CUDA the sums are 64-bit fixed point, so models repeat exactly, also with `quant_mode="none"`.
- **Current constraints**: Not compatible with `linear_tree=True`, `monotone_constraints`, `interaction_constraints`, `feature_contri`, or `post_prune_gamma > 0`.

---

## Honest Trees (`honest=True`)

Inspired by Athey & Imbens (2016) and TF-DF, **Honest Trees** partition each tree's active training rows into two disjoint subsets:

1. **Structure split** (`1 - honest_ratio_leaf_examples`): used to select split features and thresholds.
2. **Estimation split** (`honest_ratio_leaf_examples`, default `0.5`): used to re-estimate unbiased regularized leaf values for the resulting tree structure.

```python
params = {
    "objective": "binary",
    "boosting": "rf",                  # works with gbdt, rf, and batched ensembles on CPU & CUDA
    "honest": True,
    "honest_ratio_leaf_examples": 0.5, # fraction reserved for unbiased leaf estimation
    "honest_fixed_separation": False,  # False = fresh deterministic split per tree; True = fixed across trees
    "honest_seed": 23,
    "num_leaves": 127,
    "max_depth": 7,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
}
booster = flc.train(params, dtrain, num_boost_round=300)
```

Honest Trees reduce leaf-value overfitting, improve probability calibration (Brier score / ECE), and lower prediction correlation with standard greedy trees when combined in `DiverseEnsemble`.

---

## CatBoost-Style Categorical CTR Pools (`CatCTRPool`)

For high-cardinality categorical columns and pairwise categorical interactions (e.g. `RESOURCE × MGR_ID`), `falcata.CatCTRPool` computes CatBoost-style **1-way and ranked 2-way Target Statistics and Frequency features** natively in C++/CUDA (`FLC_CatCTRFitTransform` / `FLC_CatCTRTransform`) and embeds the lookup tables directly inside a `Booster`:

```python
import falcata as flc

ctr = flc.CatCTRPool(
    max_order=2,                    # 1 = 1-way only, 2 = 1-way + ranked 2-way pairs
    max_pairs=45,                   # cap on 2-way categorical combinations
    pair_selection="supervised",    # "supervised" (target variance) or "unsupervised" (MI/joint-entropy)
    priors=(1.0, 10.0),             # smoothing priors: (sum_y + prior * global_prior) / (count + prior)
    n_perms=1,                      # Ordered Target Statistics permutations when fold_ids is None
    seed=42,
)

# Pass fold_ids for out-of-fold CTR lookup statistics (use pair_selection="unsupervised" for
# strictly label-independent 2-way pair selection), or omit fold_ids for causal Ordered Target Statistics.
X_train_ctr = ctr.fit_transform(
    X_train,
    y_train,
    categorical_cols=None,  # auto-detected for pandas 'category' columns; pass list of indices for NumPy
    fold_ids=fold_ids,
    copy_orig=True,
)

dtrain = flc.Dataset(X_train_ctr, label=y_train)
booster = flc.train({"objective": "binary", "num_leaves": 63}, dtrain, num_boost_round=300)

# Embed full-dataset lookup tables inside the C++ Booster
booster.set_cat_ctr_pool(ctr)
booster.save_model("model_with_ctr.falb")

# Predict natively on raw X_test across CPU, CUDA, and direct compressors
loaded = flc.Booster(model_file="model_with_ctr.falb")
preds = loaded.predict(X_test)
```

- **Nested Per-Fold CV (`FLC_EnsembleTrainFoldMembersEx2` / `FLC_EnsembleTrainFoldMembersEx` / `train_fold_members(..., nested_cat_ctr=...)`)**: For strict outer-fold CTR isolation, pass `nested_cat_ctr={...}` to `falcata.ensemble.train_fold_members` (or call `FLC_EnsembleTrainFoldMembersEx2` with optional wall-clock `time_limit` directly). Each outer fold `f` fits its own `CatCTRPool` exclusively on its `K - 1` training rows (using either Ordered Target Statistics with `inner_nfold=0` — running causal prior for multiclass, fold-training global prior for scalar targets — or deterministic inner `K`-fold OOF with `inner_nfold >= 2`), transforms outer fold `f`'s validation rows with that fold's fitted pool, builds fold-specific Datasets (preserving parent `categorical_feature` and `linear_tree` raw storage), and embeds a clone of fold `f`'s pool directly onto every returned fold Booster. Note that when `early_stopping_rounds > 0`, outer validation labels still select `best_iteration` (set `early_stopping_rounds=0` for complete outer-label invariance).
- **Unsupervised Pair Selection (`pair_selection="unsupervised"`)**: When candidate 2-way categorical pairs exceed `max_pairs`, ranks pairs via strictly label-independent non-redundant joint-entropy gain (`H(a, b) - max(H(a), H(b))`), minimum cell support (`>= 3`), and normalized mutual information (dropping zero-gain/bijective pairs and penalizing near-ID columns without inspecting `y`; automatic order/prior defaults are likewise label-independent in unsupervised mode). Both supervised and unsupervised pair ranking use deterministic Floyd uniform row subsampling (without replacement) when `nrow > 50,000` to avoid periodic stride bias.
- **Warp-Cooperative CUDA CTR Lookup**: At GPU prediction time, small-width CTR pools (`1 + num_targets * num_priors < 8`) run in a 2D 1-thread-per-(row, spec) kernel with full 32-lane search parallelism and zero 64-bit divisions, while wide multiclass CTR pools (`>= 8` features/spec, e.g. `num_classes = 32..64`) use a 2D 32-row-parallel warp-cooperative lookup kernel where all 32 lanes search 32 consecutive rows simultaneously and then broadcast entry indices via `__shfl_sync` for coalesced `(target, prior)` writes.
- **Multiclass & v3 Random Subset Feature Compression (`max_rsfc_specs`)**: `CatCTRPool` natively supports multiclass per-class smoothed posteriors (`FLC_CatCTRFitTransformMulticlass`, format `version=2`) and opt-in k-way Random Subset Feature Compression (`max_rsfc_specs > 0`, `rsfc_min_gain=0.015`, format `version=3`) that screens 3–5-way combinations over categoricals, discrete indicators, and quantile-binned numerics for super-additive validation gain.
- **Standalone transform device**: `ctr.transform(X, device=...)` accepts `"cpu"`, `"cuda"`, `"metal"`, `"auto"` (CPU or Metal), or `None` (default). When `device=None`, it inherits the pool's device (preserving an available `"metal"` preference or `"auto"` routing), except that a CUDA-fitted pool falls back to CPU for host portability; pass `device="cpu"` to guarantee CPU execution or `device="cuda"` to run on CUDA.
- **Composable with `FeaturePool` and `ObliquePool`**: A single `Booster` can embed all three native pools. Because each setter validates the expected feature width at its stage, attach them in reverse order (`booster.set_oblique_pool(pool)`, then `booster.set_feature_pool(fp)`, then `booster.set_cat_ctr_pool(ctr)`). At prediction time, transforms execute in forward order `raw -> CatCTRPool -> FeaturePool -> ObliquePool -> Trees` inside one fused CPU/CUDA call (or Metal with zero-host-copy expansion on eligible embedded `CatCTRPool`/`FeaturePool` normal/raw predictions).
- **Persistence**: Embedded `CatCTRPool` tables serialize directly into `.txt` (`cat_ctr_pool:` section), `.falb`, `.flca`, and `FENC` (`lossless-encoding` `POOL` trailer). Standalone serialization is also available via `ctr.save(path)` / `flc.CatCTRPool.load(path)` and `ctr.to_string()` / `flc.CatCTRPool.from_string(...)`.

---

## Native Feature Engineering Pool (`FeaturePool`) and Multi-Scale RFF Kernel (`RFFKernelModel`)

### Embedded `FeaturePool` v4 ("Falcata-Prep")

`falcata.FeaturePool` performs native OpenMP C++ feature engineering with a **fused single-kernel CUDA transform** at GPU inference time:

- **Pairwise numeric interactions (v2/v3)**: diff, sum, product, safe/signed ratios, normalized diff, and `signed_log1p` diff scored via 2-fold out-of-sample histogram split gain (top-48 screening, nested K-fold consensus).
- **Empirical-Bayes relative group-by aggregations (v2/v3)**: `mean`, `std`, `z_score`, `x - mean`, `x / (|mean| + std + 1e-3)` over categorical keys, low-cardinality integer dual-view keys (`enable_low_card_int_groupby=True`), or automatically synthesized 8-bin quantile pseudo-categoricals on compact all-numeric tables.
- **Frequency encoding & row-wise statistics (v3)**: fold-clean frequency encoding (`max_freq_cols`, `min_freq_cardinality`) and row-wise numeric summaries (`enable_row_stats`).
- **Embedded Sparse Truncated SVD (v4)**: `svd_rank > 0` (`svd_max_terms`, `svd_seed`) projects high-dimensional sparse numeric blocks into dense components embedded natively inside the pool and serialized in `.txt`/`.falb`. The decomposition is computed on the CPU for every `device`; `fit_transform` with `device="cuda"` projects the training rows on the GPU, and standalone `fp.transform(X, device=...)` accepts `None` (default: inherits the pool's device, except that a CUDA-fitted pool falls back to CPU for host portability), `"cpu"`, `"cuda"`, `"metal"`, or `"auto"` (CPU or Metal).

```python
import falcata as flc

fp = flc.FeaturePool(
    max_interactions=24,
    max_groupby_pairs=8,
    groupby_prior=5.0,
    min_interaction_gain=0.015,
    max_freq_cols=8,          # v3 fold-clean frequency encoding
    enable_row_stats=True,    # v3 row-wise summaries
    svd_rank=0,               # > 0 enables v4 embedded Sparse Truncated SVD
)
X_train_fe = fp.fit_transform(X_train, y_train, fold_ids=fold_ids)
dtrain = flc.Dataset(X_train_fe, label=y_train)
booster = flc.train({"objective": "regression", "num_leaves": 63}, dtrain, num_boost_round=300)

# Attach only when screening retained at least one feature (fp.is_fitted_ is True)
if fp.is_fitted_:
    booster.set_feature_pool(fp)
booster.save_model("model_with_fp.falb")
preds = flc.Booster(model_file="model_with_fp.falb").predict(X_test)
```

### Multi-Scale Random Fourier Feature Kernel (`RFFKernelModel` v2)

For smooth continuous tabular functions where kernel methods complement decision trees, `falcata.RFFKernelModel` fits a native OpenMP C++ multi-scale RFF Kernel Ridge (`task="regression"`), damped Newton-Cholesky Kernel Logistic (`task="binary"`), or Böhning MM multiclass multinomial logistic (`task="multiclass"`, up to `64` classes via `FLC_RFFKernelFitCVMulticlass` / `FLC_RFFKernelPredictMulticlass`) model across three RBF bandwidth scales (`{0.25, 1.0, 4.0} / D_active`) with fold-clean CV regularization tuning, and integrates directly into `DiverseEnsemble(rff_kernel="auto" | True)`.

---

## 7. GPU-Native Isolation Forests (`IsolationForest`)

`falcata.IsolationForest` implements **axis-aligned** (Liu, Ting & Zhou 2008) and **sparse-oblique** (Hariri et al. 2019 / YDF-style) Isolation Forests natively in C++/CUDA (`FLC_IsolationForestFit` / `FLC_IsolationForestScore` / `FLC_IsolationForestComputeOffset`):

```python
import falcata as flc

clf = flc.IsolationForest(
    n_estimators=300,
    max_samples=256,              # exact without-replacement Floyd sampling (arbitrary size on CPU & CUDA)
    max_depth=None,               # defaults to ceil(log2(effective_samples)), up to 30
    min_samples_leaf=1,           # enforced on both children
    split_axis="sparse_oblique",  # "axis_aligned" or "sparse_oblique"
    oblique_num_features=None,    # auto: min(max(2, ceil(sqrt(d))), min(d, 8))
    contamination="auto",         # "auto" (score > 0.5) or float in (0, 0.5]
    device_type="cuda",           # "cuda" or "cpu"
    seed=42,
).fit(X_train)

anomaly_scores = clf.score_anomaly(X_test)              # Liu et al. (0, 1], higher = more anomalous
neg_scores = clf.score_samples(X_test)                  # scikit-learn convention (-anomaly_scores)
labels = clf.predict(X_test)                            # +1 inlier, -1 outlier
cpu_scores = clf.score_anomaly(X_test, device_type="cpu")  # cross-device scoring interoperability

clf.save_model("detector.flif")                         # native FLIF binary persistence
reloaded = flc.IsolationForest.load_model("detector.flif", device_type="cuda")
raw_bytes = clf.model_to_bytes()                        # in-memory bytes & pickle/deepcopy supported
```

- **Exact sampling & CPU/CUDA parity**: Row subsampling uses exact deterministic without-replacement Floyd sampling with a 64-bit Philox4x32-10 seed, and feature selection uses exact sparse Fisher–Yates without replacement. Thresholds, leaf depths, and centered sparse-oblique projections use non-contracted double precision for consistent CPU/CUDA scores.
- **Cooperative GPU training & pinned async scoring**: CUDA training uses 128-thread cooperative block reductions and warp-ballot partitioning per tree; CUDA scoring packs nodes into 32-byte sector-aligned AoS records and overlaps H2D/compute/D2H transfers across a cached 3-stream double-buffered pinned pipeline on large batches.
- **Native binary serialization (`FLIF`)**: `save_model` / `load_model`, `model_to_bytes` / `from_bytes`, `pickle`, and `copy.deepcopy` persist all trees and `offset_` in a validated binary format (checking bounds, finite values, and DAG acyclicity on load) with full CPU↔CUDA interoperability.
- **Large-table VRAM efficiency**: When `nrow > n_estimators * max_samples`, CUDA training gathers only the sampled rows into a compact upload buffer instead of transferring the full matrix to VRAM.
- **Missing values & infinities**: `NaN` values route to the smaller child (axis-aligned) or impute to the node mean (sparse-oblique); `±Inf` values are ordered at the extremes rather than treated as missing.
- **Thread safety**: Fitted models support concurrent cross-device scoring across threads; call `clf.close()` to release native memory explicitly.

---

## 8. Survival Analysis (`survival_aft` & `survival_cox`)

Falcata provides GPU-native **Accelerated Failure Time (`survival_aft`)** and **Cox Proportional Hazards (`survival_cox`)** objectives with matching CPU implementations and three native survival evaluation metrics (`aft_nll`, `cox_nll`, `c_index`):

### Accelerated Failure Time (`survival_aft`)

Supports uncensored, right-, left-, and interval-censored survival times via `Dataset(..., label=y_lower, label_upper_bound=y_upper)` (or signed labels `> 0` event / `< 0` right-censored when `label_upper_bound` is omitted):

| Censoring type | `label` (`y_lower`) | `label_upper_bound` (`y_upper`) | Meaning |
|---|---|---|---|
| Uncensored event | `t > 0` | `t` | Event at exact time $T = t$ |
| Right-censored | `t > 0` | `+inf` | Survived past $T \ge t$ |
| Left-censored | `0` | `t > 0` | Event occurred by $T \le t$ |
| Interval-censored | `a > 0` | `b > a` | Event occurred in $T \in [a, b]$ |

```python
import numpy as np
import falcata as flc

dtrain = flc.Dataset(X_train, label=y_lower, label_upper_bound=y_upper, params={"device_type": "cuda"})
dvalid = dtrain.create_valid(X_val, label=y_val_lower, label_upper_bound=y_val_upper)

booster = flc.train(
    {
        "device_type": "cuda",
        "objective": "survival_aft",
        "aft_loss_distribution": "normal",  # "normal", "logistic", or "extreme"
        "aft_loss_distribution_scale": 1.0,
        "metric": ["aft_nll", "c_index"],
        "learning_rate": 0.05,
        "num_leaves": 31,
    },
    dtrain,
    num_boost_round=500,
    valid_sets=[dvalid],
    callbacks=[flc.early_stopping(30)],
)
pred_time = booster.predict(X_test)  # predicted survival time exp(F(x))
```

- **Numerical stability**: Gradients are clamped to `[-15, 15]` and Hessians to `[1e-16, 15]` (matching XGBoost `survival:aft`); interval-censored likelihoods use cancellation-free closed-form / log-domain formulas for all three distributions.
- **Binary datasets**: `Dataset.save_binary()` persists `label_upper_bound` (and ranking `position` metadata) in a backwards-compatible tagged extension block, so interval-censored survival datasets round-trip cleanly without losing upper bounds. (Older Falcata versions written before this extension silently skip the trailing extension block and load without `label_upper_bound` / `position`.)

### Cox Proportional Hazards (`survival_cox`)

Uses XGBoost-compatible signed survival labels (`label > 0` for uncensored event time $+t$, `label < 0` for right-censored time $-t$; `label_upper_bound` is rejected) with exact **weighted Breslow tie handling** and shift-invariant GPU CUB prefix/suffix risk-set scans:

```python
dtrain = flc.Dataset(X_train, label=y_signed, params={"device_type": "cuda"})
booster = flc.train(
    {
        "device_type": "cuda",
        "objective": "survival_cox",
        "metric": ["cox_nll", "c_index"],
        "learning_rate": 0.05,
    },
    dtrain,
    num_boost_round=300,
)
pred_hazard = booster.predict(X_test)  # relative hazard ratio exp(F(x))
```

- **Weighting & multi-GPU scope**: Case weights scale both event counts and risk-set contributions (weighted Breslow partial likelihood). On single-node multi-GPU CUDA (`num_gpu > 1`), `survival_cox` synchronizes global Breslow risk sets across row-partitioned ranks using a shared time-bucket grid and two `NCCLAllReduce` collectives per iteration (`[s_max, non_finite]` max over 2 doubles + per-time-bucket hazard sums over $U$ distinct survival times, up to $N$), while `tree_learner="feature"` computes risk sets directly on each rank's full rows. Multi-machine distributed training (`num_machines > 1` / `tree_learner="data"`) remains guarded.
- **GPU-native survival metrics (`aft_nll`, `cox_nll`, `c_index`)**: On CUDA builds, all three metrics run directly on device score buffers (zero device-to-host score copies on single-GPU training/validation and feature-parallel master training metrics; row-partitioned multi-GPU training metrics still gather per-rank scores through host memory before GPU evaluation): `aft_nll` uses a deterministic 2-stage block reduction, `cox_nll` uses a GPU CUB prefix scan over sorted risk sets, and `c_index` computes exact unweighted Harrell's concordance in $O(N \log N)$ via CUB radix sort plus MSB-to-LSB wavelet dominance counting (higher is better; automatically flips score sign for `survival_aft` vs `survival_cox`; equal-time pairs and left-censored rows are excluded from comparable pairs, while non-finite scores on any row return `NaN` for datasets with $N > 1$).

---

## 9. Uncertainty Quantification (`rmse_with_uncertainty` & Virtual Ensembles)

Falcata provides CatBoost-style heteroscedastic uncertainty estimation and single-pass **Virtual Ensembles** (Malinin, Prokhorenkova & Ustimenko, ICLR 2021) natively on both CPU and CUDA.

### Distributional Regression (`objective="rmse_with_uncertainty"`)

Models $y \mid x \sim \mathcal{N}(\mu(x), \sigma^2(x))$ by jointly boosting raw mean $\mu(x)$ and log-standard-deviation $s(x) = \log \sigma(x)$ using exact Gaussian negative log-likelihood with natural-gradient / Fisher-information Hessians ($h_\mu = e^{-2s}$, $h_s = 2$):

- **`predict(X)`** returns shape `(n, 2)` with columns `[mean, variance]` ($\mu, \sigma^2 = e^{2 \cdot \mathrm{clip}(s, -15, 15)}$, covering $\sigma \in [3.1 \times 10^{-7}, 3.3 \times 10^6]$; targets with extreme scales emit an initialization warning and should be rescaled).
- **Default metric**: `rmse_with_uncertainty` (GPU-native deterministic 2-stage reduction on CUDA) computes weighted mean Gaussian NLL $\frac{1}{2}\left(\frac{(y - \mu)^2}{\sigma^2} + \log \sigma^2 + \log(2\pi)\right)$ (returns `NaN` when total weight is zero).
- **`num_class`** is automatically set to `2` while taking standard 1-D scalar regression labels `y`.

### Single-Pass Virtual Ensembles (`predict_virtual_ensemble`)

Any trained `Booster` or scikit-learn estimator (`FalcataRegressor` / `FalcataClassifier` / `LGBMRegressor` / `LGBMClassifier`) can produce $K$ virtual ensemble members from evenly spaced prefix endpoints $e_0 < \dots < e_{K-1} = \text{end\_iteration}$ (each member summing trees `0 .. e_m - 1`; `start_iteration` controls the burn-in cutoff $e_0$ and defaults to `max(1, end_iteration // 2)`, while `num_iteration` sets the absolute `end_iteration`) in a **single pass** over the trees — walking every tree in the forest exactly once on both CPU and CUDA. Because Falcata's `model_shrink_rate` preserves the intercept bias (shrinking only tree deviations), `knowledge_uncertainty` remains shift-invariant under target translations:

```python
import falcata as flc

dtrain = flc.Dataset(X_train, label=y_train, params={"device_type": "cuda"})
booster = flc.train(
    {
        "device_type": "cuda",
        "objective": "rmse_with_uncertainty",
        "langevin": True,              # SGLB posterior sampling
        "diffusion_temperature": 1e4,
        "model_shrink_rate": 0.002,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "seed": 42,
    },
    dtrain,
    num_boost_round=400,
)

# Decomposed epistemic (knowledge) and aleatoric (data) uncertainty in one pass:
# shape (n, 3): [mean_prediction, knowledge_uncertainty, data_uncertainty]
uq = booster.predict_virtual_ensemble(
    X_test,
    virtual_ensembles_count=10,
    predict_type="total_uncertainty",
    device="cuda",
)
mean_pred = uq[:, 0]
knowledge_var = uq[:, 1]
data_var = uq[:, 2]
total_var = knowledge_var + data_var

# Or inspect all K individual prefix members: shape (n, K, 2)
members = booster.predict_virtual_ensemble(
    X_test,
    virtual_ensembles_count=10,
    predict_type="virt_ensembles",
    device="cuda",
)
```

| Objective | `predict_type="total_uncertainty"` shape & columns |
|---|---|
| `rmse_with_uncertainty` | `(n, 3)`: `[mean, knowledge_var, data_var]` |
| `binary` / `cross_entropy` | `(n, 3)`: `[mean_prob, knowledge_mi, data_entropy]` |
| `multiclass` | `(n, 3)`: `[total_entropy, knowledge_mi, data_entropy]` |
| Scalar regression / survival / ranking | `(n, 2)`: `[mean, knowledge_var]` |
| `multi_regression` / `multi_quantile` / `multiclassova` (`C > 1`) | `(n, C, 2)`: `[mean_c, knowledge_var_c]` per target / quantile |

---

## 10. Multi-Quantile Regression & Non-Crossing Intervals (`objective="multi_quantile"`)

Fit an arbitrary vector of quantile levels $\alpha = (\alpha_0, \dots, \alpha_{K-1}) \in (0, 1)^K$ in a **single model** against standard 1-D regression labels `y` by minimizing mean pinball loss $\frac{1}{K}\sum_{k=0}^{K-1} \rho_{\alpha_k}(y - \hat{q}_k(x))$:

- **Shared-structure vector-leaf mode (`tree_mode="vector_leaf"`, CUDA & CPU, $2 \le K \le 16$ unsketched or arbitrary $K$ with SketchBoost)**: Because pinball loss has identical per-row Hessians ($h_{k,i} = w_i$) across all quantile levels, Falcata builds **one shared-structure tree per iteration** whose leaves hold all $K$ quantile outputs (`leaf_value_dim = K`) and renews every leaf's $K$-element quantile vector via exact weighted per-leaf percentiles (`PercentileDevice` on GPU, exact weighted quantiles on CPU). Supports both FP64 and quantized (`fixedpoint` / `stochastic`) gradients, bagging, sample weights, `boost_from_average`, `model_shrink_rate`, and SGLB (`langevin=True`).
- **Scalar round-robin mode (`tree_mode="scalar"`, CPU & CUDA, any $K \ge 2$)**: Grows $K$ independent trees per iteration (equivalent to training $K$ separate `objective="quantile"` models, using full `float64` precision for `quantile_alpha` vs `float32` `alpha` in single-target `quantile`) and works with all boosting and tree families (`gbdt`, `rf`, `dart`, `oblivious`, `honest`, `langevin`).
- **Non-crossing rearrangement (`quantile_non_crossing=True`)**: Enforces $\hat{q}_0(x) \le \hat{q}_1(x) \le \dots \le \hat{q}_{K-1}(x)$ by sorting each row's quantile outputs in ascending order at prediction time (on both CPU and GPU; requires ascending `quantile_alpha`; `raw_score=True` bypasses sorting).
- **Default metric (`metric="multi_quantile"`)**: Weighted mean pinball loss across all $K$ levels on raw (pre-rearrangement) quantile margins — matching the exact loss optimized during training — evaluated directly on GPU device score buffers with deterministic 2-stage block reduction.

```python
import numpy as np
import falcata as flc

alphas = [0.05, 0.25, 0.5, 0.75, 0.95]
dtrain = flc.Dataset(X_train, label=y_train, params={"device_type": "cuda"})
booster = flc.train(
    {
        "device_type": "cuda",
        "objective": "multi_quantile",
        "quantile_alpha": alphas,
        "quantile_non_crossing": True,
        "tree_mode": "vector_leaf",   # 1 shared-structure tree/iter instead of 5
        "learning_rate": 0.05,
        "num_leaves": 31,
        "seed": 42,
    },
    dtrain,
    num_boost_round=300,
)

# Shape: (n_test, len(alphas)), guaranteed monotonically non-decreasing across columns
q_pred = booster.predict(X_test, device="cuda")

# Conformalized Quantile Regression (CQR) for finite-sample 90% coverage
q_cal = booster.predict(X_cal, device="cuda")
scores = np.maximum(q_cal[:, 0] - y_cal, y_cal - q_cal[:, -1])
q_hat = np.quantile(scores, np.ceil((len(y_cal) + 1) * 0.9) / len(y_cal), method="higher")
lo, hi = q_pred[:, 0] - q_hat, q_pred[:, -1] + q_hat
```

---

## 11. GPU Ordered Target Statistics & Rotating Multi-Permutation Training

High-cardinality categorical columns and 2-way categorical interactions benefit strongly from CatBoost-style **Ordered Target Statistics (OTS)**, where each training row's target encoding is computed strictly from rows that precede it in a random permutation. Using a single static permutation has high variance on early rows, while averaging multiple permutations into one static matrix leaks target information across complementary prefix orders.

Falcata solves both problems natively on GPU:

1. **GPU Segmented Prefix Scan (`CatCTRPool(..., device="cuda")` / `fit_ordered_perms`)**: Builds both the full-data `EmbeddedCatCTRPool` lookup table and $M$ independent OTS training matrices directly on GPU using CUB radix sort (`(uid << 32) | inv_perm[row]`) and segmented exclusive prefix scans (`cub::DeviceScan::ExclusiveScanByKey`) for strictly causal per-category prefix counts and sums (using a causal running global prior for multiclass and the full-data global prior for scalar targets, matching CPU `CatCTRPool` across binary, regression, multiclass, weighted, and missing-category inputs).
2. **Native Per-Tree Rotating Feature Views (`fit_ordered_datasets` + `flc.train(..., feature_views=views)`)**: Holds $M$ bin-aligned warm `TreeLearner`s and rotates to `views[iter % M]` on each boosting iteration **without resetting or re-scoring prior trees**. After training, attaching the single full-data `CatCTRPool` via `booster.set_cat_ctr_pool(pool)` preserves exact single-model (`1x`) inference on raw inputs across CPU, CUDA, `.txt`, and `.falb` serialization.

```python
import falcata as flc

# 1. Fit full-data lookup table + 4 strictly causal OTS views on GPU
pool = flc.CatCTRPool(max_order=2, priors=(1.0, 10.0), seed=42)
views = pool.fit_ordered_datasets(
    X_train,
    y_train,
    n_perms=4,
    categorical_cols=cat_cols,
    device="cuda",                  # or "auto" / "cpu"
    dataset_params={"max_bin": 255},
)

# 2. Validation set uses the full-data lookup table (aligned to views[0])
X_valid_ctr = pool.transform(X_valid)
dvalid = flc.Dataset(
    X_valid_ctr,
    label=y_valid,
    reference=views[0],
    categorical_feature=cat_cols,
)

# 3. Train one Booster rotating across views[iter % 4] per tree
booster = flc.train(
    {
        "device_type": "cuda",
        "objective": "binary",
        "metric": "auc",
        "tree_growth": "oblivious",
        "max_depth": 6,
        "learning_rate": 0.05,
        "seed": 42,
    },
    views[0],
    num_boost_round=300,
    valid_sets=[dvalid],
    feature_views=views,
)

# 4. Embed the full-data pool for native 1x raw-input inference
booster.set_cat_ctr_pool(pool)
preds = booster.predict(X_test, device="cuda")
```

- **Compatible boosting & tree families**: Rotating `feature_views` works with `gbdt`, `rf`, `dart`, `oblivious`, `leaf_wise`, `honest`, quantized (`fixedpoint` / `stochastic`) and `none` gradients, bagging (including `bagging_freq > 1`), `row_mult`, `vector_leaf`, early stopping, and `rollback_one_iter()`.
- **Constraints**: Every view in `feature_views` must be bin-aligned with `train_set` (`reference=views[0]`, handled automatically by `fit_ordered_datasets`). `feature_views` is guarded against `trees_per_gradient > 1` and multi-machine distributed training (call `booster.set_feature_views(None)` to clear).

---

## 12. GPU Uplift Trees & GRF-Style Causal Forests (`CausalForest`, `UpliftForest`)

Falcata provides native CPU and CUDA implementations of **Generalized Random Forests (GRF) Causal Forests** (Athey, Tibshirani & Wager, 2019) and **YDF-style Uplift Random Forests** (Rzepakowski & Jaroszewicz, 2012) via `flc.CausalForest`, `flc.UpliftForest`, and the `FLC_CausalForest*` / `FLC_UpliftMetrics` C API:

- **Treatment-stratified GPU histograms**: Every node-feature candidate accumulates a 6-tuple sufficient-statistic histogram `(s1, sw, sy, sww, swy, st)` in 12 KB of GPU shared memory (with global weighted centering of `W` and `Y` for GRF to prevent cancellation on large treatment offsets, and original binary arm tracking `st` so `min_treatment_leaf` remains enforced even after orthogonalization). Evaluates exact Athey-Tibshirani-Wager (2019) GRF heterogeneity gradient splits (`criterion="grf"`, where `stabilize_splits=True` enforces child treatment-variance balance `var_child >= alpha_imbalance * var_parent`), or binary-treatment uplift divergence splits (`criterion="kl"`, `"euclidean"`, `"chi_squared"`, with criterion-specific Rzepakowski-Jaroszewicz `normalization_penalty=True`: Shannon entropy for KL, Gini impurity for Euclidean and Chi-Squared), plus learned missing-value and missing-vs-present routing in a single fused kernel pass.
- **Strict honest estimation & native C++ Robinson / R-learner orthogonalization**: Each tree partitions its subsample into strictly disjoint structure (`I_struct`) and estimation (`I_est`) sets. Honest leaf fallback walks only estimation-sample ancestors and never reuses structure outcomes or global training data. When `orthogonalize=True` (default in `CausalForest`), Falcata cross-fits leak-free stratified K-fold nuisance models $\hat{m}(x) = E[Y|X]$ and $\hat{e}(x) = E[W|X]$ natively in C++ using a shared fold partition and its own GPU/CPU GBDT (or accepts user-supplied `y_hat` / `w_hat`).
- **Exact $O(T \cdot D)$ GRF forest-weighted inference & Bayes-debiased BLB confidence intervals**: Stores per-leaf unit-weight-normalized sufficient statistics (note: under heterogeneous sample weights, observation weights are normalized within each leaf) so exact GRF forest-weighted CATE $\hat{\tau}_{\text{GRF}}(x)$ and exact single-pass GRF influence-function Bootstrap-of-Little-Bags (BLB) standard errors with Bayes-optimal finite-forest debiasing (`ci_group_size >= 2`) run in a single GPU/CPU pass without materializing an $N_{\text{test}} \times N_{\text{train}}$ kernel matrix. When `ci_group_size >= 2`, `n_estimators` is rounded up to a multiple of `ci_group_size` so every tree belongs to a complete half-sample group, and `subsample_fraction` must satisfy `<= 0.5`. `ate(X)` estimates the Sample Average Treatment Effect (SATE) over fixed covariates `X` using joint per-tree influence functions that account for cross-row correlations.
- **Tie-invariant uplift evaluation & persistence**: Includes native C++ `flc.qini_auc_score`, `flc.auuc_score`, `flc.uplift_at_k` (evaluated at distinct score thresholds with fractional boundary-tie interpolation for strict permutation invariance and `0.0` baseline on constant predictions), full-metadata `FLCF` binary `save()`/`load()`/`to_bytes()`/`from_bytes()`, and `pickle` support.

```python
import falcata as flc

# 1. GRF-style Honest Causal Forest on confounded observational data
cf = flc.CausalForest(
    n_estimators=200,
    max_depth=8,
    criterion="grf",
    honest=True,
    orthogonalize=True,     # Robinson/R-learner cross-fitting via Falcata GBDT
    ci_group_size=2,        # Half-sample BLB confidence intervals
    device_type="cuda",
    seed=42,
)
cf.fit(X_train, y_train, treatment_train)
cate, lo, hi = cf.predict_interval(X_test, alpha=0.05)
ate, ate_lo, ate_hi = cf.ate(X_test)

# 2. YDF-style Uplift Random Forest for randomized A/B targeting
uf = flc.UpliftForest(
    n_estimators=200,
    max_depth=6,
    criterion="kl",         # or "euclidean" / "chi_squared"
    honest=True,
    device_type="cuda",
    seed=42,
)
uf.fit(X_train, y_binary, treatment_binary)
uplift_pred = uf.predict(X_test)
qini = flc.qini_auc_score(y_test, uplift_pred, treatment_test)
auuc = flc.auuc_score(y_test, uplift_pred, treatment_test)
top30 = flc.uplift_at_k(y_test, uplift_pred, treatment_test, k=0.3)
```

---

## 13. Quadrature-TreeSHAP & GPU Pairwise SHAP Interactions (`pred_contrib`, `pred_interactions`)

Falcata computes exact TreeSHAP feature contributions (`pred_contrib=True`) and exact pairwise SHAP interaction values (`pred_interactions=True`) on both **CPU and CUDA** using **Gauss-Legendre Quadrature-TreeSHAP**:

- **Exact polynomial integration without $O(D^2)$ unwind**: A root-to-leaf path with $m$ distinct features has Shapley integrand degree at most $m - 1$, which an $n$-point Gauss-Legendre rule integrates **exactly** (to IEEE-754 machine precision, $\sim 10^{-15}$) whenever $2n - 1 \ge m - 1$ (i.e., $n = \lceil m / 2 \rceil$). Falcata automatically chooses $n \in \{4, 8, 16, 32\}$ per tree from `max_depth` (`depth <= 8 -> 4`, `<= 16 -> 8`, `<= 32 -> 16`, `> 32 -> 32`), guaranteeing exactness for all paths with up to **64 distinct features** (paths with $> 64$ distinct features use the 32-point rule). Per-tree work is $O(L \cdot (n + D))$ for first-order SHAP and $O(L \cdot D \cdot n)$ for pairwise SHAP interactions, with $O(D)$ stack space and zero recursion.
- **Bit-identical CPU and CUDA parity**: On CUDA (`device="cuda"` or device arrays), Falcata executes a subwarp-cooperative kernel (`SUBWARP = n`, processing up to 8 rows per 32-lane warp for depth $\le 8$) with non-contracted IEEE-754 double arithmetic and matching binary-tree butterfly reductions so both `pred_contrib=True` and `pred_interactions=True` are **bit-for-bit identical** to `device="cpu"` across regression, binary, multiclass, categorical splits, missing values, zero-cover nodes, and deep trees (`depth > 96`).
- **Output layout & exact Shapley identities**:
  - `pred_contrib=True`: shape `(n_samples, F + 1)` (or `(n_samples, K * (F + 1))` for multiclass), where the final entry per class is the expected value $\phi_0$ and each row sums to the raw margin prediction.
  - `pred_interactions=True`: shape `(n_samples, F + 1, F + 1)` for single-output models or `(n_samples, K, F + 1, F + 1)` for $K$-class models, where entry `[..., -1, -1]` is the expected value $\phi_0$, off-diagonal `[..., i, j] = [..., j, i]` is $\Phi_{i,j} / 2$ (symmetric), every row sums to the first-order SHAP value (`inter.sum(axis=-1) == contrib`), and the grand sum over the last two axes equals the raw margin prediction.
  - Available on `Booster.predict`, `FalcataRegressor.predict`, `FalcataClassifier.predict` / `predict_proba`, `FalcataRanker.predict`, and the C API via `C_API_PREDICT_INTERACTIONS` (`4`).
- **Constraints**: `pred_interactions=True` cannot be combined with `pred_leaf=True` or `pred_contrib=True`, and is not supported on linear trees, sparse oblique trees, or vector-leaf multi-output models.

```python
import falcata as flc

# Exact first-order SHAP values and pairwise SHAP interaction tensor on GPU
contrib = booster.predict(X_test, pred_contrib=True, device="cuda")
inter = booster.predict(X_test, pred_interactions=True, device="cuda")

# Exact Shapley identities (and bit-exact match against device="cpu"):
#   inter.shape == (len(X_test), n_features + 1, n_features + 1)  # or (N, K, F+1, F+1)
#   np.allclose(inter.sum(axis=-1), contrib)
#   np.allclose(inter.sum(axis=(-2, -1)), booster.predict(X_test, raw_score=True))
```

---

### Plots with the `shap` package (`shap_explanation`)

`shap_explanation(X)` returns a `shap.Explanation`, which every `shap.plots` function accepts. It is available on
`Booster`, on the scikit-learn estimators and on `DiverseEnsemble`, and imports `shap` only when called:

```python
import shap

explanation = model.shap_explanation(X_test)  # device="cuda" and other predict() arguments work too
shap.plots.beeswarm(explanation)
shap.plots.waterfall(explanation[0])
```

For a multiclass model, pick one class first: `shap.plots.beeswarm(explanation[:, :, "class name"])`. DataFrames,
categorical columns and sparse matrices are supported.

`shap.TreeExplainer` does not accept Falcata models, so the values are Falcata's own (`pred_contrib`). Every row's
values and base value add up to the margin the output transform is applied to. They differ from the `pred_contrib`
matrix for two kinds of models:

- **Random forests.** `pred_contrib` adds up to `raw_score`, which is the sum over the trees. The explanation is
  divided by the number of trees per output, so it adds up to the average the forest predicts from.
- **Models with embedded pools**, such as most `DiverseEnsemble` models. Their trees also split on features computed
  from the input columns, and `pred_contrib` has a value for each of those. The explanation has one value per input
  column: each computed feature's value is divided over the columns it is computed from. An oblique projection is
  divided by absolute weight, an SVD component by absolute loading, and everything else equally. This is a rule for
  sharing exact values, not the Shapley values of the input columns themselves, which TreeSHAP cannot compute.

Composite models work when they are a weighted sum of tree models. There are no exact contributions for linear trees,
sparse oblique splits, vector leaves, or composites with a clipped, log1p-target, signed-magnitude, RFF, neural or stacked part. Those
raise `FalcataError`. For numeric input, a model-agnostic explainer works for all of them (SHAP's own code raises an
error for string categories):

```python
background = X_train[:100]
explanation = shap.PermutationExplainer(model.predict, background)(X_test[:50])  # predict_proba for a classifier
```

---

## 14. Native C++ Conformal Prediction (`ConformalRegressor`, `ConformalClassifier`)

Falcata provides a zero-dependency, OpenMP-parallelized native C++ conformal prediction suite (`FLC_Conformal*` C API, `flc.ConformalRegressor`, `flc.ConformalClassifier`) that pairs directly with Falcata's all-folds GPU `flc.cv()`, `objective="multi_quantile"` vector leaves, `objective="rmse_with_uncertainty"`, and `predict_virtual_ensemble()`:

- **Regression intervals (`ConformalRegressor`)**:
  - `method="split"`: finite-sample split conformal ($\lceil (1 - \alpha)(n + 1) \rceil$-th residual quantile, returning $[-\infty, +\infty]$ when $(1 - \alpha) w_{\text{test}} > \alpha n$), achieving marginal coverage $\ge 1 - \alpha$ under exchangeability.
  - `method="normalized"`: locally-weighted adaptive intervals scaled by $\max(\hat{\sigma}(x), \epsilon)$, automatically consuming `[mean, variance]` from `objective="rmse_with_uncertainty"`, uncertainty from `predict_virtual_ensemble(..., predict_type="total_uncertainty")`, or user-supplied `sigma`.
  - `method="cqr"` and `method="cqr_r"`: additive and multiplicative Conformalized Quantile Regression (Romano et al., 2019; Sesia & Candès, 2020) pairing directly with `objective="multi_quantile"` (automatically aligning lower/upper quantile columns from `quantile_alpha` or explicit `quantile_columns`). If a negative calibrated quantile shrinks an interval past empty (`lower > upper`), it is conservatively collapsed to the zero-width midpoint `[mid, mid]` so `lower <= upper` and non-negative width always hold without reducing coverage.
  - `method="cv_plus"`, `"normalized_cv_plus"`, `"cqr_cv_plus"`, `"cqr_r_cv_plus"`: Barber et al. (2021) CV+ and Jackknife+ built on `flc.cv(..., return_oof=True, return_cvbooster=True)`. Per-fold residuals are pre-sorted once and evaluated via $O(K \log^2 n)$ weighted-median-of-midpoints selection per test row (zero $N_{\text{test}} \times N_{\text{cal}}$ memory allocation), with an automatic $O(n)$ expected-time weighted quickselect fallback for $K > 256$ (e.g., leave-one-out Jackknife+). Under exchangeability, Jackknife+ carries a worst-case theoretical coverage bound of $1 - 2\alpha$ (and K-fold CV+ its corresponding finite-sample bound), while typically achieving empirical coverage close to $1 - \alpha$.
- **Non-exchangeable weighted conformal (NexCP, Barber et al., 2023)**: Pass `decay` ($\rho \in (0, 1]$, exponential recency weights $w_i = \rho^{n - 1 - i}$ computed in C++ via `FLC_ConformalExpDecayWeights`) or custom `sample_weight` + `test_weight` to any regression, CV+, or classification method to adapt under temporal drift (e.g., TabReD, Numerai). Note that strict finite-sample coverage guarantees assume exchangeability; under drift, inspect per-era coverage with `flc.conformal_group_coverage`.
- **Classification prediction sets (`ConformalClassifier`)**:
  - `method="lac"` (Least Ambiguous Classifier, score $1 - \hat{p}_y$), `method="aps"` (Adaptive Prediction Sets, Romano et al., 2020), and `method="raps"` (Regularized APS, Angelopoulos et al., 2021, with `lambda_reg` and `k_reg`). Both deterministic and randomized modes invert the exact calibrated score (`score <= q_hat`), with optional `allow_empty_sets=False` to guarantee non-empty sets and `row_offset` for independent randomized draws in streaming single-row inference.
- **Diagnostics & zero-refit multi-alpha queries**: Evaluate any miscoverage level `alpha` on the same calibrated object without refitting, serialize via `pickle` (when wrapping picklable models such as `Booster` or `CVBooster`), and measure coverage, width, Winkler score, set size, singleton/empty rates, and per-group/era coverage via `flc.conformal_regression_metrics`, `flc.conformal_classification_metrics`, and `flc.conformal_group_coverage`.

```python
import falcata as flc

# 1. Exact CV+ on all-folds GPU CV (O(K log^2 n) per test row in C++)
cp_cv = flc.ConformalRegressor(method="cv_plus").fit_cv(
    {"objective": "regression", "device_type": "cuda", "num_leaves": 31, "verbosity": -1},
    flc.Dataset(X_train, label=y_train),
    num_boost_round=100,
    nfold=5,
)
y_pred, intervals_90 = cp_cv.predict_interval(X_test, alpha=0.10)
_, intervals_95 = cp_cv.predict_interval(X_test, alpha=0.05)  # zero refit
metrics = flc.conformal_regression_metrics(y_test, intervals_90, alpha=0.10)

# 2. CQR with GPU multi_quantile vector leaves (+ optional NexCP recency decay)
bst_mq = flc.train(
    {
        "objective": "multi_quantile",
        "quantile_alpha": [0.05, 0.5, 0.95],
        "quantile_non_crossing": True,
        "tree_mode": "vector_leaf",
        "device_type": "cuda",
        "verbosity": -1,
    },
    flc.Dataset(X_train, label=y_train),
    num_boost_round=100,
)
cp_cqr = flc.ConformalRegressor(bst_mq, method="cqr").calibrate(X_cal, y_cal, decay=0.995)
y_med, cqr_intervals = cp_cqr.predict_interval(X_test, alpha=0.10)

# 3. Multiclass RAPS prediction sets
cc = flc.ConformalClassifier(bst_multiclass, method="raps", lambda_reg=0.02, k_reg=1).calibrate(X_cal, y_cal)
probs, pred_sets = cc.predict_sets(X_test, alpha=0.10)
cls_metrics = flc.conformal_classification_metrics(y_test, pred_sets)
```

---

## 15. Nesterov-Accelerated Gradient Boosting (`nesterov=True`)

Falcata supports opt-in **Nesterov-Accelerated Gradient Boosting (AGB)** (Biau et al., 2019; Lu & Mazumder, 2020) on both **CPU and single-GPU CUDA**:

- **Lookahead functional gradient descent with zero inference overhead**: Maintains both the ensemble prediction $f_t$ and a Nesterov lookahead sequence $G_t = f_t + \beta_t (f_t - f_{t-1})$ directly on CPU or GPU (`ScoreUpdater` / `CUDAScoreUpdater`). Gradients for tree $t$ are evaluated at $G_{t-1}$, and the resulting tree weights $w_s^{(t)} = 1 + \beta_s w_{s+1}^{(t)} \ge 1$ are materialized lazily onto the stored trees via `FlushLazyShrinkage()`. The saved/served model is an ordinary LightGBM-compatible tree forest with **zero inference overhead**, compatible with `falcata.compress()`, `pred_contrib`, `pred_interactions`, text/FALB serialization, early stopping, and `rollback_one_iter()`. Because materialized forests embed final-iteration weights $w_s^{(M)}$, truncating a saved/reloaded model with `num_iteration < M` does not reproduce intermediate checkpoints $f_k$ (whereas early stopping during `train()` / `cv()` restores the exact checkpoint $f_{\text{best}}$, and continuing from a saved model starts a fresh momentum sequence).
- **Adaptive gradient restart (`nesterov_restart=True`, default)**: Evaluates the O'Donoghue-Candès (2015) inner product $\langle \nabla L(G_{t-1}), \, f_t - f_{t-1} \rangle$ against the unmodified lookahead objective gradient (via a deterministic 2-stage GPU reduction kernel on CUDA) and resets momentum whenever the combined step opposes the negative lookahead gradient, helping damp oscillation and reduce divergence risk.
- **Parameters**:
  - `nesterov=True` (alias `nesterov_boosting`, default `False`): opt-in Nesterov acceleration.
  - `nesterov_max_momentum` (alias `nesterov_momentum`, default `0.5`, strictly in `(0, 1)`): upper cap $\beta_{\max}$ on the momentum weight.
  - `nesterov_schedule` (`"nesterov"` default or `"constant"`): `"nesterov"` ramps $\beta_k = \min(\beta_{\max}, \frac{k - 1}{k + 2})$ since the last restart; `"constant"` uses $\beta_{\max}$ after step 1.
  - `nesterov_restart` (default `True`): O'Donoghue-Candès adaptive restart.
- **Constraints**: Single-machine CUDA (single- or multi-GPU) or CPU `boosting="gbdt"` only. Rejects `rf`, `dart`, `trees_per_gradient > 1`, `model_shrink_rate > 0`, `linear_tree=True`, `tree_mode="vector_leaf"`, `bagging_by_query=True`, custom objectives, rotating `feature_views`, `CUDAEnsembleTrainer`, and batched CUDA CV (`batched=True`).

```python
import falcata as flc

bst = flc.train(
    {
        "objective": "regression",
        "device_type": "cuda",
        "nesterov": True,
        "nesterov_max_momentum": 0.5,
        "nesterov_schedule": "nesterov",
        "nesterov_restart": True,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "verbosity": -1,
    },
    flc.Dataset(X_train, label=y_train),
    num_boost_round=100,
    valid_sets=[flc.Dataset(X_val, label=y_val)],
    callbacks=[flc.early_stopping(15)],
)
```

---

## 16. Fairness-Constrained Boosting (`objective="fairgbm"`)

Falcata provides native CPU and CUDA **FairGBM** (a non-degrading one-sided Proxy-Lagrangian cross-entropy variant inspired by Cruz et al., *FairGBM: Gradient Boosting with Fairness Constraints*, ICLR 2023, `arXiv:2209.07850`) for binary classification under group fairness constraints across sensitive attributes `constraint_group`:

- **Transactional Proxy-Lagrangian dual ascent with nonnegative Hessians**:
  - Pass per-row integer group identifiers via `flc.Dataset(X, label=y, constraint_group=s)` (or `dataset.set_constraint_group(s)`). Unique integer IDs are remapped in sorted order to dense zero-based indices (up to `4,096` distinct groups) and persisted in Dataset `.bin` caches.
  - On boosting round $t$, the **primal player** computes gradients and Hessians at scores $z^{(t)}$ using the current committed multipliers $\lambda^{(t)}$ ($\lambda^{(0)} = 0$ on round 0) over a dataset-average-normalized convex combination of cross-entropy surrogates with cancellation-free sigmoid tails (`hess >= 0`, preserving baseline average Hessian scale across arbitrary group counts $G$ and $\lambda_{\max}$). For error-rate constraints (`equalized_odds`, `fpr_parity`, `fnr_parity`), only above-midpoint error groups receive added cross-entropy penalty (avoiding intentional error injection on advantaged groups); `demographic_parity` applies two-sided penalties toward parity.
  - In parallel, the **dual player** evaluates per-group rates via a deterministic CSR-per-group reduction (zero FP64 atomics on CUDA) using either thresholded decisions $\mathbb{I}[p_i \ge \tau]$ (`fairness_dual_mode="hard"`, default) or expected probabilities $p_i$ (`fairness_dual_mode="soft"`), comparing each active group against the exact max-min midpoint $\frac{1}{2}(\max_g r_g + \min_g r_g)$ so dual activation matches $\max_g r_g - \min_g r_g > \text{fairness\_slack}$ for any $G \ge 2$. Updated multipliers $\lambda^{(t+1)} \in [0, \lambda_{\max}]$ are staged and committed **only** when iteration $t$ is kept (and restored on `rollback_one_iter()` and early-stopping truncation, with a bounded rollback history of 512 rounds).
  - Fully compatible with Falcata's quantized GPU histograms, oblivious trees, honest trees, early stopping, `rollback_one_iter()`, `reset_parameter()`, `falcata.compress()`, and `pred_contrib` / `pred_interactions`, with **zero inference overhead**.
- **Supported fairness constraints (`fairness_constraint`)**:
  - `"equalized_odds"` (default): simultaneous FPR and FNR parity across groups.
  - `"fpr_parity"` (alias `"predictive_equality"`): False Positive Rate parity.
  - `"fnr_parity"` (alias `"equal_opportunity"`): False Negative Rate parity.
  - `"demographic_parity"` (alias `"statistical_parity"`): Positive Prediction Rate parity.
- **Built-in CPU & CUDA fairness metrics**: Monitor `"fpr_diff"`, `"fnr_diff"`, `"equalized_odds_diff"` (`max(fpr_diff, fnr_diff)`), and `"demographic_parity_diff"` (max-minus-min group rate disparity at `fairness_threshold`, lower is better) on any single-output binary Dataset with `constraint_group`, for both `objective="binary"` and `objective="fairgbm"`. Groups with zero relevant class weight are excluded; if fewer than 2 active groups remain, the metric returns `0.0`.
- **Key parameters**: `fairness_constraint`, `fairness_multiplier_lr` (default `0.1`), `fairness_threshold` (default `0.5`), `fairness_slack` (default `0.0`), `fairness_multiplier_max` (default `100.0`), `fairness_dual_mode` (`"hard"` | `"soft"`).
- **Constraints & lifecycle notes**: Requires `boosting="gbdt"`, at least 2 (and at most 4,096) distinct `constraint_group` values, finite non-negative sample weights, and single-machine CUDA (single- or multi-GPU) or CPU training (rejects `rf`, `dart`, `nesterov`, `langevin`, `bagging_by_query`, `row_mult`, `trees_per_gradient > 1`, `vector_leaf`, and focal/unbalance modifiers). Dual Lagrange multipliers are not persisted in text/binary model files, so `init_model` continuation and `refit()` restart dual multipliers from `0` (with a warning on `init_model`).

```python
import falcata as flc

dtrain = flc.Dataset(X_train, label=y_train, constraint_group=s_train)
dvalid = flc.Dataset(X_val, label=y_val, reference=dtrain, constraint_group=s_val)

bst = flc.train(
    {
        "objective": "fairgbm",
        "fairness_constraint": "equalized_odds",
        "fairness_multiplier_lr": 0.25,
        "fairness_threshold": 0.5,
        "fairness_slack": 0.01,
        "metric": ["binary_logloss", "auc", "equalized_odds_diff", "fpr_diff", "fnr_diff"],
        "device_type": "cuda",
        "num_leaves": 31,
        "learning_rate": 0.05,
        "verbosity": -1,
    },
    dtrain,
    num_boost_round=200,
    valid_sets=[dvalid],
)
```

---

## 17. PGBM-Style Leaf Variance Propagation (`pgbm_leaf_variance=True`)

Falcata provides native CPU and CUDA **PGBM-style leaf variance propagation** (Sprangers, Schelter & de Rijke, *Probabilistic Gradient Boosting Machines for Large-Scale Probabilistic Regression*, `arXiv:2106.01682`) for fast probabilistic point-and-variance forecasts from a single point-trained GBDT ensemble:

- **Lightweight delta-method leaf variances**:
  - Enable `pgbm_leaf_variance=True` (alias `pgbm=True`) on any single-output scalar-leaf `boosting="gbdt"` model with Newton-step leaves (CPU or CUDA, leaf-wise or oblivious, quantized or non-quantized).
  - After each tree is grown, Falcata computes the exact cancellation-free sample variance of each leaf's Newton step (`arXiv:2106.01682` Eq. 14) on CPU (OpenMP) or CUDA (two-pass warp-shuffle kernel, zero FP64 atomics):
    $$\hat{v}_j^{\text{raw}} = \frac{1}{(n_j - 1)\hat{H}_j^2}\sum_{i \in L_j} \left((g_i - \mu_{g,j}) - \frac{\mu_{g,j}}{\hat{H}_j}(h_i - \mu_{h,j})\right)^2, \quad \hat{H}_j = \mu_{h,j} + \frac{\lambda_{L2}}{n_j}$$
    For weighted datasets (`weights` provided), Falcata automatically uses the reliability-weighted generalization over strictly positive weights ($w_i > 0$, denominator $W - W_2 / W$ with $\hat{H}_w = \bar{h}_w + \lambda_{L2}/W$), ignoring zero-weight rows cleanly.
  - Shrinkage-scaled leaf variances $\tilde{v}_j = \eta^2 \hat{v}_j^{\text{raw}}$ are stored directly inside each `Tree` (scaling automatically with `learning_rate`, `model_shrink_rate`, and Nesterov rescaling) and persisted losslessly in both text models (`leaf_var=`, `pgbm_init_var=`, `pgbm_tree_correlation=`) and homogeneous FALB binary models (`kSecLeafVar`).
- **Propagated prediction, intervals, and NLL calibration**:
  - `booster.predict_pgbm(X)` propagates mean and variance in exact tree order (`arXiv:2106.01682` Eq. 16) on CPU or CUDA (`var_t = max(0, var_{t-1} + v_t - 2 * rho * sqrt(var_{t-1}) * sqrt(v_t))`), starting from `init_var=0.0` by default (with an optional non-negative `init_var` prior override). For `raw_score=False`:
    - log-link objectives (`poisson`, `gamma`, `tweedie`, `aft`) emit exact LogNormal moments ($E[e^Z] = e^{\mu + v/2}$, which differs from `predict()`'s plug-in $e^\mu$, and $\mathrm{Var}[e^Z]$ evaluated in log space),
    - `binary` / `xentropy` / `fairgbm` emit delta-method probability variance,
    - `reg_sqrt` emits exact signed-square Gaussian moments for $Y = \operatorname{sign}(Z) Z^2$,
    - custom/host-only output transforms require `raw_score=True`.
  - `booster.predict_pgbm_interval(X, alpha=0.1)` returns `(mean, lower, upper)` symmetric Gaussian `(1 - alpha)` prediction intervals (zero SciPy dependency). For finite-sample distribution-free coverage guarantees, tune `calibrate_pgbm` on a validation split and calibrate `falcata.ConformalRegressor(booster, method="normalized")` on a separate held-out calibration split using `sigma_cal=np.sqrt(var_cal)` / `sigma=np.sqrt(var_test)`.
  - `booster.calibrate_pgbm(X_val, y_val)` tunes `pgbm_tree_correlation` in `[-1.0, 0.5]` by minimizing validation Gaussian NLL via a coarse bracket plus golden-section search in C++ (reusing a single cached leaf pass on CPU or CUDA) and updates the Booster's stored `pgbm_tree_correlation` without mutating other model parameters.
- **Key parameters**: `pgbm_leaf_variance` (`bool`, default `False`), `pgbm_tree_correlation` (`double`, default `0.03`, in `[-1.0, 0.5]`).
- **Constraints**: Requires `boosting="gbdt"`, `data_sample_strategy="bagging"` (rejects `goss`/`mvs`), single-output scalar-leaf Newton objectives (rejects renewed-leaf objectives `regression_l1`, `quantile`, `mape`), single-machine CUDA (single- or multi-GPU) or CPU training, and rejects `linear_tree=True`, `post_prune_gamma > 0`, `honest=True`, `langevin=True`, `row_mult`, `trees_per_gradient > 1`, `bagging_by_query=True`, batched CUDA CV (`flc.cv(..., batched="auto")` automatically falls back to standard per-fold training), and `tree_mode="vector_leaf"`. `refit()` clears stored leaf variances; FALB binary serialization rejects mixed models where only a subset of trees carry `leaf_var`.

```python
import falcata as flc

bst = flc.train(
    {
        "objective": "regression",
        "pgbm_leaf_variance": True,
        "pgbm_tree_correlation": 0.03,
        "device_type": "cuda",
        "num_leaves": 31,
        "learning_rate": 0.05,
        "verbosity": -1,
    },
    flc.Dataset(X_train, label=y_train),
    num_boost_round=200,
)

# Optional: calibrate tree_correlation on held-out validation data
rho, val_nll = bst.calibrate_pgbm(X_val, y_val)

# Predict (mean, variance) and 90% Gaussian prediction intervals on GPU or CPU
mean, var = bst.predict_pgbm(X_test)
mean, lo, hi = bst.predict_pgbm_interval(X_test, alpha=0.1)
```

---

## 18. Distributional Gradient Boosting (`objective="distributional"`)

Falcata provides native CPU and CUDA **distributional gradient boosting** (NGBoost / XGBoostLSS style, `objective="distributional"`, aliases `"dist"`, `"ngboost"`, `"lss"`) predicting all parameters of a conditional probability distribution jointly using either **scalar leaves** (`tree_mode="scalar"`, $K$ trees per round on CPU and CUDA) or **shared-structure vector leaves** (`tree_mode="vector_leaf"`, 1 multi-parameter tree per round with per-channel full Hessian refit on both CUDA and CPU):

- **Six parametric families (`dist_family`, aliases `distribution`, `dist_type`)**:
  - `"normal"` (default, 2 outputs): `[loc, scale]` ($\mu, \sigma > 0$). Supports both `dist_scoring_rule="nll"` and `"crps"`.
  - `"student_t"` (3 outputs): `[loc, scale, df]` ($\mu, \sigma > 0, \nu > 2$ guaranteeing finite variance) for heavy-tailed / outlier-prone targets.
  - `"laplace"` (2 outputs): `[loc, scale]` ($\mu, b > 0$). Supports both `dist_scoring_rule="nll"` and closed-form `"crps"`.
  - `"lognormal"` (2 outputs, requires $y > 0$): `[loc, scale]` of $\log Y \sim \mathcal{N}(\mu, \sigma^2)$.
  - `"gamma"` (2 outputs, requires $y > 0$): `[mean, shape]` in orthogonal `(log_mean, log_shape)` parameterization with an exact diagonal Fisher Information Matrix ($I_{mm} = \alpha$, $I_{kk} = \alpha^2\psi_1(\alpha) - \alpha$).
  - `"negbin"` (2 outputs, requires non-negative integer counts $y \in \{0, 1, 2, \dots\}$): `[mean, dispersion]` ($\mathrm{Var}(Y) = \mu + \mu^2 / r$) in orthogonal `(log_mean, log_dispersion)` parameterization with exact Fisher information via Lawless's positive series.
- **Natural gradients & proper scoring rules**:
  - `dist_natural_gradient=True` (default, NGBoost style): uses diagonal Fisher-information Hessians (exact for Normal, Laplace, LogNormal, Gamma, and NegBin; diagonal approximation omitting the $\sigma$–$\nu$ cross term for Student-t; expected diagonal curvature for CRPS). Set `dist_natural_gradient=False` for observed second-derivative Hessians with relative Fisher fallback on non-positive curvature (XGBoostLSS style; for Laplace NLL, channel 0 uses Fisher $1/b^2$ because $\partial^2 L/\partial \mu^2 = 0$ a.e.).
  - `dist_scoring_rule="nll"` (default) or `"crps"` (exact closed-form Continuous Ranked Probability Score for `"normal"` and `"laplace"`, automatically defaulting metric to `"dist_crps"`).
  - Native CPU & CUDA evaluation metrics `"dist_nll"` and `"dist_crps"` (deterministic 2-stage GPU reduction, zero FP64 atomics).
- **Prediction & intervals**:
  - `booster.predict(X)` returns natural distribution parameters of shape `(n, K)` directly on CPU or CUDA (device-side `ConvertDistributionalKernel`); `predict(X, raw_score=True)` returns unconstrained raw channels.
  - `booster.predict_dist_interval(X, alpha=0.1)` delegates to native C++ (`FLC_BoosterDistributionalIntervals`) to return `(point, lower, upper)` symmetric `(1 - alpha)` quantile intervals (`< 1e-11` relative accuracy across all `df > 2` and `alpha` down to `1e-17`) for `"normal"`, `"laplace"`, `"lognormal"`, and `"student_t"` with zero SciPy dependency.
- **Constraints**: Requires single-machine CUDA (single- or multi-GPU) or CPU training; `num_class` is automatically set to the family parameter count (`2` or `3`); `dist_family` cannot be changed after training starts; `monotone_constraints` in scalar mode apply across all $K$ channels; `dist_family` and `dist_scoring_rule` are persisted in the model objective string so text and FALB reloads reproduce exact parameter predictions.

```python
import falcata as flc

bst = flc.train(
    {
        "objective": "distributional",
        "dist_family": "student_t",      # or "normal", "laplace", "lognormal", "gamma", "negbin"
        "dist_scoring_rule": "nll",      # or "crps" for normal / laplace
        "dist_natural_gradient": True,   # Fisher scoring (NGBoost) vs observed Hessian (XGBoostLSS)
        "tree_mode": "vector_leaf",      # 1 shared-structure tree/round (or "scalar")
        "metric": "dist_nll",
        "device_type": "cuda",
        "num_leaves": 31,
        "learning_rate": 0.05,
        "verbosity": -1,
    },
    flc.Dataset(X_train, label=y_train),
    num_boost_round=200,
    valid_sets=[flc.Dataset(X_val, label=y_val)],
)

# Predict [loc, scale, df] on GPU and compute exact 90% Student-t prediction intervals
params_pred = bst.predict(X_test)
loc, lo, hi = bst.predict_dist_interval(X_test, alpha=0.1)
```

---

## 19. Instance-Based Tree Uncertainty (`IBUGRegressor`)

Falcata provides native CPU and CUDA **Instance-Based Uncertainty for Gradient-Boosted Trees** (**IBUG**, Brophy et al., NeurIPS 2022, [arXiv:2205.11412](https://arxiv.org/abs/2205.11412)) via `falcata.IBUGRegressor` (C API `FLC_IBUGCreate` / `FLC_IBUGPredict` / `FLC_IBUGCalibrate` / `FLC_IBUGFree`). IBUG works **post-hoc on any trained single-output scalar-leaf regression Booster** (GBDT, RF, DART, oblivious, sparse oblique, or loaded text/FALB models) without retraining:

- **Coordinate-compressed CSR inverted leaf index & zero-atomic GPU affinity join**: `fit(X_train, y_train)` extracts training leaf indices, pins the resolved iteration range, and constructs a coordinate-compressed CSR inverted leaf index per tree (`O(1)` lookup for dense trees, `O(log L)` for sparse trees). At query time on CUDA (`device="cuda"`), a zero-atomic tree-order scatter kernel accumulates leaf co-occurrence affinities into a VRAM-bounded chunk workspace and extracts the exact top-$k$ training neighbors via 8-bit radix selection — bit-identical to the CPU OpenMP path.
- **Two affinity kernels (`affinity`)**:
  - `"count"` (default): unweighted leaf co-occurrence count $A(q, i) = \sum_{t=1}^T \mathbb{I}[\mathrm{leaf}_t(q) = \mathrm{leaf}_t(i)]$.
  - `"normalized"`: leaf-size-normalized Breiman-Cutler proximity $A(q, i) = \sum_{t=1}^T \mathbb{I}[\mathrm{leaf}_t(q) = \mathrm{leaf}_t(i)] / |L_{t, \mathrm{leaf}_t(q)}|$.
- **Scale-invariant profile-likelihood calibration**: `calibrate(X_val, y_val, k_grid=(5, 11, 21, 51, 101))` computes top-`max(k_grid)` validation affinities once and tunes `(k, gamma, delta)` minimizing Gaussian NLL via a scale-invariant 1D profile-likelihood search over $\rho = \delta / \gamma$ with closed-form MLE $\gamma^*(\rho)$ and golden-section refinement.
- **Parametric & non-parametric intervals**:
  - `predict(X_test, return_std=True)` / `predict(X_test, return_var=True)` returns `(mean, std)` or `(mean, var)` with $\hat{\sigma}^2(x) = \gamma s_k^2(x) + \delta$.
  - `predict_interval(X_test, alpha=0.1, method="gaussian")` returns calibrated Gaussian intervals; `method="empirical"` returns distribution-free empirical quantiles of the $k$ leaf neighbors (unweighted or affinity-weighted).

```python
import falcata as flc

bst = flc.train(
    {"objective": "regression", "device_type": "cuda", "num_leaves": 31, "verbose": -1},
    flc.Dataset(X_train, label=y_train),
    num_boost_round=200,
)

ibug = flc.IBUGRegressor(bst, affinity="count", device="cuda")
ibug.fit(X_train, y_train, X_val=X_val, y_val=y_val, k_grid=(5, 11, 21, 51, 101))

mean, std = ibug.predict(X_test, return_std=True)
mean, lo_g, hi_g = ibug.predict_interval(X_test, alpha=0.1, method="gaussian")
mean, lo_e, hi_e = ibug.predict_interval(X_test, alpha=0.1, method="empirical")
```

---

## 20. Explainable Boosting Machine (`EBMRegressor` / `EBMClassifier`)

Falcata provides a native CPU and CUDA **Explainable Boosting Machine (EBM / GA2M)** glass-box learner (Lou et al., KDD 2013; Nori et al., 2019, [arXiv:1909.09223](https://arxiv.org/abs/1909.09223)) via `falcata.EBMRegressor` and `falcata.EBMClassifier` (C API `FLC_EBMFit` / `FLC_EBMPredict` / `FLC_EBMExplainLocal` / `FLC_EBMGetMetadata` / `FLC_EBMGetFeatureBinning` / `FLC_EBMGetTerm` / `FLC_EBMSaveToFile` / `FLC_EBMSaveToBuffer` / `FLC_EBMLoadFromFile` / `FLC_EBMLoadFromBuffer`).

EBM trains an **exact Generalized Additive Model with pairwise interactions (GA2M)**:

$$g(\mathbb{E}[y \mid x]) = \beta_0 + \sum_{i=1}^{P} f_i(x_i) + \sum_{(i,j) \in \mathcal{I}} f_{ij}(x_i, x_j)$$

Key capabilities:
- **Batched outer-bag CUDA training**: All `outer_bags` (default `8`) share quantized feature bins on GPU and execute concurrently in single-launch fused kernels with full FP64 training scores/shape tables and native FP32 shared-memory histogram accumulation (automatically falling back to 100%-FP64 multi-block kernels for multiclass, extreme weight/target scales, or large row counts).
- **GPU FAST 2D interaction detection & pure-interaction fitting**: Automatically scores all $\binom{P}{2}$ candidate feature pairs in FP64 on GPU using 2D integral-image 4-quadrant split gains (or accepts explicit `interactions=[(i, j), ...]`), and evaluates joint 4-quadrant splits alongside binary splits during 2D boosting so pure interactions such as XOR and checkerboard patterns are learned directly.
- **Exact f-ANOVA purification (`purify=True`)**: Coarsens interaction bins as exact merges of main-effect bins and solves the exact weighted additive projection normal equations per connected component, folding 2D marginals into 1D main effects and the intercept — guaranteeing zero weighted row/column marginals (even under strong feature correlation) and prediction invariance up to floating-point rounding ($\sim 10^{-12}$) on both training and unseen test inputs.
- **Glass-box interpretability & outer-bag uncertainty**: `explain_global()` returns exact per-bin shape tables, outer-bag standard deviations (`stds`), bin edges/categories, bin weights, and global importances; `explain_local(X)` returns exact per-term additive contributions summing identically to `raw_scores`.
- **Full task & feature support**: Regression (L2), binary classification (LogLoss), and multiclass classification (Softmax), native categorical features (`categorical_features`, exact Fisher `-G/H` ordering, integer category IDs representable exactly in float32 up to $\pm 2^{24}$), monotone constraints on 1D main effects (`monotone_constraints`, disallowed in both FAST and explicit 2D interactions to guarantee global monotonicity), missing values, sample weights, native binary serialization preserving feature names and class labels (`save_model` / `load_model`), and `pickle`.

```python
import falcata as flc

ebm = flc.EBMRegressor(
    outer_bags=8,
    max_rounds=2000,
    interactions=10,
    max_interaction_rounds=500,
    monotone_constraints=None,
    device="cuda",
)
ebm.fit(X_train, y_train, feature_names=feature_names)

preds = ebm.predict(X_test)
global_exp = ebm.explain_global()   # exact shape tables, outer-bag stds, importances
local_exp = ebm.explain_local(X_test)
# Exact additivity: local_exp["intercept"] + local_exp["contributions"].sum(axis=1) == preds
```

---

## 21. GPU Random Survival Forests (`RandomSurvivalForest`)

Falcata provides a native CPU and CUDA **Random Survival Forest (RSF)** (Ishwaran et al., 2008, [arXiv:0811.1645](https://arxiv.org/abs/0811.1645); Hothorn & Lausen, 2003) via `falcata.RandomSurvivalForest`, `falcata.concordance_index`, and `falcata.integrated_brier_score` (C API `FLC_SurvivalForestFit` / `FLC_SurvivalForestPredictRisk` / `FLC_SurvivalForestPredictCHF` / `FLC_SurvivalForestPredictSurvival` / `FLC_SurvivalForestGetInfo` / `FLC_SurvivalForestSaveToFile` / `FLC_SurvivalForestLoadFromFile` / `FLC_SurvivalConcordanceIndex` / `FLC_SurvivalIntegratedBrierScore`).

Key capabilities:
- **Exact GPU Log-Rank, Log-Rank Score & Gehan-Breslow Splitting**: Training data is globally sorted once in descending survival-time order and partitioned stably across every tree depth, enabling exact unweighted Mantel-Haenszel log-rank (`criterion="logrank"`, plus a scale-invariant weighted finite-population extension for unequal `sample_weight`), risk-set-weighted Gehan-Breslow (`criterion="breslow"`), and finite-sample Martingale-residual permutation (`criterion="logrank_score"`) splitting across batches of trees on GPU with deterministic CPU/CUDA parity.
- **Strictly Honest Survival Forests (`honest=True`)**: Splits each tree's bootstrap or subsampled rows at the observation level into strictly disjoint structure and leaf-estimation sets (`honest_fraction`). Leaf survival curves are estimated exclusively from estimation observations, backing off empty estimation leaves to the nearest ancestor with estimation support so structure-set outcomes never leak into leaf estimates.
- **Exact Uncoarsened Leaf Curves & Native Metrics**: Computes exact uncoarsened per-leaf Nelson-Aalen Cumulative Hazard Functions (`predict_cumulative_hazard_function`) and Kaplan-Meier survival probabilities (`predict_survival_function`) sampled onto `time_grid_` (so coarsening `max_time_grid` introduces zero hazard distortion), plus scalar ensemble mortality (`predict`), exact out-of-bag mortality & Harrell's C-index (`oob_score=True`, following Harrell / `scikit-survival` tie conventions where tied event/censored pairs are comparable), scale-invariant Graf et al. (1999) IPCW Integrated Brier Score (`integrated_brier_score`), native-endian binary `"FLSF"` serialization (`save_model` / `load_model`, preserving full config and feature names), and `pickle`. (Note: Java/SWIG wrappers are not currently generated for `FLC_SurvivalForest*`.)

```python
import falcata as flc

rsf = flc.RandomSurvivalForest(
    n_estimators=200,
    max_depth=8,
    max_leaves=64,
    min_samples_leaf=10,
    min_events_leaf=3,
    criterion="logrank",   # or "logrank_score" / "breslow"
    honest=True,
    oob_score=True,
    device="cuda",
)
rsf.fit(X_train, time_train, event_train)

risk = rsf.predict(X_test)
chf = rsf.predict_cumulative_hazard_function(X_test)   # [N_test, M]
surv = rsf.predict_survival_function(X_test)           # [N_test, M]
c_idx = flc.concordance_index(time_test, event_test, risk)
ibs = flc.integrated_brier_score(time_train, event_train, time_test, event_test, surv, rsf.time_grid_)
```

---

## 22. GPU Categorical-Set Features (`CatSetForest`)

Falcata provides native CPU and CUDA **Categorical-Set Decision Forests** (Guillame-Bert et al., 2020, [arXiv:2009.09991](https://arxiv.org/abs/2009.09991); YDF/TF-DF) via `falcata.CatSetForest` (C API `FLC_CatSetForestFit` / `FLC_CatSetForestPredict` / `FLC_CatSetForestGetInfo` / `FLC_CatSetForestGetConfig` / `FLC_CatSetForestSetVocab` / `FLC_CatSetForestGetVocab` / `FLC_CatSetForestSaveToFile` / `FLC_CatSetForestLoadFromFile`).

Each categorical-set column stores a variable-length set of tokens per row (e.g., movie genres, product tags, tokenized text) in compact CSR format, and each categorical-set split routes observations by set intersection ($S_i \cap M \neq \emptyset \to \text{right}$, disjoint $\to \text{left}$) using a learned bitset mask $M$:

- **Single-Pass Two-Way Min-Rank 1D Histogram Reduction on GPU**: At each node, candidate tokens are ranked by regularized Fisher score $-G_v / (H_v + \lambda_2)$. Evaluating all $2K$ nested prefix masks (both positive-pulling descending prefixes and negative-pulling ascending prefixes) reduces to a single CSR scan per row computing $(\min_{v \in S_i} \text{rank}(v), \max_{v \in S_i} \text{rank}(v))$ into two 1D histograms, using deterministic `int64` fixed-point accumulation and batched two-child GPU kernel waves for exact CPU/CUDA parity and bit-reproducible GPU training without FP64 atomic overhead.
- **Mixed Features & Full Task Support**: Combines dense numerical features (quantile-binned with learned NaN routing, including missing-vs-present splits) and arbitrary numbers of multi-valued categorical-set columns across regression (L2), binary classification (LogLoss), and multiclass classification (Softmax) in both GBDT (`boosting_type="gbdt"`) and Random Forest (`boosting_type="rf"`, prior-mean centered so `lambda_l2` shrinks leaves toward the prior rather than zero) modes, with one-launch GPU batch inference, native string-token vocabulary persistence in binary `"FLCS"` serialization (`save_model` / `load_model` / `to_bytes` / `from_bytes`), zero-overhead pre-packed CSR tuples, and `pickle`.

```python
import numpy as np
import falcata as flc

genres = [["action", "sci-fi"], ["drama"], ["comedy", "action"], ["sci-fi"], ["drama", "noir"], ["comedy"]] * 20
tags = [[1, 4, 9], [2], [4, 7], [1, 9], [2, 3], [7]] * 20
X_num = np.linspace(-1.0, 1.0, len(genres), dtype=np.float32)[:, None]
y = np.array([1.0 if ("sci-fi" in g or 9 in t) else 0.0 for g, t in zip(genres, tags)])

model = flc.CatSetForest(
    objective="binary",          # "regression" | "binary" | "multiclass"
    boosting_type="gbdt",        # "gbdt" | "rf"
    n_estimators=50,
    max_depth=5,
    max_leaves=16,
    min_token_count=2,
    max_selected_items=0,        # 0 = unlimited mask cardinality
    item_sampling_ratio=1.0,     # YDF stochastic item subsampling per split
    device="auto",               # "auto" | "cpu" | "cuda"
)
model.fit([genres, tags], y, X_num=X_num)
probs = model.predict([genres[:4], tags[:4]], X_num=X_num[:4])
```

---

## 23. Era-Wise Objectives (`era_corr`, `era_sharpe`) & In-Training Feature-Neutral Boosting

For multi-era, temporally shifted tabular benchmarks (such as Numerai and TabReD) where targets are evaluated cross-sectionally within each era and single-feature regime flips cause severe drawdowns, Falcata provides native CPU and CUDA **era-wise boosting objectives**, **era evaluation metrics**, and **in-training feature-neutral boosting** — composable directly with era splitting (`era_split_mode="directional"` / `"boltzmann"`), quantized gradients, Nesterov AGB, and DART:

- **Per-Era Pearson Correlation Objective (`objective="era_corr"`, alias `"era_correlation"`)**: Maximizes the unweighted mean of per-era Pearson correlations $\frac{1}{E} \sum_{e=1}^E r_e(s, y)$ across `Dataset(..., era=...)` strata using exact two-pass centered variance/covariance statistics (`era_corr_eps` variance floor in `hypot(std_e(score), era_corr_eps)`, default `1e-2`, supported range `[1e-12, 1e6]`). Both gradients and the orthogonal correlation curvature ($\max(r_e, 0.05)\,\sigma_{s,e}^{-2}$) are globally normalized so total Hessian mass equals total valid sample weight at every iteration, keeping Newton steps proportional to $\sigma_{s,e}$ (preventing weak-signal overshoot) while keeping `learning_rate`, `lambda_l2`, and `min_sum_hessian_in_leaf` on L2-equivalent scale. Note that because the smoothed objective is jointly scale-invariant in predictions and `era_corr_eps`, `era_corr_eps` sets the initial prediction scale from a zero start (and gain-based thresholds such as `min_gain_to_split` and `lambda_l1` scale with `era_corr_eps`$^2$ and `era_corr_eps`, respectively).
- **Per-Era Correlation Sharpe Surrogate (`objective="era_sharpe"`)**: A positive-weight Sharpe-inspired surrogate based on the population-variance Sharpe ratio $\mu_r / \sqrt{\sigma_r^2 + \epsilon_{\text{sharpe}}^2}$ (`era_sharpe_eps`, default `1e-2`), applying clipped chain-rule per-era weights $u_e = \max(w_{\min}, 1 - (\mu_r / \sigma_r^2)(r_e - \mu_r))$ (`era_sharpe_min_weight`, default `0.1`, normalized to mean 1) so lagging eras receive higher weight while every era keeps strictly positive Hessians for tree boosting.
- **Native CPU & CUDA Era Metrics (`metric="era_corr"`, `metric="era_sharpe"`)**: Higher-is-better validation and early-stopping metrics computing exact per-era mean Pearson correlation and cross-era correlation Sharpe ratio (using sample standard deviation `ddof=1`, matching Numerai convention) via atomic-free deterministic GPU block reductions or CPU. Eras with fewer than 2 rows, zero weight, or constant labels are excluded; constant predictions in a valid era score `0.0`; zero cross-era dispersion returns `era_sharpe = 0.0`.
- **Several targets**: with `num_class=T` and a 2-D label matrix, `era_corr` and `era_sharpe` train `T` outputs, with `tree_mode="scalar"` or `"vector_leaf"`. Each target has its own per-era means, correlations and Sharpe weights, computed over the rows that have a label for it (NaN = missing). A target without enough usable eras (1 for `era_corr`, 2 for `era_sharpe`) predicts 0, with a warning. Vector leaves score every target with its own Hessian, which these objectives scale per era and target, so `sketch_method="auto"` uses `top_k` above 16 targets. The two metrics also work with `objective="multi_regression"`; their value is the mean over the targets that have a usable era. `num_gpu > 1` is not supported for several targets.
- **Pooled Pearson Metric (`metric="pearson"`)**: Weighted Pearson correlation over all rows at once, on CPU, CUDA, and Metal (evaluated on the host on Metal), higher is better. It needs no eras and works with any single-output objective. Constant predictions score `0`. It is refused with `num_machines > 1`.
- **In-Training Feature-Neutral Boosting (`feature_neutral_lambda > 0`)**: Adds a spectrally normalized quadratic linear-feature-exposure penalty directly to every boosting round:
  $$\Omega_{\text{fn}}(s) = \frac{\lambda_{\text{fn}} W}{2 \gamma} \sum_{j=1}^{P_{\text{fn}}} c_j(s)^2, \qquad c_j(s) = \frac{1}{W} \sum_{i} w_i (s_i - \bar{s}) \hat{x}_{ji}$$
  where $\hat{x}_j$ are standardized numerical features (globally, or independently within each era when `feature_neutral_per_era=True`), $\gamma \ge 1.0$ is a deterministic power-iteration spectral normalization estimate of $\frac{1}{W}\hat{X} D_w \hat{X}^\top$ (making the penalty approximately invariant to feature count and collinearity), and learning-rate-damped diagonal curvature $h_i^{\text{fn}} = \min(1, 1.5 \max(0.01, \eta)) \lambda_{\text{fn}} w_i$ preserves the regularized stationary point $s^* = (I + \lambda_{\text{fn}} T)^{-1} y$ (shrinking principal linear feature exposure by roughly $1 / (1 + \lambda_{\text{fn}})$ while leaving orthogonal nonlinear interaction signal intact) without slowing nonlinear convergence. `feature_neutral_max_features` caps the neutralization basis size (`0` = all varying numerical features; recommended on very wide/large tables to bound VRAM; on CUDA, the host copy of $\hat{X}$ is released after GPU upload). All `FeatureNeutralizer` CUDA kernels are coalesced, atomic-free, deterministic, and sync-free per round.

```python
import falcata as flc

dtrain = flc.Dataset(X_train, label=y_train, era=era_train)
dval = flc.Dataset(X_val, label=y_val, era=era_val, reference=dtrain)

params = {
    "objective": "era_sharpe",          # or "era_corr" / "regression"
    "metric": ["era_corr", "era_sharpe"],
    "era_split_mode": "directional",    # optional: combine with era-aware splitting
    "feature_neutral_lambda": 1.5,      # shrink linear feature exposure during training
    "feature_neutral_per_era": True,    # neutralize independently inside each era
    "device_type": "cuda",
    "learning_rate": 0.05,
    "num_leaves": 31,
}
bst = flc.train(params, dtrain, num_boost_round=300, valid_sets=[dval])
```

---

## 24. Split-Time Piecewise-Linear Trees (GBDT-PL, `linear_split_gain=True`)

Standard `linear_tree=True` in LightGBM/Falcata builds each tree structure using piecewise-constant split gains first and fits linear leaf models only after the tree structure is fixed. On smooth continuous targets (such as `california`, `diamonds`, `house_16H`, and `electricity`), constant-leaf splitting wastes depth chasing linear slopes instead of placing splits at curvature bends and hinges.

Falcata adds native CPU and CUDA **GBDT-PL** (Shi, Li & Li, 2019, [arXiv:1802.05640](https://arxiv.org/abs/1802.05640)) via `linear_split_gain=True` (requires `linear_tree=True`):

- **Split-Time Ridge-Regression Gain**: At every candidate numerical bin threshold (and dual-direction Fisher-sorted categorical subset split respecting `max_cat_threshold`, with missing/unseen bin 0 always routed right), Falcata evaluates the second-order regularized child linear-leaf scores $\mathbf{b}_L^\top (\mathbf{A}_L + \Lambda)^{-1} \mathbf{b}_L + \mathbf{b}_R^\top (\mathbf{A}_R + \Lambda)^{-1} \mathbf{b}_R - S_P$ over the active path basis (capped to the most recent `linear_pl_max_features` distinct numerical ancestor + split features, default `5`, range `1..12`) using standardized coordinates and FP64 Cholesky factorization (`PLComputeLeafScore`), with constant-fallback scoring for rows containing non-finite basis features and linear leaf fitting starting from tree 0. Final leaf models are then fitted by `CalculateLinear` / `CalculateLinearCUDA` (`LinearLeafSolver`) over all numerical branch features (pruning near-zero coefficients as in standard linear trees).
- **Atomic-Free Deterministic GPU Kernels & VRAM-Bounded Batching**: On CUDA (`device_type="cuda"`), `CUDAPiecewiseLinearTreeTrainer` uses full-precision FP64 normal equations (bypassing quantized gradient discretization) via a two-stage shared-memory bucketed chunk-histogram + 256-thread parallel Cholesky scan pipeline with zero FP64 atomics, strictly capping combined histogram VRAM to <= 512 MiB through automatic feature batching and multi-wave row accumulation. Trained models use the standard linear-tree format for CPU/CUDA inference, `post_prune_gamma`, text/FALB serialization, and `pickle`.
- **Unsupported Options**: `linear_split_gain=True` rejects multi-machine distributed training, `forcedsplits_filename`, `monotone_constraints`, `interaction_constraints`, `honest=True`, `trees_per_gradient > 1`, `lambda_l1 > 0`, `path_smooth > 0`, `extra_trees=True`, CEGB penalties, `feature_contri`, and non-default `missing_value_policy`. (`data_sample_strategy="goss"` is supported on both CPU and CUDA.)

```python
import falcata as flc

dtrain = flc.Dataset(X_train, label=y_train, params={"linear_tree": True})
params = {
    "objective": "regression",
    "linear_tree": True,
    "linear_split_gain": True,
    "linear_pl_max_features": 5,   # max ancestor + split features in split-time linear basis
    "linear_lambda": 0.01,
    "num_leaves": 15,
    "learning_rate": 0.08,
    "device_type": "cuda",
}
bst = flc.train(params, dtrain, num_boost_round=150)
```

---

## 25. Feature-Use & Per-Object Penalties (`first_feature_use_penalties`, `per_object_feature_penalties`)

Falcata supports cost-aware split regularization (CEGB and CatBoost-compatible aliases) natively on **both CPU and CUDA (single- and multi-GPU)**, across **both leaf-wise (`tree_growth="leaf_wise"`) and symmetric oblivious (`tree_growth="oblivious"`) trees** (including quantized and non-quantized GPU training):

- **`first_feature_use_penalties`** (alias for `cegb_penalty_feature_coupled`): per-feature penalty paid **once per forest** when a feature is first selected in any split. Encourages feature sparsity on wide datasets (e.g., Numerai) and encodes one-time feature acquisition costs.
- **`per_object_feature_penalties`** (alias for `cegb_penalty_feature_lazy`): per-feature penalty paid **per training object** that has not yet used that feature in an earlier tree or level, tracked via exact per-row bitsets. Encodes per-sample diagnostic or sensor costs (e.g., `APSFailure`).
- **`penalties_coefficient`** (alias for `cegb_tradeoff`): global non-negative multiplier scaling all feature and split (`cegb_penalty_split`) penalties.

```python
import falcata as flc

params = {
    "objective": "binary",
    "tree_growth": "oblivious",
    "max_depth": 6,
    "penalties_coefficient": 1.0,
    "first_feature_use_penalties": [0.0, 0.0, 5.0, 20.0],
    "per_object_feature_penalties": [0.0, 0.0, 0.01, 0.05],
    "device_type": "cuda",
}
bst = flc.train(params, dtrain, num_boost_round=100)
```

**Behavioral notes:**
- **Validation & scaling:** Both penalty vectors must have length equal to `num_total_features` and contain finite, non-negative values (`cegb_tradeoff` / `penalties_coefficient` and `cegb_penalty_split` must also be finite and non-negative). Setting `penalties_coefficient=0` short-circuits all penalty calculations.
- **Parameter resets (`reset_parameter`):** First-use and per-object history are preserved across `reset_parameter` transitions (including toggling a feature's penalty to `0` and back to positive). Passing an empty list `[]` explicitly clears a penalty vector.
- **Continuation, rollback, refit & rotating views:** Forest-wide first-use (`first_feature_use_penalties`) history is reconstructed from existing tree splits on `init_model` continuation, `refit`, `rollback_one_iter`, and across rotating `feature_views`. Per-object (`per_object_feature_penalties`) row bitsets are session-local because serialized models do not record per-tree row bags.
- **Honest trees & oblivious gains:** With `honest=True`, per-object penalties apply to the structure-split subset. For oblivious trees, reported `split_gain` distributes each level's penalty proportionally across positive-gain nodes so every node stays non-negative and the level sum matches the exact penalized gain (at the root, `raw_gain - penalty`, matching leaf-wise).
- **CUDA execution:** When penalties are active on oblivious trees, CUDA uses the host-assisted oblivious path (bypassing the whole-device zero-sync kernel). Unbagged per-object tracking allocates zero bitset memory; bagged per-object tracking allocates bitsets lazily only for features selected in splits and copies active row indices once per tree. Both single- and multi-GPU (`num_gpu >= 1`) support `first_feature_use_penalties` and `per_object_feature_penalties`.

---

## 26. Native Model Export (`export_onnx`, `export_treelite_json`, `to_treelite`, `export_pmml`, `export_fpga`)

Falcata provides zero-dependency C++ exporters for deploying scalar trees, oblivious trees, **vector-leaf multi-output models**, **sparse oblique trees**, and models with embedded **`CatCTRPool`**, **`FeaturePool`**, and **`ObliquePool`** transforms without external converter stacks — plus a first-class synthesisable **FPGA Verilog-2001 RTL** compiler:

- **`bst.export_onnx(filename=None, start_iteration=0, num_iteration=None, model_name="falcata_model", raw_score=False)`** (`FLC_BoosterExportOnnxOwned`):
  - Emits a standalone ONNX protobuf binary (`.onnx`, IR v8, opset 18 + `ai.onnx.ml` v3) taking raw `float32[N, P_raw]` input `"X"` and producing `float32[N, n_targets]` output `"Y"`.
  - Automatically compiles embedded `CatCTRPool` (1-way/2-way `LabelEncoder` lookup tables with double-precision category code rounding), `FeaturePool` (pairwise interactions ops 0–6 with non-finite NaN preservation, categorical & quantile-binned group-by aggregations, frequency encoding), `ObliquePool` (v1 sparse affine projections + NA summary blocks), truncated native categorical columns, and double-precision sparse oblique tree hyperplanes into standard ONNX ops feeding `ai.onnx.ml.TreeEnsembleRegressor`.
  - Emits explicit `Sigmoid` (avoiding the ONNX Runtime scalar `LOGISTIC` limitation), native `SOFTMAX`, `Exp`, `Softplus`, `RegSqrt`, `Normalize`, `MeanVariance` (matching `[-15, 15]` log-std clamping), and non-crossing `TopK` quantile sorting.
  - Rounds float32 `BRANCH_LEQ` thresholds toward `-inf` so float32 inputs match double thresholds, and implements inclusive `[-kZeroThreshold, +kZeroThreshold]` routing for `MissingType::Zero`.
- **`bst.export_treelite_json(filename=None, start_iteration=0, num_iteration=None, expand_pools=True, raw_score=False)`** (`FLC_BoosterExportTreeliteJsonOwned`) & **`bst.to_treelite(...)`**:
  - Emits Treelite v4/v5 `dump_as_json`-compatible JSON with native scalar leaves, vector leaves (`leaf_vector_shape` + array-valued `leaf_value`), numerical & categorical splits, and postprocessors (`identity`, `sigmoid`, `multiclass_ova`, `softmax`, `exponential`, `signed_square`, `logarithm_one_plus_exp`; unsupported postprocessors fail loudly unless `raw_score=True`).
  - With `expand_pools=True`, splits on 1-way `CatCTRPool` features, 1-way `FeaturePool` frequency features (whenever missing/key-0 routes identically to unseen categories), and 1-term affine `ObliquePool` projections are eliminated into native Treelite splits on raw columns. Multi-column pools and sparse oblique splits serialize complete `falcata_preprocessing` tables.
  - `bst.to_treelite()` builds a native `treelite.Model` directly via `treelite.model_builder.ModelBuilder` when the optional `treelite>=4.0` package is installed.
- **`bst.export_pmml(filename=None, start_iteration=0, num_iteration=None, model_name="falcata_model", raw_score=False)`** (`FLC_BoosterExportPmmlOwned`):
  - Emits PMML 4.4 XML with `<DataDictionary>`, `<TransformationDictionary>` (including encoded category codes, `MapValues` with `mapMissingTo`, all 7 FeaturePool interaction ops with clamping, affine `ObliquePool`, truncated categoricals, and sparse oblique splits), `<MiningModel>` tree segmentation, explicit `<OutputField feature="predictedValue">` bindings, and a softmax `<RegressionModel>` segment for multiclass models.

- **`bst.export_fpga(out_dir, *, target="generic", clock_ns=4.0, input="float32", frac_bits="auto", tolerance=1e-6, reload="none", share_comparators=True, axi_stream=False, emit_argmax=False, **kwargs)`** / **`flc.export_fpga(bst, out_dir, ...)`** (`FLC_BoosterExportFpga`):
  - Compiles any scalar axis-aligned `Booster` (numerical and categorical splits, exact `NaN`/`zero_as_missing`/`kZeroThreshold` routing, regression/binary/multiclass, and `average_output` Random Forests) into a self-contained synthesisable **Verilog-2001 RTL** directory with top-level & per-tree modules, shared comparator bank (`share_comparators=True`), pipelined adder tree (`adder_levels_per_stage`), optional runtime leaf-value reload bus (`reload="leaves"`), optional AXI4-Stream wrapper (`axi_stream=True`) and hardware argmax (`emit_argmax=True`), golden bit-exact test vectors & Icarus/Verilator testbench, target synthesis/P&R scripts (`"generic"`, `"xilinx_xc7"`, `"ecp5"`, `"gowin"`), and `report.json` / `meta.json` (returning the parsed `report.json` dictionary). See [`docs/design/fpga-export.md`](https://github.com/MechaFauna-ai/Falcata/blob/master/docs/design/fpga-export.md).

```python
import falcata as flc

bst = flc.train(params, dtrain, num_boost_round=100)
onnx_bytes = bst.export_onnx("model.onnx")
tl_json = bst.export_treelite_json("model_treelite.json", expand_pools=True)
pmml_xml = bst.export_pmml("model.pmml")
fpga_report = bst.export_fpga("fpga_out", target="xilinx_xc7", input="float32")
# Optional: if treelite>=4.0 is installed
# tl_model = bst.to_treelite()
```

**Notes & limitations:** All four exporters use iterative heap-stack traversals (safe for arbitrarily deep trees). `linear_tree=True` models are rejected explicitly. `export_fpga` requires scalar axis-aligned trees without embedded feature pools (rejects `linear_tree`, sparse oblique splits, and vector-leaf models). `CatCTRPool` v3 k-way RSFC hashes, `ObliquePool` v2 RankGauss knots, and `FeaturePool` row-stats/SVD blocks fail loudly in `export_onnx` / `export_pmml`; `export_treelite_json` records full metadata in `falcata_preprocessing`. Pass `raw_score=True` when exporting objectives whose post-transform is not natively supported by the target format.

---

## 27. Coherent Signed Hurdle Probabilities (`reconcile_hurdle`)

A signed hurdle model predicts a target with many exact zeros as $P(y>0)\,E[y \mid y>0] - P(y<0)\,E[-y \mid y<0]$. When the two probabilities come from separate binary models, each can be reasonable on its own while their sum exceeds one, which implies a negative $P(y=0)$. `flc.reconcile_hurdle` (`FLC_HurdleReconcile` in the C API) works on the predictions of any two binary and two magnitude models:

1. **Pool over seeds.** It averages the probabilities and the probability-weighted magnitudes over the seeds, then divides to get the conditional magnitudes $a$ (positive) and $b$ (negative). A seed that gives a sign little probability therefore has little say in that sign's magnitude.
2. **Apply one policy to each pooled row** with excess $e = p_+ + p_- - 1 > 0$. Rows without excess are never changed.

| `policy` | Effect on rows with excess | Signed mean |
| --- | --- | --- |
| `"report"` (default) | none; the returned zero mass is $-e$ | unchanged |
| `"mean_preserving"` | $p_+$ loses $e\,b/(a+b)$, $p_-$ loses $e\,a/(a+b)$ (half each if $a=b=0$) | unchanged |
| `"proportional"` | both are divided by $p_+ + p_-$ | changes |

With $p_+ = 0.8$, $p_- = 0.6$, $a = 2$, $b = 1$ the prediction is 1. `"mean_preserving"` gives probabilities 2/3 and 1/3 and keeps it; `"proportional"` moves it to 0.714.

```python
import numpy as np
import falcata as flc

def head(objective, X_head, y_head):
    models = [flc.train({"objective": objective, "bagging_fraction": 0.8, "bagging_freq": 1, "seed": s},
                        flc.Dataset(X_head, y_head), num_boost_round=200) for s in range(5)]
    return np.column_stack([m.predict(X_test) for m in models])  # (n_rows, n_seeds)

pos, neg = y > 0, y < 0
result = flc.reconcile_hurdle(
    head("binary", X, pos.astype(float)),
    head("binary", X, neg.astype(float)),
    np.maximum(head("regression", X[pos], y[pos]), 0),   # magnitudes must be non-negative
    np.maximum(head("regression", X[neg], -y[neg]), 0),
    policy="mean_preserving",
)
result.masses        # (n_rows, 3): P(negative), P(zero), P(positive)
result.cond_means    # (n_rows, 2): pooled magnitude given negative, given positive
result.signed_mean   # (n_rows,)
result.excess_count, result.max_excess  # measured before the correction
```

- **What it does not do:** only the signed mean is preserved. The event probabilities and the unsigned moments change, and a corrected row always gets $P(y=0) = 0$. A corrected distribution is coherent, not necessarily more accurate; a joint `objective="multiclass"` model is coherent by construction and worth comparing.

  Measured with five seeds on held-out groups (`benchmarks/bench_hurdle_reconcile.py`; CUDA training; Brier and $R^2$ differences against the independent heads, with 95% intervals from a bootstrap over days or eras):

  | Data | Method | Brier (3 classes) | Difference | $R^2$ | Difference |
  | --- | --- | --- | --- | --- | --- |
  | Airline arrival delay, 4.3% zeros, 719,151 test rows; 10.7% of rows have excess (mean 0.015, max 0.145) | independent heads | 0.50100 | | 0.08111 | |
  | | mean preserving | 0.50080 | -0.00021 [-0.00022, -0.00019] | 0.08111 | 0 |
  | | proportional | 0.50080 | -0.00021 [-0.00022, -0.00020] | 0.08108 | -0.00003 [-0.00008, +0.00001] |
  | | joint three-class | 0.50061 | -0.00039 [-0.00051, -0.00028] | 0.08042 | -0.00069 [-0.00090, -0.00047] |
  | Numerai target, 50% zeros, 269,289 test rows; 2 rows have excess | independent heads | 0.55189 | | 0.00011 | |
  | | mean preserving, proportional | 0.55189 | below 1e-7 | 0.00011 | 0, below 1e-7 |
  | | joint three-class | 0.55135 | -0.00054 [-0.00062, -0.00047] | -0.00016 | -0.00027 [-0.00042, -0.00012] |

  So the correction gives coherent probabilities and a slightly better Brier score where excess is common, and makes no practical difference where zeros are frequent. The mean-preserving policy never changes the regression score. The joint classifier has the best Brier score on both sets and the lower $R^2$ on both.
- **Validation** is a separate first step. A value that is not finite, a probability outside $[0, 1]$ or a negative magnitude raises an error that counts each kind; nothing is clipped or reconciled.
- **Devices:** host arrays are processed on the CPU, on every build including Metal ones. CuPy arrays and PyTorch CUDA tensors are processed on their GPU and the row outputs stay there; the results have the same bits as on the CPU. There is no Metal kernel, and PyTorch MPS tensors are refused.

---

## 28. Comparing Two Sets of Predictions (`paired_group_bootstrap`)

`flc.paired_group_bootstrap(y, pred_a, pred_b, groups)` (`FLC_PairedGroupBootstrap`) estimates how certain the difference between two models' scores is when rows are not independent, for example several rows per user, device or trajectory. It takes plain arrays, so it works on Falcata out-of-fold predictions and on saved predictions of any other model.

```python
import falcata as flc

r = flc.paired_group_bootstrap(
    y, oof_a, oof_b, groups=user_id, sample_weight=w, metric="pearson", num_replicates=2000
)
print(f"B - A = {r.difference:+.5f}, SE {r.standard_error:.5f}, {r.confidence_level:.0%} [{r.lower:+.5f}, {r.upper:+.5f}]")
```

- **What a replicate is**: as many groups as the data has, drawn with replacement. Both predictions are scored on the same draw, so what they have in common cancels. `groups=None` resamples single rows.
- **Metrics**: `"rmse"` (lower is better, so a better B gives a negative difference) and `"pearson"`, the weighted correlation over all rows pooled (higher is better). The interval is the percentile interval, the standard error the standard deviation over the replicates.
- **Cost**: rows are reduced once to a few sums per group on the CPU. Memory grows with rows and groups, not with replicates times rows. The replicates run on CUDA (`device="cuda"`), Apple Silicon Metal (`device="metal"`), or the CPU (`device="auto"` picks CUDA if available, Metal on Apple Silicon when `num_groups * num_replicates >= 50,000,000`, and CPU otherwise). A seed draws the same groups on all devices and with any number of threads; CPU results do not depend on the number of threads, and CUDA/Metal scores can differ from them in the last digits (Metal uses compensated double-double arithmetic with exact FP64 fallback for numerically ambiguous or recentered replicates).
- **Weights of zero**: such rows contribute nothing and may hold NaN. A group with only such rows can still be drawn (`num_zero_weight_groups`). Remove its rows to leave it out.
- **Degenerate replicates**: a replicate without any weight, or for Pearson with a constant label or prediction, has no score. It is left out for both predictions, logged, and counted in `num_excluded_zero_weight`, `num_excluded_constant_label` or `num_excluded_constant_prediction`. The call fails when a score is undefined on the data itself.

**What it does not tell you**: the groups must be independent of each other, and the result is conditional on the two given sets of predictions. It covers neither refitting nor a change of distribution, and it is no correction for picking the winner out of many candidates after looking at the results.

---

## 29. Ordinal Regression on Cumulative Indicators (`objective="ordinal_cdf"`)

For zero-inflated, heavy-tailed or censored targets (many exact zeros, spikes at a cap), `ordinal_cdf` replaces the squared error by one bounded binary log loss per label threshold. For each threshold $t_k$ in `ordinal_thresholds` the model learns a tail probability: $P(y \ge t_k)$ for $t_k > 0$ and $P(y \le t_k)$ for $t_k \le 0$. It is the one-model form of training a `binary` booster per threshold on `y >= t` / `y <= t`; labels stay the plain 1-D target.

- **Thresholds**: pass `ordinal_thresholds` (strictly ascending, at least 2), or let the training labels choose at most `ordinal_num_thresholds` (default 16). `ordinal_threshold_method="tick"` puts one threshold midway between every two adjacent distinct labels, `"quantile"` takes equal steps of label weight on each side of zero (a label heavier than a step counts as one), and `"auto"` (default) uses ticks when they fit. The model stores them, and `num_class` follows from them. Distributed training needs explicit thresholds.
- **Predictions**: `booster.predict(X)` returns `(n, K)` tail probabilities, made consistent: the two next to zero are scaled to add up to at most 1, and each side is monotone from zero outwards. `raw_score=True` skips that. `booster.predict_ordinal_mean(X)` returns the expected value `(n,)`, and `FalcataRegressor.predict` returns it directly. From C, use `FLC_BoosterOrdinalExpectedValue`.
- **Expected value**: the thresholds cut the label axis into $K + 1$ bins, and $E[y] = \sum_b P(\text{bin } b)\, m_b$ with $m_b$ the weighted mean training label of the bin. In tail probabilities, each $P$ counts with the distance between the means of the two bins its threshold separates. So thresholds may be unevenly spaced, and labels beyond the last threshold count with their own mean. `booster.ordinal_info()` returns the thresholds and these widths. `refit` and `refit_many` keep the thresholds and update each mean like the leaf values, to `decay_rate` times the old mean plus `1 - decay_rate` times the mean of the new labels; continued training takes the means of the new labels. A bin without new labels keeps its old mean.
- **Metrics**: `ordinal_cdf` (default; mean binary log loss over the thresholds) and `ordinal_rmse` (RMSE of the expected value), on CPU and CUDA.
- **Tree modes**: `tree_mode="scalar"` grows one tree per threshold and round, `"vector_leaf"` one shared tree. On CPU and CUDA.
- **Not supported**: `sigmoid` other than 1, `monotone_constraints`, `row_mult`, the batched CUDA `Ensemble` and `cv(batched=True)` trainers, the ONNX, Treelite and PMML exporters without `raw_score=True`, and the compressors that only take single-output models. These raise an error. `export_fpga` exports raw scores, as for every objective.

```python
import falcata as flc

booster = flc.train(
    {"objective": "ordinal_cdf", "metric": ["ordinal_cdf", "ordinal_rmse"], "learning_rate": 0.05},
    flc.Dataset(X_train, label=y_train),
    num_boost_round=300,
)
tail_probabilities = booster.predict(X_test)      # (n, K)
expected = booster.predict_ordinal_mean(X_test)   # (n,)
```
