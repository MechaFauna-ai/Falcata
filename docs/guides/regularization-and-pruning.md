# Pruning, Regularization & Constraints

Falcata exposes the full LightGBM tree-regularization toolkit on both GPU and CPU, plus CUDA-specific optimizations for per-node feature sampling, categorical split finding, and leaf/tree pruning.

---

## Tree Capacity & Leaf Size Controls

| Parameter | Alias | Default | Role |
| --- | --- | --- | --- |
| `num_leaves` | `max_leaves` | `31` | Maximum number of leaves per tree (`2 <= num_leaves <= 131072`). Primary capacity knob for leaf-wise growth. |
| `max_depth` | — | `-1` (unlimited) | Maximum tree depth. Setting `max_depth > 0` with `2^max_depth <= num_leaves + 1` (e.g. `max_depth=7, num_leaves=127`) unlocks Falcata's fastest complete-device-tree CUDA graph path. |
| `min_data_in_leaf` | `min_child_samples` | `20` | Minimum number of rows required in any leaf. |
| `min_sum_hessian_in_leaf` | `min_child_weight` | `1e-3` | Minimum sum of hessians required in any leaf. |
| `max_delta_step` | `max_tree_output`, `max_leaf_output` | `-1.0` (auto) | Limits maximum raw leaf output. Negative values enable **automatic stabilization** for non-quantized `binary`, `multiclass`, `multiclassova`, `fairgbm`, `ordinal_cdf`, and `survival_cox` (GBDT/GOSS/DART) to prevent huge Newton steps when Hessians approach zero (with `tree_mode=vector_leaf`, it limits only refitted leaf outputs, not split search); with `linear_tree=true`, the limit also stabilizes centered intercepts and standardized slope norms (including under quantized histograms and `cross_entropy`). `0.0` disables the constraint (historical unbounded Newton step); positive values cap raw leaf outputs (final step bounded by `learning_rate * max_delta_step`) and apply in vector-leaf split search too. |

---

## Weight Regularization & Path Smoothing

| Parameter | Alias | Default | Formula / Behavior |
| --- | --- | --- | --- |
| `lambda_l1` | `reg_alpha` | `0.0` | L1 penalty on leaf weights (soft-thresholds the leaf gradient sum). |
| `lambda_l2` | `reg_lambda` | `0.0` | L2 penalty added to the denominator of leaf weights and split gains. |
| `path_smooth` | — | `0.0` | Hierarchical shrinkage smoothing each child leaf output toward its parent's smoothed output: `w_smooth = (n * w + path_smooth * w_p) / (n + path_smooth)`. Automatically raises `min_data_in_leaf` to `2` if set smaller. |

---

## Split Pruning: Pre-Pruning vs Bottom-Up Post-Pruning

### Pre-Pruning (`min_gain_to_split`)

`min_gain_to_split` (alias `min_split_gain`, default `0.0`) is a **greedy pre-pruning** threshold evaluated during tree growth:

- Before applying a split, the learner checks whether `gain > min_gain_to_split`.
- If a node's best split falls below the threshold, that node stops splitting immediately — **descendant splits below it are never explored**.
- Because stopped leaves are never expanded, `min_gain_to_split` also speeds up training.

### Bottom-Up Post-Pruning (`post_prune_gamma`)

Unlike pre-pruning, **XGBoost-style bottom-up post-pruning** (`post_prune_gamma` / `min_split_loss`, default `0.0`, shipped in Falcata 1.4.0 on both CPU and CUDA) lets the tree grow first (discovering multi-step interaction splits such as XOR where a shallow split has near-zero immediate gain but unlocks high-gain child splits), and then **recursively collapses leaf-pair subtrees bottom-up at the end of each tree** whenever an internal node's split gain is below the threshold:

- **When it runs**: Automatically inside tree construction (`Train()`), immediately after tree growth finishes and *before* shrinkage, leaf renewal, and score updates — so subsequent boosting iterations train on the exact residuals of the pruned tree.
- **How it differs from `min_gain_to_split`**:
  - `min_gain_to_split` prunes **top-down during growth** (cannot look past weak parent splits).
  - `post_prune_gamma` prunes **bottom-up after growth** (preserves weak parent splits if they lead to strong grandchildren, while collapsing dead branches that never paid off).
- **Scale note**: `post_prune_gamma` is evaluated in Falcata's native `split_gain` units, matching XGBoost's `gamma` / `min_split_loss` **1:1**. With `monotone_constraints`, only `monotone_constraints_method="basic"` is supported.

---

## Feature & Row Sampling

### Feature Sampling

| Parameter | Alias | Default | Behavior |
| --- | --- | --- | --- |
| `feature_fraction` | `colsample_bytree` | `1.0` | Fraction of features sampled **once per tree**. On CUDA, activates Falcata's compact column views (`compact_quant`) and code-word packing — strongly accelerating wide datasets. |
| `feature_fraction_bylevel` | `colsample_bylevel` | `1.0` | Fraction of the tree's features sampled **once per tree depth**, shared by all nodes at that depth. |
| `feature_fraction_bynode` | `colsample_bynode` | `1.0` | Fraction of the level's features sampled **independently at each node** (effective fraction is `feature_fraction * feature_fraction_bylevel * feature_fraction_bynode`). |
| `feature_fraction_seed` | — | `2` | Seed controlling feature subsampling. |

The three samples nest, as in XGBoost: the tree's sample contains each level's sample, which contains the samples of that level's nodes. With 64 features and `0.5` for all three, a tree has 32 features, each depth 16 of them, and each node 8 of those 16.

In leaf-wise growth a level is a depth: nodes at the same depth search the same level sample however far apart they are grown. An oblivious tree has one split per level, so its nodes share the node sample as well.

`feature_fraction_bylevel` and `feature_fraction_bynode` regularize; only `feature_fraction` makes training faster, because histograms are still built for all of the tree's features.

With `feature_fraction_bylevel < 1`, a level's sample depends only on `feature_fraction_seed`, the tree's index and the depth, and a node's sample only on its path from the root as well. CPU, CUDA, and Metal then search the same features at every node, in every growth mode, whatever `cuda_plan` says. Set the option from the start: training continued from `init_model` counts its trees from zero again, so it repeats the draws, as `feature_fraction` does. Multi-target `tree_mode="vector_leaf"`, `split_select_weights`, `always_split_variables`, `feature_groups` and `feature_group_weights` do not support it and raise an error.

!!! note "Keyed `feature_fraction_bynode` RNG on CUDA"
    On `device_type="cuda"` (without `interaction_constraints`), Falcata draws each node's feature mask from an independent counter-based RNG keyed by `(feature_fraction_seed, tree_index, node_path)` (`level_bynode_masks` / `device_bynode_masks`). This allows `feature_fraction_bynode < 1.0` to stay inside level-batched and complete-device-tree CUDA graphs (5–40× faster than the legacy per-split loop). The masks have the exact same sample size, but differ in draw sequence from the CPU shared-stream RNG; set `cuda_plan="auto,level_bynode_masks:off"` if you specifically need legacy shared-stream draws.

### Row Sampling (Bagging & GOSS)

| Parameter | Alias | Default | Behavior |
| --- | --- | --- | --- |
| `bagging_fraction` | `subsample` | `1.0` | Fraction of rows sampled without replacement. Requires `bagging_freq > 0` to take effect. |
| `bagging_freq` | `subsample_freq` | `0` | Perform bagging every `k` iterations (`0` disables bagging). Required to be non-zero for `boosting="rf"`. |
| `bagging_seed` | — | `3` | Seed for row bagging. On CUDA, bagging uses a single-pass Philox4x32-10 ballot scan (`bagging_fused_scan`). |
| `bagging_by_query` | — | `false` | Sample entire query groups together rather than individual rows (for ranking tasks). |
| `data_sample_strategy` | — | `"bagging"` | `"bagging"`, `"goss"` (Gradient-based One-Side Sampling with `top_rate`/`other_rate`), or `"mvs"` (GPU/CPU Minimal Variance Sampling, see below). |

### Early Stopping on Out-of-Bag Rows

`oob_early_stopping_window=N` ends training without a validation set, much like
[GRNBoost2](https://github.com/aertslab/arboreto): after each tree, Falcata measures how much the tree improved the
training loss on the rows bagging left out of it, and stops when the mean improvement of the last `N` trees is no
longer positive. The loss before and after a tree is measured on the same rows, so a change of bag does not look like
an improvement.

```python
params = {
    "objective": "multi_regression",
    "num_class": Y.shape[1],
    "learning_rate": 0.01,
    "bagging_freq": 1,
    "bagging_fraction": 0.9,
    "oob_early_stopping_window": 25,
}
booster = flc.train(params, flc.Dataset(X, Y), num_boost_round=5000)
booster.oob_stop_iterations()  # per target: the iteration it stopped at, 0 if it never did
```

- `multi_regression` and `multi_label` stop each target on its own. A stopped target gets one-leaf trees with value 0
  from there on, so the model keeps one tree per target and iteration and every reader accepts it; growing them costs
  no training time. Training ends when every target has stopped.
- The trees of the last window stay in the model, as in GRNBoost2.
- A window whose mean improvement is exactly 0 stops too, for example when no split is left. GRNBoost2 and
  `FLC_ManyTargetImportance` stop only below 0.
- An iteration in which no target that still trains can split is not added to the model, but counts as an improvement
  of 0. `oob_stop_iterations()` counts iterations of the model, so it can be smaller than the window.
- It can be combined with a validation set and `early_stopping_round`; whichever fires first ends the training.
- With `pos_bagging_fraction` / `neg_bagging_fraction`, the left-out rows of each class are weighted back to the class
  mix the trees are grown on.
- Training on from a saved model (`init_model`) starts the rule anew.
- [Parameters](../reference/parameters.md#oob_early_stopping_window) lists the supported objectives and the refused combinations.

---

## Categorical Features

Falcata supports native optimal multi-way categorical partitioning (Fisher's exact ordering by `Σ g_i / (Σ h_i + cat_smooth)`) on both GPU and CPU without one-hot encoding:

- **Specifying categoricals**:
  - Pass `categorical_feature=[col_idx_or_name, ...]` to `flc.Dataset(...)` or `estimator.fit(...)`.
  - Or pass a pandas DataFrame with `category` dtype columns (`categorical_feature="auto"` detects them automatically).
- **Regularization knobs**:
  - `cat_smooth` (default `10.0`): Smoothing added to category denominators to reduce noise on low-frequency categories.
  - `cat_l2` (default `10.0`): L2 regularization applied specifically to categorical splits.
  - `min_data_per_group` (default `100`): Minimum rows per categorical group.
  - `max_cat_threshold` (default `32`): Maximum split points considered when partitioning sorted categories.
  - `max_cat_to_onehot` (default `4`): Categories with cardinality `<=` this value use one-vs-rest splits.
  - `cat_random_search` (default `0`): When `> 0`, evaluates `cat_random_search` random category subsets (each drawing a uniform subset size in `[1, min(max_cat_threshold, (num_candidate_cats + 1) / 2)]` without replacement) instead of the exact sorted search — acting as a strong TF-DF-style regularizer on high-cardinality categorical features. Supported on CPU and CUDA (in 1.4.0, CUDA runs `cat_random_search` via stateless Philox RNG inside level-batched and complete `device_tree` flows).
- **CUDA performance**: Mixed numerical + categorical datasets run numerical features on the warp split finder and categorical features in a compact block launch (`warp_find_mixed_cat`), using ordered integer category sorting and certified FP32 gain-bound pruning.

---

## Missing-Value Handling (`missing_value_policy`)

By default (`missing_value_policy="default_direction"`), Falcata learns the gradient-optimal direction (left or right) for missing values at every split. Inspired by TF-DF, Falcata 1.4.0 adds local imputation policies natively on CPU and CUDA for datasets with missingness shift or high missing-value rates:

| `missing_value_policy` | Behavior |
| --- | --- |
| `"default_direction"` *(default)* | Evaluates routing missing values left vs. right and picks the gradient-optimal direction at each split. |
| `"local_imputation"` | Routes missing values according to the node's Hessian-weighted observed mean bin (deterministic, robust when missingness patterns shift at test time; equals row frequency for unweighted L2). |
| `"random_local_imputation"` | Samples a routing bin from the node's Hessian-weighted observed bin distribution (controlled by `missing_imputation_seed`, default `29`), adding diversity across trees and ensembles. |

!!! note "Supported tree modes for local imputation"
    `missing_value_policy="local_imputation"` and `"random_local_imputation"` require `tree_growth="leaf_wise"` and `split_axis="axis_aligned"`. Combining them with `tree_growth="oblivious"` or `split_axis="sparse_oblique"` raises `FalcataError`. Multi-target vector leaves (`tree_mode="vector_leaf"`) support them on the CPU and CUDA.

---

## Monotone & Interaction Constraints

### Monotone Constraints

Enforce monotonic relationships between specific features and model predictions using `monotone_constraints` (`1` = monotonically increasing, `-1` = monotonically decreasing, `0` = unconstrained):

```python
params = {
    "objective": "regression",
    "monotone_constraints": [1, -1, 0, 0],
    "monotone_constraints_method": "basic",  # "basic", "intermediate", or "advanced" (CPU & CUDA)
    "monotone_penalty": 0.0,                 # Supported on both CPU and CUDA (quantized & non-quantized)
}
```

!!! note "CUDA constraint support"
    On `device_type="cuda"`, `monotone_constraints_method` supports `"basic"`, `"intermediate"`, and `"advanced"` (with both quantized and non-quantized gradients, `monotone_penalty`, and `forcedsplits_filename`), and all CEGB options including `cegb_penalty_feature_lazy` are GPU-native on both single- and multi-GPU training. Note that `quant_train_renew_leaf=True` logs a warning and retains quantized leaf values under `"intermediate"`/`"advanced"` or `"basic"` with `post_prune_gamma > 0`.

### Interaction Constraints

Restrict which features may appear together on the same root-to-leaf decision path:

```python
params = {
    "interaction_constraints": [[0, 1], [2, 3, 4]],
}
```

Features `0` and `1` may interact with each other, and `2`, `3`, `4` may interact with each other, but splits from group 1 will never appear in the same branch as splits from group 2.

### Feature Cost, Forced Splits, Feature Neutralization & Nesterov Acceleration

- `feature_contri`: Per-feature split-gain multipliers (default `1.0` per feature).
- `cegb_tradeoff` (alias `penalties_coefficient`), `cegb_penalty_split`, `cegb_penalty_feature_lazy` (alias `per_object_feature_penalties`), `cegb_penalty_feature_coupled` (alias `first_feature_use_penalties`): Cost-Effective Gradient Boosting feature-acquisition penalties — supported on CPU and CUDA (single- and multi-GPU) for both leaf-wise and **oblivious** (`tree_growth="oblivious"`) trees (see [Advanced Features §25](advanced-features.md)).
- `forcedsplits_filename`: Path to a JSON file prescribing fixed top-of-tree splits.
- **In-training Feature-Neutral Boosting** (`feature_neutral_lambda`, `feature_neutral_per_era`, `feature_neutral_max_features`): Projects out linear feature exposure from gradients during training on CPU and CUDA (see [Advanced Features §23](advanced-features.md)).
- **Nesterov-Accelerated Gradient Boosting (AGB)** (`nesterov=True` with adaptive restart): Lookahead momentum boosting on CPU and CUDA (see [Advanced Features §15](advanced-features.md)).

---

## Minimal Variance Sampling (MVS) & Langevin Boosting (SGLB)

### Minimal Variance Sampling (`data_sample_strategy="mvs"`)

GPU-native and CPU-native **Minimal Variance Sampling** (Ibragimov & Gusev, NeurIPS 2019) draws rows with probability proportional to their regularized gradient norm $w_i = \sqrt{\sum_k (g_{k,i}^2 + \lambda h_{k,i}^2)}$, solving the sampling threshold $\mu^*$ deterministically via a log-spaced 1,024-bin histogram and rescaling kept rows in place by $1 / p_i$:

```python
params = {
    "objective": "regression",
    "data_sample_strategy": "mvs",
    "bagging_fraction": 0.5,  # target expected keep fraction (draws every iteration)
    "mvs_reg": -1.0,          # < 0 auto-estimates lambda = max(sum(g^2)/max(sum(h^2), 1e-12), 1e-6)
}
```

- Runs 100% on GPU when `device_type="cuda"` (both single- and multi-GPU) with zero PCIe gradient traffic and deterministic fixed-order reductions.
- Requires non-leaf-renewal objectives (not `regression_l1`, `quantile`, or `mape`).

### Langevin Gradient Noise & Model Shrinkage (`langevin`, `model_shrink_rate`)

Inject calibrated zero-mean Gaussian gradient noise $\mathcal{N}(0, 2 / (\eta T))$ and apply intercept-preserving per-iteration model shrinkage (SGLB-style regularization):

```python
params = {
    "objective": "regression",
    "learning_rate": 0.05,
    "langevin": True,
    "diffusion_temperature": 10000.0,  # larger = less gradient noise
    "model_shrink_rate": 0.01,         # weight decay gamma (0.0 disables)
    "model_shrink_mode": "constant",   # "constant": 1 - lr * gamma; "decreasing": 1 - gamma / iter
}
```

- Zero-weight rows (`weight == 0`) receive zero Langevin noise.
- `model_shrink_rate > 0` preserves the `boost_from_average` intercept, restores exact historical checkpoints on `rollback_one_iter()` and early stopping, and requires `boosting="gbdt"` without external `init_score`, custom objectives, or `init_model`.
- With `model_shrink_rate > 0` or `nesterov=True`, the fold models of `DiverseEnsemble` and `Ensemble` that stopped early have no trees after their best iteration. Each round rescales the earlier trees, so later rounds cannot be cut off with `num_iteration`.

---

## Early Stopping

Use the `falcata.early_stopping` callback during `train()`, `cv()`, or scikit-learn `fit()`:

```python
booster = flc.train(
    params,
    dtrain,
    num_boost_round=5000,
    valid_sets=[dvalid],
    callbacks=[
        flc.early_stopping(
            stopping_rounds=100,
            first_metric_only=False,
            min_delta=0.0,       # minimum improvement required to reset patience
            min_iterations=0,    # do not stop before this iteration
            verbose=True,
        ),
    ],
)
print("Best iteration:", booster.best_iteration)
```

When predicting with a model trained using early stopping, `num_iteration=None` automatically uses `booster.best_iteration` (as long as `start_iteration <= 0`).
