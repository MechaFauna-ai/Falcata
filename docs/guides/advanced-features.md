# Random Forests, Vector Leaves & Linear Trees

Beyond standard scalar GBDT, Falcata ships GPU-native engines for **Random Forests**, **multi-target vector-leaf trees**, **piecewise-linear trees** (with INT8 Tensor Core Gram matrices), and **sparse oblique feature projections**.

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

### Multiclass Random Forests (`class_share`, Falcata 1.3.0+)

Starting in Falcata 1.3.0, multiclass Random Forests (`boosting="rf"`, `objective="multiclass"`) use **unit hessians** so every leaf stores the smoothed empirical class share of its rows instead of `1 / (p_k (1 - p_k))`-scaled softmax Newton steps (which previously let rare classes outweigh common ones by >100×). Predictions are clipped at `0` and normalized to sum to `1` on the GPU.

- Saved models record `class_share` in their objective line.
- Models saved by Falcata 1.2.0 or earlier continue to load and predict with their original softmax semantics, though continuing training or merging across modes is rejected.

---

## Multi-Target Regression & Vector-Leaf Trees

Falcata supports two multi-target regression modes via `objective="multi_regression"` and `num_class=T`. Pass labels to `Dataset(X, label=Y)` either as a **2-D array of shape `(n_rows, T)`** (transposed internally by `Dataset.set_label`) or as a **1-D array flattened in target-major order** (`Y.ravel(order="F")`, where target `t`, row `i` sits at `t * n_rows + i`). Do **not** pass a row-major flattened 1-D array (`Y.ravel(order="C")`), as 1-D arrays are forwarded unchanged and would associate targets with the wrong rows.

| Mode | Configuration | Tree Structure | Best For |
| --- | --- | --- | --- |
| **Round-robin scalar** | `objective="multi_regression"`, `num_class=T`, `tree_mode="scalar"` *(default)* | `T` independent trees per iteration (one per target). | Independent targets; strict stock-LightGBM text format compatibility. |
| **Shared vector-leaf** | `objective="multi_regression"`, `num_class=T`, `tree_mode="vector_leaf"` | **One** shared-structure tree per iteration; every leaf holds a `T`-element output vector, and split gain is the sum of per-target gains. | Correlated multi-horizon / multi-task targets (e.g., Numerai auxiliary targets) — acts as structural regularization and trains several times faster per target. |

### Vector-Leaf Example

```python
import falcata as flc
import numpy as np

X = np.random.randn(100_000, 100).astype(np.float32)
Y = np.random.randn(100_000, 4).astype(np.float32)  # 4 correlated regression targets

dtrain = flc.Dataset(X, label=Y)
params = {
    "objective": "multi_regression",
    "metric": "multi_rmse",
    "num_class": 4,
    "tree_mode": "vector_leaf",
    "num_leaves": 63,
    "max_depth": 6,
    "learning_rate": 0.05,
    "quant_mode": "fixedpoint",
}
booster = flc.train(params, dtrain, num_boost_round=300)

# Shape: (n_rows, 4)
preds = booster.predict(X[:1_000], device="cuda")
```

### Vector-Leaf Capabilities & Limits

- **Supported**: CUDA single-GPU training, L2 loss (`multi_regression`), up to **`T <= 16` targets**, numerical features (and categorical features when `quant_mode="none"`), plain per-row bagging (`bagging_fraction`), quantized (`fixedpoint` / `stochastic`, numerical features) and non-quantized training, both exact depth-limited and selective grow-then-prune hybrid level flows, and native GPU/CPU prediction.
- **Shared-hessian optimization**: Because squared-error hessians are target-independent, gradient planes `1 .. T-1` construct **gradients only**, cutting histogram traffic from `2T` to `T + 1` per row.
- **Current constraints**: `cuda_precision="fp64"` only, `max_bin <= 256`, `boost_from_average` is forced off, single GPU only, and no GOSS, query/balanced bagging, `linear_tree`, L1, `path_smooth`, `max_delta_step`, `extra_trees`, monotone/interaction constraints, forced splits, `cat_random_search`, or CEGB.
- **Model format note**: Vector-leaf text models add `leaf_value_dim=T` to each tree and store `num_leaves * T` leaf values. Both Falcata text and `.falb` support vector-leaf models seamlessly, but **stock LightGBM cannot load vector-leaf models**. See [Model Formats & Compatibility](formats-and-compatibility.md).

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
  - Works with `cpu` and `cuda` (`tree_learner="serial"` only).
  - `regression_l1` and `zero_as_missing=True` are not supported with `linear_tree=True` (fatal error).
  - Encode missing values as `np.nan` (never `0`), and consider standardizing features so linear coefficients are well-conditioned.
  - Significantly increases memory usage compared to constant-leaf trees.
  - `monotone_constraints` are enforced on tree splits, not on leaf linear coefficients.
  - **Serialization**: `.falb` binary serialization does not support linear trees — save linear-tree models in LightGBM text format (`format="txt"`). Python `pickle` automatically falls back to text for linear-tree models.

---

## Sparse Oblique Projections (`ObliquePool`)

Axis-aligned decision trees struggle to approximate diagonal linear interactions (`y ≈ f(w1*x1 + w2*x2)`) without deep staircasing. `falcata.ObliquePool` implements dataset-level **Sparse Projection Oblique Randomer** features (Tomita et al., JMLR 2020) that append `K` sparse random linear combinations of robust-scaled numerical features before binning — requiring no changes to the tree format or predictor:

```python
import falcata as flc

pool = flc.ObliquePool(
    num_projections=256,  # number of z-columns appended
    density=3.0,          # average features per projection (geometric, min 2)
    seed=17,
    sample_rows=100_000,  # row sample for median/IQR robust scaling
)

X_train_aug = pool.fit_transform(X_train)  # NumPy, pandas DataFrame, or CuPy array
dtrain = flc.Dataset(X_train_aug, label=y_train)
booster = flc.train(
    {"objective": "regression", "num_leaves": 63, "feature_fraction": 0.5},
    dtrain,
    num_boost_round=300,
)

# Persist the projection sidecar alongside the model
pool.save("model.oblique.json")
booster.save_model("model.falb")

# At inference time:
pool_loaded = flc.ObliquePool.load("model.oblique.json")
preds = booster.predict(pool_loaded.transform(X_test))
```

### `ObliquePool` Numerical & Schema Behavior

- **Fast execution**: Runs via the native C++ `FLC_ObliqueTransform` kernel on NumPy inputs and via a fused CuPy `ElementwiseKernel` when `X` already resides on the GPU (no host copy).
- **Scaling & missing values**: Each feature is centered by its sample median and scaled by its sample IQR (falling back to `1.0` for zero-IQR columns). NaNs are imputed with the feature median *only inside the projection terms* — original feature columns retain their NaNs untouched.
- **Weights**: Continuous uniform in `[-1, 1]` across `density` distinct features on average (minimum 2).
- **pandas DataFrame schema enforcement**: Fitting on a pandas DataFrame records exact typed column labels and order. Subsequent `transform()` calls validate that DataFrame columns match in name, type, and order (pass `check_schema=False` if explicitly transforming raw arrays with a DataFrame-fitted pool). Output columns are named `<original_names> + ["oblique_0", ..., "oblique_{K-1}"]`.
