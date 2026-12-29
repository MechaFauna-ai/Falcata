# Many Models, Feature Selection & Bioinformatics

Falcata 1.5 expands beyond single-model tabular training with a native C++/CUDA/Metal toolkit for **fitting hundreds or thousands of small models on one shared binned matrix** (`fit_many`), plus high-level workflows for gene regulatory networks, all-relevant feature selection, interaction discovery, chained-forest imputation, multi-label classification, ultra-wide $p \gg n$ training, sub-byte genotype/packed-bit datasets, and count modeling.

All `fit_many`-backed modules accept `device="auto"` (default), `"cpu"`, `"cuda"`, or `"metal"` (on Apple Silicon Metal builds). Retained `FitManyResult` models and fitted estimators serialize cleanly via `pickle` and `copy.deepcopy` (`FLFM v1` binary serialization).

---

## 1. Batched Many-Model Training (`fit_many` & `many_target_importance`)

When an analysis fits one small tree model per target column against the same feature matrix $X$, re-binning $X$ per model wastes most of the runtime. `falcata.fit_many` bins $X$ once (or reuses an explicit `FitManyBinnedMatrix`) and trains all target models in parallel on CPU, CUDA, or Metal:

```python
import numpy as np
import falcata as flc

rng = np.random.default_rng(0)
X = rng.normal(size=(500, 32)).astype(np.float32)
Y = np.column_stack([X[:, 0], X[:, 1] * X[:, 2], X[:, 3] ** 2]).astype(np.float32)

# Reuse a binned matrix across multiple fit_many calls
binned = flc.FitManyBinnedMatrix(X)
res = flc.fit_many(
    binned,
    Y,
    learner="gbdt",          # "gbdt" | "rf" | "extra_trees"
    n_estimators=100,
    keep_models=True,
    device="auto",           # "auto" | "cpu" | "cuda" | "metal"
)

# Importances have shape (n_targets, n_features)
top_features = res.importances_gain.argmax(axis=1)
preds = res.predict(X)       # shape (500, 3)

res.close()
binned.close()
```

For lightweight importance-only extraction (returning only `(importance, n_trees)` without retaining models, with optional `self_feature` masking when targets are also columns of `X`), use `flc.many_target_importance(X, Y, params={"boosting": "rf", "device_type": "cuda", ...}, self_feature=...)`.

---

## 2. Gene Regulatory Networks (`falcata.grn`)

`falcata.grn` requires `pandas` (`pip install "falcata[pandas]"`) even when passing NumPy arrays, and provides arboreto- and SCENIC+-compatible gene regulatory network inference backed by `fit_many`:

- `grn.grnboost2(expression_data, ...)` — GBDT-based regulator-to-target scoring.
- `grn.genie3(expression_data, ...)` — Random-Forest-based regulator-to-target scoring.
- `grn.diy(expression_data, regressor_type=..., ...)` — custom learner/config wrapper.
- `grn.region_to_gene(region_data, gene_data, ...)` — enhancer/region-to-gene scoring with optional genomic-distance filtering via `region_coords` / `gene_coords` or explicit `region_masks`.

```python
import numpy as np
import falcata as flc

rng = np.random.default_rng(0)
expr = rng.normal(size=(300, 8)).astype(np.float32)
expr[:, 5] = expr[:, 0] + 0.1 * rng.normal(size=300)
names = [f"gene_{i}" for i in range(8)]

edges = flc.grn.grnboost2(
    expr,
    gene_names=names,
    tf_names=["gene_0", "gene_1", "gene_2"],
    n_estimators=100,
    device="auto",
)
# pandas.DataFrame with columns: TF, target, importance
print(edges.head())
```

---

## 3. All-Relevant Feature Selection (`falcata.select`)

`falcata.select` runs shadow-feature and permutation importance tests on CPU, CUDA, or Metal:

- **`select.boruta(X, y, ...)`**: compares each feature against shuffled shadow features across iterations (requires `scipy`). Returns `BorutaResult` with `support_`, `support_weak_`, `ranking_`, and `decision`.
- **`select.altmann(X, y, *, n_permutations=100, ...)`**: empirical permutation p-values by refitting on shuffled labels. Returns `SelectionPValuesResult` (`importance`, `pvalue`, `pvalue_bh`).
- **`select.vita(X, y, *, n_folds=2, ...)`**: cross-validated Vita null distribution estimated from non-positive feature importances. Returns `SelectionPValuesResult`.

```python
import numpy as np
import falcata as flc

rng = np.random.default_rng(42)
X = rng.normal(size=(500, 12)).astype(np.float32)
y = X[:, 0] + 2.0 * X[:, 1] + 0.5 * rng.normal(size=500)

boruta_res = flc.select.boruta(X, y, max_runs=25, n_estimators=100, device="auto")
print("Confirmed:", np.flatnonzero(boruta_res.support_))

vita_res = flc.select.vita(X, y, n_folds=2, n_estimators=100, device="auto")
print("BH-adjusted p-values:", vita_res.pvalue_bh)
```

---

## 4. Iterative Random Forests & Interaction Discovery (`falcata.irf`)

`falcata.irf` implements iterative Random Forests with Random Intersection Trees (RIT) to discover stable higher-order feature interactions:

- `irf.irf(X, y, *, task="binary", ...)` returns an `IRFResult` with `interactions` (list of `InteractionResult`), `feature_importances_`, `predict(X)`, and `to_records()`.
- `irf.IterativeRandomForest` provides a scikit-learn-style estimator interface.
- `irf.export_decision_paths` (returning `DecisionPaths`) and `irf.generalized_rit` expose the individual stages.

```python
import numpy as np
import falcata as flc

rng = np.random.default_rng(0)
X = rng.random((600, 10)).astype(np.float32)
y = ((X[:, 0] > 0.5) & (X[:, 1] > 0.5)).astype(int)

found = flc.irf.irf(X, y, n_iter=3, n_estimators=50, n_bootstrap=5, device="auto")
for inter in found.interactions[:5]:
    print(inter.features, inter.stability)
```

---

## 5. Missing-Value Imputation (`falcata.impute`)

`falcata.impute` provides `missforest` and `MissForestImputer` (matching R's `missForest` / `missRanger`, with optional predictive mean matching via `pmm_k` and multiple imputations via `n_imputations > 1`):

```python
import numpy as np
import falcata as flc

rng = np.random.default_rng(0)
X = rng.normal(size=(400, 6)).astype(np.float32)
X[:, 5] = X[:, 0] + X[:, 1]
X[rng.random(X.shape) < 0.1] = np.nan

res = flc.impute.missforest(X, n_estimators=50, device="auto")
print("OOB NRMSE:", res.oob_nrmse, "Remaining NaNs:", np.isnan(res.X_imputed).sum())

# Reuse the fitted imputer on new rows
X_new_imputed = res.imputer.transform(X[:20])
```

---

## 6. Multi-Label & Multi-Output Models (`falcata.multilabel`)

`falcata.multilabel` offers three multi-output strategies:

- **`MultiOutputFalcataClassifier` / `MultiOutputFalcataRegressor`**: trains one model per output column in a single `fit_many` call.
- **`FalcataClassifierChain` / `FalcataClassifierChainEnsemble`**: conditions each label on preceding labels in chain order (or averages `n_chains` random chains).
- **`VectorLeafMultiLabelClassifier`**: trains a single shared-structure `tree_mode="vector_leaf"` model emitting all labels per leaf. Note that `VectorLeafMultiLabelClassifier(device="auto")` routes to `"metal"` on Apple Silicon and `"cpu"` on non-Metal hosts (pass `device="cuda"` explicitly to train it on CUDA).

```python
import numpy as np
from falcata.multilabel import MultiOutputFalcataClassifier

rng = np.random.default_rng(0)
X = rng.normal(size=(400, 8)).astype(np.float32)
Y = np.column_stack([X[:, 0] > 0, (X[:, 1] + X[:, 2]) > 0]).astype(int)

clf = MultiOutputFalcataClassifier(n_estimators=50, device="auto").fit(X, Y)
preds = clf.predict(X)  # shape (400, 2)
```

---

## 7. Genotype & Sub-Byte Packed-Bit Datasets, and Ultra-Wide $p \gg n$ Training

### Zero-Expansion 1-Bit and 2-Bit Datasets

For binary indicators and biallelic genotype matrices (0/1/2/missing), Falcata reads packed bit matrices directly into 1-bit or 2-bit native columns on CPU, CUDA, and Metal without expanding them to full bytes on the host:

- `flc.read_plink_bed(prefix_or_bed, ...)` — reads PLINK 1 `.bed` (+ `.bim` / `.fam` companion files).
- `flc.read_plink_pgen(prefix_or_pgen, ...)` — reads PLINK 2 `.pgen` (unphased biallelic hardcall modes `0x02`, `0x10`, `0x11`, + `.pvar`/`.bim` and `.psam`/`.fam`).
- `flc.dataset_from_packed_bits(packed, *, n_rows, n_cols, bits_per_value=1, ...)` — ingests `np.packbits` (1-bit) or 4-values-per-byte packed arrays (2-bit).
- `flc.dataset_bit_widths(dataset)` — returns `(bit_widths, host_bin_bytes)` to verify bit-width storage.

```python
import numpy as np
import falcata as flc

rng = np.random.default_rng(0)
bits = rng.integers(0, 2, size=(1000, 16), dtype=np.uint8)
y = bits[:, 0] ^ bits[:, 1]

dtrain = flc.dataset_from_packed_bits(
    np.packbits(bits, axis=1),
    n_rows=1000,
    n_cols=16,
    label=y,
)
bit_widths, host_bytes = flc.dataset_bit_widths(dtrain)
booster = flc.train({"objective": "binary", "verbosity": -1}, dtrain, num_boost_round=20)
```

For general dense float inputs with low-cardinality features, setting `FALCATA_MIN_DENSE_BIN_BITS=1` enables automatic 1-bit/2-bit dense column packing across CPU, CUDA, and Metal.

### Ultra-Wide $p \gg n$ Training & Feature Grouping

For wide matrices with far more features than rows ($p \gg n$, e.g. gene expression or GWAS matrices), Falcata provides an opt-in $O(\text{mtry})$ ultra-wide tree learner on CPU, CUDA (with out-of-core GPU column streaming when columns exceed VRAM), and Apple Silicon Metal (`MetalWideTreeLearner`, tunable via `FALCATA_WIDE_GPU_COL_BUDGET_MB`).

Activate it by setting **`wide_bynode_histograms=True`** together with `feature_fraction_bynode < 0.5` on datasets with at least `1024` features (see [`wide_bynode_histograms`](../reference/parameters.md#wide_bynode_histograms)). It also activates automatically when custom per-node feature controls (`split_select_weights`, `always_split_variables`, or `feature_groups`) are configured:

```python
params = {
    "objective": "binary",
    "device_type": "cuda",          # or "metal" / "cpu"
    "wide_bynode_histograms": True,
    "feature_fraction_bynode": 0.05,  # must be < 0.5 with >= 1024 features
    "max_depth": 6,
    "num_leaves": 63,
}
```

**GPU eligibility constraints (`CUDAWideTreeLearner` / `MetalWideTreeLearner`):**

- Requires **numerical features only** with at most **256 bins** per feature (plus `zero_as_missing=False` on CUDA; Metal wide training supports `zero_as_missing=True`).
- Requires standard scalar leaf-wise trees without `linear_tree`, `tree_growth="oblivious"`, `tree_mode="vector_leaf"`, `split_axis="sparse_oblique"`, monotone constraints, forced splits, `honest=True`, `post_prune_gamma > 0`, `pgbm_leaf_variance`, `era_split_mode`, CEGB penalties, non-default `missing_value_policy`, or L1/Huber/Fair/Quantile/MAPE objectives.
- **Backend-specific exclusions**:
  - **CUDA**: plain `wide_bynode_histograms` runs exclude `use_quantized_grad` and `interaction_constraints`; `nonquant_deterministic` is excluded only in `SCORE_T_USE_DOUBLE` builds (default float builds support deterministic wide histograms).
  - **Metal**: always excludes `interaction_constraints`, quantized training (`quant_mode != "none"`), `rf_breiman_leaves=True`, and `multi_quantile`.
- If `wide_bynode_histograms=True` is set on an ineligible GPU dataset or config (for example, one containing a categorical feature), Falcata falls back to the ordinary GPU learner instead of out-of-core wide streaming. By contrast, requesting custom per-node controls (`split_select_weights`, `always_split_variables`, `feature_groups`) on an ineligible GPU config raises an error.

You can also guide feature sampling and split scoring across modalities or prior knowledge with:

- `split_select_weights` — per-feature sampling probabilities (ranger-style weighted `mtry`)
- `always_split_variables` — feature indices always included in every node's split candidate set
- `feature_groups` — blockForest-style grouped feature sampling across omics modalities (one non-negative group ID per input feature; prefer contiguous 0-based IDs)
- `feature_group_weights` — per-group split-gain multipliers applied when scoring splits (not sampling probabilities); requires `feature_groups` to be set, and `feature_group_weights` itself must have length `max(feature_groups) + 1`

---

## 8. Count Modeling, `gbm_step`, Ranger Parity & `strict_params`

- **Negative Binomial count objective (`objective="negative_binomial"`)**: models overdispersed count targets with size/dispersion parameter `negbin_dispersion` (aliases `negbin_theta`, `negbin_size`, `nb_dispersion`; set `negbin_estimate_dispersion=True` to estimate it via profile MLE during training) and optional `init_score` log-exposure offsets, alongside Poisson, Tweedie, Gamma, and deviance metrics.
- **Stagewise CV tree selection (`falcata.gbm_step`)**: replicates R `dismo::gbm.step`, growing trees in increments of `step_size` under $K$-fold CV and choosing the best iteration (maximizing metrics like `auc` or minimizing losses) plus the `one_se_iteration` 1-SE rule.
- **Ranger parity (`falcata.ranger` & R bindings)**: `falcata.ranger(...)` mirrors R's `ranger` split rules, OOB error, and importance modes on CPU, CUDA, and Metal; the R package also exports `falcata.ranger()`, `falcata.treeInfo()`, `falcata.xgbtrain()`, and `falcata.use_in_scDblFinder()`.
- **Strict parameter validation (`strict_params=True`)**: turns unrecognized parameter names into an error instead of a warning (available in `train`, `cv`, `Dataset`, and estimators).

---

## See Also

- [Python API Reference](../reference/python-api.md#many-small-models-and-bioinformatics) — Full signatures for `fit_many`, `grn`, `select`, `irf`, `impute`, `multilabel`, `gbm_step`, and PLINK readers.
- [Random Forests, Vector Leaves & Linear Trees](advanced-features.md) — `FalcataRandomForest*`, `FalcataExtraTrees*`, `RandomSurvivalForest`, `shap_explanation`, and `ordinal_cdf`.
- [Apple Silicon (Metal) Guide](apple-silicon-metal.md) — Metal coverage for `fit_many`, wide $p \gg n$ streaming, and 1/2-bit packed columns.
