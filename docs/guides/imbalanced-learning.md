# Imbalanced Learning & Unified Row Multiplicities

Falcata provides a cohesive CPU, CUDA, and Apple Silicon Metal toolkit for imbalanced binary classification and zero-copy resampling:

1. **Unified 1-byte-per-row `uint8` sample multiplicities (`row_mult`)** — one shared representation for Random Undersampling (RUS), Random Oversampling (ROS), Tomek Links cleaning, CV fold masking, subsampling, and bootstrap bagging with zero data copying or re-binning.
2. **Exact GPU & CPU Tomek Links (`find_tomek_links`)** — a 2-pass minority-seeded exact 1-NN detector ($O(2 N_{\min} N F)$ instead of $O(N^2 F)$) that directly outputs a `uint8` `row_mult` mask.
3. **Prior-odds probability recalibration (`recalibrate_prior`, `prior_odds_shift`)** — exact Elkan (2001) Bayes log-odds adjustment to recover calibrated probabilities after RUS/ROS.
4. **Native CPU & CUDA Focal Loss, Asymmetric Loss (ASL) & LDAM Positive-Margin Objectives** (`objective="focal"`, `asl_gamma_neg`, `binary_pos_margin`) — exact gradients, convex-safe Hessians, bisection `boost_from_average`, fused-sigmoid CUDA metric, and Platt-aligned `pr_auc_blend` selection for top-tail Average Precision.

---

## Unified `uint8` `row_mult` Sampling Primitive

Every row-level sampling strategy reduces to a single contiguous `uint8` vector `row_mult[0..N-1]` (1 byte per row, fitting comfortably in L2 cache even for million-row datasets):

| Value | Meaning | Typical Producer |
|---|---|---|
| `0` | Excluded row (skipped during histogram construction & split finding; excluded from `boost_from_average` and quantization bounds) | Held-out CV fold, removed Tomek link, RUS dropped majority, OOB bootstrap/subsample |
| `1` | Active row with multiplicity 1× | Normal row, active CV training row, retained minority/majority row |
| `2..255` | Active row replicated $m$ times via exact gradient/hessian scaling — **zero row copying or re-binning** | Zero-copy ROS (`BalancedROS`), bootstrap replications (`Bootstrap`) |

Independent policies compose via saturating multiplication (`compose_row_mult`), where each entry is $\min(255, \prod_k m_k[i])$:

```python
import falcata as flc

# Bin the dataset once
dtrain = flc.Dataset(X_train, label=y_train, params={"device": "cuda"}).construct()

# 1. Clean noisy boundary majority points with exact GPU/CPU Tomek links (1 = keep, 0 = remove)
tomek_keep, num_links, elapsed_ms = flc.find_tomek_links(X_train, y_train, remove="majority")

# 2. Compose Tomek links with mild Random Undersampling (or zero-copy ROS / Bootstrap / FoldMask)
row_mult = flc.build_row_mult(
    y_train,
    rows=flc.BalancedRUS(ratio="auto"),
    base_mask=tomek_keep,
    seed=42,
)

# 3. Train directly on the original Dataset with zero re-binning or row copying
booster = flc.train(
    {"objective": "binary", "device": "cuda", "learning_rate": 0.05, "num_leaves": 63},
    dtrain,
    num_boost_round=300,
    row_mult=row_mult,
)
```

### Supported Row Policies

All policies use Falcata's stateless counter-based Philox4x32-10 RNG (exact CPU/CUDA parity for `Subsample`, `Bootstrap`, `FoldMask`, `BalancedRUS`, deterministic `BalancedROS`, and stochastic `BalancedROS` with target multiplier $\le 21$; larger stochastic ROS multipliers share the same Philox stream using single-precision Box-Muller):

| Policy | Description | Output Range |
|---|---|---|
| `flc.Subsample(fraction=0.8)` | Independent Bernoulli(`fraction`) row subsampling | `{0, 1}` |
| `flc.Bootstrap()` | Poisson(1) bootstrap bagging | `0..255` |
| `flc.FoldMask(fold_ids, holdout_fold)` | Exclude rows where `fold_ids == holdout_fold` | `{0, 1}` |
| `flc.BalancedRUS(ratio=1.0)` | Keep all minority rows (`1`), subsample majority rows to target `n_min / n_maj = ratio`. Pass `ratio="auto"` for mild adaptive balancing (`min(0.5, max(0.05, 5 * minority_rate))`). | `{0, 1}` |
| `flc.BalancedROS(ratio=1.0, stochastic=True)` | Keep all majority rows (`1`), replicate minority rows with integer multiplicities targeting `n_min / n_maj = ratio` (`1 + Poisson(M - 1)` when `stochastic=True`, or floor/ceil when `stochastic=False`). `ratio="auto"` uses the same mild adaptive target as `BalancedRUS`. | `1..255` |

### Row policies with CV folds

`flc.Ensemble` composes a row policy with CV `fold_ids` natively. Give every member the same policy with `Bags(rows=...)`, or one per member with `member_rows=[...]`:

```python
fold_ids = np.random.default_rng(0).integers(0, 5, size=len(y), dtype=np.uint8)
ens = flc.Ensemble(params, members=flc.Bags(k=5, rows=flc.BalancedRUS(ratio="auto")), num_boost_round=300)
ens.fit(X, y, fold_ids=fold_ids, early_stopping_rounds=30, return_oof=True)
# member f trains on RUS-resampled rows outside fold f and is validated on all of fold f
```

In the C API, a member with `member_fold_ids[k] >= 0` is a CV member whatever its `member_row_policies[k]`. A RUS/ROS `member_row_params[k] <= 0` selects the auto ratio, and `FLC_BuildRowMult` accepts the same convention.

You can also set or clear multiplicities dynamically on an existing `Booster`:

```python
booster.set_row_mult(row_mult)   # activate or replace uint8 row_mult
booster.set_row_mult(None)       # clear and restore all rows
```

!!! note "Zero Leakage, Scope & Composing with Per-Iteration Bagging"
    - Excluded rows (`row_mult[i] == 0`) are omitted from `boost_from_average` and replaced with active-row fill values prior to quantized gradient min/max reduction, so held-out or dropped rows never leak into initial scores or quantization scales.
    - When `bagging_fraction < 1.0` and `bagging_freq > 0` are also configured alongside `row_mult`, Falcata composes the static `row_mult` with each iteration's bagging draw on the fly (`effective_mult[i] = bag_keep[i] ? row_mult[i] : 0`).
    - `row_mult` is supported on CUDA (single- and multi-GPU), Apple Silicon Metal, and CPU learners with `data_sample_strategy="bagging"`. Objectives that renew leaf outputs from raw residuals (`regression_l1`, `quantile`, `mape`) support `{0, 1}` masks (e.g. CV folds, RUS, Tomek links) and reject multiplicities `> 1`.

---

## Exact GPU & CPU Tomek Links (`find_tomek_links`)

A **Tomek link** is a mutual opposite-class 1-nearest-neighbor pair $(p, q)$ where $p$'s nearest neighbor in the entire dataset is $q$, $q$'s nearest neighbor is $p$, and $y_p \neq y_q$. Removing the majority-class endpoint (`remove="majority"`) cleans overlapping class boundaries without discarding rare positives.

Instead of $O(N^2 F)$ all-pairs search, `find_tomek_links` uses an exact **2-pass minority-seeded algorithm** ($O(2 N_{\min} N F)$):

1. **Pass 1**: Find exact 1-NN across all $N$ rows for the $N_{\min}$ minority rows only.
2. **Pass 2**: Verify exact 1-NN only for the unique majority rows that appeared as a minority row's 1-NN (at most $N_{\min}$ candidates).

On a 1% minority dataset this cuts FLOPs by **~50×–500×** while remaining an exact mutual 1-NN detector on CPU, CUDA, and Apple Silicon Metal (`device="metal"` compiles with `#pragma METAL fp contract(off)` and deterministic lowest-index tie-breaking to match CPU bit-for-bit; on CUDA, near-tied floating-point distances may differ by 1 ULP between CPU sequential summation and GPU tiled FMA summation).

```python
keep_mult, num_links, elapsed_ms = flc.find_tomek_links(
    X_train,
    y_train,
    standardize=True,    # z-score features before Euclidean distance (ignores NaN/Inf)
    remove="majority",   # "majority" (default) or "both"
    device="auto",       # "auto" (CUDA, or Metal for N >= 2,000, else CPU), "cuda", "metal", or "cpu"
)
```

---

## Prior-Odds Probability Recalibration

Undersampling or oversampling shifts the effective training positive rate $\pi_{\text{train}}$ away from the deployment prevalence $\pi_{\text{true}}$. While ranking metrics (ROC-AUC, PR-AUC, TPR@FPR) are invariant to monotone transforms, probability metrics (log-loss, Brier score, expected value thresholds) benefit from exact Bayes prior-odds recalibration (Elkan, 2001):

$$\operatorname{logit}(p_{\text{cal}}) = \operatorname{logit}(p_{\text{raw}}) + \log\!\left(\frac{\pi_{\text{true}} / (1 - \pi_{\text{true}})}{\pi_{\text{train}} / (1 - \pi_{\text{train}})}\right)$$

```python
raw_probs = booster.predict(X_test)

true_prior = float((y_train > 0.5).mean())
train_prior = float(row_mult[y_train > 0.5].sum() / row_mult.sum())

cal_probs = flc.recalibrate_prior(
    raw_probs,
    true_prior=true_prior,
    train_prior=train_prior,
)
```

---

## Native Focal Loss (`objective="focal"`)

On imbalanced binary datasets, standard binary cross-entropy spends most of its gradient budget on easy majority negatives. Focal Loss (Lin et al., 2017) adds a modulating factor $(1 - p_t)^\gamma$ that smoothly down-weights well-classified examples so tree splits focus on hard boundary cases:

$$\mathcal{L}(p_t) = -\alpha_t (1 - p_t)^\gamma \log(p_t), \qquad p_t = y \cdot p + (1 - y)(1 - p)$$

where $p = \sigma(s \cdot z)$ is the sigmoid probability, $\gamma \ge 0$ (`focal_gamma`) controls how strongly easy examples are down-weighted, and $\alpha_t$ (`focal_alpha`, optional) applies class balancing ($\alpha$ for positives, $1 - \alpha$ for negatives).

### Quick Start

```python
import falcata as flc

dtrain = flc.Dataset(X_train, label=y_train)
dvalid = flc.Dataset(X_valid, label=y_valid, reference=dtrain)

params = {
    "objective": "focal",      # alias for binary with focal_gamma=2.0 & metric="binary_focal"
    "focal_gamma": 2.0,        # focusing parameter (>= 0.0; 0.0 reduces to binary logloss)
    "focal_alpha": 0.25,       # optional class balance in (0, 1); omit or <0 to disable
    "metric": ["binary_focal", "average_precision", "auc"],
    "max_depth": 6,
    "num_leaves": 63,
    "learning_rate": 0.05,
}

booster = flc.train(
    params,
    dtrain,
    num_boost_round=500,
    valid_sets=[dvalid],
    callbacks=[flc.early_stopping(50)],
)

# Standard sigmoid probabilities in (0, 1)
probs = booster.predict(X_test)
```

You can combine Focal Loss directly with `row_mult` (for example, Tomek Links cleaning + Focal Loss, or mild `BalancedRUS` + Focal Loss):

```python
tomek_keep, _, _ = flc.find_tomek_links(X_train, y_train)
booster = flc.train(
    {"objective": "focal", "focal_gamma": 1.5, "learning_rate": 0.05},
    dtrain,
    num_boost_round=300,
    row_mult=tomek_keep,
)
```

### Parameters & Aliases

| Parameter / Alias | Default | Behavior |
|---|---|---|
| `objective="focal"` (also `"binary_focal"`, `"focal_loss"`) | — | Resolves to `"binary"`, defaults `focal_gamma=2.0` (if unset), and defaults `metric="binary_focal"` (if unset). |
| `focal_gamma` | `0.0` (or `2.0` with `focal` alias) | Non-negative focusing exponent $\gamma \ge 0$. When `0.0` and `focal_alpha < 0`, Falcata runs the exact unmodified binary logloss kernels with zero overhead. |
| `focal_alpha` | `-1.0` (disabled) | Optional class-balancing factor in `(0, 1)`: positive samples receive weight `focal_alpha`, negative samples receive `1 - focal_alpha`. Cannot be combined with `is_unbalance` or `scale_pos_weight`. |
| `asl_gamma_neg` | `0.0` (disabled) | Asymmetric Loss (ASL) negative-class focusing exponent $\gamma_- \in [0, 50]$. Suppresses easy majority negatives while preserving full unweighted positive gradients when `focal_gamma=0.0`, focusing splits on top-tail hard false positives for PR-AUC (note: standalone `flc.train` probabilities are shifted and should be calibrated if calibrated probabilities are needed). |
| `binary_pos_margin` | `0.0` (disabled) | LDAM positive-class margin shift $\Delta_+ \in [0, 50]$. Evaluates positive samples at $s \cdot z - \Delta_+$, enforcing a larger positive margin while preserving strict convexity when `focal_gamma=0.0` and `asl_gamma_neg=0.0` (standalone probabilities are shifted; `DiverseEnsemble` calibrates them automatically). |
| `metric="binary_focal"` (also `"focal"`, `"focal_loss"`) | — | Native CPU and fused-sigmoid CUDA evaluation metric for Focal Loss. |

### Numerical & Training Details

- **Exact gradients & convex-safe Hessians**: Both CPU and CUDA compute exact analytical first derivatives and exact second derivatives everywhere Focal Loss is convex. In the far misclassified tail ($y_\pm s z \ll 0$) where Focal Loss is mildly concave, the Hessian smoothly floors at the focal-weighted binary cross-entropy curvature $s^2 p_t (1 - p_t)^{\gamma + 1} > 0$, preserving strictly positive split denominators and stable Newton steps without arbitrary clipping.
- **Exact initial score (`boost_from_average=True`)**: Rather than starting from the unweighted log-odds $\log(\bar{p} / (1 - \bar{p}))$, Falcata solves for the exact constant margin minimizing the Focal Loss via dynamically bracketed bisection on both CPU and CUDA (including multi-GPU NCCL; single-GPU/CPU runs with `row_mult` weight the active rows accordingly).
- **Fused CUDA execution**: Quantized CUDA training uses a fused 256-thread chunk kernel (`grad_minmax_fuse`) that computes Focal gradients, Hessians, and per-chunk min/max quantization bounds in a single device pass.
- **Dynamic schedules via `reset_parameter`**: Calling `booster.reset_parameter({"focal_gamma": ...})` or `{"focal_alpha": ...}` rebuilds the active objective and evaluation metrics so you can anneal $\gamma$ during training.
- **LightGBM compatibility**: Focal-trained models use the standard sigmoid output transform and serialize as standard `objective=binary sigmoid:<s_val>` models, so they load cleanly in both `.falb` and stock LightGBM text tooling.

---

## 8-Bit Tail-Aware Binning (`tail_bin_fraction`)

Standard equal-frequency (`max_bin=255`) quantile binning allocates bins uniformly across the bulk of each numerical feature, which can lump extreme positive-class outliers (for example, top-0.5% transaction amounts or anomaly scores) into a single coarse tail bin.

Setting `tail_bin_fraction` (range `[0.0, 0.5]`, default `0.0`) dedicates that fraction of the `max_bin` budget to finer quantization of the extreme lower and upper 2% tails of every numerical feature — split evenly between both tails while keeping total bins `<= max_bin` (so 8-bit GPU bin packing is preserved with zero VRAM or kernel-tier overhead):

```python
dtrain = flc.Dataset(
    X_train,
    label=y_train,
    params={"max_bin": 255, "tail_bin_fraction": 0.2},  # 20% of bins refine extreme 2% tails
)
```

When `DiverseEnsemble` detects an imbalanced binary dataset (`imbalance="auto"` or `imbalance=True`), it automatically sets `tail_bin_fraction=0.2` unless you explicitly override it in `base_params`.

---

## Automatic Imbalanced Ensembles (`DiverseEnsemble(imbalance="auto")`)

You usually don't know in advance whether RUS, ROS, Tomek-link cleaning, Focal Loss or class weights will help on a dataset, or with which kind of tree. `DiverseEnsemble` tries them all in one GPU run and lets the sparse selector decide:

```python
import falcata as flc

ens = flc.DiverseEnsemble(task="binary", preset="standard")  # imbalance="auto", batch_mode="all_at_once" by default
ens.fit(X_train, y_train)
probs = ens.predict(X_test)          # calibrated to the true class prior
labels = ens.predict_classes(X_test) # uses OOF-optimized optimal_threshold_ (F1 by default)

print(ens.imbalance_applied_, ens.minority_rate_, ens.optimal_threshold_)
for row in ens.selected_summary():   # which families/remedies the selector kept
    print(row["name"], row["imbalance"], round(row["weight"], 3))
```

When the minority class makes up less than `imbalance_threshold` (default `0.15`) of the training rows (measured natively, see `flc.imbalance_profile(y)` / `FLC_EnsembleImbalanceProfile`), the standard zoo (GBDT, Extra-Trees GBDT, DART, RF, ERT, optional oblique trees) is extended with `flc.imbalanced_diverse_specs(preset)`: 6/7 (`fast`), 12/15 (`standard`), 15/18 (`automl`), or 17/23 (`max`/`tabarena`, adding stronger ASL/LDAM screening variants, with the higher counts active under PR-AUC selectors) families that pair a tree type with one remedy, including `gbdt_rus`, `gbdt_ros`, `gbdt_focal`, `gbdt_fine_tail`, `rf_rus` (true dynamic per-tree Balanced Random Forest), `ert_rus`, `gbdt_tomek_focal`, `gbdt_is_unbalance`, regularized depth-3/depth-2 families (`gbdt_imb_shallow_reg`, `gbdt_imb_d2_reg`), and top-tail Asymmetric Loss / LDAM positive-margin families (`gbdt_asl_neg2`, `gbdt_ldam`, plus `et_gbdt_asl_neg2` in `automl` and `gbdt_asl_neg3` / `gbdt_asl_neg2_deep` / `gbdt_ldam_m25` / `oblivious_d6_asl_neg2` in `max`/`tabarena`). On datasets where `>= 15%` of active raw columns (at least 2 newly pruned active columns) are constant or ultra-sparse (`>= 95%` missing), `sparse_pruning="auto"` additionally appends family-masked sparse-pruned candidates (`gbdt_sparse_pruned`, `gbdt_imb_sparse_reg`) computed natively via `FLC_EnsembleSparseFeatureMaskEx`. The unified family catalog lives in the C++ core (`FLC_EnsembleDiverseFamiliesAdaptiveEx` / `FLC_EnsembleImbalancedFamilies` / `FLC_EnsembleSparsePrunedFamilies`), so every language binding trains the same families. Pass `imbalance=True` to force it on, or `imbalance=False` to switch it off.

How it stays fast and correct:

- **One single GPU pass (`batch_mode="all_at_once"` default).** Standard, oblique, RF/ERT/DART, focal, Tomek, RUS/ROS, and `is_unbalance` families train together in a single `FLC_EnsembleTrainCUDAEx3` call on one GPU-resident `Dataset` with per-member early-stopping patience, per-member Tomek gating, native wall-clock `time_limit`, and 16-slot dynamic work-stealing.
- **Resampling only touches training rows & calibrated early stopping.** Each family's row policy is composed with its CV fold mask natively (`FLC_EnsembleTrainCUDAEx3` / `FLC_EnsembleTrainCPUEx2`), with RUS/ROS class counts and `ratio="auto"` taken from the rows outside the held-out fold (`rf_rus` and `ert_rus` draw fresh balanced majority subsets per tree on GPU/CPU). Held-out rows stay unresampled, and shifted families (`RUS`, `ROS`, `is_unbalance`, `scale_pos_weight`) apply their analytical prior-odds offset during held-out validation loss evaluation so early stopping tracks calibrated true-distribution loss rather than stopping prematurely.
- **Cross-fold Tomek exemption with automatic size guard.** `find_tomek_links_cv` (`FLC_FindTomekLinksCV`) runs one GPU/CPU pass and records cross-fold partner fold IDs so held-out-label-driven removals never drop a training majority row (without paying K full 1-NN passes). On very large tables where `n_min * n_rows > tomek_max_pairs` (default `500_000_000`), automatic Tomek cleaning is skipped with a warning so training stays fast.
- **Native C++ selection, calibration, nested CatCTR & time budgets.** Single-launch `FLC_EnsembleSelectAndMerge` performs OpenMP-parallel fold-sliced CV alpha selection (`FLC_SelectEnsembleWeightsCV`) for `nn_logistic` (with intercept absorbing prior-odds offsets), `caruana_pr_auc` (accelerated via exact 6-pass 11-bit LSD radix sort for `N >= 2,048`), or LogLoss-guarded `pr_auc_blend` (with large-N candidate shortlisting for `N >= 100,000`), computes `optimal_threshold_` natively via `FLC_OptimizeBinaryThreshold` (F1, F-beta, Youden-J, or MCC), and merges surviving families into one pruned native `Booster`. On high-cardinality imbalanced categorical tables (`max_card >= 64`), `cat_ctr_nested="auto"` (`FLC_CatCTRFitNestedFold`, adaptive `inner_nfold = min(8, max(2, min_tr_n // 2))`) eliminates outer-fold CTR label leakage while keeping full `to_booster()` / `compress()` alignment, and `time_limit=` enforces a soft wall-clock budget natively. On `preset="max"` / `"tabarena"`, Stage-1 successive halving gives ASL families their own archetype quota (`min_per_archetype=1`) and a higher `350`-round screening cap, and enables CV-gated pure-tree / hybrid L2 residual stacking (`meta_learner="auto"`) alongside the up to 3-config C++/CUDA TabM-mini neural zoo. See [Diverse Ensembles & AutoML](diverse-ensembles-automl.md) for the complete `DiverseEnsemble` guide and matched-240 s imbalanced benchmarks.

You can also put row policies on your own specs:

```python
specs = flc.default_diverse_specs("binary", preset="fast") + [
    flc.ModelSpec(name="gbdt_rus_02", params={"num_leaves": 63}, rows=flc.BalancedRUS(ratio=0.2)),
    flc.ModelSpec(name="gbdt_tomek", params={"num_leaves": 63}, tomek=True),
]
ens = flc.DiverseEnsemble(task="binary", specs=specs).fit(X_train, y_train)
```

!!! note
    For `tomek=True` specs, `FLC_FindTomekLinksCV` runs once over numeric features (z-scored) and exempts any majority row whose Tomek partner belongs to a member's held-out fold, so held-out labels do not delete training rows.

!!! tip "Tuning Imbalanced Pipelines"
    - Start with `objective="focal"` (`focal_gamma=1.0` or `2.0`) or `BalancedRUS(ratio="auto")` when optimizing rank-based metrics such as PR-AUC (`average_precision`) or TPR@5%FPR.
    - Prefer `BalancedRUS` with `ratio="auto"` (or moderate `0.1–0.5`) over extreme 1:1 undersampling on 100:1 datasets so informative majority negatives are not discarded.
    - When calibrated probabilities are needed after `BalancedRUS` or `BalancedROS`, apply `flc.recalibrate_prior` using the original and effective training priors.
    - To train K diverse balanced members simultaneously on one shared GPU `Dataset`, see [Batched GPU Ensembles & All-Folds-at-Once CV](batched-ensembles.md).
