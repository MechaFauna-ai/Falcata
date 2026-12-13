# Diverse-Tree GPU Ensembling & Sparse Non-Negative Selection for Tabular AutoML

> **Dated benchmark & engineering report, 13 December 2026**
> **Reproducible benchmark script:** `benchmarks/diverse_ensemble_automl.py`
> **Raw benchmark records (all 10 datasets + batch-mode comparison + 107k-tree showcase):** [`docs/2026-12-13_diverse-tree-ensemble-automl-results.json`](2026-12-13_diverse-tree-ensemble-automl-results.json)

## Executive Summary

Falcata recently ported several high-value tree variants from TensorFlow Decision Forests (TFDF) — including GPU `extra_trees`, `path_smoothing`, `post_prune_gamma`, `cat_random_search`, GPU `dart`, and CUDA-accelerated `ObliquePool` sparse oblique projections — alongside its single-GPU batched `CUDAEnsembleTrainer`. This work integrates **Random Forests (`rf`)**, **Extremely Randomized Forests (`rf + extra_trees`)**, **GPU DART**, **Extra-Trees GBDT**, **Categorical Random Search**, **Path-Smoothed / Post-Pruned GBDT**, and **Oblique Trees** into one unified ensembling + native C++ selection pipeline (`DiverseEnsemble`), where a sparse selector (Non-Negative Ridge, Non-Negative Logistic, or Caruana Greedy) picks the winning subset on out-of-fold (OOF) predictions and compiles only the surviving non-zero-weight trees directly into a pruned native `Booster`.

Across **10 real OpenML AutoML tabular benchmarks** (6 binary classification + 4 regression, spanning `20k` to `539k` rows and `0` to `9` categorical columns) on a single **NVIDIA RTX 5090**:

- **Scale & Speed:** Trains **39k–53.5k diverse trees** (23–25 distinct tree families × 5-fold CV = 115–125 models) in **48.5–79.5 seconds** on 8/10 datasets (up to **1,151 trees/sec** on 539k-row `airlines` at `4.2 GB` VRAM), and **107,000 diverse trees** (25 families × 10 folds = 250 models) on `airlines` in **100.65 s total wall** (`94.02 s` training, **1,138 trees/sec**, `6.4 GB` VRAM).
- **Accuracy:** Sparse non-negative selection (`nn_logistic` for binary, `nn_ridge` for regression) **beats a single tuned-early-stopped GPU GBDT baseline on 10/10 datasets** — and beats the dataset-specific **best individual 5-fold family on 9/10 datasets** (trailing `gbdt_cat_rand` by `0.00008` on `adult`, where `nn_ridge` beats it at `0.27479`) — while **naive uniform averaging (`mean`) underperforms even a single default GBDT on 8/10 datasets** on the primary loss metric (`logloss` / `RMSE`).
- **Tree Pruning & Inference Speedup:** Sparse selection prunes **55.7%–87.2%** of trained trees (mean **76.5% pruned**), shrinking the compiled `Booster` and speeding up test inference by **1.8×–7.8×** relative to keeping all families (e.g., `airlines` 107k-tree run: `106,984 → 14,997` trees, test inference `315.0 ms → 56.1 ms` on `107,877` rows = **1.92M rows/sec**).
- **Ported TFDF & Oblique Variants Drive the Gains:** On **7/10 datasets**, the single strongest individual family was a ported variant (`oblique_et_gbdt`, `oblique_gbdt_deep`, `oblique_gbdt`, `et_gbdt_deep`, `gbdt_path_smooth_pruned`, `gbdt_cat_rand`) rather than vanilla GBDT. In the final sparse ensembles, `ObliquePool` variants were selected on **9/10 datasets**, `extra_trees` GBDT on **6/10**, `path_smoothing + post_prune_gamma` on **6/10**, and `cat_random_search` on **4/5 categorical datasets (80%)**.
- **Bugs Caught & Fixed During Experimentation:** Stress-testing heterogeneous zoos uncovered and resolved **two real CUDA concurrency/caching bugs** (multi-stream categorical bitset & `StartTrainAsync` sync-fallback race; stale pointer-keyed `forest_count_hist` cache across overwritten RF/ERT slot buffers) and replaced first-order SPG with **2nd-order Projected Newton** in `FLC_FitNonNegativeLogistic` (**14×–47× faster**).

---

## 1. Architecture & What Was Built

All performance-critical computation lives in C++/CUDA behind the C ABI, with Python acting as a thin orchestration layer:

1. **Native RF & ERT in `CUDAEnsembleTrainer`** (`src/treelearner/cuda/cuda_ensemble_trainer.{hpp,cpp,cu}`):
   - Supports `boosting="rf"` (and `boosting="rf" + extra_trees=True` for ERT) concurrently with `gbdt` and `dart` on a single shared GPU `Dataset`.
   - Constant-score gradient kernel mode (`const_score = m.init_score` when `scores == nullptr`, zero extra VRAM), per-tree `AddBiasOnStream(m.init_score)` before scoring, running-average `cuda_scores` update via `EnsembleLaunchScaleDouble` for exact in-pass OOF and validation metrics, and `model->average_output_ = (config.boosting == "rf")` in `GBDT::BuildFromTrainedTrees`.
2. **Heterogeneous Merge + Zero-Weight Pruning + Intercept Folding** (`src/boosting/gbdt.h`, `src/boosting/gbdt_model_text.cpp`, `include/Falcata/c_api.h`, `src/c_api.cpp`):
   - `FLC_EnsembleMergeBoostersWithIntercept` / `GBDT::BuildMergedEnsemble(..., double intercept)`:
     - Handles mixed `average_output_` (RF/ERT) and additive (GBDT/DART) boosters seamlessly by scaling RF tree leaves by `w / num_trees`.
     - Drops zero-weight members (`weights[k] == 0.0` copies zero trees).
     - Folds a scalar `intercept` (e.g. logistic recalibration bias or regression intercept) into tree 0's leaf values (or emits a 1-leaf constant tree if all weights are zero).
3. **Native C++ Ensemble Selectors behind the C ABI** (`src/boosting/ensemble_selector.hpp`, `src/c_api.cpp`):
   - `FLC_FitNonNegativeRidge`: OpenMP-parallel $M \times M$ Gram matrix + exact cyclic coordinate descent (`!simplex`) or adaptive-restart FISTA with Duchi simplex projection (`simplex`).
   - `FLC_FitNonNegativeLogistic`: 2nd-order **Projected Newton (exact IRLS $D \times D$ Hessian + cyclic CD / Schur-complement FISTA + Armijo line search)** with OpenMP parallelism. Converges to $10^{-10}$ in 6–15 Newton steps even under strongly collinear OOF logits (**14×–47× faster** than first-order Barzilai-Borwein SPG).
   - `FLC_FitCaruanaGreedy`: Caruana et al. (2004) greedy forward selection with replacement supporting MSE, Binary Logloss, and tie-aware negative ROC-AUC.
4. **High-Level `DiverseEnsemble` API** (`python-package/falcata/diverse_ensemble.py`, `python-package/falcata/ensemble.py`):
   - `default_diverse_specs(task, has_categoricals, include_oblique, preset)` with `fast` (7–8 families), `standard` (11–14 families), and `automl` (23–25 families).
   - Stratified/K-fold native `FLC_BuildFoldIds` CV + inner-CV L2 `alpha` grid selection.
   - `select(method=...)` switches selectors instantaneously on cached OOF predictions without retraining and recompiles the pruned `Booster`s.
   - Supports both `batch_mode="by_family"` (lower VRAM, native per-family OOF & early stopping) and `batch_mode="all_at_once"` (packs all compatible families into single `CUDAEnsembleTrainer` calls).

---

## 2. Experimental Setup

- **Hardware:** NVIDIA GeForce RTX 5090 (`32 GiB`, `sm_120`, driver `595.99.02`), Intel Core Ultra 9 285K (24 threads).
- **Software:** Falcata `origin/master` @ `c920a321e` + this branch, CUDA 13.5.37 (`/usr/local/cuda/bin/nvcc`), `-DUSE_WERROR=ON`.
- **Protocol:** Strict 80/20 train/test split (`seed=42`, stratified for binary). Baseline is a single default GPU GBDT (`num_leaves=31, lr=0.05`, 15% internal early-stopping split). `DiverseEnsemble` uses `preset="automl"`, `nfold=5`, `num_boost_round=500`, `early_stopping_rounds=50`, `include_oblique=True` (`oblique_projections=64`), `batch_mode="by_family"`, with selector L2 `alpha` tuned via inner 5-fold CV on OOF predictions. *(Note on early stopping: `early_stopping_mode="per_fold"` picks each fold's `best_iteration` on that fold's held-out rows — standard LightGBM CV practice — which can give early-stopped GBDTs a slight optimistic OOF bias relative to fixed-round RF/ERT/DART; all reported test metrics are evaluated strictly on the untouched 20% holdout split.)*
- **Datasets (10 OpenML benchmarks):**
  - **Binary (6):** `adult` (48.8k × 14, 8 cats), `electricity` (45.3k × 8, 1 cat), `bank-marketing` (45.2k × 16, 9 cats), `higgs` (98.1k × 28, 0 cats), `MiniBooNE` (130.1k × 50, 0 cats), `airlines` (539.4k × 7, 4 cats).
  - **Regression (4):** `california` (20.6k × 8, 0 cats), `diamonds` (53.9k × 9, 3 cats), `house_16H` (22.8k × 16, 0 cats), `superconduct` (21.3k × 79, 0 cats).

---

## 3. End-to-End Scale, Throughput & Memory (10 Datasets + 107k-Tree Showcase)

| Dataset | Task | Rows × Cols (Cats) | Families × Folds | Trees Trained | Wall Time (Train) | Throughput | Peak VRAM | Pruned Trees | Pred Latency (`mean` → Selected) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `adult` | Binary | `48,842 × 14` (8) | `25 × 5` | 42,318 | `133.1 s` (`132.6 s`) | `319 trees/s` | `3.6 GB` | **-87.2%** (`5,101`) | `20.7 → 6.4 ms` (**3.2×**) |
| `electricity` | Binary | `45,312 × 8` (1) | `25 × 5` | 53,500 | `59.0 s` (`57.8 s`) | `926 trees/s` | `3.5 GB` | **-81.3%** (`9,999`) | `36.4 → 9.3 ms` (**3.9×**) |
| `bank-marketing` | Binary | `45,211 × 16` (9) | `25 × 5` | 39,144 | `180.3 s` (`179.6 s`) | `218 trees/s` | `4.7 GB` | **-55.7%** (`15,771`) | `17.7 → 9.6 ms` (**1.8×**) |
| `higgs` | Binary | `98,050 × 28` (0) | `23 × 5` | 48,394 | `79.5 s` (`78.8 s`) | `614 trees/s` | `3.8 GB` | **-69.6%** (`14,358`) | `32.5 → 13.0 ms` (**2.5×**) |
| `MiniBooNE` | Binary | `130,064 × 50` (0) | `23 × 5` | 48,500 | `62.0 s` (`60.5 s`) | `802 trees/s` | `3.6 GB` | **-84.6%** (`7,484`) | `43.2 → 12.5 ms` (**3.5×**) |
| `airlines` | Binary | `539,383 × 7` (4) | `25 × 5` | 53,500 | **`50.2 s`** (`46.4 s`) | **`1,151 trees/s`** | `4.2 GB` | **-86.0%** (`7,498`) | `141.1 → 39.3 ms` (**3.6×**) |
| `california` | Regr. | `20,640 × 8` (0) | `23 × 5` | 48,445 | `48.5 s` (`48.3 s`) | `1,001 trees/s` | `3.3 GB` | **-79.3%** (`9,828`) | `130.9 → 16.8 ms` (**7.8×**) |
| `diamonds` | Regr. | `53,940 × 9` (3) | `25 × 5` | 52,392 | `48.7 s` (`48.5 s`) | `1,081 trees/s` | `3.5 GB` | **-69.8%** (`15,744`) | `21.9 → 8.5 ms` (**2.6×**) |
| `house_16H` | Regr. | `22,784 × 16` (0) | `23 × 5` | 47,186 | `52.3 s` (`52.1 s`) | `905 trees/s` | `3.4 GB` | **-67.0%** (`15,353`) | `13.3 → 5.9 ms` (**2.3×**) |
| `superconduct` | Regr. | `21,263 × 79` (0) | `23 × 5` | 48,500 | `69.6 s` (`69.5 s`) | `699 trees/s` | `3.5 GB` | **-84.5%** (`7,500`) | `14.3 → 2.8 ms` (**5.1×**) |
| **`airlines` (10-fold)** | **Binary** | **`539,383 × 7` (4)** | **`25 × 10`** | **`107,000`** | **`100.6 s` (`94.0 s`)** | **`1,138 trees/s`** | **`6.4 GB`** | **-86.0%** (`14,997`) | **`315.0 → 56.1 ms` (5.6×)** |

Peak per-family GPU throughput reached **7,077 trees/sec** (`higgs` `gbdt_stumps_d3`), **6,384 trees/sec** (`airlines` `gbdt_stumps_d3`), and **5,464 trees/sec** (`airlines` `gbdt_shallow`). Dataset construction (`0.01–0.03 s`), `ObliquePool` GPU projection (`0.00–0.09 s`), and final pruned `Booster` compilation (`0.02–0.10 s`) together represent **< 0.5%** of total wall time.

---

## 4. Predictive Performance Across Combination & Selection Strategies

### 4.1 Binary Classification — Test LogLoss (lower is better)

| Dataset | Single GBDT | `best` | `mean` | `prob_mean` | `top_k` (5) | `caruana` | `nn_ridge` | `nn_logistic` | `nn_log_simplex` | Δ vs Single |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `adult` | 0.27833 | 0.27485 | 0.28539 | 0.29643 | 0.27547 | 0.27480 | **0.27479** | 0.27490 | 0.27486 | **-0.00354** |
| `electricity` | 0.23366 | 0.22404 | 0.28314 | 0.29996 | 0.22930 | 0.22422 | 0.22966 | **0.21101** | 0.22425 | **-0.02265 (-9.7%)** |
| `bank-marketing` | 0.19722 | 0.19714 | 0.20350 | 0.21200 | 0.19655 | 0.19652 | 0.19673 | **0.19610** | 0.19615 | **-0.00112** |
| `higgs` | 0.53387 | 0.52476 | 0.53430 | 0.53963 | 0.52467 | 0.52425 | **0.52375** | 0.52395 | 0.52430 | **-0.01012** |
| `MiniBooNE` | 0.14095 | 0.13282 | 0.13981 | 0.15064 | 0.13339 | 0.13223 | 0.13232 | **0.13218** | 0.13219 | **-0.00877 (-6.2%)** |
| `airlines` (5-fold) | 0.60969 | 0.60154 | 0.61168 | 0.61221 | 0.60255 | 0.60110 | **0.60074** | **0.60074** | 0.60111 | **-0.00895** |
| `airlines` (10-fold, 107k) | 0.60969 | 0.60129 | 0.61158 | 0.61211 | 0.60224 | 0.60086 | 0.60051 | **0.60050** | 0.60086 | **-0.00919** |

### 4.2 Binary Classification — Test ROC-AUC (higher is better)

| Dataset | Single GBDT | `best` | `mean` | `rank_mean` | `top_k` (5) | `caruana` | `caruana_auc` | `nn_ridge` | `nn_logistic` | `nn_log_simplex` | Δ vs Single |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `adult` | 0.92774 | 0.92958 | 0.92664 | 0.92544 | 0.92937 | **0.92963** | 0.92952 | 0.92952 | 0.92961 | 0.92962 | **+0.00189** |
| `electricity` | 0.96974 | 0.97241 | 0.95869 | 0.95394 | 0.97119 | **0.97243** | 0.97234 | 0.97176 | 0.97229 | 0.97242 | **+0.00269** |
| `bank-marketing` | 0.93353 | 0.93419 | 0.93267 | 0.93033 | 0.93440 | 0.93471 | 0.93486 | **0.93489** | 0.93477 | 0.93477 | **+0.00136** |
| `higgs` | 0.80465 | 0.81260 | 0.80830 | 0.80603 | 0.81292 | **0.81324** | 0.81318 | 0.81314 | 0.81316 | 0.81321 | **+0.00859** |
| `MiniBooNE` | 0.98464 | 0.98640 | 0.98546 | 0.98469 | 0.98638 | 0.98650 | 0.98650 | **0.98651** | 0.98650 | 0.98650 | **+0.00187** |
| `airlines` (5-fold) | 0.71689 | 0.72794 | 0.71716 | 0.71546 | 0.72702 | **0.72867** | 0.72864 | 0.72865 | 0.72865 | **0.72867** | **+0.01178** |
| `airlines` (10-fold, 107k) | 0.71689 | 0.72828 | 0.71735 | 0.71562 | 0.72729 | **0.72900** | 0.72895 | 0.72895 | 0.72896 | 0.72899 | **+0.01211** |

### 4.3 Regression — Test RMSE (lower is better) & $R^2$

| Dataset | Single GBDT | `best` | `mean` | `top_k` (5) | `caruana` | `nn_ridge` | `nn_ridge_simplex` | $R^2$ (Single → Best Selector) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `california` | 0.13283 | 0.12975 | 0.14239 | 0.13191 | 0.12962 | **0.12938** | 0.12953 | `0.8600 → 0.8672` (**+0.72 pts**) |
| `diamonds` | 537.24 | 527.35 | 561.83 | 526.25 | **519.24** | 520.41 | 519.74 | `0.9818 → 0.9830` (**-3.35% RMSE**) |
| `house_16H` | 30,587.9 | 29,206.1 | 30,174.9 | 29,264.1 | 29,120.2 | **29,096.4** | 29,129.0 | `0.6669 → 0.6986` (**+3.17 pts**) |
| `superconduct` | 9.3386 | 8.8802 | 9.5811 | 8.9831 | 8.8554 | **8.8536** | 8.8589 | `0.9242 → 0.9319` (**-5.19% RMSE**) |

### Key Takeaways on Selectors
1. **Unconstrained `nn_logistic` learns free Platt calibration alongside ensembling:** On `electricity`, unconstrained `nn_logistic` improved test logloss by **-9.7%** (`0.23366 → 0.21101`, beating `nn_logistic_simplex` `0.22425` by `0.01324`) because the 500-round GBDTs were still slightly under-confident (`sum(w) = 1.41`, `b = -0.055`), and the scalar intercept + unconstrained weights folded cleanly into tree 0 of the compiled `Booster`.
2. **Simplex `caruana` and `nn_logistic_simplex` lead on pure ranking (ROC-AUC):** Because simplex weights cannot over-stretch logits on noisy classes, `caruana` achieved the top or tied-top ROC-AUC on **4/6 binary datasets** (`adult`, `electricity`, `higgs`, `airlines`), while `nn_logistic` / `nn_ridge` led on calibrated logloss and RMSE.
3. **Never average a heterogeneous zoo uniformly:** Uniform `mean` was worse than a single default GBDT on **8/10 datasets** on the primary loss metric (every dataset except `MiniBooNE` and `house_16H`, and `prob_mean` was worse on 6/6 binary datasets) because shallower stumps, RF/ERT, and heavy-reg families dilute high-capacity GBDTs. Non-negative sparse selection eliminates that risk completely (zero weight = zero trees kept).

---

## 5. Which Tree Families Actually Won?

No single tree family dominated across datasets — confirming why training a diverse zoo and selecting sparsely works so well:

| Dataset | #1 Individual 5-Fold Family | Selected Families & Weights (Primary Selector: `nn_logistic` / `nn_ridge`) |
| --- | --- | --- |
| `adult` | `gbdt_cat_rand` (`0.27482`) | `gbdt_path_smooth_pruned` (`0.689`), `gbdt_cat_rand` (`0.245`), `oblique_gbdt` (`0.061`), `gbdt_shallow` (`0.026`) |
| `electricity` | `gbdt_path_smooth_pruned` (`0.22404`) | `gbdt_path_smooth_pruned` (`0.640`), `gbdt_deep` (`0.449`), `gbdt_cat_rand` (`0.165`), `oblique_gbdt_deep` (`0.157`) |
| `bank-marketing` | `gbdt_wide_leaves255` (`0.19684`) | `gbdt_deep` (`0.225`), `gbdt_wide_leaves255` (`0.203`), `et_gbdt_med` (`0.156`), `gbdt_cat_rand` (`0.154`), `gbdt_lr02_leaves127` (`0.094`), `oblique_gbdt_deep` (`0.090`), `et_gbdt_cat_rand` (`0.055`), `gbdt_heavy_reg` (`0.049`) |
| `higgs` | `gbdt_deep` (`0.52476`) | `et_gbdt_deep` (`0.317`), `gbdt_deep` (`0.245`), `oblique_et_gbdt` (`0.170`), `gbdt_wide_leaves255` (`0.145`), `oblique_gbdt_deep` (`0.131`), `gbdt_path_smooth_pruned` (`0.054`) |
| `MiniBooNE` | `oblique_et_gbdt` (`0.13273`) | `et_gbdt_deep` (`0.518`), `oblique_et_gbdt` (`0.410`), `oblique_gbdt_deep` (`0.067`) |
| `airlines` | `oblique_gbdt_deep` (`0.60146`) | `oblique_gbdt_deep` (`0.429`), `gbdt_deep` (`0.355`), `gbdt_wide_leaves255` (`0.277`) |
| `california` | `gbdt_deep` (`0.12975`) | `gbdt_deep` (`0.548`), `oblique_gbdt` (`0.212`), `gbdt_wide_leaves255` (`0.164`), `oblique_gbdt_deep` (`0.102`) |
| `diamonds` | `oblique_gbdt` (`521.07`) | `oblique_gbdt` (`0.223`), `gbdt_deep` (`0.213`), `gbdt_balanced` (`0.207`), `gbdt_path_smooth_pruned` (`0.143`), `oblique_gbdt_deep` (`0.101`), `gbdt_cat_rand` (`0.062`), `et_gbdt_med` (`0.053`) |
| `house_16H` | `oblique_et_gbdt` (`29,206`) | `oblique_et_gbdt` (`0.521`), `gbdt_path_smooth_pruned` (`0.140`), `oblique_gbdt_deep` (`0.134`), `dart_deep` (`0.107`), `et_gbdt_deep` (`0.084`), `oblique_gbdt` (`0.059`), `gbdt_deep` (`0.020`) |
| `superconduct` | `et_gbdt_deep` (`8.8802`) | `et_gbdt_deep` (`0.705`), `gbdt_path_smooth_pruned` (`0.267`), `gbdt_wide_leaves255` (`0.034`) |

### Family Selection Frequency & Observations
- **`ObliquePool` (`oblique_gbdt_deep` 8/10, `oblique_gbdt` 4/10, `oblique_et_gbdt` 3/10):** Selected on **9/10 datasets** — the single highest-impact addition for tabular ensembling because sparse linear projections capture diagonal decision boundaries that axis-aligned trees approximate poorly.
- **`extra_trees=True` GBDT (`et_gbdt_deep`, `et_gbdt_med`, `oblique_et_gbdt`):** Selected on **6/10 datasets** (`bank-marketing`, `higgs`, `MiniBooNE`, `diamonds`, `house_16H`, `superconduct`), taking the **#1 weight** on `superconduct` (`0.705`), `house_16H` (`0.521`), `MiniBooNE` (`0.518`), and `higgs` (`0.317`).
- **`path_smoothing` + `post_prune_gamma` (`gbdt_path_smooth_pruned`):** Selected on **6/10 datasets**, taking the **#1 weight** on `adult` (`0.689`) and `electricity` (`0.640`).
- **`cat_random_search` (`gbdt_cat_rand`, `et_gbdt_cat_rand`):** Selected on **4/5 categorical datasets (80%)** — `adult`, `electricity`, `bank-marketing`, `diamonds`.
- **GPU `dart` (`dart_deep`):** Selected on `house_16H` (`0.107`), providing regularization diversity on noisy high-variance regression.
- **Why RF & ERT (`rf_deep`, `ert_deep`, `rf_wide`, `oblique_ert`) received `0/10` weight despite clean, fast training:** Even after fixing the stale `forest_count_hist` cache bug (e.g., `airlines` `rf_deep` `1.6 s` / `ert_deep` `1.5 s` for 1,250–1,500 255-leaf trees; `MiniBooNE` `rf_deep` AUC `0.9763` in `2.6 s`; `superconduct` `rf_wide` $R^2 = 0.9040$ in `3.8 s`), 255-leaf RF/ERT still has a substantial bias gap relative to 500-round boosted trees on `20k–539k` rows. Two structural factors amplify this gap:
  1. **1-step Newton leaves from constant `init_score`:** LightGBM/Falcata `rf` computes leaves as $-\sum g / (\sum h + \lambda)$ around the global prior rather than Breiman probability-averaged leaf proportions, compressing binary RF logits to $\approx [-2, +2]$ compared to GBDT's $[-8, +8]$.
  2. **Depth/leaf cap (`max_depth=10, num_leaves=255`):** Classical tabular RFs (TFDF / scikit-learn) grow near-pure trees (`max_depth=-1, num_leaves=4096+`) to reduce bias while relying on averaging across trees to cancel variance. RF/ERT becomes genuinely competitive on small/high-noise datasets (`N < 5k`), label-noise regimes, or with deeper unconstrained leaves + Breiman probability leaves (see Roadmap §7).

---

## 6. Bottlenecks, Challenges & Engineering Bugs Uncovered

### 6.1 Two Real CUDA Bugs Discovered & Fixed
1. **Multi-Stream Categorical Bitset & `StartTrainAsync` Sync-Fallback Race** (`src/treelearner/cuda/cuda_single_gpu_tree_learner.{cu,cpp}`):
   - *Symptom:* `cudaErrorIllegalAddress` on `adult` when training `num_leaves=511` + categorical features inside `CUDAEnsembleTrainer`.
   - *Root Cause:* (a) `LaunchConstructBitsetForCategoricalSplitKernel` and `LaunchBatchConstructCatBitsetsKernel` launched on legacy stream 0 instead of `multiclass_exec_stream()` (which is `cudaStreamNonBlocking`); (b) when `StartTrainAsync` fell back to synchronous `Train()` (`!candidate_async`), `multiclass_stream_active_` remained `true`, causing legacy stream-0 kernels in `Train()` to race against subcomponents bound to `multiclass_exec_stream_`.
   - *Fix:* Routed both categorical bitset kernels onto `multiclass_exec_stream()` (with async memset/memcpy + stream sync) and wrapped the `StartTrainAsync` sync fallback in `DisableMulticlassStream()` + RAII restore guard.
2. **Stale `forest_count_hist` Cache Across Overwritten Ensemble Slot Gradient Buffers** (`src/treelearner/cuda/cuda_single_gpu_tree_learner.cpp`):
   - *Symptom:* Binary RF/ERT with `bagging_fraction < 1.0` + `fold_ids` inside `CUDAEnsembleTrainer` produced corrupted leaf values down to `-2,140` (`higgs` `rf_deep` logloss `0.76055` vs `0.58016`; `electricity` `0.56073` vs `0.43603`; `MiniBooNE` `0.34461` vs `0.23349`).
   - *Root Cause:* `CUDACountHistCache::Get()` keys solely on `(gradients_, hessians_)` device pointer addresses (valid for standalone RF where gradients are immutable). Inside `CUDAEnsembleTrainer`, `slot_grads_[w]` is reused and overwritten in-place on every tree with member-specific `d_eff_row_mult`, AND `StartTrainAsync`'s sync fallback temporarily cleared `multiclass_stream_active_`.
   - *Fix:* Added `CUDASingleGPUTreeLearner::DisableCountHistCache()` and called it on `CUDAEnsembleTrainer` slots inside `EnsureSlots()` (leaving `CUDAMulticlassTrainer` RF's `forest_count_hist` optimization intact), plus added a dedicated regression test (`test_cuda_ensemble_rf_bagging_fold_ids_no_stale_grad_cache`).

### 6.2 Selector Solver Bottleneck: SPG → 2nd-Order Projected Newton (14×–47× Speedup)
Our initial `FLC_FitNonNegativeLogistic` used first-order Barzilai-Borwein SPG. Because OOF logits from 25 correlated tree families have condition numbers $\kappa > 10^4$, SPG needed hundreds of full $N \times M$ passes per CV fold (`5 folds × 7 alphas = 36 fits`), taking **15–48 seconds**. Replacing it with **2nd-order Projected Newton** (exact $D \times D$ IRLS Hessian accumulated in OpenMP + cyclic CD / Schur-complement FISTA subproblem, converging in 6–15 outer passes) delivered massive speedups with exact 8-digit parity against SciPy SLSQP:

| Dataset | OOF Shape | SPG (v1) | Projected Newton (v2) | Speedup |
| --- | --- | ---: | ---: | ---: |
| `higgs` | `78,440 × 23` | `25,909 ms` | **`551 ms`** | **47.0×** |
| `adult` | `39,073 × 25` | `21,591 ms` | **`505 ms`** | **42.8×** |
| `bank-marketing` | `36,168 × 25` | `24,995 ms` | **`631 ms`** | **39.6×** |
| `MiniBooNE` | `104,051 × 23` | `30,564 ms` | **`1,837 ms`** | **16.6×** |
| `electricity` | `36,249 × 25` | `14,781 ms` | **`953 ms`** | **15.5×** |
| `airlines` | `431,506 × 25` | `47,625 ms` | **`3,393 ms`** | **14.0×** |

### 6.3 GPU Throughput Bottlenecks
1. **`feature_fraction_bynode < 1.0` + Categoricals = 25.3× GPU Cliff:**
   - Micro-benchmark on `adult` (`48.8k × 14`, 8 categoricals): `num_leaves=255, feature_fraction_bynode=0.7` took **`13.77 s`** vs **`0.54 s`** for `bynode=1.0` (**25.3× slower**), whereas numeric-only `california` showed **0.0% overhead** (`1.424 s` vs `1.428 s`).
   - *Cause:* `device_bynode` on categorical datasets falls off the `device_tree` CUDA Graph path onto classic 1-split-at-a-time GPU training. `default_diverse_specs` currently mitigates this by automatically using per-tree `feature_fraction` when `has_categoricals=True`.
2. **Categorical-Heavy Deep Trees (2.65×–3.6× Slower Wall Time / 3.6×–5.3× Lower Throughput Than 11× Larger `airlines`):**
   - `adult` (`48.8k`, 8 categoricals, `133.1 s` wall, `319 trees/s`) and `bank-marketing` (`45.2k`, 9 categoricals, `180.3 s` wall, `218 trees/s`) were **2.65×–3.6× slower in wall time** (**3.6×–5.3× lower throughput**) than `airlines` (`539.4k`, 4 categoricals, `50.2 s` wall, `1,151 trees/s`).
   - Per-family profiling shows the slowest families on `bank-marketing` and `adult` are all 255-leaf categorical trees (`rf_wide` `19.4 s`, `gbdt_wide_leaves255` `16.7 s`, `ert_deep` `15.5 s`, `rf_deep` `13.8 s` — 56% of total runtime comes from just 6 deep families!), due to GPU categorical histogram sorting & bitset construction scaling with `num_leaves × n_categorical_features`.
3. **`by_family` vs `all_at_once` Batching Trade-Off (`standard` preset, 11 families × 5 folds = 55 models):**

| Dataset | Mode | Train Time | Total Wall | Throughput | Peak VRAM | Test LogLoss / AUC |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `higgs` | `by_family` | `28.10 s` | `28.55 s` | `685 trees/s` | `3,534 MB` | `0.52481 / 0.81242` |
| `higgs` | `all_at_once` | **`24.00 s`** | **`24.45 s`** (**1.17×**) | **`802 trees/s`** | `6,366 MB` (**1.80×**) | `0.52481 / 0.81242` |
| `MiniBooNE` | `by_family` | `22.59 s` | `23.12 s` | `852 trees/s` | `3,289 MB` | `0.13384 / 0.98618` |
| `MiniBooNE` | `all_at_once` | **`22.50 s`** | **`23.01 s`** (**1.00×**) | **`856 trees/s`** | `5,699 MB` (**1.73×**) | `0.13384 / 0.98618` |

   - `all_at_once` yields up to **1.17×** speedup on `higgs` by amortizing slot initialization and keeping more concurrent slots saturated across families, with identical predictions, at ~1.75× VRAM. On `MiniBooNE` (50 features, already compute-bound at 5 concurrent folds), gains flatten out because: (a) `CUDAEnsembleTrainer` currently returns only a single 1-D `oof_predictions` array, requiring a post-hoc held-out fold prediction pass in `all_at_once` mode; and (b) heterogeneous `num_leaves` inside one lockstep wave makes shallow-tree slots wait for deep-tree slots at wave boundaries.
4. **Dual Dataset & Dual Compiled Booster When Mixing Raw + Oblique Families:**
   - Because `CUDAEnsembleTrainer` does not yet support per-member feature masks on a shared `[X, Z_oblique]` dataset, axis-aligned and oblique families construct two separate GPU `Dataset`s and compile into up to two merged `Booster`s (one raw, one oblique) summed at inference time. When only axis-aligned (or only oblique) families survive selection, `DiverseEnsemble.to_booster()` returns a single unified native `Booster`.

---

## 7. Roadmap for the Next Pass

Ranked by expected impact on AutoML throughput, accuracy, and deployment simplicity:

1. **P0 — Categorical `device_bynode` Support on `device_tree` Path:** Eliminate the 25.3× GPU performance cliff when combining `feature_fraction_bynode < 1.0` with categorical features, unlocking node-level feature subsampling for RF/ERT and Extra-Trees GBDT on categorical datasets.
2. **P0 — Optimize High-Leaf Categorical Split Finding on GPU:** Profile and fuse categorical histogram sorting / bitset kernels in `CUDABestSplitFinder` for `num_leaves >= 127` with many categorical columns — closing the 3.5× throughput gap on `adult` / `bank-marketing` would cut the entire 25-family `automl` runtime on those datasets from `~150 s` down to `~45 s`.
3. **P1 — Per-Member Column Masks in `CUDAEnsembleTrainer`:** Allow raw members to mask out `Z_oblique` columns on a single shared `[X, Z_oblique]` `Dataset` so axis-aligned and oblique families train in ONE GPU pass and compile into ONE unified native `Booster` (single-pass inference, zero duplicate feature binning).
4. **P1 — Multi-Family 2-D OOF Output & Dynamic Wave Scheduling in `FLC_EnsembleTrainCUDA`:** Return an `(n_families, n_rows)` OOF matrix directly from a single heterogeneous `CUDAEnsembleTrainer` call (removing the post-hoc fold predict pass in `all_at_once`) and allow fast shallow/RF slots to advance without waiting on 255-leaf GBDT stragglers.
5. **P2 — Breiman Probability-Averaged Leaves & Deeper Unconstrained GPU RF/ERT:** Add a `rf_leaf_mode=breiman_prob` option (leaf probability / log-odds calibration + `num_leaves=2048–4096`) so RF/ERT closes the bias gap on binary/tabular benchmarks and contributes positive weight on noisy/small datasets.
6. **P2 — Multiclass `DiverseEnsemble` Support & Nested Inner-Validation Early Stopping:** Extend `CUDAEnsembleTrainer` and `FLC_FitNonNegativeLogistic` (multinomial cross-entropy / Dirichlet simplex weights per class) to native $K$-class tabular AutoML benchmarks, and add an optional nested inner-validation early-stopping split per fold so OOF predictions used by the meta-selector have zero `best_iteration` selection bias.
