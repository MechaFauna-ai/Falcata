# Falcata Diverse-Tree Ensembling & Lossless Inference Optimization vs. SOTA AutoML

> **Evaluation Report — 13 December 2026**
> **Evaluated Commit:** `master` @ `789e721ff` (includes unified C++ lossless compression & CPU/CUDA auto-routing from PR #884, embedded C++ `ObliquePool` from PR #880, and diverse-tree GPU ensembling from PRs #869–#873)
> **Hardware:** 1× NVIDIA GeForce RTX 5090 (32 GB VRAM, SM 120, CUDA 13.5) + Intel Core Ultra 9 285K (24 cores, AVX2)
> **Reproducible Benchmark CLI:** [`benchmarks/diverse_trees_vs_sota_automl.py`](https://github.com/MechaFauna-ai/Falcata/blob/master/benchmarks/diverse_trees_vs_sota_automl.py)
> **Verbatim Raw Results JSON:** [`docs/2026-12-13_diverse-trees-vs-sota-automl-results.json`](https://github.com/MechaFauna-ai/Falcata/blob/master/docs/2026-12-13_diverse-trees-vs-sota-automl-results.json) *(recorded on the initial benchmark run before subsequent CLI hardening added cache-key metadata, unrounded parity floats, and `.flca` reload verification — parity values in the JSON are rounded to 6 decimals where `0.0` denotes `< 5e-7`, and fresh reruns populate the additional metadata fields)*

> **Read with care:** this report predates the [comparison rules](https://github.com/MechaFauna-ai/Falcata/blob/master/benchmarks/README.md#comparing-against-other-automl-systems).
> It uses one split per dataset. Falcata ran on the GPU without a time limit (84–255 s), while FLAML (120 s) and AutoGluon (120 s and 240 s) ran on 24 CPU cores.

---

## Executive Summary

Falcata introduces **pure-tree, single-GPU diverse ensembling (`DiverseEnsemble`)** paired with **native C++ sparse non-negative selection**, **pruned single-`Booster` compilation with embedded `ObliquePool`**, and **unified C++ lossless inference compression & self-calibrated CPU↔CUDA routing** (`compression="optimal"` / `"dynamic"`). Rather than orchestrating dozens of heterogeneous Python/PyTorch/sklearn frameworks behind a heavy multi-layer serving stack, Falcata trains **24–26 structurally distinct tree families across 5 CV folds concurrently on one shared GPU `Dataset`**, prunes away 52%–81% of trees via C++ convex optimization, and compiles every surviving tree into **one self-contained native C++ `Booster`**.

We benchmarked **Falcata Diverse Trees Only** (zero neural networks, zero PyTorch) against **live same-hardware SOTA AutoML** (**AutoGluon 1.6.3** `medium_quality` & `best_quality` with Ray parallel bagging across 24 cores, and **FLAML 2.8.0** across 24 cores) plus the **official AMLB 2023Q2 1-hour and 4-hour leaderboards** on **10 real OpenML tabular datasets** (6 binary classification + 4 regression, `20.6K` to `539K` rows, `0` to `9` categorical features) using **identical 90:10 splits** (exact row-for-row official OpenML AMLB Fold-0 indices on all 6 AMLB tasks).

### Headline Comparison Across All 10 Datasets (Exact 90:10 Splits; Speedups & Disk Ratios Are Geometric Means)

| Falcata Pure-Tree Tier vs. Baseline | Primary Loss Wins | Median Loss Gap *(neg = Falcata better)* | Training Speedup *(GPU vs 24c CPU)* | `N=1` Online Latency Speedup | `N=64` Batch Speedup | Full 10% Test Speedup (`auto`/CUDA) | Full 10% Test Speedup (CPU 24T Only) | Disk Footprint Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Diverse-Trees Full`** *(84–255s)* vs. **Single Tuned GBDT** | **10 / 10** | **-1.46%** | — | — | — | — | — | — |
| **`Diverse-Trees Full`** vs. **FLAML 2.8.0** *(120s, 24c)* | **8 / 10** | **-1.64%** | `0.91×` | **18.2×** | **44.2×** | **2.5×** | `0.07×` | `0.1×` *(best pickled model)* |
| **`Diverse-Trees Full`** vs. **AutoGluon 1.6.3 `medium`** *(120s, 24c)* | **3 / 10** | `+1.13%` | `0.77×` | **261×** | **623×** | **34.6×** | `0.95×` | **39.0×** *(full AG dir)* |
| **`Diverse-Trees Full`** vs. **AutoGluon 1.6.3 `best`** *(240s, 24c+Ray)* | **1 / 10** | `+2.09%` | **1.66×** | **6,705×** | **14,338×** | **779×** | **21.5×** | **52.6×** *(full AG dir)* |
| **`Diverse-Trees Fast`** *(17–45s)* vs. **FLAML 2.8.0** *(120s, 24c)* | **6 / 10** | **-1.02%** | **5.03×** | **16.2×** | **66.8×** | **7.4×** | `0.21×` | `0.2×` |
| **`Diverse-Trees Fast`** vs. **AutoGluon 1.6.3 `medium`** *(120s, 24c)* | **2 / 10** | `+1.63%` | **4.25×** | **232×** | **941×** | **103×** | **2.98×** | **128×** |
| **`Diverse-Trees Fast`** vs. **AutoGluon 1.6.3 `best`** *(240s, 24c+Ray)* | **1 / 10** | `+3.24%` | **9.20×** | **5,965×** | **21,669×** | **2,318×** | **67.2×** | **172×** |
| **`Diverse-Trees Full`** vs. **AMLB 1h AutoGluon `best`** *(6 tasks, ref.)* | **1 / 6** | `+4.06%` | `25.2×` *(vs actual dur.)* | `3,129×` *(cross-hw)* | — | `4,847×` *(cross-hw)* | — | — |
| **`Diverse-Trees Full`** vs. **AMLB 1h LightAutoML / FLAML / H2O** *(6 tasks, ref.)* | **3 / 6** each | `-0.02%` to `+0.10%` | `24.7×–28.5×` *(vs actual dur.)* | `37×–779×` *(LAML/FLAML; H2O N/A)* | — | `147×–1,055×` *(cross-hw)* | — | — |

*(Methodology note: Live training compares Falcata on 1× RTX 5090 GPU against AutoGluon/FLAML on 24-core CPU; headline Falcata latencies use contiguous `float32` arrays while AutoGluon/FLAML include DataFrame preprocessing; AutoGluon disk sizes reflect full training directories rather than `clone_for_deployment`/`save_space`; AMLB rows are cross-hardware 8-vCPU `m5.2xlarge` 1h-budget references, and their training speedups are geometric means against actual recorded AMLB `training_duration_s` — vs. the nominal 3,600 s budget cap, the geometric mean is `28.0×`. See Section 2 for full protocol details.)*

### Key Takeaways

1. **Near-SOTA Quality — and Outright Wins at Scale — From Pure Trees Alone:**
   - Across all 10 datasets, `DiverseEnsemble` (`diverse_trees_full_2500r`) **beats a single tuned 5-fold GPU GBDT on 10/10 datasets**, **beats live 24-core FLAML 2.8.0 on 8/10 datasets**, and lands within **`+1.13%` median loss of AutoGluon 1.6.3 `medium_quality`** and **`+2.09%` median loss of AutoGluon 1.6.3 `best_quality`**.
   - On the largest dataset (**539K-row `airlines`**, exact AMLB Fold-0 90:10), pure-tree `diverse_trees_full_2500r` (`AUC=0.73303 / LL=0.59763` in `4.2 min`) **beats live AutoGluon `medium_quality` (`0.73010`), live AutoGluon `best_quality` (`0.72789`), live FLAML (`0.72158`), 1h AMLB AutoGluon `best` (`0.73258`), 4h AMLB AutoGluon `high` (`0.73256`), 4h H2O (`0.73295`), 4h FLAML (`0.73199`), and 4h LightAutoML (`0.73139`)** — with **`0.041 ms` (`N=1`)** and **`45.4 ms` full 53,939-row test inference (1.19M rows/sec)**.
   - Even the **`diverse_trees_fast`** preset (8 tree families, **16.7–45.3 seconds total**) beats 120s FLAML on 6/10 datasets while training **4.25×–9.20× faster** than AutoGluon.
2. **Three to Four Orders of Magnitude Faster Inference & 40×–170× Smaller Artifacts:**
   - Multi-layer AutoML stacks pay an enormous production tax: on our 24-core Intel Core Ultra 9 285K, AutoGluon 1.6.3 `best_quality` requires **`147 ms` to `4,879 ms` per single-row (`N=1`) prediction**, **`437 ms` to `7,614 ms`** for the 10% test batch, and **`188 MB` to `5,020 MB` (`5.0 GB`!)** on disk.
   - Falcata compiles every surviving diverse tree family into **one native C++ `Booster`** (`9–88 MB` `.flca`, **52.6× smaller** than `best_quality`), delivering **`0.039–0.815 ms` single-row (`N=1`) latency (`6,705×` faster)**, **`0.071–0.162 ms` `N=64` latency (`14,338×` faster)**, and **`1.18–45.4 ms` full test-set inference (`779×` faster on `auto`/CUDA and `21.5×` faster even on pure 24-thread CPU)**.
3. **Sub-Second Optimization & Compilation with Lossless Runtime Parity:**
   - Native C++ sparse selection (`nn_logistic` / `nn_ridge`) takes **`0.085–3.47 s`** on `Full` (`< 1.4%` of wall time; `0.07–2.36 s` on `Fast`, up to `6.0%` on 485K-row `airlines`) and prunes **52.1%–80.9%** of trained trees (mean **68.3% pruned**).
   - Single-`Booster` compilation takes **`0.049–0.58 s`** on `Full` (`< 0.25%` of wall time; `airlines` `0.23%`).
   - PR #884's empirical C++ micro-tuner (`compression="dynamic"`) verified **`< 5e-7` max abs diff** (rounded to `0.000000` in the JSON) on every dataset and variant, accelerating pure-CPU inference by up to **`2.36×`** via AVX2 `v-QuickScorer` (shallow GBDTs) and **`1.26×`** via per-tree **`Hybrid` CPU partitioning** (on `california` and `house_16H` axis-aligned ensembles), while shrinking `.txt → .flca` by **`8.5×–13.6×`** (mostly text-to-binary; Painsky & Rosset entropy coding adds a further **1.18×–1.22×** over `.falb` on axis-aligned diverse ensembles and **1.04×–1.11×** on single GBDTs, whereas oblique/categorical models fall back to `.falb` inside `.flca`). *(Caveat: static `compression="optimal"` can underperform native CUDA/CPU on some regimes — e.g., when selecting `compiler-fil` on small-batch GPU or `rapidscorer` — so `compression="dynamic"` is recommended whenever a calibration sample is available.)*

---

## 1. How Falcata Diverse-Tree Ensembling Works (and Why It Is Fast)

Traditional AutoML frameworks (AutoGluon, H2O, LightAutoML) achieve strong accuracy by stitching together separate Python packages (LightGBM, CatBoost, XGBoost, scikit-learn RF/ET, PyTorch MLPs) across independent data copies, CV fold splits, and multi-layer Python inference graphs. That delivers high accuracy, but incurs $K\times$ dataset duplication during training, gigabytes of pickled model directories, and hundreds to thousands of milliseconds of Python/framework dispatch latency at serving time.

Falcata takes a fundamentally different, **C++/CUDA-native** approach:

```mermaid
flowchart LR
    A["Raw Tabular Data (X, y)"] --> B["1 Shared GPU Dataset + Multi-Scale ObliquePool (128 proj, density 2/3/5)"]
    B --> C["CUDAEnsembleTrainer: 24-26 Diverse Tree Families x 5 Folds (GBDT, ET-GBDT, DART, Breiman RF/ERT, CatRandomSearch, PathSmooth+Prune, Oblique)"]
    C --> D["Native 2-D In-Pass OOF Matrix (N x M) Zero Separate OOF Predict Pass"]
    D --> E["Native C++ Sparse Selector: Projected-Newton nn_logistic / nn_ridge / Caruana (0.085-3.47s Full, Prunes 52%-81% Trees)"]
    E --> F["Single-Booster Compilation: Leaf Weight & Intercept Folding + Embedded C++ ObliquePool (0.049-0.58s Full)"]
    F --> G["PR #884 Unified C++ AutoCompressor: v-QuickScorer / RapidScorer / Hybrid CPU / Native CUDA + 5ns Device Router + .flca Entropy Coding"]
```

### The Five Core Architectural Pillars

1. **True Structural Tree Diversity Inside One GPU Engine (`CUDAEnsembleTrainer` + PRs #869–#873):**
   Rather than training homogeneous GBDTs with different seeds, `default_diverse_specs(preset="automl")` spans **7 genuinely distinct inductive biases** — all implemented natively in Falcata's C++/CUDA core:
   - **Core GBDT spectrum:** depth-3 stumps (`7L`), shallow (`15L/d4`), balanced (`63L/d6`), deep (`255L/d10`), slow-LR bagged (`127L/d8, lr=0.02`), wide regularized (`255L/d11`), and heavy L1/L2 regularized GBDT.
   - **TFDF Extra-Trees GBDT (`extra_trees=True`):** GPU stateless Philox randomized split thresholds (`shallow`, `med`, `deep`, `bagged`) — acts as a strong regularizer on noisy continuous features (`MiniBooNE`, `higgs`, `superconduct`).
   - **Path-Smoothed & Post-Pruned GBDT:** hierarchical `path_smoothing` + XGBoost-style bottom-up `post_prune_gamma`.
   - **Categorical Random Search (`cat_random_search`):** TFDF-style GPU randomized categorical subset search on categorical datasets (`electricity`, `adult`, `diamonds`, `bank-marketing`, `airlines`).
   - **GPU-Native Fast DART:** cached leaf-ID score updates with dropout regularization (`dart_med`, `dart_et`, `dart_deep`).
   - **Deep Unconstrained GPU Random Forests & Extremely Randomized Forests (`rf` / `ert`):** `1024–2048` leaves, `max_depth=-1`, with **Breiman log-odds leaves** on binary classification (#873) and non-quantized sparse batched GPU histograms (#870).
   - **Multi-Scale Sparse Oblique Trees (`ObliquePool`):** GPU-computed sparse linear feature projections across cardinalities `(2, 3, 5)` fed into Oblique GBDT, Oblique Extra-Trees GBDT, Oblique DART, and Oblique ERT (#863, #871).
2. **Zero-Copy Shared-Dataset Batched GPU CV & Dynamic Work-Stealing (#841, #871, #872):**
   All `120–130` models (`24–26 families × 5 folds`) train in lockstep on **one shared GPU `Dataset`** (using 1-byte `fold_id` masks and per-member column masks, eliminating $K\times$ dataset duplication), with dynamic GPU slot work-stealing as early-stopped members finish and **native 2-D in-pass OOF scoring** (`0.000s` separate OOF prediction overhead).
3. **Native C++ Sparse Non-Negative Convex Optimization (`nn_logistic`, `nn_ridge`, `caruana`):**
   Naive uniform averaging of a diverse zoo hurts accuracy because weak/high-bias families dilute top learners. Falcata's native C++ 2nd-order Projected Newton `nn_logistic` (binary) and `nn_ridge` (regression) solve for sparse non-negative family weights + a scalar intercept in milliseconds to seconds, automatically **zeroing out 15–22 redundant families** and **dropping 52%–81% of trained trees**. Unconstrained `nn_logistic` also delivers free Platt-style probability calibration in logit space.
4. **One Self-Contained Native C++ `Booster` with Embedded `ObliquePool` (#880):**
   `FLC_EnsembleMergeBoostersWithIntercept` folds each surviving family's weight $w_m / K$ and the selector intercept directly into tree leaf values and embeds the `ObliquePool` projection matrix natively inside the C++ `Booster`. At inference time there is **no Python ensemble loop, no sidecar preprocessor, and no PyTorch runtime** — `booster.predict(X_raw)` runs directly on raw features across CPU and CUDA and persists in a single file.
5. **Unified C++ Lossless Inference Compression & Self-Calibrated CPU↔CUDA Routing (#884):**
   Calling `ens.compress("optimal")` or `ens.compress("dynamic", X_sample=X_cal)` runs a 100% C++ inference planner:
   - Inspects tree structure (`FLC_BoosterInspectStructure`) in `< 1 ms`.
   - Selects **AVX2 `v-QuickScorer` / `RapidScorer`** for shallow/medium forests (`L <= 64`), **per-tree `Hybrid` CPU partitioning** (AVX2 QuickScorer on shallow trees + branchless `FlatForestF32` on deep RF/ERT trees) for heterogeneous axis-aligned ensembles, and fused **`FlatForestF32` / `CUDAPackedForest`** for oblique/categorical ensembles.
   - Calibrates a ~5 ns per-call `DeviceCostModel` to route small batches to CPU and large batches (or very large ensembles where even `N=1` beats 1-thread CPU) to CUDA automatically.
   - Persists in `.flca` format using **Painsky & Rosset Lossless Entropy Encoding** on axis-aligned models (**1.18×–1.22×** smaller than `.falb` on axis-aligned diverse ensembles, **1.04×–1.11×** on single GBDTs; **8.5×–13.6×** smaller than `.txt`) with automatic `.falb` fallback for oblique/categorical models. *(Prefer `compression="dynamic"` over static `"optimal"` in production so the C++ micro-tuner empirically verifies both CPU and GPU backends on your hardware.)*

### Minimal API Usage

```python
import falcata as flc

ens = flc.DiverseEnsemble(
    task="binary",                 # or "regression"
    preset="automl",               # "fast" (8 fam, ~20-45s) | "standard" | "automl" (24-26 fam)
    nfold=5,
    num_boost_round=2500,
    early_stopping_rounds=75,
    selector="nn_logistic",        # "nn_ridge" for regression, or "caruana"
    batch_mode="all_at_once",
    compression="dynamic",         # unified C++ lossless compressor + CPU<->CUDA auto-router
)
ens.fit(X_train, y_train)
preds = ens.predict(X_test)        # automatically routes CPU vs CUDA with 0.00e+00 parity
ens.compressed_model_.save("model.flca")
```

---

## 2. Evaluation Protocol & Fairness Notes

- **Datasets (10 Real Tabular Benchmarks, Exact 90:10 Splits):**
  - **6 Official OpenML AMLB 2023Q2 Fold-0 tasks** using the exact downloaded `Task_<tid>_splits.arff` (`repeat=0, fold=0`, 90% train / 10% test): `airlines` (`189354`, 539K rows, 4 cat), `MiniBooNE` (`359990`, 130K rows, numeric), `diamonds` (`233211`, 54K rows, 3 cat), `adult` (`359983`, 49K rows, 8 cat), `bank-marketing` (`359982`, 45K rows, 9 cat), and `house_16H` (`359952`, 23K rows, numeric).
  - **4 Additional OpenML benchmarks** using deterministic 90:10 splits (`test_size=0.1, random_state=42`, stratified on binary): `higgs` (`23512`, 98K rows, numeric), `electricity` (`151`, 45K rows, 1 cat), `superconduct` (`44148`, 21K rows, 79 numeric cols), and `california` (`44025`, 21K rows, numeric).
- **Falcata Pure-Tree Variants Evaluated:**
  - `single_gbdt_2500r`: Single 5-fold CV balanced GPU GBDT (`63L/d6, lr=0.05, 2500r, ES=75`) — ablation baseline.
  - `diverse_trees_fast`: `DiverseEnsemble(preset="fast", 8 families × 5 folds, 1000r, ES=50, include_oblique=True)`.
  - `diverse_trees_full_2500r`: `DiverseEnsemble(preset="automl", 24–26 families × 5 folds, 2500r, ES=75, include_oblique=True)`.
  - `diverse_trees_axis_2500r` (all 5 pure-numeric datasets): `DiverseEnsemble(preset="automl", 2500r, ES=75, include_oblique=False)` — isolates the accuracy vs. AVX2 QuickScorer/`Hybrid` CPU speed trade-off.
- **Live SOTA AutoML Baselines (Same Host Machine & Identical 90:10 Splits; GPU vs. 24-Core CPU):**
  - **AutoGluon 1.6.3 `medium_quality`** (`time_limit=120s`, `num_cpus=24, num_gpus=0`, optimizing `log_loss` / `root_mean_squared_error`). Trains 6–11 models (`LightGBM`, `LightGBMXT`, `LightGBMLarge`, `CatBoost`, `XGBoost`, `RF`, `XT`, `NeuralNetTorch`, `WeightedEnsemble_L2`).
  - **AutoGluon 1.6.3 `best_quality`** (`time_limit=240s`, `num_cpus=24, num_gpus=0`, **`ray 2.58.2` parallel fold bagging**). Trains 9–27 bagged & stacked L2/L3 models (`WeightedEnsemble_L2/L3`). *(Note: on 485K-row `airlines`, the 240s CPU cap allowed only 9 bagged models to finish, so live `best` scored below live `medium` and below the 1h AMLB `best` reference.)*
  - **FLAML 2.8.0** (`time_budget=120s`, `n_jobs=24`, estimators: `lgbm`, `xgboost`, `catboost`, `rf`, `extra_tree`).
  - *Important methodology & fairness notes:*
    1. **Hardware asymmetry:** Falcata trains on 1× RTX 5090 GPU (`device_type="cuda"`), whereas AutoGluon and FLAML ran on 24-core CPU (`num_gpus=0`) because passing `num_gpus=1` caused experimental CatBoost/LightGBM GPU paths in AutoGluon to stall on Blackwell `sm_120`. Importing `flaml` in the same Python process as AutoGluon also caused OpenMP thread-pool contention slowing `LightGBMXT` >10×, so **AutoGluon and FLAML were executed in isolated subprocesses** with **`ray 2.58.2`** installed (`NeuralNetFastAI` was skipped because optional `fastai` was not installed; `NeuralNetTorch` ran in all presets).
    2. **Input format & artifact scope:** Headline Falcata latencies measure pre-encoded contiguous `float32` arrays (end-to-end native `pandas.DataFrame` timings are also recorded in the JSON under `native_ms.df_*`, adding ~0.1–4.0 ms of pandas marshaling overhead across batch sizes — e.g., `1.2–1.4 ms` on full test for `adult`/`bank-marketing`/`airlines`, up to `4.0 ms` at `N=64` on `MiniBooNE`, and `2.0 ms` at `N=1` on `superconduct`), whereas AutoGluon/FLAML timings include DataFrame preprocessing. Falcata `Fit Time` excludes the optional `compress("dynamic")` step (`0.55–3.31 s`, reported separately in Section 4.2). AutoGluon `Disk Size` measures the full predictor working directory (`dir_size_bytes`, not `clone_for_deployment`/`save_space`), while FLAML measures the pickled best estimator (`pickle.dumps(automl.model)`).
    3. **Single-split precision:** Each dataset is evaluated on one 90:10 split (official AMLB Fold-0 where available), so sub-0.0005 differences (e.g., `0.73303` vs. 4h H2O `0.73295` on `airlines`, or `0.27153` vs. `0.27159` on `adult`) are within single-split variance.
- **Official AMLB 2023Q2 Fold-0 Reference:** Verbatim fold-0 records from `PGijsbers/amlb-results/data/amlb_2023Q2.csv` (1h and 4h budgets on 8-vCPU AWS `m5.2xlarge`) on the exact same 6 Fold-0 90:10 splits.
- **Latency Measurement:** All inference timings report the warmed 25th-percentile wall latency across repeated calls (`N=1`, `N=16`, `N=64`, and full 10% test set). Falcata `float32` vs. `pandas.DataFrame` prediction parity was verified at `< 5e-7` max abs diff (`0.000000` rounded to 6 decimals in the JSON).

---

## 3. Predictive Quality Comparison (Same 90:10 Splits)

### 3.1 Binary Classification (6 Datasets — ROC-AUC ↑ / LogLoss ↓ / Accuracy ↑)

| Dataset *(train / test)* | Metric | Falcata Single GBDT | **Falcata Fast** *(8 fam)* | **Falcata Full** *(24–26 fam)* | AutoGluon 1.6 `medium` *(120s)* | AutoGluon 1.6 `best` *(240s)* | FLAML 2.8 *(120s)* |
|---|---|---:|---:|---:|---:|---:|---:|
| **`airlines`** *(485K / 53.9K)* | AUC / LL / Acc | 0.73048 / 0.59975 / 67.48% | 0.73182 / 0.59854 / 67.49% | **0.73303 / 0.59763 / 67.60%** | 0.73010 / 0.59998 / 67.45% | 0.72789 / 0.60151 / 67.22% | 0.72158 / 0.60673 / 66.81% |
| **`MiniBooNE`** *(117K / 13.0K)* | AUC / LL / Acc | 0.98483 / 0.14119 / 94.38% | 0.98561 / 0.13682 / 94.49% | 0.98578 / 0.13595 / 94.51% | **0.98655 / 0.13237 / 94.74%** | 0.98585 / 0.13511 / 94.64% | 0.98494 / 0.14375 / 94.54% |
| **`higgs`** *(88.2K / 9.8K)* | AUC / LL / Acc | 0.80786 / 0.52986 / 72.89% | 0.81142 / 0.52549 / 72.95% | 0.81268 / 0.52409 / 73.09% | 0.81340 / 0.52366 / 73.01% | **0.81561 / 0.52057 / 73.49%** | 0.80412 / 0.53591 / 72.72% |
| **`adult`** *(44.0K / 4.9K)* | AUC / LL / Acc | 0.93141 / 0.27227 / 87.39% | 0.93160 / 0.27175 / 87.49% | 0.93171 / 0.27153 / 87.43% | **0.93359 / 0.26807 / 87.86%** | 0.93299 / 0.26916 / 87.59% | 0.93163 / 0.27159 / 87.49% |
| **`electricity`** *(40.8K / 4.5K)* | AUC / LL / Acc | 0.98356 / 0.16431 / 93.60% | 0.97955 / 0.18086 / 93.05% | 0.98432 / 0.15795 / 93.76% | 0.98840 / 0.13451 / 94.90% | **0.98937 / 0.13025 / 95.04%** | 0.98487 / 0.15507 / 94.09% |
| **`bank-marketing`** *(40.7K / 4.5K)* | AUC / LL / Acc | 0.93300 / 0.19783 / 91.02% | 0.93503 / 0.19532 / 91.00% | 0.93570 / 0.19449 / 91.11% | 0.94012 / 0.18938 / 91.09% | **0.94224 / 0.18555 / 91.31%** | 0.93676 / 0.19354 / 91.00% |

*(Note: Switching the selector to `caruana` on the exact same OOF matrix improves `airlines` (`0.73312 / 0.59760`, 29.0K trees), `higgs` (`0.81271 / 0.52408`), and `adult` (`0.93175 / 0.27152`, 13.2K trees), but is slightly worse than `nn_logistic` on `bank-marketing` and `electricity`.)*

### 3.2 Regression (4 Datasets — RMSE ↓ / MAE ↓ / R² ↑)

| Dataset *(train / test)* | Metric | Falcata Single GBDT | **Falcata Fast** *(8 fam)* | **Falcata Full** *(24–26 fam)* | AutoGluon 1.6 `medium` *(120s)* | AutoGluon 1.6 `best` *(240s)* | FLAML 2.8 *(120s)* |
|---|---|---:|---:|---:|---:|---:|---:|
| **`diamonds`** *(48.5K / 5.4K)* | RMSE / MAE / R² | 496.53 / 253.07 / 0.98408 | 491.22 / 250.60 / 0.98442 | 490.48 / 249.81 / 0.98447 | 476.46 / 242.52 / 0.98534 | **467.22 / 238.31 / 0.98591** | 496.06 / 256.23 / 0.98411 |
| **`house_16H`** *(20.5K / 2.3K)* | RMSE / MAE / R² | 29,438 / 14,741 / 0.66524 | 28,866 / 14,366 / 0.67812 | 28,657 / 14,124 / 0.68276 | 28,938 / 13,946 / 0.67651 | **27,377 / 13,074 / 0.71047** | 29,176 / 14,602 / 0.67118 |
| **`superconduct`** *(19.1K / 2.1K)* | RMSE / MAE / R² | 8.708 / 5.168 / 0.93388 | 8.696 / 5.188 / 0.93407 | 8.467 / 4.923 / 0.93748 | 8.535 / 4.993 / 0.93648 | **8.452 / 4.750 / 0.93771** | 8.659 / 5.325 / 0.93463 |
| **`california`** *(18.6K / 2.1K)* | RMSE / MAE / R² | 0.1273 / 0.0863 / 0.87329 | 0.1268 / 0.0860 / 0.87434 | 0.1264 / 0.0855 / 0.87507 | 0.1252 / 0.0852 / 0.87747 | **0.1224 / 0.0813 / 0.88292** | 0.1321 / 0.0910 / 0.86370 |

*(Note: Switching to `caruana` on the same OOF matrix improves `diamonds` (`RMSE=489.00 / R²=0.98456`, 25.0K trees) and `superconduct` (`RMSE=8.4669 / R²=0.93749`), but is slightly worse than `nn_ridge` on `california` and `house_16H`.)*

### 3.3 Exact Matched 90:10 Official AMLB 2023Q2 Fold-0 Comparison (1h & 4h Budgets)

All 6 datasets below use the **exact row-for-row OpenML AMLB `repeat=0, fold=0` splits**. AMLB baselines ran under 1h/4h budgets on 8-vCPU AWS `m5.2xlarge`; Falcata stopped upon convergence on 1× RTX 5090 (`1.4–4.2 min` total).

| Dataset *(AMLB Task)* | Metric | **Falcata Fast** *(17–45s)* | **Falcata Full** *(1.4–4.2m)* | AG `best` *(1h)* | AG `best` *(4h)* | AG `high` *(1h)* | LightAutoML *(1h)* | FLAML *(1h)* | H2O *(1h)* |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`airlines`** (`189354`) | AUC ↑ / LL ↓ | 0.73182 / 0.59854 | **0.73303 / 0.59763** | 0.73258 / 0.59813 | **0.73371 / 0.59718** | 0.73245 / 0.59811 | 0.72792 / 0.60145 | 0.73176 / 0.59876 | 0.73241 / 0.59816 |
| **`MiniBooNE`** (`359990`) | AUC ↑ / LL ↓ | 0.98561 / 0.13682 | 0.98578 / 0.13595 | 0.98718 / 0.12902 | **0.98723 / 0.12884** | 0.98705 / 0.12959 | 0.98576 / 0.14659 | 0.98576 / 0.27349 | 0.98491 / 0.14064 |
| **`diamonds`** (`233211`) | RMSE ↓ / R² ↑ | 491.22 / 0.98442 | 490.48 / 0.98447 | **466.90 / 0.98593** | 468.01 / 0.98586 | 623.42 / 0.97491 | 487.55 / 0.98465 | 484.52 / 0.98484 | 480.19 / 0.98511 |
| **`house_16H`** (`359952`) | RMSE ↓ / R² ↑ | 28,866 / 0.67812 | 28,657 / 0.68276 | 27,366 / 0.71070 | 27,229 / 0.71359 | **27,164 / 0.71496** | 28,882 / 0.67777 | 29,046 / 0.67410 | 29,006 / 0.67500 |
| **`adult`** (`359983`) | AUC ↑ / LL ↓ | 0.93160 / 0.27175 | 0.93171 / 0.27153 | **0.93286 / 0.26942** | 0.93283 / 0.26944 | 0.93274 / 0.26951 | 0.93269 / 0.26943 | 0.93223 / 0.27070 | 0.93211 / 0.27074 |
| **`bank-marketing`** (`359982`) | AUC ↑ / LL ↓ | 0.93503 / 0.19532 | 0.93570 / 0.19449 | 0.94092 / 0.18807 | **0.94098 / 0.18800** | 0.94031 / 0.18852 | 0.93930 / 0.19143 | 0.93661 / 0.19354 | 0.93921 / 0.19070 |

---

## 4. Full Lifecycle Speed Comparison: Data, Training, Optimization, Compilation & Inference

### 4.1 End-to-End Speed & Artifact Footprint vs. Live SOTA AutoML (Same Machine, 90:10 Splits)

| Dataset *(10% test rows)* | System | Fit Time | Disk Size | `N=1` Latency | `N=64` Latency | Full Test Latency | Throughput *(rows/s)* |
|---|---|---:|---:|---:|---:|---:|---:|
| **`airlines`** *(53,939)* | **Falcata Fast** | **39.2 s** | 26.9 MB | 0.299 ms | **0.065 ms** | **10.59 ms** *(CUDA)* | **5.09M /s** |
| | **Falcata Full** | 254.7 s | 87.9 MB | **0.041 ms** | 0.162 ms | 45.44 ms *(CUDA)* | 1.19M /s |
| | AutoGluon `medium` | 121.3 s | 1,434 MB | 649.8 ms | 660.3 ms | 948.6 ms | 56.9K /s |
| | AutoGluon `best` | 241.6 s | 188.3 MB | 160.4 ms | 172.6 ms | 2,971.6 ms | 18.2K /s |
| | FLAML 2.8 | 171.5 s | 0.8 MB | 3.87 ms | 4.12 ms | 21.0 ms | 2.57M /s |
| **`MiniBooNE`** *(13,007)* | **Falcata Fast** | **45.3 s** | 12.7 MB | **0.219 ms** | **0.054 ms** | **3.10 ms** *(CUDA)* | **4.20M /s** |
| | **Falcata Full** | 209.7 s | 30.9 MB | 0.578 ms | 0.090 ms | 8.10 ms *(CUDA)* | 1.61M /s |
| | AutoGluon `medium` | 120.2 s | 1,495 MB | 18.72 ms | 20.81 ms | 187.3 ms | 69.4K /s |
| | AutoGluon `best` | 241.3 s | 1,236 MB | 1,497.8 ms | 1,665.5 ms | 2,606.6 ms | 5.0K /s |
| | FLAML 2.8 | 125.4 s | 3.7 MB | 2.95 ms | 3.90 ms | 18.3 ms | 711K /s |
| **`higgs`** *(9,805)* | **Falcata Fast** | **40.0 s** | 10.4 MB | 0.244 ms | **0.076 ms** | **1.95 ms** *(CUDA)* | **5.03M /s** |
| | **Falcata Full** | 187.6 s | 55.6 MB | **0.039 ms** | 0.112 ms | 8.55 ms *(CUDA)* | 1.15M /s |
| | AutoGluon `medium` | 93.2 s | 2,474 MB | 18.34 ms | 48.01 ms | 104.3 ms | 94.0K /s |
| | AutoGluon `best` | 241.0 s | 5,020 MB | 4,878.8 ms | 5,029.1 ms | 7,613.9 ms | 1.3K /s |
| | FLAML 2.8 | 124.5 s | 1.3 MB | 1.79 ms | 1.82 ms | 4.2 ms | 2.33M /s |
| **`adult`** *(4,885)* | **Falcata Fast** | **19.5 s** | 3.7 MB | **0.130 ms** | **0.063 ms** | **0.69 ms** *(CUDA)* | **7.08M /s** |
| | **Falcata Full** | 87.8 s | 9.0 MB | 0.294 ms | 0.071 ms | 1.30 ms *(CUDA)* | 3.76M /s |
| | AutoGluon `medium` | 120.1 s | 1,423 MB | 12.47 ms | 13.25 ms | 30.1 ms | 162K /s |
| | AutoGluon `best` | 242.9 s | 1,740 MB | 146.6 ms | 157.4 ms | 437.2 ms | 11.2K /s |
| | FLAML 2.8 | 182.9 s | 4.3 MB | 5.49 ms | 6.53 ms | 12.3 ms | 397K /s |
| **`electricity`** *(4,532)* | **Falcata Fast** | **23.2 s** | 8.5 MB | 0.250 ms | **0.076 ms** | **0.92 ms** *(CUDA)* | **4.93M /s** |
| | **Falcata Full** | 214.1 s | 41.7 MB | **0.051 ms** | 0.125 ms | 4.46 ms *(CUDA)* | 1.02M /s |
| | AutoGluon `medium` | 107.8 s | 1,306 MB | 34.26 ms | 34.88 ms | 74.0 ms | 61.2K /s |
| | AutoGluon `best` | 244.4 s | 2,262 MB | 2,470.1 ms | 2,460.9 ms | 4,687.1 ms | 1.0K /s |
| | FLAML 2.8 | 120.4 s | 1.4 MB | 2.41 ms | 2.67 ms | 3.5 ms | 1.29M /s |
| **`bank-marketing`** *(4,522)* | **Falcata Fast** | **19.1 s** | 16.3 MB | **0.221 ms** | **0.076 ms** | **1.19 ms** *(CUDA)* | **3.80M /s** |
| | **Falcata Full** | 84.1 s | 17.0 MB | 0.429 ms | 0.080 ms | 1.81 ms *(CUDA)* | 2.50M /s |
| | AutoGluon `medium` | 81.3 s | 792.7 MB | 18.22 ms | 19.30 ms | 48.2 ms | 93.8K /s |
| | AutoGluon `best` | 243.0 s | 1,496 MB | 1,981.0 ms | 2,365.6 ms | 3,069.6 ms | 1.5K /s |
| | FLAML 2.8 | 121.0 s | 0.2 MB | 5.40 ms | 5.49 ms | 8.0 ms | 565K /s |
| **`diamonds`** *(5,394)* | **Falcata Fast** | **16.7 s** | 7.5 MB | **0.229 ms** | **0.063 ms** | **1.26 ms** *(CUDA)* | **4.28M /s** |
| | **Falcata Full** | 110.3 s | 24.3 MB | 0.815 ms | 0.100 ms | 3.29 ms *(CUDA)* | 1.64M /s |
| | AutoGluon `medium` | 120.4 s | 1,249 MB | 704.6 ms | 1,105.3 ms | 1,198.5 ms | 4.5K /s |
| | AutoGluon `best` | 240.7 s | 1,497 MB | 1,755.1 ms | 1,767.0 ms | 2,481.3 ms | 2.2K /s |
| | FLAML 2.8 | 121.4 s | 3.9 MB | 3.49 ms | 4.50 ms | 10.8 ms | 499K /s |
| **`house_16H`** *(2,279)* | **Falcata Fast** | **21.4 s** | 6.2 MB | **0.175 ms** | **0.076 ms** | **0.44 ms** *(CUDA)* | **5.18M /s** |
| | **Falcata Full** | 104.2 s | 25.5 MB | 0.498 ms | 0.076 ms | 1.29 ms *(CUDA)* | 1.77M /s |
| | AutoGluon `medium` | 120.3 s | 885.3 MB | 15.37 ms | 17.30 ms | 31.5 ms | 72.3K /s |
| | AutoGluon `best` | 240.1 s | 2,204 MB | 1,892.0 ms | 2,052.9 ms | 3,408.3 ms | 0.7K /s |
| | FLAML 2.8 | 129.9 s | 24.1 MB | 2.48 ms | 7.74 ms | 18.6 ms | 123K /s |
| **`superconduct`** *(2,127)* | **Falcata Fast** | **35.0 s** | 7.6 MB | 0.256 ms | **0.064 ms** | **0.61 ms** *(CUDA)* | **3.49M /s** |
| | **Falcata Full** | 184.0 s | 51.8 MB | **0.052 ms** | 0.149 ms | 2.86 ms *(CUDA)* | 744K /s |
| | AutoGluon `medium` | 119.6 s | 705.5 MB | 369.8 ms | 398.8 ms | 468.5 ms | 4.5K /s |
| | AutoGluon `best` | 241.3 s | 2,012 MB | 2,167.2 ms | 2,302.0 ms | 2,979.9 ms | 0.7K /s |
| | FLAML 2.8 | 120.1 s | 11.2 MB | 17.69 ms | 17.74 ms | 18.4 ms | 116K /s |
| **`california`** *(2,064)* | **Falcata Fast** | **20.4 s** | 7.3 MB | **0.216 ms** | **0.053 ms** | **0.53 ms** *(CUDA)* | **3.89M /s** |
| | **Falcata Full** | 125.8 s | 21.1 MB | 0.633 ms | 0.076 ms | 1.18 ms *(CUDA)* | 1.75M /s |
| | AutoGluon `medium` | 120.0 s | 876.3 MB | 16.93 ms | 19.15 ms | 32.9 ms | 62.7K /s |
| | AutoGluon `best` | 239.6 s | 2,303 MB | 2,405.6 ms | 3,258.1 ms | 4,142.9 ms | 0.5K /s |
| | FLAML 2.8 | 120.3 s | 0.8 MB | 1.41 ms | 1.62 ms | 1.9 ms | 1.09M /s |

*(Note: Even on **CPU-only 24 threads** without touching the GPU, `Falcata Full` runs full 10% test inference in `44–148 ms` on 7/10 datasets and `265–1,668 ms` on the largest 100K–539K datasets — still **21.5× faster** gmean than AutoGluon `best_quality`!)*

### 4.2 Falcata Stage-by-Stage Lifecycle Breakdown (`diverse_trees_full_2500r`)

Over **98%** of Falcata's wall time goes straight into GPU tree learning — data prep, oblique projections, C++ sparse optimization, and single-`Booster` compilation together take **< 2% of total runtime**:

| Dataset | Data + Oblique Fit | GPU Zoo Training *(trees/s)* | C++ Sparse Selection | Single-Booster Compile | `optimal` / `dynamic` Plan | Trees Trained → Kept *(Pruned %)* | Selected Families |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`airlines`** | 0.37 s | 249.8 s *(775 /s)* | 3.465 s | 0.580 s | 2.13 s / 3.31 s | `193,634 → 36,994` (**80.9%**) | 6 / 26 |
| **`MiniBooNE`** | 0.17 s | 207.5 s *(452 /s)* | 1.850 s | 0.091 s | 0.67 s / 1.45 s | `93,737 → 32,693` (**65.1%**) | 6 / 24 |
| **`higgs`** | 0.09 s | 186.6 s *(441 /s)* | 0.700 s | 0.138 s | 1.24 s / 2.51 s | `82,312 → 39,454` (**52.1%**) | 9 / 24 |
| **`adult`** | 0.04 s | 86.9 s *(727 /s)* | 0.645 s | 0.049 s | 0.21 s / 0.55 s | `63,207 → 18,268` (**71.1%**) | 8 / 26 |
| **`electricity`** | 0.04 s | 213.4 s *(1,043 /s)* | 0.444 s | 0.166 s | 1.04 s / 2.32 s | `222,735 → 48,556` (**78.2%**) | 4 / 26 |
| **`bank-marketing`** | 0.04 s | 83.2 s *(655 /s)* | 0.798 s | 0.076 s | 0.40 s / 0.83 s | `54,484 → 21,325` (**60.9%**) | 9 / 26 |
| **`diamonds`** | 0.05 s | 109.9 s *(899 /s)* | 0.139 s | 0.083 s | 0.58 s / 1.33 s | `98,945 → 36,651` (**63.0%**) | 9 / 26 |
| **`house_16H`** | 0.03 s | 104.0 s *(751 /s)* | 0.086 s | 0.090 s | 0.59 s / 1.22 s | `78,121 → 22,901` (**70.7%**) | 5 / 24 |
| **`superconduct`** | 0.03 s | 183.8 s *(801 /s)* | 0.089 s | 0.164 s | 1.14 s / 2.69 s | `147,287 → 56,407` (**61.7%**) | 8 / 24 |
| **`california`** | 0.02 s | 125.6 s *(980 /s)* | 0.085 s | 0.080 s | 0.50 s / 1.13 s | `123,168 → 25,532` (**79.3%**) | 5 / 24 |

### 4.3 Impact of PR #884 Lossless Compression & Auto-Routing

Every compressed model verified **`< 5e-7` max abs diff** (`0.000000` rounded to 6 decimals in the JSON) against the uncompressed native C++ `Booster` across CPU and CUDA (table below reports `compression="dynamic"` speedups; static `"optimal"` can occasionally regress on small-batch GPU when choosing `compiler-fil`, so `"dynamic"` is recommended when calibration data is available):

| Model Regime | Dataset | Trees (`L≤64` / `L>64`) | `optimal` / `dynamic` CPU Backend | CPU 1T Speedup | CPU 24T Speedup | `N=1` Latency *(auto)* | Full Test *(auto)* | `.txt → .flca` Ratio |
|---|---|---:|---|---:|---:|---:|---:|---:|
| **Shallow GBDT** *(single 5-fold)* | `adult` | 1,785 / 0 | `rapidscorer` / **`v-quickscorer`** | **2.36×** | **2.03×** | `0.013 ms` | `0.14 ms` *(CUDA)* | **13.5×** |
| **Shallow GBDT** *(single 5-fold)* | `diamonds` | 3,585 / 0 | `rapidscorer` / **`v-quickscorer`** | **2.29×** | **2.09×** | `0.018 ms` | `0.23 ms` *(CUDA)* | **11.0×** |
| **Shallow GBDT** *(single 5-fold)* | `house_16H` | 2,373 / 0 | `rapidscorer` / **`v-quickscorer`** | **2.03×** | **1.78×** | `0.025 ms` | `0.09 ms` *(CUDA)* | **10.4×** |
| **Shallow GBDT** *(single 5-fold)* | `california` | 5,643 / 0 | `rapidscorer` / **`v-quickscorer`** | **1.75×** | **1.97×** | `0.060 ms` | `0.17 ms` *(CUDA)* | **11.2×** |
| **Shallow GBDT** *(single 5-fold)* | `bank-marketing` | 1,651 / 0 | `rapidscorer` / **`v-quickscorer`** | **1.64×** | **1.33×** | `0.013 ms` | `0.12 ms` *(CUDA)* | **13.6×** |
| **Mixed Diverse Zoo** *(axis-aligned)* | `california` | 27,210 / 12,704 | **`hybrid`** / **`hybrid`** | **1.26×** | **1.20×** | **`0.037 ms`** | `1.38 ms` *(CUDA)* | **11.0×** |
| **Mixed Diverse Zoo** *(axis-aligned)* | `house_16H` | 15,084 / 12,318 | **`hybrid`** / **`hybrid`** | **1.23×** | **1.09×** | **`0.037 ms`** | `1.26 ms` *(CUDA)* | **10.5×** |
| **Mixed Diverse Zoo** *(axis-aligned)* | `MiniBooNE` | 20,227 / 8,927 | `hybrid` / `native-cpu` | `1.01×` | `1.03×` | `0.559 ms` | `4.55 ms` *(CUDA)* | **12.6×** |
| **Mixed Diverse Zoo** *(axis-aligned)* | `higgs` | 11,614 / 21,239 | `hybrid` / `native-cpu` | `1.00×` | `1.00×` | **`0.037 ms`** | `4.27 ms` *(CUDA)* | **12.6×** |
| **Mixed Diverse Zoo** *(+ ObliquePool)* | `airlines` | 9,906 / 27,088 | `native-cpu` / `native-cpu` | `1.00×` | `1.01×` | **`0.041 ms`** | `45.44 ms` *(CUDA)* | **10.6×** |

**Two insightful empirical findings from PR #884's empirical micro-tuner:**
1. **Self-Calibrated `N=1` GPU Routing on Massive Ensembles:** When an ensemble exceeds ~30K–50K trees (`airlines` 37K, `higgs` 39K, `electricity` 49K, `superconduct` 56K, `california` axis-aligned 40K), single-thread CPU evaluation takes **`0.84–2.62 ms`** per row, whereas RTX 5090 CUDA kernel launch + execution takes only **`37–52 µs`**. PR #884's C++ `DeviceCostModel` discovered this crossover empirically and routed even `N=1` requests to CUDA — cutting online single-row latency by **`23×–50×`** automatically!
2. **Axis-Aligned vs. Embedded `ObliquePool` Trade-Off:** On the 5 numeric datasets, disabling `ObliquePool` (`diverse_trees_axis_2500r`) trains **1.4×–1.6× faster** (`64–145 s` vs `104–210 s`), unlocks **`Hybrid` AVX2 QuickScorer CPU acceleration** on `california` (`1.26×` 1T / `1.20×` 24T) and `house_16H` (`1.23×` 1T / `1.09×` 24T; while `dynamic` safely kept `native-cpu` on `MiniBooNE`, `higgs`, and `superconduct`), enables **10.5×–12.6×** `.txt → .flca` (**1.18×–1.22×** vs. `.falb`) Painsky & Rosset entropy compression, and cuts GPU full-test latency up to **2.0×** (`higgs`: `8.55 ms → 4.27 ms`, `MiniBooNE`: `8.10 ms → 4.55 ms`) at a small quality cost (`MiniBooNE`: `-0.00003` AUC, `higgs`: `-0.00019` AUC, `superconduct`: `+0.0029` RMSE, `california`: `+0.0006` RMSE; larger on `house_16H`: `+342` RMSE where oblique splits carry major signal).

---

## 5. Which Tree Families Actually Drove the Gains?

Across all 10 datasets, **no single tree family dominated**, validating why training a structurally diverse zoo and sparsely selecting beats single-family tuning:

- **Most frequently selected families across 10 datasets (`diverse_trees_full_2500r`):**
  - `gbdt_deep` (`8/10`), **`oblique_gbdt_deep` (`7/10`)**, `gbdt_wide_leaves255` (`6/10`), **`et_gbdt_med` (`5/10`)**, **`et_gbdt_deep` (`5/10`)**, **`oblique_gbdt` (`4/10`)**, **`oblique_et_gbdt` (`4/10`)**, **`gbdt_path_smooth_pruned` (`4/10`)**, **`et_gbdt_bagged` (`4/10`)**.
- **Top #1 weighted family per dataset:**
  - `MiniBooNE`, `house_16H`, `superconduct`: **`oblique_et_gbdt`** (sparse oblique + Extra-Trees!)
  - `california`: **`oblique_gbdt`**
  - `higgs`: **`et_gbdt_deep`** (Extra-Trees GBDT!)
  - `electricity`: **`gbdt_cat_rand`** (TFDF categorical random search!)
  - `airlines`, `bank-marketing`: **`gbdt_wide_leaves255`**
  - `diamonds`: **`gbdt_deep`**
  - `adult`: **`gbdt_balanced`**

On **6 of 10 datasets**, the single highest-weighted family in the winning ensemble was one of Falcata's newly ported TFDF/Oblique tree variants (`oblique_et_gbdt`, `oblique_gbdt`, `et_gbdt_deep`, `gbdt_cat_rand`) rather than vanilla GBDT — and `ObliquePool` families survived selection on **all 10 of 10 datasets** (including `adult`, which retained `oblique_dart`).

---

## 6. Honest Assessment: Strengths, Gaps & Next Optimizations

### Where Falcata Diverse-Trees Only Shines
- **Production Serving SLA & Deployment Simplicity:** Single compiled native C++ `Booster` (zero PyTorch/Python runtime): `Full` ships in `9–88 MB` `.flca` with `0.039–0.815 ms` `N=1`, `1.18–45.4 ms` full test batch, and up to **3.77M rows/sec**; `Fast` ships in `3.7–26.9 MB` `.flca` with `0.130–0.299 ms` `N=1`, `0.44–10.6 ms` full test batch, and up to **7.05M rows/sec**. Compared to AutoGluon `best_quality`'s `0.2–5.0 GB` multi-framework directories and `147–4,879 ms` single-row latency, Falcata is **three to four orders of magnitude faster to serve** while landing within `~1–2%` median loss.
- **Large Tabular Datasets (`>100K` rows):** On 539K-row `airlines`, Falcata's pure-tree ensemble (`255 s` GPU) beats live AutoGluon `medium` (`120 s` CPU), live AutoGluon `best` (`240 s` CPU, 9 models), live FLAML (`120 s` CPU), and 1h AMLB AutoGluon `best`, while serving **`3,912×` faster at `N=1` and `65×` faster on the full test set** vs. live AutoGluon `best` (`15,800×` at `N=1` and `21×` full test vs. live `medium`).
- **Rapid Iteration (`preset="fast"`):** 16.7–45.3 seconds end-to-end training across all 10 datasets — beating 120s FLAML on 6/10 datasets in **5× less time**.

### Where Multi-Layer AutoML (`AutoGluon best_quality`) Still Leads
- On `electricity` (`LogLoss 0.13025` vs `0.15795`, `-17.5%`), `diamonds` (`RMSE 467.2` vs `490.5`, `-4.7%`), `house_16H` (`RMSE 27,377` vs `28,657`, `-4.5%`), and `bank-marketing` (`LogLoss 0.18555` vs `0.19449`, `-4.6%`), AutoGluon `best_quality` gains an extra **4.5%–17.5%** on primary loss from:
  1. **Multi-layer stacking (L2/L3)** over out-of-fold predictions (`WeightedEnsemble_L2/L3`), trading a multi-order-of-magnitude inference slowdown and much larger training directories for that final accuracy edge.
  2. **Cross-framework model diversity** (blending LightGBM, CatBoost, XGBoost, RF/XT, and neural models under fold bagging).

### High-Value Next Engineering Steps
1. **Fused `ObliquePool` + QuickScorer / `Hybrid` CPU Execution:** Right now `auto_compressor` falls back to `native-cpu` (`FlatForestF32`) whenever an embedded `ObliquePool` is present (all 10/10 Full ensembles). Projecting the batch through the embedded `ObliquePool` once into a contiguous buffer and then dispatching AVX2 `v-QuickScorer` / `Hybrid` on the projected features will unlock the full `1.3×–2.3×` CPU speedup on oblique diverse ensembles too.
2. **Native C++ Target/Ordered Categorical Encoding + Optional Pure-Tree L2 Stacker:** Adding native out-of-fold target encoding and an optional lightweight native C++ L2 tree stacker would close much of the remaining gap on `diamonds`, `bank-marketing`, and `house_16H` while keeping everything 100% pure C++/CUDA with zero PyTorch dependency.
