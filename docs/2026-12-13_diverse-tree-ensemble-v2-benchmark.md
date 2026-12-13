# DiverseEnsemble v2 AutoML Benchmark: GPU Bottleneck Fixes, Layer-2 Stacking, and Optional GPU TabM

**Date:** 2026-12-13
**Hardware:** NVIDIA GeForce RTX 5090 (32 GB VRAM), CUDA 13.5 (`sm_120`), PyTorch 2.14.0+cu130
**Baseline Comparison:** v1 DiverseEnsemble ([PR #869](https://github.com/MechaFauna-ai/Falcata/pull/869), [v1 analysis report](2026-12-13_diverse-tree-ensemble-automl-analysis.md))
**Protocol:** Identical 80/20 `train_test_split(..., random_state=42)` as v1; `preset="automl"`, `nfold=5`, `batch_mode="all_at_once"`, `oblique_projections=128`, `oblique_density=(2.0, 3.0, 5.0)`, `include_neural=True`, `stack_layer2=True`, `layer2_model="gbdt"`, `layer2_blend=True`, `layer2_holdout_frac=0.0` (AutoGluon-style same-fold K-fold stacking on 100% of training rows; note that PR `#874` defaults to `layer2_holdout_frac=0.15` for strictly disjoint outer meta-validation).

**PR Stack Evaluated:**
- **Stack 1/6 (PR #870, merged):** Non-quantized sparse batched GPU level histograms (eliminates the 22.5× `feature_fraction_bynode < 1.0` + categorical cliff).
- **Stack 2/6 (PR #871, merged):** Per-member raw-feature masks in `CUDAEnsembleTrainer`/`CPU`, multi-scale `ObliquePool(128, (2.0, 3.0, 5.0))`, and unified single-`Dataset` + single-`Booster` `DiverseEnsemble`.
- **Stack 3/6 (PR #872, merged):** Native 2-D `(num_oof_groups, num_data)` OOF output (`oof_predict_s == 0.0`) and dynamic slot-level work-stealing in `CUDAEnsembleTrainer`.
- **Stack 4/6 (PR #873, merged):** Breiman log-odds binary RF leaves (`rf_breiman_leaves=true`) and unconstrained deep GPU RF/ERT (`num_leaves=1024..2048, max_depth=-1`).
- **Stack 5/6 (PR #874, open for review):** Uncapped preset rounds (`automl`: 2,500 rounds / 100 ES + `gbdt_slow_lr015` 4,000 rounds / 120 ES), Layer-2 GBDT/linear stacker with L1+L2 blend, pluggable `ExternalModelSpec` protocol, and optional lazy-imported GPU `TabularTabM` (`k=16` BatchEnsemble MLP).
- **Stack 6/6 (this PR, open for review):** Reproducible v2 benchmark script (`benchmarks/diverse_ensemble_automl_v2.py`), full 10-dataset JSON results ([`2026-12-13_diverse-tree-ensemble-v2-results.json`](2026-12-13_diverse-tree-ensemble-v2-results.json) — recorded from the RTX 5090 run + matched-500r probe and packaged with run metadata), before-vs-after analysis, and official AMLB 2023Q2 SOTA comparison.

---

## Executive Summary

Across **all 10 real OpenML AutoML benchmarks** (6 binary classification + 4 regression), the **full v2 stack (`v2 Full: Trees + TabM + L2`) beats v1 (`nn_logistic` / `nn_ridge`) on 10/10 datasets on every primary and secondary metric** (zero regressions, with no per-dataset configuration picking):

- **Total scale trained:** **1,314,640 trees** (**2.73×** more trees than v1's **481,879**) + **50 GPU TabM neural networks** (5 folds × 10 datasets) + **10 Layer-2 GBDT stackers** in **33.5 minutes total** across all 10 datasets (**1.7–5.7 minutes per dataset** on a single RTX 5090).
- **Consistent Full-Stack (`Trees + TabM + L2`) accuracy gains over v1:**
  - **`electricity`:** Logloss **`0.21101 → 0.15607` (-26.04%)**, ROC-AUC **`0.97229 → 0.98486` (+0.01257)**
  - **`MiniBooNE`:** Logloss **`0.13218 → 0.12498` (-5.44%)**, ROC-AUC **`0.98650 → 0.98776` (+0.00126)**
  - **`house_16H`:** RMSE **`29,096 → 27,966` (-3.88%)**, R² **`0.69863 → 0.72158` (+0.02295)**
  - **`superconduct`:** RMSE **`8.8536 → 8.5855` (-3.03%)**, R² **`0.93190 → 0.93596` (+0.00406)**
  - **`california`:** RMSE **`0.12938 → 0.12607` (-2.56%)**, R² **`0.86719 → 0.87390` (+0.00671)**
  - **`bank-marketing`:** Logloss **`0.19610 → 0.19284` (-1.66%)**, ROC-AUC **`0.93477 → 0.93654` (+0.00176)**
  - **`higgs`:** Logloss **`0.52395 → 0.52023` (-0.71%)**, ROC-AUC **`0.81316 → 0.81606` (+0.00290)**
  - **`airlines` (539K rows):** Logloss **`0.60074 → 0.59712` (-0.60%)**, ROC-AUC **`0.72865 → 0.73294` (+0.00429)**
  - **`diamonds`:** RMSE **`520.41 → 518.05` (-0.45%)**, R² **`0.98296 → 0.98312` (+0.00015)**
  - **`adult`:** Logloss **`0.27490 → 0.27430` (-0.22%)**, ROC-AUC **`0.92961 → 0.92984` (+0.00023)**
- **Matched 500-round categorical GPU speedups:**
  - **`bank-marketing` (9 categoricals):** **`180.35s → 58.20s` (3.10× faster wall time; 218 → 807 trees/s = 3.70× throughput)**
  - **`adult` (8 categoricals):** **`133.09s → 59.04s` (2.25× faster wall time; 319 → 855 trees/s = 2.68× throughput)**
  - **`airlines` (539K rows, 4 categoricals):** `50.23s → 97.09s` (0.52× — see §2.1 & §5 for hypotheses and next-pass fixes).
  - **`oof_predict_s`:** **`0.000s`** on all datasets (native GPU 2-D OOF completely eliminated post-training CPU OOF prediction).
- **Component contributions:**
  - **Multi-scale `ObliquePool(128, (2, 3, 5))`** won non-zero selector weight on **10/10 datasets** (simple mean **26.6%** weight in trees-only ensembles, up to **65.5%** on `house_16H` and **47.6%** on `california`).
  - **GPU `TabularTabM`** won non-zero selector weight on **9/10 datasets** (winning the **#1 single-family weight** on `MiniBooNE` 0.373, `house_16H` 0.368, `diamonds` 0.325, `bank-marketing` 0.301, and `higgs` 0.214 in 14–46s) and was automatically pruned to **`0.000`** on `california` where trees dominated.
  - **Layer-2 GBDT stacker + L1/L2 blend** cost **0.6s–4.0s** per dataset and improved test error on **9/10 datasets** (up to **-0.0121 additional logloss** on `electricity`).
  - **Breiman log-odds binary RF leaves + deeper unconstrained RF/ERT** improved standalone binary RF/ERT logloss on 5/6 datasets (`adult`, `electricity`, `MiniBooNE` by 9.6%–27.2%; `higgs`, `airlines` by 1.1%–4.2%), while `bank-marketing` `rf_wide` regressed (`0.23863 → 0.25767`) at `num_leaves=2048, min_data_in_leaf=3`. Uncapped 2,500–4,000-round GBDTs + TabM still dominated final ensemble weights (RF/ERT won `0.034` weight on `superconduct` and `0.000` elsewhere).

---

## 1. End-to-End Accuracy: v1 vs v2 Ablation Progression

All numbers are strictly evaluated on the **identical 20% held-out test set** (`train_test_split(..., random_state=42)`). "Delta vs v1" compares **v2 Full (`Trees + TabM + L2`)** against **v1 (`#869`)** uniformly across every dataset (no per-dataset column picking):

- **v1 (`#869`):** 500-round capped `automl` tree zoo (`nn_logistic` / `nn_ridge`).
- **v2 Trees L1:** Pure-tree v2 (uncapped 2500/4000 rounds + multi-scale Oblique 128 + Breiman RF/ERT + unified single `Booster`).
- **v2 Trees + L2:** Pure-tree v2 + Layer-2 GBDT stacker blend (zero PyTorch dependency).
- **v2 Trees + TabM L1:** Layer-1 selector over trees + GPU `TabularTabM`.
- **v2 Full (T+TabM+L2):** Full v2 stack (trees + GPU `TabularTabM` + Layer-2 GBDT blend).

### 1.1 Binary Classification (6 OpenML Datasets)

| Dataset | Rows × Cols (Cats) | Metric | v1 (`#869`) | v2 Trees L1 | v2 Trees + L2 | v2 Trees + TabM L1 | v2 Full (T+TabM+L2) | Full Delta vs v1 |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **`adult`** | 48,842 × 14 (8) | Logloss | 0.27490 | 0.27431 | 0.27428 | 0.27438 | **0.27430** | **-0.22%** |
| | | ROC-AUC | 0.92961 | 0.92984 | 0.92983 | 0.92981 | **0.92984** | **+0.00023** |
| **`electricity`** | 45,312 × 8 (1) | Logloss | 0.21101 | 0.16835 | 0.15785 | 0.16815 | **0.15607** | **-26.04%** |
| | | ROC-AUC | 0.97229 | 0.98231 | 0.98450 | 0.98234 | **0.98486** | **+0.01257** |
| **`bank-marketing`** | 45,211 × 16 (9) | Logloss | 0.19610 | 0.19619 | 0.19390 | 0.19394 | **0.19284** | **-1.66%** |
| | | ROC-AUC | 0.93477 | 0.93475 | 0.93565 | 0.93605 | **0.93654** | **+0.00176** |
| **`higgs`** | 98,050 × 28 (0) | Logloss | 0.52395 | 0.52249 | 0.52168 | 0.52136 | **0.52023** | **-0.71%** |
| | | ROC-AUC | 0.81316 | 0.81432 | 0.81480 | 0.81527 | **0.81606** | **+0.00290** |
| **`MiniBooNE`** | 130,064 × 50 (0) | Logloss | 0.13218 | 0.13073 | 0.12970 | 0.12534 | **0.12498** | **-5.44%** |
| | | ROC-AUC | 0.98650 | 0.98672 | 0.98689 | 0.98773 | **0.98776** | **+0.00126** |
| **`airlines`** | 539,383 × 7 (4) | Logloss | 0.60074 | 0.59806 | 0.59773 | 0.59755 | **0.59712** | **-0.60%** |
| | | ROC-AUC | 0.72865 | 0.73193 | 0.73219 | 0.73252 | **0.73294** | **+0.00429** |

### 1.2 Regression (4 OpenML Datasets)

| Dataset | Rows × Cols (Cats) | Metric | v1 (`#869`) | v2 Trees L1 | v2 Trees + L2 | v2 Trees + TabM L1 | v2 Full (T+TabM+L2) | Full Delta vs v1 |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **`california`** | 20,640 × 8 (0) | RMSE | 0.12938 | 0.12692 | 0.12599 | 0.12692 | **0.12607** | **-2.56%** |
| | | R² | 0.86719 | 0.87220 | 0.87407 | 0.87220 | **0.87390** | **+0.00671** |
| **`diamonds`** | 53,940 × 9 (3) | RMSE | 520.41 | 523.35 | 522.11 | 518.58 | **518.05** | **-0.45%** |
| | | R² | 0.98296 | 0.98277 | 0.98285 | 0.98308 | **0.98312** | **+0.00015** |
| **`house_16H`** | 22,784 × 16 (0) | RMSE | 29,096 | 28,860 | 28,737 | 28,052 | **27,966** | **-3.88%** |
| | | R² | 0.69863 | 0.70351 | 0.70602 | 0.71987 | **0.72158** | **+0.02295** |
| **`superconduct`** | 21,263 × 79 (0) | RMSE | 8.8536 | 8.5918 | 8.5929 | 8.5840 | **8.5855** | **-3.03%** |
| | | R² | 0.93190 | 0.93587 | 0.93585 | 0.93599 | **0.93596** | **+0.00406** |

---

## 2. Speed, Throughput & Matched-500-Round Speedup Analysis

### 2.1 Apples-to-Apples Matched 500-Round Speedup (Same Tree Cap as v1)

Because full v2 uncaps `num_boost_round` from 500 to 2,500–4,000 (training **2.73×** more trees), `benchmarks/diverse_ensemble_automl_v2.py` also runs a matched-500-round probe (`oblique_projections=64`, `batch_mode="all_at_once"`) on the three categorical-heavy datasets from v1:

| Dataset | v1 Wall Time (`by_family`, 500r) | v2 Wall Time (`all_at_once`, 500r) | Speedup | v1 Throughput | v2 Throughput | v2 `oof_predict_s` |
|---|---:|---:|---:|---:|---:|---:|
| **`adult`** (8 cats) | 133.09s | **59.04s** | **2.25× faster** | 319 trees/s | **855 trees/s (2.68×)** | **0.000s** |
| **`bank-marketing`** (9 cats) | 180.35s | **58.20s** | **3.10× faster** | 218 trees/s | **807 trees/s (3.70×)** | **0.000s** |
| **`airlines`** (539K rows, 4 cats) | 50.23s | 97.09s | 0.52× (see hypotheses below) | 1,151 trees/s | 619 trees/s | **0.000s** |

**Why `adult` & `bank-marketing` accelerated 2.25×–3.10×:** PR `#870` eliminated the 22.5× non-quantized sparse categorical cliff for `feature_fraction_bynode < 1.0`, PR `#871` unified raw and oblique families onto one GPU `Dataset`, and PR `#872` packed heterogeneous families across up to 16 concurrent slots with native GPU 2-D OOF (`oof_predict_s = 0.000s`).

**Hypotheses for the `airlines` (539K rows) 0.52× regression in `all_at_once` (to be profiled in the next pass):**
1. PR `#873` raised `rf_wide` / `ert_deep` / `oblique_ert` from `num_leaves=127–255` (`max_depth=8–10`) to unconstrained `num_leaves=1024–2048` (`max_depth=-1, min_data_in_leaf=3`), substantially increasing per-tree leaf-growing work on 539K rows.
2. In `all_at_once` on a unified `[7 raw + 64 oblique]` Dataset with 539K rows, interleaving masked raw members and all-ones oblique members across 16 dynamic slots invokes `SetAllowedFeatures` on slot switches (clearing prefill metadata and device-level CUDA graphs) and increases concurrent memory/L2 footprint across 16 slots.

### 2.2 Full Uncapped v2 Wall-Time Breakdown (All 10 Datasets)

| Dataset | v1 Trees | v2 Trees Trained | Trees Wall (s) | Trees/s | TabM GPU (s) | Layer-2 (s) | Total v2 Wall (s) | Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `adult` | 42,318 | 71,752 | 91.19 | 796 | 15.84 | 0.93 | 107.97 | 12,765 |
| `electricity` | 53,500 | 243,215 | 226.17 | 1,078 | 28.97 | 1.94 | 257.08 | 15,307 |
| `bank-marketing` | 39,144 | 60,733 | 85.92 | 713 | 14.54 | 0.67 | 101.13 | 14,696 |
| `higgs` | 48,394 | 89,718 | 193.06 | 467 | 13.79 | 1.60 | 208.45 | 16,885 |
| `MiniBooNE` | 48,500 | 100,271 | 214.34 | 473 | 18.75 | 1.73 | 234.82 | 19,201 |
| `airlines` | 53,500 | 211,050 | 262.86 | 816 | 75.83 | 3.98 | 342.67 | 15,919 |
| `california` | 48,445 | 137,909 | 133.05 | 1,039 | 28.16 | 1.21 | 162.42 | 15,318 |
| `diamonds` | 52,392 | 116,239 | 117.41 | 993 | 46.27 | 1.04 | 164.72 | 15,109 |
| `house_16H` | 47,186 | 97,210 | 115.02 | 847 | 19.33 | 1.14 | 135.49 | 16,023 |
| `superconduct` | 48,500 | 186,543 | 215.20 | 868 | 37.90 | 0.58 | 253.68 | 18,965 |
| **Total (Agg. Rate)** | **481,879** | **1,314,640** | **1,654.2s** | **800** *(agg.)* | **299.4s** | **14.8s** | **1,968.4s** | **19,201 max** |

*(Note: Per-row `Trees/s` divides `v2 Trees Trained` by `trees_only_train_s`; on that same definition, aggregate throughput is `1,314,640 / 1,643.1s = 800 trees/s` (`795 trees/s` against `1,654.2s` trees wall time, and `809 trees/s` unweighted mean across the 10 datasets). The total script wall time of `2,007.5s` / 33.5 min also includes test-set evaluation and independent trees-only Layer-2 ablation runs.)*

Notice how inexpensive the neural and Layer-2 additions are relative to tree training:
- **5-fold GPU `TabularTabM` (`k=16` BatchEnsemble MLP):** **13.8s–46.3s** on 20K–130K rows (`75.8s` on 539K `airlines`) — **15.2% of total fit time**.
- **5-fold GPU Layer-2 GBDT stacker:** **0.58s–3.98s** (**0.75% of total fit time**) while improving test error on 9/10 datasets.

---

## 3. Family Diversity, Breiman RF/ERT & Selector Weight Diagnostics

| Dataset | Oblique Weight (Trees-only) | Oblique Weight (Trees+TabM) | `tabm_neural` Weight | RF/ERT Weight | `rf_wide` Logloss (v1 → v2) | `ert_deep` Logloss (v1 → v2) | Top 3 Families (Trees+TabM L1) |
|---|---:|---:|---:|---:|---:|---:|---|
| `adult` | 0.087 | 0.072 | 0.035 | 0.000 | 0.33530 → **0.30301** | 0.34509 → **0.30860** | `gbdt_shallow` (0.287), `gbdt_deep` (0.184), `gbdt_stumps_d3` (0.174) |
| `electricity` | 0.130 | 0.099 | 0.054 | 0.000 | 0.43386 → **0.34030** | 0.47134 → **0.41361** | `gbdt_cat_rand` (0.506), `gbdt_deep` (0.236), `gbdt_path_smooth_pruned` (0.166) |
| `bank-marketing` | 0.085 | 0.066 | **0.301** | 0.000 | 0.23863 → 0.25767 | 0.24306 → **0.23150** | **`tabm_neural` (0.301)**, `gbdt_slow_lr015` (0.282), `gbdt_deep` (0.192) |
| `higgs` | 0.312 | 0.217 | **0.214** | 0.000 | 0.59923 → **0.57379** | 0.59244 → **0.57040** | **`tabm_neural` (0.214)**, `et_gbdt_deep` (0.166), `gbdt_wide_leaves255` (0.152) |
| `MiniBooNE` | 0.236 | 0.109 | **0.373** | 0.000 | 0.24227 → **0.17636** | 0.24579 → **0.18076** | **`tabm_neural` (0.373)**, `et_gbdt_med` (0.196), `et_gbdt_bagged` (0.130) |
| `airlines` | 0.320 | 0.349 | **0.209** | 0.000 | 0.62811 → **0.61348** | 0.64151 → **0.63443** | `gbdt_wide_leaves255` (0.362), **`tabm_neural` (0.209)**, `oblique_gbdt_deep` (0.198) |
| `california` | **0.476** | **0.476** | 0.000 | 0.000 | — | — | **`oblique_gbdt` (0.287)**, `gbdt_wide_leaves255` (0.259), `gbdt_deep` (0.199) |
| `diamonds` | 0.222 | 0.202 | **0.325** | 0.000 | — | — | **`tabm_neural` (0.325)**, `gbdt_balanced` (0.184), `oblique_gbdt` (0.107) |
| `house_16H` | **0.655** | **0.389** | **0.368** | 0.000 | — | — | **`tabm_neural` (0.368)**, `oblique_gbdt_deep` (0.204), `oblique_et_gbdt` (0.161) |
| `superconduct` | 0.134 | 0.123 | 0.102 | **0.034** | — | — | `et_gbdt_deep` (0.263), `et_gbdt_bagged` (0.225), `gbdt_wide_leaves255` (0.182) |

### Key Takeaways from Family Diagnostics

1. **Multi-scale `ObliquePool(128, (2, 3, 5))` is a consistent winner (10/10 datasets):** Unlike v1's single-scale 64-projection pool, multi-scale sparse linear projections captured 8.5%–65.5% of total ensemble weight in trees-only mode (simple mean **26.6%**, including **32.0%** on categorical-heavy `airlines`, rising to **34.9%** alongside TabM).
2. **Heterogeneous tree + neural diversity (`TabularTabM`) unlocks gains trees alone did not reach:** Comparing pure `Trees L1` directly against `Trees + TabM L1` (isolating `TabM` without Layer-2), adding a single 16-head GPU `TabularTabM` (14–46s) delivered substantial further error reductions on **`MiniBooNE` (-4.12% logloss)**, **`house_16H` (-2.80% RMSE)**, **`bank-marketing` (-1.15% logloss)**, **`diamonds` (-0.91% RMSE)**, and **`higgs` (-0.22% logloss)** — while native C++ non-negative selection automatically pruned it to `0.000` on `california`.
3. **Breiman log-odds leaves + deeper unconstrained RF/ERT improved most standalone forests, but uncapped GBDT + TabM still dominate ensemble weight:** Combining Breiman log-odds leaves with unconstrained `num_leaves=1024..2048` cut standalone `rf_wide` / `ert_deep` logloss by **9.6%–27.2%** on `adult`, `electricity`, and `MiniBooNE`, and by **1.1%–4.2%** on `higgs` and `airlines`. On `bank-marketing`, `ert_deep` improved (`0.24306 → 0.23150`) while `rf_wide` regressed (`0.23863 → 0.25767`, +8.0%), indicating that `num_leaves=2048, min_data_in_leaf=3` overfits that dataset's sparse categoricals. Note that v2 changed both leaf estimation and tree depth/leaf limits together; isolated leaf-formula ablation is reported in PR `#873`. Against 2,500–4,000-round GBDTs + TabM, RF/ERT won weight only on `superconduct` (`0.034`).
4. **End-to-end AutoML profile:** All 10 datasets completed in **1.7–5.7 minutes** on 1 GPU, while pure-tree ensembles (`Trees L1`) still compile into a single pruned native C++ `Booster` with zero Python/PyTorch inference dependency.

---

## 4. Comparison vs. Published AutoML SOTA (Official AMLB 2023Q2 & Modern TabArena Context)

Six of our ten OpenML datasets appear verbatim as official tasks in the **AutoML Benchmark (AMLB 2023Q2; Gijsbers et al., JMLR 2024; `PGijsbers/amlb-results`, `data/amlb_2023Q2.csv`, deduplicated 10-fold means)**. (`electricity`, `california`, and `superconduct` are not in `amlb_2023Q2.csv`, and AMLB's `Higgs` task `360114` uses 1M rows rather than OpenML `23512`'s 98K subset, so it is excluded below.)

> **Protocol Caveats (Directional Comparison, Not Controlled Hardware Head-to-Head):**
> - **Split:** AMLB evaluates **10-fold CV** (90% train / 10% test per fold), whereas Falcata v2 uses a single **80/20** split (11% fewer training rows, 2× larger test fold per predict call).
> - **Hardware & Time-Budget Protocol:** Official AMLB runs on **8 vCPU AWS `m5.2xlarge`** under fixed **`1h8c_gp3` and `4h8c_gp3` wall-time budgets** — time-budgeted frameworks like AutoGluon, FLAML, and H2O are designed to fill their allotted budget (51–62 min in 1h runs), whereas Falcata v2 stops upon convergence on **1× RTX 5090 GPU** (1.7–5.7 min). Training speed ratios below therefore compare GPU time-to-convergence against fixed 1h/4h CPU AutoML budgets rather than matched-compute convergence. Similarly, AMLB's `predict_duration` measures end-to-end test prediction on 8 vCPU and may include framework-specific preprocessing or model-loading overhead.
> - **AutoGluon presets:** `AutoGluon_benchmark` is AutoGluon's `best_quality` multi-layer bagged stacker (LightGBM + CatBoost + XGBoost + neural nets + RF/XT); `AutoGluon_hq` is `high_quality`.

### 4.1 Predictive Performance vs. Official Published AMLB 2023Q2

| Dataset (OpenML Task) | Metric | **Falcata v2 Full** *(1.7–5.7 min, 1 GPU)* | AutoGluon `best` *(1h, 8 CPU)* | AutoGluon `best` *(4h, 8 CPU)* | AutoGluon `high` *(1h, 8 CPU)* | LightAutoML *(1h, 8 CPU)* | FLAML *(1h, 8 CPU)* | H2OAutoML *(1h, 8 CPU)* |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`house_16H`** (`359952`) | RMSE ↓ / R² ↑ | **27,966 / 0.72158** | 28,053 / 0.71702 | 28,012 / 0.71786 | 28,363 / 0.71078 | 29,410 / 0.68919 | 29,402 / 0.68920 | 29,479 / 0.68750 |
| **`airlines`** (`189354`, 539K) | AUC ↑ / LL ↓ | **0.73294 / 0.59712** | 0.73250 / 0.59789 | **0.73346** / 0.59715 | 0.73233 / 0.59799 | 0.72679 / 0.60210 | 0.73116 / 0.59906 | 0.73116 / 0.59909 |
| **`MiniBooNE`** (`359990`, 130K) | AUC ↑ / LL ↓ | 0.98776 / 0.12498 | 0.98860 / 0.12097 | **0.98863 / 0.12085** | 0.98841 / 0.12210 | 0.98759 / 0.13443 | 0.98742 / 0.17261 | 0.98703 / 0.12973 |
| **`diamonds`** (`233211`, 54K) | RMSE ↓ / R² ↑ | 518.05 / 0.98312 | **504.05 / 0.98402** | 504.54 / 0.98399 | 528.87 / 0.98234 | 522.14 / 0.98285 | 518.85 / 0.98307 | 515.99 / 0.98326 |
| **`adult`** (`359983`, 49K) | AUC ↑ / LL ↓ | 0.92984 / 0.27430 | 0.93165 / 0.27049 | 0.93165 / 0.27051 | 0.93152 / 0.27068 | **0.93194 / 0.26980** | 0.93168 / 0.27022 | 0.93111 / 0.27182 |
| **`bank-marketing`** (`359982`, 45K) | AUC ↑ / LL ↓ | 0.93654 / 0.19284 | **0.94085** / 0.18865 | 0.94084 / **0.18864** | 0.94059 / 0.18881 | 0.94033 / 0.18998 | 0.93740 / 0.19451 | 0.93848 / 0.19990 |

### 4.2 Training & Test Inference Speed vs. AutoGluon `best_quality` (AMLB 2023Q2)

| Dataset | Falcata v2 Train *(1 GPU, to convergence)* | AG `best` 1h Train *(8 CPU budget, Ratio)* | AG `best` 4h Train *(8 CPU budget, Ratio)* | Falcata v2 Predict *(20% test)* | AG `best` 1h Predict *(10% test)* | AG `best` 4h Predict *(10% test)* |
|---|---:|---:|---:|---:|---:|---:|
| **`house_16H`** | **2.26 min** (135s) | 58.5 min (**25.9×**) | 136.4 min (**60.4×**) | **0.17 s** (4,557 rows) | 23.13 s (**139×** wall / **279×** rows/s) | 55.75 s (**336×** wall) |
| **`airlines`** | **5.71 min** (343s) | 61.8 min (**10.8×**) | 238.8 min (**41.8×**) | **1.77 s** (107,877 rows) | 32.07 s (**18×** wall / **36×** rows/s) | 34.26 s (**19×** wall) |
| **`MiniBooNE`** | **3.91 min** (235s) | 50.9 min (**13.0×**) | 228.2 min (**58.3×**) | **0.58 s** (26,013 rows) | 25.84 s (**44×** wall / **88×** rows/s) | 99.40 s (**170×** wall) |
| **`diamonds`** | **2.75 min** (165s) | 56.9 min (**20.7×**) | 225.3 min (**82.1×**) | **0.22 s** (10,788 rows) | 33.96 s (**152×** wall / **303×** rows/s) | 148.22 s (**662×** wall) |
| **`adult`** | **1.80 min** (108s) | 53.9 min (**30.0×**) | 146.7 min (**81.5×**) | **0.30 s** (9,769 rows) | 5.55 s (**18×** wall / **36×** rows/s) | 14.12 s (**46×** wall) |
| **`bank-marketing`** | **1.69 min** (101s) | 55.9 min (**33.2×**) | 114.0 min (**67.6×**) | **0.20 s** (9,043 rows) | 15.16 s (**76×** wall / **152×** rows/s) | 30.17 s (**152×** wall) |

### 4.3 Where Falcata v2 Sits on the 2025–2026 SOTA Frontier

- **Where Falcata v2 matches or beats 1h–4h AMLB SOTA:** On **`house_16H`**, Falcata v2 beats both 1h and 4h AutoGluon `best_quality` on RMSE and R² while converging in **2.26 min** (vs 58.5–136.4 min CPU budgets) and serving test predictions in **0.17 s** (vs 23.1–55.8 s). On 539K-row **`airlines`**, Falcata v2 beats 1h AutoGluon `best_quality`, AutoGluon `high_quality`, LightAutoML, FLAML, and H2OAutoML while matching 4h AutoGluon `best_quality` logloss (`0.59712` vs `0.59715`) in **5.71 min**.
- **Mid-pack / competitive vs. 1h AMLB:** On **`MiniBooNE`**, Falcata v2 beats 1h LightAutoML, FLAML, and H2OAutoML on both AUC and logloss in **3.91 min**, while trailing all three AutoGluon configurations (`-0.00084` AUC / `+3.3%` logloss vs 1h `best_quality`). On **`diamonds`**, Falcata v2 beats 1h AutoGluon `high_quality`, LightAutoML, and FLAML in **2.75 min**, while trailing H2OAutoML (`515.99`) and AutoGluon `best_quality` (`504.05`, +2.8% RMSE gap).
- **Where a gap remains (categorical-heavy classification):** On **`adult`** and **`bank-marketing`** ROC-AUC, Falcata v2 trails all six 1h AMLB baselines — not just AutoGluon `best_quality` (`-0.0018` / `-0.0043` AUC), though on `bank-marketing` logloss (`0.19284`) it still outperforms 1h FLAML (`0.19451`) and 1h H2OAutoML (`0.19990`). These gaps are likely driven by (a) CatBoost ordered target statistics and categorical interactions, (b) 8-fold bagging + multi-layer (L2/L3) stacking with raw-feature `passthrough`, and (c) AMLB's larger 90% vs 80% training fold.
- **2025–2026 TabArena landscape:** Recent living benchmarks such as **TabArena** (Erickson et al., 2025, `arXiv:2506.16791`) show that tabular foundation models (`TabPFN-v2`, `TabICL`) and `AutoGluon 1.4–1.5 extreme` ensembles (combining GBDTs + `TabM` [Gorishniy et al., ICLR 2025, `arXiv:2410.24210`] + `RealMLP` + `TabPFN`) lead Elo rankings on small-to-medium IID datasets (≤10K–50K rows). On larger datasets (`50K–540K+` rows) and latency-sensitive serving, GPU GBDT + `TabM` stacking (as implemented in PRs `#870`–`#874`) offers a strong accuracy-vs-latency trade-off, and `ExternalModelSpec` leaves the door open to plugging in `TabPFN` or `RealMLP` as additional candidates when desired.

---

## 5. Next-Pass Engineering Opportunities Identified

1. **Profile & fix the `airlines` 539K-row `all_at_once` regression:** Profile `SetAllowedFeatures` slot-switch overhead vs unconstrained 2048-leaf RF/ERT cost on 539K rows. Candidate fixes: (a) skip `SetAllowedFeatures` when the incoming member mask matches the slot's cached mask, (b) group raw-masked vs unmasked oblique members into contiguous queue order to minimize mask transitions, and (c) tune/cap RF/ERT `num_leaves` on large datasets (or expose `include_rf=False` in `automl` for users optimizing pure GBDT+TabM speed).
2. **Layer-2 passthrough & multi-model Layer-2 zoo:** This benchmark evaluated `layer2_passthrough=False` with a single Layer-2 GBDT. Testing `layer2_passthrough=True` (passing top-importance raw features alongside Layer-1 OOFs) plus combining Layer-2 GBDT + Layer-2 TabM is a promising next step for datasets like `electricity` and `higgs`.
3. **Native multi-class support:** Extending `DiverseEnsemble` from binary/regression to native `multiclass` (using `CUDAMulticlassTrainer` + multi-class non-negative logloss selector) will cover the remaining OpenML/TabArena benchmark tasks.
