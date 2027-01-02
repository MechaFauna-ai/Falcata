# Apple Silicon & Metal Backend

Falcata ships a first-class, native **Apple Silicon Metal GPU backend** (`device_type="metal"` / `device="metal"`) engineered specifically for Apple's Unified Memory Architecture (UMA) across M1–M5+ GPUs (Apple7+ / Metal 3–4). All algorithms, kernels, and routing live in the C++/Objective-C++ core (`src/**/metal/`) and are exposed through the standard `FLC_*` C ABI — Python, R, Java/SWIG, and CLI callers share the exact same Metal implementation.

---

## Architecture & Apple Silicon UMA Design

Unlike discrete PCIe GPUs, Apple Silicon shares one coherent physical memory pool between CPU and GPU cores. Falcata's Metal backend exploits UMA throughout training and inference:

- **Unified Memory Architecture (`MTLResourceStorageModeShared`)**: Training packs binned dataset columns into shared UMA Metal buffers alongside quantized gradients and row indices so CPU and GPU cores operate on one coherent memory pool without PCIe transfers. In dense Metal inference, eligible page-aligned inputs are aliased directly via `newBufferWithBytesNoCopy` (falling back to multi-threaded `FastParallelMemcpy` into shared buffers when unaligned; Arrow inputs materialize dense temporary buffers).
- **Private GPU-only scratch buffers (`MTLResourceStorageModePrivate`)**: Intermediate partial histograms, device-tree frontiers, and bitonic-sort buffers use private GPU memory for full Apple GPU SLC (System Level Cache) and bandwidth utilization.
- **Zero-toolchain runtime MSL compilation**: Embedded Metal Shading Language (MSL) kernels compile at runtime via `MTLDevice newLibraryWithSource:` — only macOS Command Line Tools are required (no Xcode IDE or offline `xcrun metal` toolchain needed).
- **Decoupled availability probe & lazy PSOs**: `FLC_HasMetalPredictor` checks hardware availability (`Apple7+` GPU family) in microseconds without triggering shader JIT compilation. Compute pipeline states (`MTLComputePipelineState`) compile lazily per kernel family on first use, and optional disk caching is available via `FALCATA_METAL_BINARY_ARCHIVE=1` (or by setting `FALCATA_METAL_CACHE_DIR`).
- **Single-CB complete & selective device trees**: Eligible depth-limited (`2^max_depth <= num_leaves + 1`, depth ≤ 11) and selective leaf-wise (`num_leaves <= 1024`) trees execute split selection, row partitioning, histogram construction, sibling subtraction, and argmax reduction inside a **single Metal command buffer per tree** using indirect dispatches.
- **Training rounds that stay on the GPU**: For `regression` (L2), `huber`, `fair`, `poisson`, `gamma`, `tweedie`, `binary`, `cross_entropy`, `multiclass` and `multiclassova`, scores, gradients, trees and score updates all run on the GPU, and the next round is queued before the last one is read back. Bagging draws the same rows as on the CPU. GOSS takes its threshold over all rows, as on CUDA, while the CPU takes one per thread. Everything else, such as objectives that fit their leaf values again (`l1`, `quantile`, `mape`), ranking, custom objectives, DART and the focal variants of `binary`, computes gradients on the CPU and grows trees on the GPU. Except for custom objectives, a warning names the reason.
- **Whole trees per command buffer**: Trees grow level by level on the GPU, including leaf-wise trees: each level splits only the leaves that can still be part of the finished tree, and a last kernel replays the exact best-first order. Numerical features with more than 256 bins are searched as several columns of 256 bins. With `extra_trees` leaf-wise growth makes one split at a time; `feature_fraction_bylevel`, `interaction_constraints`, `zero_as_missing` or categorical features with more than 256 bins, and CEGB evaluate splits partly on the CPU.
- **Deterministic fixed-point integer histograms**: Metal training accumulates exact 32-bit (with automatic 64-bit promotion when overflow bounds require it) integer histograms and uses double-double (`float2`) split-gain math for tight numerical parity with FP64 CPU and CUDA paths.

---

## Hardware & Build Requirements

- **Hardware**: Apple Silicon Mac (M1, M2, M3, M4, M5 or newer — `MTLGPUFamilyApple7+`). Intel Macs are not supported.
- **OS & Compiler**: macOS 26 (Tahoe) with Xcode 26 / AppleClang Command Line Tools and Homebrew `libomp` (`brew install cmake libomp ninja`) is the primary supported baseline (older macOS versions still build with slower `std::to_chars`/`std::from_chars` text I/O).
- **Default CMake behavior**: With AppleClang on macOS `arm64`, CMake enables **`USE_METAL=ON` by default** (and `OFF` on other compilers or platforms).

### Building from Source

```bash
# Build and install the Python package with Metal enabled (default on Apple Silicon)
sh build-python.sh install --metal
# For a CPU-only macOS build instead:
# sh build-python.sh install --nometal
```

Or build the standalone shared library (`lib_falcata.dylib`) and CLI (`./falcata`) directly with CMake:

```bash
cmake -B build -S . -G Ninja -DUSE_METAL=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

*(If you also want to install the Python package against the precompiled `lib_falcata.dylib`, run `sh ./build-python.sh install --precompile` — note that `build-python.sh` removes the `./falcata` CLI binary from the repository root, so copy `./falcata` elsewhere first if you need both.)*

---

## Quick Start

### Training & Inference

```python
import falcata as flc
import numpy as np

rng = np.random.default_rng(42)
X_train = rng.standard_normal((100_000, 64)).astype(np.float32)
y_train = (X_train[:, 0] * 1.8 - X_train[:, 1] * 1.2 + rng.normal(0.0, 0.5, 100_000)).astype(np.float32)
X_test = rng.standard_normal((50_000, 64)).astype(np.float32)

dtrain = flc.Dataset(X_train, label=y_train, params={"device_type": "metal"})
booster = flc.train(
    {
        "objective": "regression",
        "device_type": "metal",
        "max_depth": 6,
        "num_leaves": 63,
        "learning_rate": 0.08,
        "quant_mode": "fixedpoint",  # or "none" / "stochastic"
    },
    dtrain,
    num_boost_round=100,
)

# Explicit Metal prediction (fast SIMD-tiled kernel)
preds_metal = booster.predict(X_test, device="metal")

# Automatic cost-model routing (CPU on tiny batches, Metal on large batches)
preds_auto = booster.predict(X_test)

# Bit-identical IEEE-754 tree-order summation matching device="cpu"
preds_exact = booster.predict(X_test, device="metal", deterministic=True)
```

---

## Feature & Estimator Coverage Matrix

### Core GBDT & Tree Modes (`device_type="metal"`)

| Feature / Mode | Metal Support | Details |
| --- | --- | --- |
| **Scalar Leaf-Wise GBDT** | Native | Complete & selective single-CB device trees, compact active views, `quant_mode` (`"none"`, `"fixedpoint"` with error feedback, `"stochastic"`), `quant_train_renew_leaf`, `post_prune_gamma`, forced splits, `extra_trees`, monotone constraints (`basic`, `intermediate`, `advanced`), categorical features (`max_cat_to_onehot`, `cat_random_search`), `feature_fraction_bylevel`, `feature_fraction_bynode`, `bagging`, `row_mult`, `oob_early_stopping_window`, and `refit`/`refit_many`. |
| **Concurrent Multiclass GBDT** | Native | Up to 4 concurrent Metal command queues sharing immutable dataset buffers across classes. |
| **Random Forests (`boosting="rf"`)** | Native | Concurrent multi-slot `MetalForestTrainer` (up to 6 slots), Breiman empirical log-odds binary leaves (`rf_breiman_leaves`), multiclass `class_share`. |
| **Oblivious (Symmetric) Trees** | Native | `tree_growth="oblivious"` via `MetalObliviousTreeTrainer` with oblivious CEGB and `feature_fraction_bylevel` support. |
| **Vector-Leaf & SketchBoost** | Native | `tree_mode="vector_leaf"` for `multi_regression`, `multi_quantile`, `multiclass`, `multiclassova`, `multi_label`, `ordinal_cdf`, and `distributional` (including arbitrary $T > 16$ SketchBoost, missing values, categoricals, bagging, and quantized modes; datasets exceeding 2M rows, 256 leaves, 256 bins, or 256 MiB of histograms fall back to CPU; multi-target vector-leaf `lambda_l1`, `path_smooth`, `max_delta_step`, `extra_trees`, `feature_fraction_bynode`, `post_prune_gamma`, `monotone_constraints`, `interaction_constraints`, `boosting="dart"`/`"rf"`, and per-target differing missing labels currently refuse Metal; `feature_fraction_bylevel` is refused for multi-target vector leaves on all devices). |
| **Sparse Columns** | Native | Zero-expansion CSR sparse column storage (`hist_sparse_cols_i32` / `hist_sparse_cols_long`) activated when sparse columns form a majority or save memory beyond 256 MiB. |
| **1-bit & 2-bit Packed Columns** | Native | Zero-expansion 1-bit (`0.125 B/val`) and 2-bit (`0.25 B/val`) storage (`flc.dataset_from_packed_bits`, `flc.read_plink_bed`, `FALCATA_MIN_DENSE_BIN_BITS=1`) with register-only zero-atomic multi-block Metal histogram kernels (`hist_subbyte_cols_i32` / `reduce_subbyte_partials_i32` / `hist_subbyte_cols_long`). |
| **Ultra-Wide $p \gg n$ Omics (`MetalWideTreeLearner`)** | Native | Column-parallel mtry-only histograms (`wide_bynode_histograms=True`) with native 1/2/4/8/16-bit decoding, parallel 256-bin SIMD prefix-sum split search, `feature_fraction_bylevel`, scalar-leaf `split_select_weights`, `always_split_variables`, `feature_groups`, `feature_group_weights` (unsupported with `tree_mode="vector_leaf"`), resident UMA slab, and bounded chunked streaming (`FALCATA_WIDE_GPU_COL_BUDGET_MB`). |
| **Advanced Tree Modes** | Native (hybrid predict for linear trees) | Era splitting (`era_split_mode`: `"mean"`, `"boltzmann"`, `"directional"`, `"directional_gain"`), sparse-oblique splits (`split_axis="sparse_oblique"` with parallel MHLD), Honest Trees (`honest=True` with GPU honest split & routing), piecewise-linear trees (`linear_tree=True`, `linear_split_gain=True` — trained on Metal; linear-tree prediction runs on CPU), PGBM leaf variance (`pgbm_leaf_variance=True`), Langevin (`langevin=True`), and Nesterov AGB (`nesterov=True`). |
| **Objectives & Bioinformatics Losses** | Metal / Hybrid | `survival_aft`, `survival_cox`, and `negbin` (`negative_binomial`) compute gradients natively on Metal, and count deviance metrics (`poisson`, `gamma`, `mean_gamma`, `tweedie`, `negbin`) run on Metal from 16,384 rows for identity/exp output transforms (CPU otherwise). All other standard objectives (regression, binary, `cross_entropy` soft labels, focal, ASL, LDAM, multiclass, `ordinal_cdf`, ranking, `poisson`, `tweedie`, `gamma`, offset/exposure `init_score`) and `metric="pearson"` evaluate gradients/metrics on the CPU and feed native Metal tree growth. |

### Standalone Estimators, Ensembles & Utilities on Metal

| Component | Metal Support | `device="auto"` Crossover Behavior |
| --- | --- | --- |
| **Batched Ensembles & CV (`Ensemble`, `DiverseEnsemble`, `flc.cv`)** | Native (`FLC_EnsembleTrainMetalEx3`) | Concurrent shared-dataset Metal training (`device_type="metal"`): `Ensemble` and `DiverseEnsemble` support L2 regression, binary, `cross_entropy` soft labels, focal, multiclass, and fused Metal ensemble aggregation (`FLC_BoosterPredictEnsembleAggMetal`); `DiverseEnsemble` additionally supports `ModelSpec(target_transform=...)` (`asinh`, `clip`, `clip_excess`), `ModelSpec(signed_magnitude=True)`, and Metal Tomek cleaning (`find_tomek_links`). `flc.cv(batched=True)` supports L2 regression, binary, focal, multiclass, and ranking (query-aligned folds, single `eval_at`, no position debiasing); `cross_entropy` falls back to the legacy CV loop. |
| **Neural Tabular Zoo (`NeuralTabularModel`)** | Native (`FLC_NeuralTabularFitCVEx2`, `FLC_NeuralTabularPredictEx2`) | Native Metal TabM-mini batch-ensemble MLP training and prediction (`device_type="metal"` / `"auto"`); `auto` tries Metal whenever CUDA is unavailable for fitting and routes prediction to Metal at `>= 256` rows. |
| **Embedded Feature Pools (`ObliquePool`, `CatCTRPool`, `FeaturePool`)** | Native transforms / Hybrid fit (`FLC_ObliqueTransformMetal*`, `FLC_CatCTRTransformEx`, `FLC_FeaturePoolTransformEx`) | Pool fitting runs on CPU/CUDA (including ordered target-statistic views via `CatCTRPool.fit_ordered_perms`). Standalone transforms run natively on Metal (`auto` crossover applies to standalone transforms). Under explicit `Booster.predict(..., device="metal")`, eligible `CatCTRPool`/`FeaturePool` normal/raw predictions without `ObliquePool` or zero-threshold sanitization expand directly on Metal with zero host copy; `ObliquePool`, leaf/SHAP, and other embedded pools use hybrid host expansion (`device=None` auto-routing excludes embedded pools). |
| **Many-Target & Bio Orchestration (`fit_many`, `many_target_importance`, GRNBoost2, GENIE3, iRF, Feature Selection, Imputation, scDblFinder)** | Native | `fit_many` auto-routes to Metal when total work clears the GPU crossover; `many_target_importance` (C: `FLC_ManyTargetImportance`, powering GRNBoost2 & GENIE3) runs batched Metal tree growth with automatic CPU/Metal selection. |
| **Random Survival Forest (`RandomSurvivalForest`)** | Native | GPU-native risk-set log-rank split scoring & CHF/survival prediction; `auto` uses CPU for small forests and Metal when forest work exceeds crossover. |
| **Isolation Forest (`IsolationForest`)** | Native | GPU-native axis-aligned & sparse-oblique fitting (arbitrary `max_samples`, including `> 1024`) and scoring via `device_type="metal"` / `device_type="auto"`. |
| **Causal & Uplift Forests (`CausalForest`, `UpliftForest`)** | Native | GPU-native honest R-learner split scoring & prediction with calibrated `auto` CPU/Metal crossover. |
| **Ranger & Extra-Trees Forests (`FalcataRandomForest*`, `FalcataExtraTrees*`, `falcata.ranger`)** | Native (training) | Native Metal GPU training for both scikit-learn rules (`rules="sklearn"`, default) and ranger rules (`rules="ranger"`), covering all 7 split rules (`variance`, `gini`, `extratrees`, `maxstat`, `beta`, `hellinger`, `poisson`) with exact FP64 split scoring on `gini`, `variance`, and `extratrees` over accumulated sums (`auto` routes when `n_classes <= 4`, `1 <= max_depth <= 10`, `n >= 100000`, and `n * n_trees >= 10M` for `rules="sklearn"`, or `n_classes <= 4` and `n * n_trees >= 10M` / `n >= 65536 && n * n_trees >= 6M` for `rules="ranger"`), plus bit-exact Metal `geurts` extra-trees (`FalcataExtraTreesRegressor`, `FalcataExtraTreesClassifier`, `splitrule="geurts"`, `auto` routes when `n_classes <= 8` and `n * n_trees >= 15M` for `n >= 65536` or `>= 20M`). Prediction runs on CPU. |
| **Instance-Based Tree Uncertainty (`IBUGRegressor`)** | GPU-accelerated (`FLC_IBUGPredictEx`, `FLC_IBUGCalibrateEx`) | Metal computes leaf-affinity neighbor weights and posterior moments (`device="metal"` / `"auto"`); calibration searches variance candidates on the host from those GPU moments. |
| **Signed Hurdle Reconciliation (`reconcile_hurdle`)** | Native (`FLC_HurdleReconcileEx`) | GPU-native multi-seed hurdle probability pooling and mean-preserving reconciliation with explicit `device="metal"` (`device_mode=2`); `device="auto"` runs host arrays on CPU. |
| **Uncertainty & PGBM Prediction (`predict_virtual_ensemble`, `predict_pgbm`)** | Hybrid (Metal traversal) (`FLC_BoosterPredictVirtualEnsembleForMatEx`, `FLC_BoosterPredictPGBMForMatEx`) | Metal accelerates per-tree/leaf traversal (`device="metal"` / `"auto"`), while host OpenMP accumulates virtual-ensemble prefixes and PGBM leaf-variance propagation. |
| **Paired Group Bootstrap (`paired_group_bootstrap`)** | Native (`FLC_PairedGroupBootstrap`) | GPU-native resampled group-level RMSE and pooled Pearson bootstrap intervals (`device="metal"` / `"auto"`). |
| **Partial Dependence (`partial_dependence`)** | Native | GPU recursion and brute-force grid evaluation (`device="metal"` / `"auto"`); axis-aligned and categorical trees support both recursion and brute-force, while sparse-oblique models require `method="brute"` with background data (recursion raises a fatal error on oblique splits). |
| **Explainable Boosting Machines (`EBMRegressor`, `EBMClassifier`)** | Native | GPU-native cyclic boosting histograms and interaction screening (`device="metal"`), with calibrated `auto` crossover. |
| **Categorical-Set Forests (`CatSetForest`)** | Native | GPU-native subset-membership histograms & scoring (`device="metal"` / `"auto"`). |
| **Exact Tomek Links (`find_tomek_links`, `find_tomek_links_cv`)** | Native (`device="metal"` / C API `device_type=3`) | Exact tiled 1-NN pairwise squared Euclidean distance (`#pragma METAL fp contract(off)`), bit-identical to CPU; `auto` routes to Metal for $N \ge 2{,}000$. |
| **Cross-fitted teachers (`cross_fit_teacher`)** | Training only | No `auto`: teacher and student each train on the `device_type` in their own parameters, through the ordinary training path. Predictions between the fits run on the CPU. |

### Inference & Prediction Features

#### Explicit Metal Prediction (`device="metal"`)

- **Dense `float32` & `float64` prediction** (`FLC_BoosterPredictForMatMetal`): Lockstep SIMD-tiled traversal with fused Metal output transforms (`sigmoid`, `exp`, `log1p`, `softplus`, and a dedicated Metal `softmax` kernel), column-major input support, and hybrid host-side transforms for `class_share`, `multi_quantile`, and `distributional`. Eligible normal/raw predictions with embedded `CatCTRPool` and/or `FeaturePool` (without `ObliquePool` or zero-threshold sanitization) expand pool features directly on Metal GPU with zero host staging before tree scoring; embedded `ObliquePool`, leaf/SHAP requests, and composite sub-models with embedded pools/RFF/neural terms use hybrid host expansion and host-side term combination (including `signed_magnitude`).
- **PyTorch MPS tensors & zero-copy `MTLBuffer`**: Passing a 2-D PyTorch `mps` tensor to `booster.predict()` scores it directly on Metal and returns an MPS tensor with zero host staging. C/ObjC++ callers can also pass caller-owned `id<MTLBuffer>` input/output buffers via `FLC_BoosterPredictForMTLBuffer` (byte offsets must be multiples of the respective element sizes, input/output regions must not overlap, and vector-leaf or embedded-pool models are not supported on this entry point).
- **Native `int32` leaf indices** (`pred_leaf=True` / `FLC_BoosterPredictLeafForMatMetal`): Direct `int32` output buffer with zero `float64` widening.
- **Metal TreeSHAP (`pred_contrib=True`)**: Lockstep float32 TreeSHAP by default (`deterministic=False`); pass `deterministic=True` to use the double-double Quadrature-TreeSHAP kernel on eligible tree depths for tight CPU parity.
- **Early-stopping prediction (`pred_early_stop=True`)**: Exact parity with CPU margin early stopping.
- **Sparse CSR/CSC & Arrow C Stream inputs**: Native `FLC_BoosterPredictForCSRMetal`, `FLC_BoosterPredictForCSCMetal`, and `FLC_BoosterPredictForArrowStreamMetal` (Arrow batches materialize dense temporary host buffers before Metal scoring).
- **Batched multi-model & ensemble scoring**: `falcata.predict_many(..., device="metal")` (`FLC_BoostersPredictForMatMetal`) and fused ensemble aggregation (`FLC_BoosterPredictEnsembleAggMetal`).
- **Known CPU fallbacks under `device="metal"`**: Linear-tree models (`linear_tree=True`) predict on CPU (silently, without warning); vector-leaf models fall back to CPU with a logged warning for `pred_contrib=True`, `pred_early_stop=True`, and column-major inputs.

#### Automatic Routing (`device=None`) & C-API Observability

- **Automatic routing scope**: `device=None` routes PyTorch MPS tensors directly to Metal, and runs `FLC_BoosterChoosePredictDeviceMetal` on dense host NumPy/DataFrame arrays for `device_type="metal"` models (using row count, tree count, input bytes, and fixed timing constants; excluding linear models, embedded pools, and Python `pred_early_stop` requests; defaulting to `deterministic=True` for CPU bit-identity). TreeSHAP (`pred_contrib=True`), `pred_early_stop=True`, CSR/CSC, and Arrow inputs run on CPU unless `device="metal"` is passed explicitly.
- **Execution telemetry (`FLC_BoosterPredictForMatAutoEx`)**: C/C++ callers using `FLC_BoosterPredictForMatAutoEx` receive both the selected backend (`out_selected_backend`: `1=CPU`, `2=CUDA`, `3=Metal`) and actual execution telemetry (`out_cpu_rows`, `out_cuda_rows`, `out_metal_rows`, and `out_fallback_reason` — e.g. when Metal is selected but a column-major vector-leaf model executes its rows on CPU). *(This telemetry is exposed via the C API and is not returned by `Booster.predict()` in Python.)*

---

## Environment Variables and Diagnostics

| Environment Variable | Default | Description |
| --- | --- | --- |
| `FALCATA_METAL_BINARY_ARCHIVE` | `0` (off) | Set to `1` to enable persistent on-disk `MTLBinaryArchive` caching of compiled Metal pipelines across process restarts (reduces cold-start JIT time on repeated CLI/worker launches). Set to `0` to force caching off even if `FALCATA_METAL_CACHE_DIR` is set. |
| `FALCATA_METAL_CACHE_DIR` | System cache dir | Custom directory for `MTLBinaryArchive` files. Setting `FALCATA_METAL_CACHE_DIR` to a non-empty path enables binary-archive caching automatically (unless `FALCATA_METAL_BINARY_ARCHIVE=0`). |
| `FALCATA_METAL_PROFILE` | `0` (off) | Set to `1` to print per-phase Metal training breakdown (`init`, `prep_grad`, `gpu_cb`, `split_red`, `part`, `commit`, `cpu_small`, `add_pred`) to `stderr` when `MetalTreeLearner` finishes. |
| `FALCATA_METAL_KERNEL_PROFILE` | `0` (off) | Set to `1` to print the GPU time of every training kernel to `stderr`. Each kernel then runs in its own pass, so training is slower. |
| `FALCATA_METAL_GPU_ROUNDS` | `1` (on) | Set to `0` to compute gradients and scores on the CPU between trees, for comparison. |
| `FALCATA_METAL_COMPRESSED_COLUMNS` | `0` (automatic) | Set to `1` to always keep sparse and 1/2-bit columns compressed. By default they are compressed only when dense columns would take a large share of memory, because only dense columns can grow whole trees on the GPU. |
| `FALCATA_METAL_PREDICT_PROFILE` | `0` (off) | Set to `1` to log Metal predictor kernel and staging timings to `stderr`. |
| `FALCATA_WIDE_GPU_COL_BUDGET_MB` | Auto (`min(workingSet/3, 2048)`) | Override the resident UMA column slab budget (in MiB) for `MetalWideTreeLearner`. Setting `0` forces bounded chunked streaming (useful for testing streaming parity). |
| `FALCATA_MIN_DENSE_BIN_BITS` | `4` | Minimum bit width for dense float-binned columns (`1`, `2`, `4`, or `8`). Setting `1` enables automatic 1-bit/2-bit packing for low-cardinality float columns on CPU, CUDA, and Metal. |

### Debugging & Shader Validation

Apple's built-in Metal validation layers work directly with Falcata tests and binaries:

```bash
# API validation (buffer bounds, encoder lifetimes, command buffer errors)
MTL_DEBUG_LAYER=1 pytest tests/python_package_test/test_metal_backend.py

# Full GPU-side shader bounds validation on kernels with <= 24 KiB threadgroup memory
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 pytest tests/python_package_test/test_metal_packed_wide_tomek.py
```

---

## Determinism & Parity Guarantees

- **Training determinism**: Metal's integer fixed-point histograms (`quant_mode="none"`, `"fixedpoint"`, `"stochastic"`) accumulate integers deterministically without floating-point atomic races, so repeated Metal runs with the same seed produce repeatable models.
- **Inference bit-identity**: Pass `deterministic=True` to `booster.predict(X, device="metal", deterministic=True)` (the default when `device=None` auto-routes to Metal) for strict IEEE-754 double tree-order summation that is **bit-identical** to `device="cpu"`.
- **Exact algorithms**: `find_tomek_links(..., device="metal")` compiles with `#pragma METAL fp contract(off)` and deterministic lowest-index tie-breaking to match CPU keep masks and link counts **bit-for-bit**.
- **Resident vs. streaming wide parity**: `MetalWideTreeLearner` produces bit-identical trees between its resident UMA slab and `FALCATA_WIDE_GPU_COL_BUDGET_MB=0` bounded chunked streaming.

---

## Paired Apple Silicon Benchmarks (M5 Max)

Measured on an **Apple M5 Max** (18 CPU cores, 40 GPU cores, Apple10 / Metal 4, 64 GB UMA, macOS 27.2, Release build with `-DUSE_METAL=ON`) via interleaved A/B/A/B trials comparing multi-threaded OpenMP CPU (`device="cpu"`) against native Metal (`device="metal"`):

| Workload | CPU (ms) | Metal (ms) | Speedup | Parity |
| --- | ---: | ---: | ---: | --- |
| GBDT Regression (100,000 × 64, 100 rounds) | 1329.56 | 347.77 | **3.82×** | `corr=1.00000` |
| Batch Predict (500,000 × 48, 100 trees) | 39.40 | 2.59 | **15.20×** | `max_diff=9.31e-07` |
| 1-bit Packed GBDT (120,000 × 64, 80 rounds) | 501.62 | 264.42 | **1.90×** | `corr=1.00000` |
| Wide $p \gg n$ GBDT (4,000 × 16,000, 50 rounds) | 659.90 | 492.44 | **1.34×** | `corr=0.97546` |
| Tomek Links Exact 1-NN (10,000 × 64) | 31.53 | 15.87 | **1.99×** | `exact=True` |

Reproduce these exact five interleaved A/B/A/B benchmarks and device telemetry on your own Mac with:

```bash
python3 benchmarks/apple_silicon_bench.py
# Or quick mode / JSON output:
python3 benchmarks/apple_silicon_bench.py --quick --json /tmp/metal_bench.json
```

Additional paired CPU-vs-Metal measurements recorded on the same Apple M5 Max machine during PR verification (`#1354`, `#1358`, `#1368`, not part of `apple_silicon_bench.py`):

| Workload | CPU (ms) | Metal (ms) | Speedup | Parity |
| --- | ---: | ---: | ---: | --- |
| GBDT `feature_fraction_bylevel=0.5` (100,000 × 64, depth 6, 100 rounds) | 1219.4 | 292.4 | **4.17×** | exact feature-mask parity |
| `NeuralTabularModel` TabM-mini Fit (50,000 × 64, 30 epochs) | 1612.8 | 131.8 | **12.24×** | matched validation loss |
| `NeuralTabularModel` TabM-mini Predict (50,000 × 64) | 21.14 | 2.20 | **9.61×** | FP32 parity |
| `FalcataRandomForestRegressor` (200,000 × 64, 100 trees, depth 8) | 1674.3 | 641.7 | **2.61×** | `max_diff=0.000e+00` |
| `FalcataExtraTreesRegressor` (200,000 × 64, 100 trees, depth 8) | 1057.1 | 494.8 | **2.14×** | `max_diff=0.000e+00` |

---

## See Also

- [Installation Guide](../getting-started/installation.md) — Building Falcata from source with `USE_METAL=ON` or `--nometal`.
- [GPU Inference & `predict_many`](gpu-inference.md) — Auto routing, `deterministic=True`, TreeSHAP, and batched multi-model scoring.
- [C API, R Package & CLI Reference](../reference/c-api-r-cli.md) — Complete list of `FLC_*Metal*` and `FLC_BoosterPredictForMatAutoEx` C ABI functions.
- [Imbalanced Learning](imbalanced-learning.md) — `row_mult`, Tomek Links (`device="metal"`), and Focal/ASL/LDAM losses.
