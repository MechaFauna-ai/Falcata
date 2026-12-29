<img class="mf-hero-mark" src="logo/falcata-mark.svg" alt="Falcata" width="150" height="150">

# Falcata

**GPU-native gradient boosted decision trees, random forests, and diverse-tree ensembles for NVIDIA CUDA and Apple Silicon Metal GPUs — with a LightGBM-compatible API and model format.**

Built by [MechaFauna](https://mechafauna.ai), Falcata is a fork of LightGBM rebuilt from the ground up around GPU acceleration — both NVIDIA CUDA and native [Apple Silicon Metal](guides/apple-silicon-metal.md). Rather than adapting CPU leaf-wise loops to the GPU one split at a time, Falcata executes complete trees and [batched diverse-tree ensembles](guides/diverse-ensembles-automl.md) on the device using level-batched kernels, cached CUDA graphs / single-CB Metal indirect dispatches, compact bit-packed feature views, warp/SIMD split finders, concurrent multiclass streams, lossless forest compression, and native GPU predictors.

---

## Why Falcata

| Capability | Details |
| --- | --- |
| **CUDA-native training** | Complete depth-bounded and selective leaf-wise trees execute on the GPU with cached CUDA graphs, hybrid level-batched kernels, and GPU-native dense binning. |
| **Single-node multi-GPU (Linux only)** | Scale across 2–8 NVIDIA GPUs on Linux with `num_gpu > 1` (`tree_learner="serial"` row-split NCCL or `tree_learner="feature"` feature-split) with near-complete single-GPU CUDA feature parity (see [Multi-GPU & Distributed Training](guides/multi-gpu-and-distributed.md) for the few single-GPU-only exceptions) — **8.21×** on 8× RTX PRO 6000 PCIe and **6.76×** on 8× H100 NVLink (200M × 64F, `pred_head_max_diff = 0.0`). Windows CUDA builds are single-GPU only; macOS uses single-GPU Metal. |
| **Apple Silicon Metal backend** | Native Unified Memory (UMA) Metal training and inference (`device_type="metal"`, Apple7+ M1–M5+): single-CB device trees, quantized & full-precision histograms, concurrent multiclass & RF, oblivious/vector-leaf/sparse/1–2-bit/wide $p \gg n$ trees, standalone estimators (Ranger, Survival, Isolation, Causal, EBM, CatSet, ManyTarget, PDP, Tomek Links), Metal TreeSHAP, zero-copy `MTLBuffer` inference, and opt-in `MTLBinaryArchive` caching. See the [Apple Silicon (Metal) Guide](guides/apple-silicon-metal.md). |
| **Quantized & full-precision modes** | Choose `quant_mode="stochastic"` (fastest), `quant_mode="fixedpoint"` (near-lossless, deterministic across GPUs), or `quant_mode="none"` (full precision with `fp64` or `fp32`). |
| **Native GPU inference, compression & `predict_many`** | Automatic CPU/GPU routing (`FLC_BoosterChoosePredictDevice`), zero-copy CuPy/PyTorch tensor I/O, Gauss-Legendre Quadrature-TreeSHAP (`pred_contrib` and GPU pairwise `pred_interactions`), native GPU `pred_early_stop`, batched multi-model scoring (`falcata.predict_many`), and unified C++ lossless forest compression (`falcata.compress`: adaptive QuickScorer/v-QuickScorer/RapidScorer with bit-exact block-parallelism, Hybrid CPU, small-batch auto CPU calibration, Painsky & Rosset entropy coding, ADD, Born-Again, FIL/C/LLVM/Tensor). |
| **Pure-tree & hybrid GPU AutoML** | `DiverseEnsemble` trains heterogeneous tree families (GBDT, Extra-Trees, fast GPU DART, Breiman RF/ERT, oblivious, oblique, supervised MHLD sparse-oblique, extrapolation-guarded linear & GPU/CPU piecewise-linear trees, interaction-masked families, and skewed-target Huber/`log1p`), embeds `CatCTRPool` (multiclass, nested fold-clean `cat_ctr_nested`, v3 RSFC), `FeaturePool` v4 (interactions, group-by, frequency, row stats, Sparse SVD), and `ObliquePool` (v2 RankGauss) transforms, selects a sparse subset natively in C++ (with exact 11-bit LSD radix ranking selectors, native `time_limit` budgeting, and CV-gated multiclass temperature calibration), and compiles pure-tree selections into a single self-contained `Booster`. `preset="max"` / `"tabarena"` adds 2-stage GPU batched successive halving, an up to 3-config native zero-dependency C++/CUDA TabM-mini neural zoo (`NeuralTabularModel`), multi-scale `RFFKernelModel` v2 blending, and CV-gated pure-tree / hybrid L2 residual stacking. |
| **Advanced trees, uncertainty, causal & glass-box models** | Batched GPU random forests (`boosting="rf"`, Breiman log-odds leaves), zero-sync oblivious trees (`tree_growth="oblivious"`), adaptive MHLD sparse oblique splits (`split_axis="sparse_oblique"`), Honest Trees (`honest=True`), split-time GBDT-PL (`linear_split_gain=True`), Tensor Core linear trees (`linear_tree=True`), multi-target / `multi_label` / `multi_quantile` / `distributional` vector leaves (`tree_mode="vector_leaf"`), PGBM leaf variance, `IBUGRegressor`, `ConformalRegressor` / `ConformalClassifier`, glass-box `EBMRegressor` / `EBMClassifier` (GA2M), `CatSetForest`, `CausalForest` / `UpliftForest`, `RandomSurvivalForest`, `survival_aft` / `survival_cox`, GPU `IsolationForest`, `fairgbm`, era splitting / `era_corr` / `era_sharpe` & feature-neutral boosting, Nesterov AGB, and first-class imbalanced learning (Focal, ASL, LDAM, `row_mult`, Tomek Links, tail binning). |
| **Many-model, feature selection & bioinformatics** | Native `fit_many` batched trainer powering `falcata.grn` (GRNBoost2, GENIE3, `region_to_gene`), `falcata.select` (Boruta, Altmann, Vita), `falcata.irf` (iterative random forests & RIT), `falcata.impute` (MissForest), and `falcata.multilabel`, alongside `falcata.ranger`, scikit-learn-parity `FalcataRandomForest*` / `FalcataExtraTrees*`, ultra-wide $p \gg n$ trees, zero-expansion PLINK `.bed`/`.pgen` & 1/2-bit packed columns, `negative_binomial`, `ordinal_cdf`, `gbm_step`, `partial_dependence`, `shap_explanation`, `refit_many`, and `strict_params`. See [Many Models, Feature Selection & Bioinformatics](guides/bioinformatics-and-many-models.md). |
| **Drop-in LightGBM compatibility** | Same core and scikit-learn APIs (including `LGBMRegressor` / `LGBMClassifier` / `LGBMRanker` aliases), `Booster.to_lightgbm()` and `sys.modules["lightgbm"] = falcata` ecosystem interoperability, format-compatible scalar text models (`version=v4`, excluding multiclass RF, vector-leaf, linear-leaf, sparse-oblique, and embedded-pool extensions), and a ~10× smaller binary `.falb` format. |
| **Foreign import & zero-dep native export** | Exact import of XGBoost (`from_xgboost`) and CatBoost (`from_catboost`) models into Falcata `Booster`s, plus zero-dependency native C++ export to **ONNX** (`export_onnx`), **Treelite v4/v5 JSON / `to_treelite`**, **PMML 4.4** (`export_pmml`), and synthesisable **FPGA Verilog-2001 RTL** (`export_fpga`). |

---

## Quick Install

On Linux x86_64 with an NVIDIA GPU (Turing `sm_75` through Blackwell `sm_120`, CUDA 13 driver R580+):

```bash
pip install falcata
```

For multi-GPU training (`num_gpu > 1`, **Linux only**), install the NCCL runtime extra:

```bash
pip install "falcata[multigpu]"
```

On **Apple Silicon macOS (M1+)**, build from source with Metal enabled by default (`sh build-python.sh install --metal`) — see the [Installation Guide](getting-started/installation.md) and [Apple Silicon (Metal) Guide](guides/apple-silicon-metal.md) for source builds, GPU architecture targeting, optional extras, and CPU-only builds.

---

## Minimal Example

On CUDA builds, Falcata automatically selects the GPU when a usable NVIDIA device is present.

```python
import falcata as flc
import numpy as np

X = np.random.randn(200_000, 100).astype(np.float32)
y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(np.float32)

dtrain = flc.Dataset(X, label=y)
params = {
    "objective": "binary",
    "num_leaves": 127,
    "max_depth": 7,
    "learning_rate": 0.05,
    "quant_mode": "fixedpoint",  # deterministic, near-lossless GPU quantization
}
booster = flc.train(params, dtrain, num_boost_round=500)

# Predict on GPU (or omit device= for automatic CPU/GPU routing)
preds = booster.predict(X[:10_000], device="cuda")

# Save in Falcata's compact binary format (.falb) or LightGBM-compatible text (.txt)
booster.save_model("model.falb")
booster.save_model("model.txt")
```

---

## Documentation Map

- **Getting Started**
    - [Installation](getting-started/installation.md) — Prebuilt wheels, optional extras, source builds, CMake options, and versioning.
    - [Quick Start](getting-started/quickstart.md) — Core `train`/`cv`, scikit-learn estimators, GPU-resident CuPy/PyTorch inputs, and saving/loading.
- **User Guides**
    - [GPU Training Engine](guides/gpu-training.md) — How Falcata's CUDA pipeline works, precision modes, VRAM management, and determinism.
    - [Apple Silicon (Metal)](guides/apple-silicon-metal.md) — Native macOS Metal GPU training, inference, estimator matrix, `auto` routing, environment variables, and paired M5 Max benchmarks.
    - [Quantized Training & Determinism](guides/quantized-training.md) — `stochastic`, `fixedpoint`, `none`, error feedback, outlier-robust scaling, and bit-reproducibility.
    - [GPU Inference & `predict_many`](guides/gpu-inference.md) — Auto routing, pairwise vs tree-order summation, GPU TreeSHAP, and batched multi-model scoring.
    - [Random Forests, Advanced Trees & Feature Pools](guides/advanced-features.md) — Batched GPU forests, Breiman RF leaves, oblivious trees, MHLD sparse oblique splits, Honest Trees, `FeaturePool` v4, `CatCTRPool`, `ObliquePool` v2, `RFFKernelModel` v2, vector leaves, GBDT-PL & Tensor Core linear trees, `IsolationForest`, survival (`survival_aft`/`survival_cox`/`RandomSurvivalForest`), `CausalForest`/`UpliftForest`, `EBMRegressor`/`EBMClassifier`, `CatSetForest`, `ConformalRegressor`/`ConformalClassifier`, PGBM/Distributional/`IBUGRegressor`, `fairgbm`, era objectives, and native ONNX/Treelite/PMML/FPGA export.
    - [Imbalanced Learning & Unified Row Multiplicities](guides/imbalanced-learning.md) — Unified `uint8` `row_mult` resampling (RUS/ROS), exact GPU/CPU Tomek Links, Elkan prior recalibration, Focal / Asymmetric Loss (ASL) / LDAM positive-margin objectives, `pr_auc_blend`, and 8-bit tail-aware binning.
    - [Batched Ensembles & GPU CV](guides/batched-ensembles.md) — Single-GPU multi-family batched ensembles (`CUDAEnsembleTrainer` / `Ensemble`), all-folds-at-once GPU CV (`flc.cv`), native `time_limit` budgeting, and native C++ fold splitters.
    - [Diverse Ensembles & AutoML](guides/diverse-ensembles-automl.md) — Pure-tree & hybrid GPU AutoML (`DiverseEnsemble`), 2-stage GPU successive halving (`preset="max"`/`"tabarena"`), native `time_limit`, C++ sparse selection & multiclass temperature calibration, embedded `FeaturePool` v4 / `CatCTRPool` (nested & v3 RSFC) / `ObliquePool` v2, up to 3-config C++/CUDA TabM-mini zoo (`NeuralTabularModel`), `RFFKernelModel` v2, and pure-tree / hybrid L2 residual stacking.
    - [Lossless Forest Compression](guides/forest-compression.md) — Unified C++ compression (`falcata.compress`), adaptive QuickScorer/v-QuickScorer/RapidScorer (`block_size=0` auto L2 chunking & bit-exact block-parallelism), Hybrid CPU, small-batch auto CPU calibration, entropy coding (`.flca`/`FENC`), ADD, Born-Again, and FIL/C/LLVM/Tensor compilers.
    - [Pruning, Regularization & Constraints](guides/regularization-and-pruning.md) — Leaf/depth controls, L1/L2/path smoothing, pre-pruning & post-pruning, sampling (bagging/GOSS/MVS), categoricals, CatBoost CEGB penalty aliases, feature-neutral boosting, Nesterov AGB, and monotone/interaction constraints.
    - [Multi-GPU & Distributed Training](guides/multi-gpu-and-distributed.md) — Single-node multi-GPU via NCCL (**Linux only**, near-complete CUDA feature parity), multi-machine CPU distributed learning, and Dask estimators.
    - [Many Models, Feature Selection & Bioinformatics](guides/bioinformatics-and-many-models.md) — `fit_many`, `falcata.grn`, `falcata.select`, `falcata.irf`, `falcata.impute`, `falcata.multilabel`, `falcata.ranger`, PLINK/packed-bit I/O, ultra-wide $p \gg n$ trees, `negative_binomial`, and `gbm_step`.
    - [Model Formats, Importers & LightGBM Compatibility](guides/formats-and-compatibility.md) — `.falb` vs text v4, pickle payloads, `from_xgboost`, `from_catboost`, native ONNX / Treelite / PMML / FPGA Verilog export, and LightGBM migration notes.
    - [Using Falcata with Other Tools](guides/other-tools.md) — `Booster.to_lightgbm()`, `shap_explanation()`, ONNX, Treelite, dtreeviz, MLflow, Optuna, and `sys.modules["lightgbm"] = falcata`.
    - [CUDA Execution Plan & Environment Variables](guides/cuda-plan-and-env.md) — Complete `cuda_plan` key reference and `FALCATA_*` environment variables.
- **Reference**
    - [Python API](reference/python-api.md) — All exported classes, methods, functions, callbacks, and plotting helpers.
    - [Parameters](reference/parameters.md) — Auto-generated complete list of every engine parameter from `include/Falcata/config.h`.
    - [C API, R Package & CLI](reference/c-api-r-cli.md) — Exported `FLC_*` symbols, `LGBM_*` compatibility aliases, R package, and CLI tools.
    - [Performance & Design Notes](reference/performance-and-design.md) — Benchmark methodology, headline speedups, and pointers to design docs.
- **Release Notes**
    - [Falcata 1.5.0](release-notes/1.5.0.md), [1.4.0](release-notes/1.4.0.md), [1.3.0](release-notes/1.3.0.md), [1.2.0](release-notes/1.2.0.md), and [1.1.0](release-notes/1.1.0.md).
