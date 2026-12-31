<p align="center">
  <img src="docs/logo/falcata-mark.svg" alt="Falcata" width="180">
</p>

Falcata
=======

GPU-native gradient boosted decision trees, random forests, and diverse-tree
AutoML ensembles for NVIDIA CUDA and Apple Silicon Metal GPUs, plus lossless
forest compression for CPU and CUDA.

*Falcataria moluccana* — the falcata — is one of the fastest-growing trees on
earth. This one grows them faster too.

Falcata is a GPU-native library (NVIDIA CUDA and Apple Silicon Metal) for
gradient boosted decision trees, random forests (`boosting="rf"`), and
pure-tree / hybrid tabular AutoML (`DiverseEnsemble`): a leaf-wise learner whose
training loop was rebuilt around batched, level-parallel GPU kernels rather than
one split at a time.

For the story behind the design, see [Falcata: GPU gradient boosting](https://mechafauna.ai/blog/falcata-gpu-gradient-boosting)
on the MechaFauna blog. [Falcata 1.3.0: four months on, measured again](https://mechafauna.ai/blog/falcata-1.3.0)
benchmarks 1.3.0 against 1.0.0, XGBoost, LightGBM, CatBoost and cuML, and
[Falcata 1.4.0: AutoML-level accuracy with microsecond inference](https://mechafauna.ai/blog/falcata-1.4.0)
covers batched diverse ensembles, lossless compression, and multi-architecture
GPU support.
Full documentation — covering installation, CUDA & [Apple Silicon Metal](docs/guides/apple-silicon-metal.md)
GPU training, quantized modes, [multi-GPU scaling & benchmarks (Linux only)](MULTI_GPU.md),
GPU inference, `DiverseEnsemble`, lossless forest compression, imbalanced
learning, many-model / bioinformatics workflows (`grn`, `select`, `irf`,
`impute`, `multilabel`, PLINK/packed-bit I/O), `cuda_plan`, parameters, and the
Python/C/R/CLI APIs — is hosted at
[docs.mechafauna.ai/Falcata](https://docs.mechafauna.ai/Falcata/).
What changed in each version is in [CHANGELOG.md](CHANGELOG.md), with the full
notes on the [releases page](https://github.com/MechaFauna-ai/Falcata/releases).

What makes it fast
------------------

- **Hybrid level-batched growth.** Whole levels of sibling pairs are scored,
  synchronized, and applied in one launch each instead of per split — turning a
  latency-bound loop into a throughput-bound one, with leaf-wise-identical
  trees.
- **Complete device trees.** Eligible CUDA trees (both single-GPU and eligible
  multi-GPU NCCL trees) grow level by level on the GPU (split search, apply and
  partition, with one readback per tree). Eligible are quantized trees within
  the depth bound (`2^max_depth <= num_leaves + 1`) at any depth (in chunks
  where device memory is short), with per-node feature sampling, L1 and path
  smoothing, categorical splits and single-tree random-forest groups; quantized
  leaf-budgeted or unlimited-depth trees up to their first binding level; and
  non-quantized trees within the depth bound up to depth 11 and 2,047 leaves,
  without categorical features, per-node sampling, L1 or path smoothing.
  Vector-leaf and constrained training keep their earlier routes.
- **Per-tree compact column view.** With any `feature_fraction < 1`, only the
  sampled columns are materialized and gathered for histogram construction.
  The win scales with the excluded fraction: on the Numerai deep regime
  (2,000 trees, stochastic) it is 29.7× end-to-end training at
  `feature_fraction = 0.1`, 4.25× at 0.3 and 2.33× at 0.6, with the same model
  either way (21 Oct 2026 on `a82336d8`).
- **GPU-native dataset construction.** Dense binning, row-data build, and EFB
  pre-checking run on the device; CuPy and `__cuda_array_interface__` inputs are
  ingested without a host round-trip.
- **Quantized training, two ways.** `quant_mode=stochastic` is the speed end:
  gradients packed into 4 bins with seeded stochastic rounding (unbiased in
  expectation). `quant_mode=fixedpoint` is the near-lossless end: deterministic
  rounding, with an internal outlier-robust gradient scale so rare huge
  gradients don't crush the quantization range. Bin counts default to 4 and 64
  respectively; stochastic raises itself automatically to 16 (64 for
  constant-hessian objectives) on large data with small leaves (at least 100k
  rows and fewer than 4,096 expected rows per leaf; not for multiclass or
  ≥50:1-imbalanced binary). Override with `quant_bins` (any value in
  `[2, 32767]`, the int16 range of the per-row quantized hessian — training also
  refuses counts whose histogram sums could overflow at your row count). Both modes are bit-reproducible — not just run to run, but
  across GPU models and host machines: the same seed trains the bit-identical
  model on any CUDA device (verified sm_89 vs sm_120 on a pre-launch build; the
  integer-only Philox stream keeps the guarantee by construction).
  With `quant_mode=none`, the `nonquant_hist_cost` planner rule selects float
  atomics or fixed point from the training shape and histogram precision.
  Float atomics can give different model bits on repeated runs.
  Set `deterministic=true` with `quant_mode=none` (or
  `use_quantized_grad=false`) to request repeatable models.
- **An execution planner.** Shape-conditional kernel choices are resolved once
  from the data and parameters (`cuda_plan=auto`) instead of from a pile of
  environment variables — every decision bit-identical except where the
  `cuda_plan` documentation says otherwise (`robust_scale`,
  `nonquant_deterministic`, `nonquant_hist_cost`), and individually
  overridable for experiments.
- **Single-node multi-GPU scaling with near-complete CUDA feature parity (Linux only).**
  Set `num_gpu=N` (`tree_learner="serial"` for row-split NCCL or
  `tree_learner="feature"` for in-process feature-parallel) to scale across 1–8
  NVIDIA GPUs on Linux with near-complete single-GPU CUDA feature parity
  (`gbdt`, `rf`, `dart`, oblivious, sparse-oblique, piecewise-linear,
  vector-leaf, and rotating `feature_views`; see [MULTI_GPU.md](MULTI_GPU.md)
  for the remaining single-GPU-only exceptions; Windows CUDA builds are
  single-GPU only, and macOS uses single-GPU Apple Silicon Metal). On
  200M × 64F (depth 8, quantized fixed-point), 8× RTX PRO 6000 PCIe scales
  **8.21×** (`17.27 s → 2.10 s`, no NVLink required) and 8× H100 SXM NVLink
  scales **6.76×** (`13.44 s → 1.99 s`), both with measured
  `pred_head_max_diff = 0.0`. See [MULTI_GPU.md](MULTI_GPU.md) for full
  benchmarks, wire-traffic measurements, and setup instructions.
- **Native Apple Silicon Metal backend.** On M1–M5+ Macs (`device_type="metal"`
  / `device="metal"`), Falcata executes single-command-buffer device trees,
  deterministic quantized and full-precision histograms, concurrent multiclass
  and Random Forests, oblivious/vector-leaf/sparse/1–2-bit/ultra-wide $p \gg n$
  trees, batched ensembles & CV, standalone estimators, Metal TreeSHAP, and
  zero-copy `MTLBuffer` inference directly in Unified Memory (UMA) — with zero
  Xcode IDE or offline shader toolchain required. See
  [Apple Silicon (Metal)](#apple-silicon-metal) and the
  [Apple Silicon (Metal) Guide](docs/guides/apple-silicon-metal.md).
- **Native GPU inference & lossless forest compression.** `Booster.predict()`
  scores dense rows with its own CUDA predictor, faster than NVIDIA FIL's
  default configuration on all 113 benchmark cells with device input (median
  2.84x; [docs/performance.md section 8](docs/performance.md#8-gpu-inference-the-native-cuda-predictor)),
  with an opt-in deterministic mode that gives the CPU predictor's results;
  device arrays stay on the device end to end, `pred_contrib=True` and
  `pred_interactions=True` compute Gauss-Legendre Quadrature-TreeSHAP values and
  GPU pairwise SHAP interactions, and `falcata.predict_many` scores many models in
  one call. For deployment, `falcata.compress()` compiles models natively in C++
  via lossless QuickScorer / v-QuickScorer / RapidScorer (with L1 active-feature
  tiling, adaptive L2 tree-chunking, and bit-exact block-parallel small-batch
  execution), Painsky & Rosset entropy coding (`.flca` / `FENC`), Algebraic
  Decision Diagrams, FIL/C/LLVM/Tensor backends, an empirical `dynamic`
  CPU↔CUDA router (with small-batch CPU calibration below the GPU crossover),
  and Born-Again single-tree compilation (preserving the binary decision
  boundary in default `mode="sign"` or exact leaf values in `mode="exact"`).
- **Batched diverse-tree AutoML (`DiverseEnsemble`).** Trains a structurally
  diverse zoo of tree families (leaf-wise GBDT, Extra-Trees GBDT, oblivious
  trees, GPU DART, Breiman RF/ERT, multi-scale oblique & supervised MHLD
  per-node sparse-oblique trees, regularized extrapolation-guarded
  piecewise-linear trees including GPU/CPU split-time `gbdt_pl_d4`,
  interaction-masked families, and skewed-target Huber/`log1p` families) across
  CV folds (sharing one GPU `Dataset` across all standard, oblique, and
  imbalanced families, with dedicated datasets for `linear_tree`, `log1p`,
  MHLD sparse-oblique, and per-fold nested CatCTR), selects a sparse subset
  natively in OpenMP C++ (`nn_logistic`, `nn_ridge`, `auc_blend`,
  `pr_auc_blend`, exact 11-bit LSD radix-sorted Caruana greedy, CV-gated
  multiclass temperature calibration), supports native wall-clock `time_limit`
  budgeting and pre-pipeline datetime string parsing, and compiles pure-tree
  selections into one self-contained `Booster` with embedded `CatCTRPool`
  (1-way/2-way, multiclass, schema-aligned strictly nested fold-clean
  `cat_ctr_nested="auto"`, opt-in v3 RSFC), `FeaturePool` v4 (pairwise numeric
  interactions, fold-clean relative group-by aggregations, frequency encoding,
  row statistics, and embedded Sparse Truncated SVD), and `ObliquePool`
  (multi-scale random + supervised Ridge + v2 RankGauss). `preset="max"` /
  `"tabarena"` adds native C++ 2-stage GPU batched successive halving (up to 18
  diverse champions), an up to 3-config native zero-dependency C++/CUDA
  TabM-mini neural zoo (`tabm_neural`, `tabm_regularized`, `tabm_wide` where
  eligible), multi-scale RFF kernel v2 blending (`RFFKernelModel`), supervised
  MHLD sparse-oblique families, and CV-gated pure-tree / hybrid L2 residual
  stacking.
- **First-class imbalanced learning, survival, causal, uncertainty & glass-box models.**
  Unified 1-byte `uint8` `row_mult` resampling (RUS, dynamic per-tree Balanced
  RF/ERT, zero-copy ROS, Tomek Links via exact 2-pass $O(2 N_{\min} N F)$
  GPU/CPU detection), native CPU/CUDA Focal Loss, Asymmetric Loss
  (`asl_gamma_neg`), LDAM positive-margin (`binary_pos_margin`), 8-bit
  tail-aware binning (`tail_bin_fraction`), Elkan prior recalibration,
  GPU-native `IsolationForest` (axis-aligned & sparse-oblique), GPU
  `survival_aft` / `survival_cox` (`c_index`) and `RandomSurvivalForest`,
  `CausalForest` & `UpliftForest`, glass-box `EBMRegressor` / `EBMClassifier`
  (GA2M), `CatSetForest`, `ConformalRegressor` / `ConformalClassifier` (Split,
  CQR, CV+, NexCP, LAC/APS/RAPS), probabilistic uncertainty (`distributional`
  boosting, PGBM leaf variance, `IBUGRegressor`, `rmse_with_uncertainty` /
  virtual ensembles, non-crossing `multi_quantile`), `fairgbm` fairness-constrained
  boosting, `multi_label` / GPU SketchBoost, `query_softmax` & `yetirank`
  ranking, era splitting / `era_corr` / `era_sharpe` & feature-neutral boosting,
  and Nesterov-accelerated gradient boosting (`nesterov=True`).
- **Many-model, feature-selection, scikit-learn forest & bioinformatics toolkit.**
  Built on native `fit_many` (training hundreds to thousands of small models on
  one shared binned matrix on CPU, CUDA, and Metal), Falcata ships `falcata.grn`
  (GRNBoost2, GENIE3, `region_to_gene`), `falcata.select` (Boruta, Altmann,
  Vita), `falcata.irf` (iterative random forests & Random Intersection Trees),
  `falcata.impute` (`missforest` / `MissForestImputer`), `falcata.multilabel`
  (multi-output classifiers/regressors, classifier chains, and single-model
  `VectorLeafMultiLabelClassifier`), `falcata.ranger` and scikit-learn-parity
  `FalcataRandomForest*` / `FalcataExtraTrees*`, an $O(\text{mtry})$ ultra-wide
  $p \gg n$ tree learner, zero-expansion 1-bit & 2-bit PLINK (`.bed`/`.pgen`)
  and packed-bit readers (`read_plink_bed`, `read_plink_pgen`,
  `dataset_from_packed_bits`), count/ordinal objectives (`negative_binomial`,
  `ordinal_cdf`), `feature_fraction_bylevel` (`colsample_bylevel`), `gbm_step`,
  `partial_dependence`, `shap_explanation`, `refit_many`,
  `paired_group_bootstrap`, `cross_fit_teacher` / `CrossFitTeacherResult`,
  `SignedMagnitude`, `reconcile_hurdle`, `strict_params`, and
  `get_version_info()`.
- **Zero-dependency native model export & FPGA RTL compilation.** Export any
  trained `Booster` directly from C++ with zero Python export dependencies to
  **ONNX** (`export_onnx`), **Treelite v4/v5 JSON & `to_treelite`**
  (`export_treelite_json`, `to_treelite`), **PMML 4.4** (`export_pmml`), and
  synthesisable **FPGA Verilog-2001 RTL** (`export_fpga` / `FLC_BoosterExportFpga`
  with exact float32 or binned datapaths, optional comparator sharing, runtime
  leaf reload, AXI4-Stream wrapper, and bit-exact verification testbench).

Diverse-tree AutoML quick start
-------------------------------

```python
import falcata as flc

# Binary GPU AutoML (use task="regression", selector="nn_ridge" or task="multiclass", selector="nn_logistic")
ens = flc.DiverseEnsemble(
    task="binary",
    preset="standard",      # "fast" | "standard" | "automl" | "max" ("tabarena")
    nfold="auto",
    selector="auc_blend",   # or "pr_auc_blend" for imbalanced PR-AUC
    include_linear_trees=False,  # guarantees single pure-tree Booster export via to_booster()
    device_type="cuda",
    seed=42,
).fit(X_train, y_train)

probs = ens.predict(X_test)
booster = ens.to_booster()              # single self-contained native Booster
cm = flc.compress(booster, "dynamic", X_sample=X_val)  # lossless CPU/CUDA auto-router
```

On the 51-dataset **TabArena-Lite (`r0f0`)** benchmark (NVIDIA RTX 5090, 0%
imputed), `DiverseEnsemble` achieves:

| System | Rank of 134 | Elo | Median Train (s/1K) | Median Predict (s/1K) |
|---|---:|---:|---:|---:|
| CAUSILO-1.5 (default), highest | 1 | 2138 | 1.10 | 0.274 |
| AutoGluon 1.6 (extreme, 4h) | 26 | 1744 | 12.35 | 0.647 |
| LightGBM-Prep-FTE200 | 38 | 1543 | 1,606.92 | 9.196 |
| AutoGluon 1.4 (best, 4h) | 40 | 1520 | 1,754.94 | 1.766 |
| RealMLP (tuned + ensembled) | 44 | 1487 | 2,791.97 | 13.886 |
| TabM-A (tuned + ensembled) | 45 | 1478 | 6,015.85 | 2.814 |
| **Falcata (`preset="max"`)** | **46** | **1458** | **50.50** | **0.107** |
| RealMLP (tuned) | 48 | 1425 | 2,791.97 | 0.373 |
| TabM-A (tuned) | 52 | 1408 | 6,015.85 | 0.176 |
| **Falcata (`preset="standard"`, pure-tree)** | **53** | **1403** | **13.89** | **0.035** |
| TabM (tuned + ensembled) | 54 | 1398 | 2,462.02 | 1.988 |
| CatBoost (tuned) | 56 | 1391 | 1,347.32 | 0.037 |
| LightGBM (tuned + ensembled) | 58 | 1383 | 416.63 | 2.236 |
| CatBoost (tuned + ensembled) | 60 | 1382 | 1,347.32 | 0.364 |
| **Falcata (`preset="fast"`, pure-tree)** | **62** | **1367** | **4.70** | **0.019** |
| XGBoost (tuned + ensembled) | 67 | 1344 | 700.96 | 1.438 |

Read these as development results:

- **Falcata is not the leader.** 45 of the 133 published methods rank above `preset="max"`, including every AutoGluon
  entry. The table shows selected methods.
- **The presets were tuned on these same 51 datasets**, with one split each. The other methods' results are the published ones.
- Each Falcata preset was ranked separately against the published methods. The times come from different machines, so
  compare them only roughly.

On single datasets, `preset="max"` scores higher than XGBoost (tuned + ensembled) on 39 of 51, CatBoost (tuned +
ensembled) on 37 and LightGBM (tuned + ensembled) on 34. It is level with TabM (tuned + ensembled, 27 of 51), and
`preset="standard"` is level with CatBoost (tuned + ensembled, 30 of 51).

There is no published result for imbalanced datasets at the moment. An earlier version claimed a win over AutoGluon and
FLAML, but Falcata had optimised PR-AUC while they had optimised log loss, so it was withdrawn. The comparison is being
rerun under the [comparison rules](https://github.com/MechaFauna-ai/Falcata/blob/master/benchmarks/README.md#comparing-against-other-automl-systems).

Correctness discipline
----------------------

Every optimization above must be *bit-identical* to the reference path, and
that is enforced mechanically rather than trusted. A regression-gate suite runs
locally on a GPU for every merge and nightly (hosted CI has no GPU): a 496-cell
lattice of (config × data-shape) training cells (148 md5-fingerprinted, 345
plan-flip equality cells that prove each planner decision changes nothing,
3 metric cells), validity assertions, metric floors, and a perf gate against a
rolling baseline. The nightly tier adds a config × shape fuzzer with CPU-parity
checks plus full-scale gates on real datasets.

See [tests/gates/README.md](tests/gates/README.md).

Quick start
-----------

```python
import falcata as flc

ds = flc.Dataset(X_train, label=y_train, params={"device_type": "cuda"})
model = flc.train(
    {
        "objective": "regression",
        "device_type": "cuda",
        "num_leaves": 255,
        "quant_mode": "stochastic",   # none | stochastic | fixedpoint
        "cuda_precision": "fp32",     # fp64 (default) | fp32
        "cuda_plan": "auto",          # the planner picks the kernels
    },
    ds,
    num_boost_round=1000,
)
```

GPU inference
-------------

`Booster.predict()` has its own CUDA predictor: the trees are packed once for
the device (and kept until the model changes), and dense rows are scored on
the GPU with no extra dependency. Every row reaches the CPU predictor's
leaves: float32 inputs are routed with thresholds rounded down to float (exact
for every float), and NaN, zero-as-missing and categorical splits follow the
CPU rules, so leaf indices and feature contributions are bit-identical.
How each output's leaf values are added depends on the mode:

- **pairwise (fast)**, for models with scalar leaves the default for device
  arrays and `device="cuda"`, and with `deterministic=False`: in one fixed
  pairwise order (groups of 8 iterations in tree order, then a binary tree
  over the groups), so that one row's trees are spread over the GPU. The order
  depends only on the model and the iteration range: a row gets the same bits
  in any batch, call and GPU. It differs from the CPU predictor's in-order sum
  by rounding only (largest difference on the benchmark models about 1e-13,
  see docs/performance.md section 8);
- **tree order**, with `deterministic=True`, the default when `device=None`
  sends a numpy array to the GPU, and always for vector-leaf models: exactly as
  the CPU predictor adds them, so raw scores and normal predictions are
  bit-identical to `device="cpu"`.

Normal (transformed) predictions are converted from the raw scores by the same
host code the CPU predictor runs.

```python
preds = model.predict(X_test)                       # numpy in -> numpy out
preds = model.predict(cupy_X)                       # device in -> device out (CuPy, PyTorch, any __cuda_array_interface__)
preds = model.predict(X_test, device="cuda")        # force the GPU (an error where it cannot run)
preds = model.predict(X_test, device="cpu")         # force the CPU predictor
preds = model.predict(X_test, deterministic=True)   # GPU sums in tree order: bit-identical to the CPU predictor
outs = falcata.predict_many([m1, m2, m2], [X1, X2, X2], num_iteration=[None, 100, 200])  # many models, one call
```

- With `device=None` (the default) a device array is predicted on its GPU. A
  2-D numpy array of a `device_type="cuda"` model goes to the GPU only when a
  cost estimate expects the GPU to be at least 1.3x faster and the call's device
  buffers are small (at most 256 MiB and a tenth of the free device memory);
  it then sums in tree order, so the result is the CPU predictor's either way
  (`deterministic=False` makes it pairwise, which can change the last bits).
  Everything else, including feature contributions of a host array, uses the
  CPU predictor. A failure on the GPU is raised, never retried on the CPU.
- `falcata.predict_many` predicts many (booster, input, iteration range) jobs
  in a few launches, each job with exactly its own `predict` result: the shape
  of a daily scoring run of thousands of small predictions. Without a GPU (or
  with `device="cpu"`) it runs the small jobs side by side on the CPU threads.
- Host inputs go to the device in row chunks (any number of rows, 64-bit
  offsets); `Booster.cuda_predict_stats` reports the device memory of the last
  CUDA prediction (the cached model and the call's buffers) and its chunking.
- Normal and raw-score predictions, prediction early stopping
  (`pred_early_stop`, exact CPU parity), leaf indices (`pred_leaf`), feature
  contributions (`pred_contrib`, TreeSHAP, bit-identical too), iteration
  slices, multiclass, vector leaves, linear trees and categorical splits are
  served.
- Training-time validation metrics (and early stopping) do not go through
  `predict()`: they use the booster's internal evaluation on the attached
  validation set, which is already GPU-resident under `device_type=cuda`.

Install
-------

```bash
pip install falcata
```

On Linux x86_64 this installs a **prebuilt wheel** — no compilation, no CUDA
toolkit needed — built with CUDA 13, with native GPU code for sm_75 through
sm_120 (T4, RTX 20xx, A100, RTX 30xx/40xx, H100, B100/B200/B300, RTX 50xx)
and PTX for GPUs newer than that, which the driver compiles on first use (once;
it caches the result) after a warning. It needs an NVIDIA driver that supports
CUDA 13 (R580 or newer). Older GPUs (Pascal and Volta: P100, GTX 10xx, V100)
fail fast with a message pointing at the source build below; build with CUDA
12.x for those.

**Multi-GPU training** (`num_gpu > 1`, **Linux only**) with the prebuilt wheel
loads `libnccl.so.2` at runtime: install it with `pip install "falcata[multigpu]"`,
or an NCCL 2.x wheel that installs into `nvidia/nccl/lib` (e.g.
`nvidia-nccl-cu13`), or a system `libnccl.so.2` on the loader path (without
it, training warns and continues on one GPU). See [MULTI_GPU.md](MULTI_GPU.md)
and `num_gpu` in the [Parameters reference](docs/reference/parameters.md#num_gpu)
for scaling benchmarks and guidance. Linux ARM64 source builds are also
supported for CPU and CUDA (including Jetson Orin `sm_87` and Jetson Thor
`sm_110`).

Everywhere else (and with `pip install --no-binary falcata falcata`), pip
builds from source, which needs the **CUDA toolkit (>= 11.0; for CUDA 13 builds CUDA >= 13.3 is recommended, 13.0 is refused, and 13.1 and 13.2 are not tested for this crash)**, CMake >= 3.28,
a C++17 compiler and Python >= 3.10. Nothing else:
the source distribution vendors every dependency, so no `git clone` and no
submodule dance.

The build detects the GPU(s) in the machine and **compiles only for those**
(a clean build for the local GPU takes about 42 s on a 32-thread desktop with
CUDA 13.3, ccache off; 21 Oct 2026 on `a82336d8`). CUDA 13 cannot
compile for GPUs below sm_75: it skips such a GPU with a warning, and the build
fails if no detected GPU is left, so use CUDA 12.x for those cards. When no GPU is
visible at build time — docker build stages, CPU-only CI — it instead targets
every architecture the toolkit supports (sm_60 upward on CUDA 11/12, sm_75
upward on CUDA 13+, plus PTX for the newest so future cards still run), which
takes several times as long. That path was not timed for 1.1; for scale, a 1.1-era
build of seven architectures (`sm_75` through `sm_120`, no PTX) took about
2.5 minutes on the same machine (current release wheels also include `compute_120` PTX). To build for a card other than the one
present, or to pick one explicitly (`--no-binary falcata` makes `pip` build from source; without it, `pip` takes the
prebuilt wheel on Linux x86_64 and ignores the setting):

```bash
# RTX 5090 = 120, RTX 4090 = 89, A100 = 80, T4 = 75
pip install falcata --no-binary falcata --config-settings=cmake.define.CMAKE_CUDA_ARCHITECTURES=89
```

No GPU? There is a CPU build, though it is not what this library is for:

```bash
pip install falcata --no-binary falcata --config-settings=cmake.define.USE_CUDA=OFF
```

**Multi-GPU training** on Linux works out of the box with source builds too:
`USE_NCCL` is enabled by default using the vendored header and loads
`libnccl.so.2` at runtime via `dlopen` (no build-time NCCL headers needed). At
runtime, provide `libnccl.so.2` via `pip install "falcata[multigpu]"`, system
`libnccl2`, or `conda install -c conda-forge nccl`.

Build from source (development)
-------------------------------

```bash
git clone https://github.com/MechaFauna-ai/Falcata.git
cd Falcata
sh build-python.sh install --cuda
```

Development builds, like `pip install`, compile only for the GPU(s) that
`nvidia-smi` reports. Set `CUDAARCHS` for `build-python.sh`, or
`-DCMAKE_CUDA_ARCHITECTURES` for `cmake`, to choose explicitly. Release wheels
are built by `tools/build-release-wheel.sh` for a fixed list of architectures
(override with `FALCATA_WHEEL_ARCHS`), whatever GPU the build machine has.

**Windows.** CUDA builds and runs on Windows too (single-GPU). Use the Ninja
generator from an *x64 Native Tools Command Prompt for VS* (so `nvcc` finds
`cl.exe`), then install against the compiled DLL:

```console
cmake -B build -S . -G Ninja -DUSE_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
sh ./build-python.sh install --precompile
```

See the [Installation Guide](docs/getting-started/installation.md) for the
details — notably, use Ninja (not the VS generator), and if `nvcc` rejects your
MSVC as an "unsupported Microsoft Visual Studio version" add
`-DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler`. Multi-GPU NCCL training
(`num_gpu > 1`) is Linux-only.

### Apple Silicon (Metal)

On macOS, Falcata requires Apple Silicon (M1 or newer); Intel Macs are not
supported. With AppleClang, CMake enables the native Metal backend by default
(`USE_METAL=ON`; `OFF` with other compilers and on other platforms).
Embedded Metal Shading Language (MSL) kernels are compiled at runtime via
`MTLDevice newLibraryWithSource:` and cached per process — only macOS Command
Line Tools are required, with zero Xcode IDE or offline `xcrun metal` toolchain
needed.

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
# Optional: install the Python package against lib_falcata.dylib (note: removes ./falcata)
# sh ./build-python.sh install --precompile
```

Select Metal with `device_type="metal"` for training and `device="metal"` (or
`device=None` for automatic cost-model CPU/Metal routing) for inference:

- **Training modes**: scalar leaf-wise GBDT (single-CB complete & selective
  device trees, `quant_mode` `"none"` / `"fixedpoint"` / `"stochastic"`,
  numerical & categorical features, sparse CSR columns, native 1-bit & 2-bit
  packed columns, ultra-wide $p \gg n$ `MetalWideTreeLearner` with scalar-leaf
  `split_select_weights` / `always_split_variables` / `feature_groups`,
  concurrent multiclass, `quant_train_renew_leaf`, `post_prune_gamma`, forced
  splits, `extra_trees`, `basic` monotone constraints), concurrent Random
  Forests (`boosting="rf"`, Breiman leaves, `class_share`), oblivious trees
  (`tree_growth="oblivious"`), vector-leaf & SketchBoost
  (`tree_mode="vector_leaf"`), era splitting, sparse-oblique splits, honest
  trees, piecewise-linear trees (`linear_tree=True`, `linear_split_gain=True`),
  PGBM leaf variance, Langevin/Nesterov, Metal-native survival/count gradients
  (`survival_aft`, `survival_cox`, `negbin`), plus CPU-gradient / Metal-tree
  support for standard regression, binary, focal, multiclass, ranking,
  `poisson`, `tweedie`, and `gamma` objectives.
- **Standalone estimators & ensembles**: batched Metal ensembles & CV
  (`Ensemble`, `DiverseEnsemble`, `FLC_EnsembleTrainMetalEx3`), `fit_many`,
  `many_target_importance` (GRNBoost2 & GENIE3), `FalcataRandomForestRegressor`
  / `FalcataRandomForestClassifier`, `RandomSurvivalForest`, `IsolationForest`,
  `CausalForest` / `UpliftForest`, `EBMRegressor` / `EBMClassifier`,
  `CatSetForest`, `ObliquePool`, `partial_dependence`, and exact bit-identical
  `find_tomek_links` (`device="metal"` / `"auto"`).
- **Inference**: dense `float32`/`float64`, PyTorch MPS tensors, `pred_leaf`
  (native `int32`), Metal TreeSHAP (`pred_contrib`, with double-double mode
  under `deterministic=True`), `pred_early_stop`, sparse CSR/CSC, Arrow C
  Stream, zero-copy `MTLBuffer` (`FLC_BoosterPredictForMTLBuffer`), batched
  `predict_many`, fused ensemble aggregation, and
  `FLC_BoosterPredictForMatAutoEx` routing telemetry (pass `deterministic=True`
  for exact IEEE-754 double tree-order summation that is bit-identical to
  `device="cpu"`).

```python
import falcata as flc

ds = flc.Dataset(X_train, label=y_train, params={"device_type": "metal"})
model = flc.train(
    {
        "objective": "regression",
        "device_type": "metal",
        "max_depth": 8,
        "num_leaves": 255,
        "quant_mode": "fixedpoint",
    },
    ds,
    num_boost_round=100,
)
preds = model.predict(X_test, device="metal")
```

Set `FALCATA_METAL_BINARY_ARCHIVE=1` to cache compiled Metal pipelines on disk
across runs, or `FALCATA_METAL_PROFILE=1` to inspect per-phase training times.
See the full [Apple Silicon (Metal) Guide](docs/guides/apple-silicon-metal.md)
and run `benchmarks/apple_silicon_bench.py` for Apple Silicon telemetry and
interleaved paired CPU vs. Metal benchmarks.

Falcata installs under its own name only, so it coexists with stock LightGBM in
one environment; `import lightgbm` keeps resolving to LightGBM.

Compatibility with LightGBM
---------------------------

Falcata began as a fork of LightGBM and deliberately stays interoperable at the
data boundaries:

- **Models** with scalar leaves (without Falcata-specific extensions such as
  vector leaves, linear leaves, multiclass RF `class_share`, per-node
  sparse-oblique splits, embedded feature pools, or objectives LightGBM lacks) written by Falcata load in stock LightGBM (and
  vice versa) with bit-identical predictions. `Booster.to_lightgbm()` returns a
  `lightgbm.Booster`, and refuses the models LightGBM would predict differently
  (see [Using Falcata with Other Tools](docs/guides/other-tools.md)).
- **Binary datasets** (`.dataset`) interchange in both directions.
- **Parameter names** are unchanged; Falcata's additions (`quant_mode`,
  `cuda_precision`, `cuda_plan`) are new names that upstream simply ignores.
- The historical `LGBM_*` C API names remain as aliases for `FLC_*`. The
  Python package is `import falcata` only — code written against
  `import lightgbm` needs its import changed, nothing else.

See [docs/design/format-compatibility.md](docs/design/format-compatibility.md).

Contributing
------------

See [CONTRIBUTING.md](CONTRIBUTING.md). Human and AI contributors are welcome on
the same terms.

License
-------

MIT — see [LICENSE](LICENSE) and [NOTICE](NOTICE). Falcata derives from
LightGBM (copyright Microsoft Corporation and the LightGBM developers, MIT);
that copyright is retained. Falcata is not affiliated with, endorsed by, or
supported by Microsoft or the LightGBM maintainers.

Reference papers
----------------

Falcata builds on the algorithms described in:

- Yu Shi, Guolin Ke, Zhuoming Chen, Shuxin Zheng, Tie-Yan Liu. "[Quantized Training of Gradient Boosting Decision Trees](https://papers.nips.cc/paper_files/paper/2022/hash/77911ed9e6e864ca1a3d165b2c3cb258-Abstract.html)". NeurIPS 2022.
- Guolin Ke, Qi Meng, Thomas Finley, Taifeng Wang, Wei Chen, Weidong Ma, Qiwei Ye, Tie-Yan Liu. "[LightGBM: A Highly Efficient Gradient Boosting Decision Tree](https://papers.nips.cc/paper/6907-lightgbm-a-highly-efficient-gradient-boosting-decision-tree)". NIPS 2017.
- Qi Meng, Guolin Ke, Taifeng Wang, Wei Chen, Qiwei Ye, Zhi-Ming Ma, Tie-Yan Liu. "[A Communication-Efficient Parallel Algorithm for Decision Tree](https://papers.nips.cc/paper/6380-a-communication-efficient-parallel-algorithm-for-decision-tree)". NIPS 2016.
- Huan Zhang, Si Si, Cho-Jui Hsieh. "[GPU Acceleration for Large-scale Tree Boosting](https://arxiv.org/abs/1706.08359)". SysML 2018.
