Falcata
=======

GPU-native gradient boosted decision trees, random forests, and diverse-tree
AutoML ensembles for NVIDIA CUDA and Apple Silicon Metal GPUs, plus lossless
forest compression for CPU and CUDA.

*Falcataria moluccana* — the falcata — is one of the fastest-growing trees on
earth. This one grows them faster too.

Falcata is a GPU-native library (NVIDIA CUDA and Apple Silicon Metal) for
gradient boosted decision trees, random forests (``boosting="rf"``), and
pure-tree / hybrid tabular AutoML (``DiverseEnsemble``): a leaf-wise learner
whose training loop was rebuilt around batched, level-parallel GPU kernels
rather than one split at a time.

Full documentation is hosted at `docs.mechafauna.ai/Falcata <https://docs.mechafauna.ai/Falcata/>`_.
See the `MechaFauna blog <https://mechafauna.ai/blog>`_ for architecture and
benchmark write-ups (including `Falcata 1.3.0 <https://mechafauna.ai/blog/falcata-1.3.0>`_
and `Falcata 1.4.0 <https://mechafauna.ai/blog/falcata-1.4.0>`_), and the
`GitHub releases page <https://github.com/MechaFauna-ai/Falcata/releases>`_ for
full release notes.

What makes it fast
------------------

- **Hybrid level-batched growth** — whole levels of sibling pairs are scored,
  synchronized, and applied in one launch each instead of per split, turning a
  latency-bound loop into a throughput-bound one, with leaf-wise-identical
  trees.
- **Complete device trees** — eligible single-GPU trees grow level by level on
  the GPU (split search, apply, and partition, with one readback per tree),
  including quantized trees within the depth bound (at any depth, with
  categorical splits, per-node feature sampling, L1, and path smoothing),
  whole-device zero-sync oblivious trees, and eligible non-quantized trees up
  to depth 11.
- **Per-tree compact column view** — with any ``feature_fraction < 1``, only
  the sampled columns are materialized for histogram construction; the win
  scales with the excluded fraction (29.7× end-to-end at
  ``feature_fraction = 0.1``, 2.33× at 0.6, on the Numerai deep regime;
  21 Oct 2026 on ``a82336d8``).
- **GPU-native dataset construction** — dense binning, row-data build, and EFB
  pre-checking run on the device; CuPy and ``__cuda_array_interface__`` inputs
  are ingested without a host round-trip.
- **Quantized training, two ways** — ``quant_mode=stochastic`` is the speed
  end (default 4 bins, auto-raising to 16/64 on large data with small leaves);
  ``quant_mode=fixedpoint`` is the near-lossless end (default 64 bins,
  deterministic rounding with outlier-robust scaling). Override with
  ``quant_bins`` in ``[2, 32767]``. Both modes are bit-reproducible run to run
  and across GPU models (verified sm_89 vs sm_120). With ``quant_mode=none``,
  set ``deterministic=true`` for repeatable non-quantized models.
- **An execution planner** — shape-conditional kernel choices are resolved once
  from the data and parameters (``cuda_plan=auto``), bit-identical except where
  documented (``robust_scale``, ``nonquant_deterministic``,
  ``nonquant_hist_cost``), and individually overridable.
- **Single-node multi-GPU scaling (Linux only)** — set ``num_gpu=N``
  (``tree_learner="serial"`` for row-split NCCL or ``tree_learner="feature"``
  for in-process feature-parallel) to scale across 1–8 NVIDIA GPUs on Linux
  with near-complete single-GPU CUDA feature parity (see ``MULTI_GPU.md`` for
  the remaining single-GPU-only exceptions; Windows CUDA builds are single-GPU
  only, and macOS uses single-GPU Apple Silicon Metal). On 200M × 64F, 8× RTX
  PRO 6000 PCIe scales **8.21×** (no NVLink required) and 8× H100 SXM NVLink
  scales **6.76×**, both with measured ``pred_head_max_diff = 0.0``.
- **Native Apple Silicon Metal GPU backend** — on M1–M5+ Macs
  (``device_type="metal"`` / ``device="metal"``), runs single-command-buffer
  device trees, quantized and full-precision integer histograms, concurrent
  multiclass and Random Forests, oblivious / vector-leaf / sparse / 1–2-bit /
  ultra-wide ``p >> n`` trees, batched ensembles and CV, standalone estimators
  (``FalcataRandomForest*``, ``FalcataExtraTrees*``, ``RandomSurvivalForest``,
  ``IsolationForest``, ``CausalForest``, ``EBMRegressor`` / ``EBMClassifier``,
  ``CatSetForest``, ``NeuralTabularModel``, ``fit_many``, Tomek Links), Metal
  TreeSHAP, and zero-copy ``MTLBuffer`` inference directly in Unified Memory
  with zero Xcode IDE or offline shader toolchain needed.
- **Native GPU inference & lossless forest compression** — ``Booster.predict()``
  scores dense rows on the GPU with zero extra dependencies, with fast pairwise
  summation (default on CUDA, ~1e-13 rounding vs CPU) and ``deterministic=True``
  tree-order summation (bit-identical to CPU, default when host arrays
  auto-route to GPU). Supports CuPy/PyTorch device arrays, Gauss-Legendre
  Quadrature-TreeSHAP (``pred_contrib`` and ``pred_interactions``),
  ``pred_early_stop``, and batched multi-model ``falcata.predict_many``.
  ``falcata.compress()`` compiles models natively in C++ via adaptive
  QuickScorer / v-QuickScorer / RapidScorer, Painsky & Rosset entropy coding
  (``.flca`` / ``FENC``), Algebraic Decision Diagrams, Born-Again single-tree
  compilation, FIL/C/LLVM/Tensor backends, and an empirical ``dynamic``
  CPU↔CUDA auto-router with small-batch CPU calibration.
- **Batched diverse-tree AutoML (``DiverseEnsemble``)** — trains a diverse GPU
  zoo of tree families (leaf-wise GBDT, Extra-Trees, oblivious, GPU DART,
  Breiman RF/ERT, multi-scale & supervised MHLD sparse-oblique, piecewise-linear
  ``gbdt_pl_d4`` / ``linear_tree``, skewed-target Huber/``log1p``), with native
  embedded ``CatCTRPool`` (multiclass, nested fold-clean, RSFC),
  ``FeaturePool`` v4 (interactions, group-by, frequency, row stats, Sparse
  SVD), and ``ObliquePool`` v2 (RankGauss), native C++ selection & ``time_limit``
  budgeting, plus 2-stage GPU successive halving, native C++/CUDA TabM-mini
  neural zoo, multi-scale ``RFFKernelModel`` v2, and L2 residual stacking in
  ``preset="max"``.
- **Broad tabular ML, bioinformatics & zero-dependency export** — first-class
  imbalanced learning (``row_mult`` RUS/ROS, Tomek Links, Focal/ASL/LDAM, tail
  binning, Elkan prior recalibration), GPU ``IsolationForest``,
  ``survival_aft`` / ``survival_cox`` & ``RandomSurvivalForest``,
  ``CausalForest`` / ``UpliftForest``, glass-box ``EBMRegressor`` /
  ``EBMClassifier`` (GA2M), ``CatSetForest``, ``ConformalRegressor`` /
  ``ConformalClassifier``, probabilistic uncertainty (``distributional``, PGBM,
  ``IBUGRegressor``, ``multi_quantile``, virtual ensembles), ``fairgbm``, era
  splitting/objectives & feature-neutral boosting, Nesterov AGB,
  ``feature_fraction_bylevel``, ``ordinal_cdf`` & ``negative_binomial``,
  scikit-learn-parity ``FalcataRandomForest*`` / ``FalcataExtraTrees*`` &
  ``falcata.ranger``, native ``fit_many`` & bioinformatics modules
  (``falcata.grn`` GRNBoost2/GENIE3, ``falcata.select`` Boruta/Altmann/Vita,
  ``falcata.irf``, ``falcata.impute`` MissForest, ``falcata.multilabel``,
  ultra-wide ``p >> n``, zero-expansion PLINK ``.bed``/``.pgen`` & 1/2-bit
  packed-bit readers, ``gbm_step``, ``partial_dependence``,
  ``shap_explanation``, ``refit_many``, ``strict_params``), and zero-dependency
  native C++ exporters for **ONNX**, **Treelite v4/v5 JSON / ``to_treelite``**,
  **PMML 4.4**, and synthesisable **FPGA Verilog RTL** (``export_fpga``).

Every training optimization is enforced by a local GPU regression-gate suite
(496-cell config × shape lattice: 148 md5-fingerprinted, 345 plan-flip
equality, 3 metric cells) plus nightly CPU-parity fuzzing and performance gates.

Install
-------

.. code:: sh

    pip install falcata

On Linux x86_64 this installs a **prebuilt wheel** — no compilation, no CUDA
toolkit needed — built with CUDA 13, with native GPU code for sm_75 through
sm_120 (T4, RTX 20xx, A100, RTX 30xx/40xx, H100, B100/B200/B300, RTX 50xx) and
PTX forward compatibility for newer architectures. It needs an NVIDIA driver
that supports CUDA 13 (R580 or newer). Older GPUs (Pascal and Volta) fail fast
with a message pointing at the source build; build with CUDA 12.x for those.

Everywhere else (and with ``pip install --no-binary falcata falcata``), pip
builds from source, which needs the CUDA toolkit (>= 11.0), CMake >= 3.28, a
C++17 compiler, and Python >= 3.10. The source distribution vendors every
dependency. The build compiles only for the GPU(s) in the machine (or all
supported toolkit architectures when no GPU is visible). To pick an
architecture explicitly (``--no-binary falcata`` makes ``pip`` build from source;
without it, ``pip`` takes the prebuilt wheel on Linux x86_64 and ignores the
setting):

.. code:: sh

    # RTX 5090 = 120, RTX 4090 = 89, A100 = 80, T4 = 75
    pip install falcata --no-binary falcata --config-settings=cmake.define.CMAKE_CUDA_ARCHITECTURES=89

There is a CPU build, though it is not what this library is for:

.. code:: sh

    pip install falcata --no-binary falcata --config-settings=cmake.define.USE_CUDA=OFF

Multi-GPU training (``num_gpu > 1``) is **Linux only** and enabled by default
on Linux — both the prebuilt wheel and source builds load ``libnccl.so.2`` at
runtime via ``dlopen`` (no build-time NCCL headers are needed). At runtime,
install ``libnccl.so.2`` via ``pip install "falcata[multigpu]"``, an NCCL 2.x
wheel (e.g. ``nvidia-nccl-cu13``), system ``libnccl2``, or
``conda install -c conda-forge nccl``. Windows CUDA builds are single-GPU only.

On **Apple Silicon macOS (M1 or newer)**, CMake enables the native Metal GPU
backend (``USE_METAL=ON``) by default with AppleClang (only macOS Command Line
Tools and Homebrew ``cmake``/``libomp``/``ninja`` are required; Intel Macs are
not supported). Select Metal with ``device_type="metal"`` for training and
``device="metal"`` (or omit ``device`` for automatic CPU/Metal routing) for
inference. Linux ARM64 source builds also support CPU and CUDA (including
Jetson Orin ``sm_87`` and Jetson Thor ``sm_110``).

Falcata installs under its own name only, so it coexists with stock LightGBM in
one environment; ``import lightgbm`` keeps resolving to LightGBM.

Quick start
-----------

.. code:: python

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

    # Lossless C++ forest compression & CPU/CUDA auto-routing
    cm = flc.compress(model, "dynamic", X_sample=X_valid)
    preds = cm.predict(X_test)

Compatibility with LightGBM
---------------------------

Falcata began as a fork of LightGBM and deliberately stays interoperable at the
data boundaries:

- **Models** with scalar leaves (without Falcata-specific extensions such as
  vector leaves, linear leaves, multiclass RF ``class_share``, per-node
  sparse-oblique splits, embedded feature pools, or objectives LightGBM lacks)
  written by Falcata load in stock LightGBM (and vice versa) with bit-identical
  predictions. ``Booster.to_lightgbm()`` returns a ``lightgbm.Booster`` (and
  refuses incompatible extensions), and ``sys.modules["lightgbm"] = falcata``
  works with tools such as Optuna and MLflow (for MLflow autologging, pass
  ``log_models=False`` and log models separately — see
  `Using Falcata with Other Tools <https://docs.mechafauna.ai/Falcata/guides/other-tools/>`_).
- **Binary datasets** (``.dataset``) interchange in both directions.
- **Parameter names** are unchanged; Falcata's additions (``quant_mode``,
  ``cuda_precision``, ``cuda_plan``) are new names upstream simply ignores.
- The historical ``LGBM_*`` C API names remain as aliases for ``FLC_*``. The
  Python package is ``import falcata`` only — code written against
  ``import lightgbm`` needs its import changed, nothing else.

License
-------

MIT. Falcata derives from LightGBM (copyright Microsoft Corporation and the
LightGBM developers, MIT); that copyright is retained. Falcata is not affiliated
with, endorsed by, or supported by Microsoft or the LightGBM maintainers.
