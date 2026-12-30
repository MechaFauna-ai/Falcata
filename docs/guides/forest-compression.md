# Lossless Forest Compression

Falcata includes a unified C++ **lossless forest compression and inference optimization suite** (`falcata.compress`) that compiles any trained `Booster`, `DiverseEnsemble`, or fitted `FalcataModel` into faster runtime representations and smaller disk artifacts — without changing model predictions.

---

## Quick Start

Compress any trained model after training, or inline during `falcata.train()` / `DiverseEnsemble.fit()`:

```python
import falcata as flc

# 1. Compress an existing Booster, DiverseEnsemble, or fitted FalcataModel
cm = flc.compress(booster, "dynamic", X_sample=X_valid)  # recommended ("auto" is an alias)
preds = cm.predict(X_test)                               # routes CPU vs CUDA automatically
print(cm.cpu_method, cm.gpu_method, cm.crossover_rows, cm.last_device_)
print(cm.stats)

# Persist as a self-contained .flca archive and reload in C++
cm.save("model.flca")
cm_loaded = flc.AutoCompressedModel.load("model.flca")

# 2. Or compress directly at the end of falcata.train()
cm = flc.train(
    params,
    dtrain,
    num_boost_round=500,
    compression="dynamic",
    compression_kwargs={"goal": "speed", "device": "auto"},
)
```

To list all registered compressor names and aliases in your environment:

```python
print(flc.available_compressors())
```

---

## Compression Modes & Backends

Every compressor returns a `CompressedModel` exposing `.predict(data, raw_score=False, num_threads=None, **kwargs)`, `.stats` (`CompressorStats`), and `.method`. Backends that preserve or emit a tree ensemble also expose `.to_booster()`, and serializable backends expose `.save(path)`, `.load(path)`, `.to_bytes()`, and `.from_bytes()`.

### 1. Unified C++ Auto-Compressors (`AutoCompressedModel`)

All planning heuristics, empirical micro-benchmarking, parity checks, per-tree hybrid CPU partitioning, ~5 ns per-call CPU↔CUDA batch-size routing, and archive persistence live in C++ (`src/compressor/auto_compressor.cpp`):

| Method | Aliases | Behavior | Key Kwargs |
| --- | --- | --- | --- |
| `"dynamic"` *(recommended)* | `"auto"` | Empirically micro-benchmarks eligible CPU/GPU backends on `X_sample` (up to 16,384 rows, auto-sampled from `train_set` in `flc.train()` and `X` in `DiverseEnsemble`), checks numerical parity (`parity_atol`), and calibrates the CPU↔CUDA batch-size crossover (`crossover_rows`). When a GPU backend handles medium/large batches (`0 < crossover_rows <= 64`), re-selects the fastest parity-verified CPU backend strictly on small batch sizes below `crossover_rows` (`N=1`, `N=8`, `N=16`) and updates the CPU cost model accordingly. | `X_sample=None`, `goal="speed"\|"size"\|"interpretability"`, `device="auto"\|"cpu"\|"cuda"`, `sign_only=False`, `target_threads=None`, `allow_aot=None`, `time_budget_s=2.0`, `hybrid_leaf_cutoff=64`, `gpu_backend="auto"\|"compiler-fil"\|"native-cuda"\|"none"`, `parity_atol=1e-4` |
| `"optimal"` | — | Zero-cost (`< 1 ms`) analytical planner using `FLC_BoosterInspectStructure` without empirical timing. Routes by active feature count (`v-quickscorer` for `64..159` active low-dedup features, `native-cpu` for `>= 160` active low-dedup features; `rapidscorer` is only picked by `"dynamic"`, when it measures fastest). Useful when no calibration sample is available or compile time must stay sub-millisecond. | `goal="speed"\|"size"\|"interpretability"`, `device="auto"\|"cpu"\|"cuda"`, `sign_only=False`, `target_threads=None`, `allow_aot=False`, `hybrid_leaf_cutoff=64`, `gpu_backend="auto"\|"compiler-fil"\|"native-cuda"\|"none"`, `eager_gpu=False` |
| `"hybrid"` | — | Partitions a heterogeneous forest per tree on CPU: routes shallow trees (`<= leaf_cutoff` leaves) to AVX2 QuickScorer and deep trees (`> leaf_cutoff` leaves) to branchless `FlatForestF32`. | `leaf_cutoff=64`, `device="cpu"\|"auto"\|"cuda"`, `gpu_backend="auto"\|"compiler-fil"\|"native-cuda"\|"none"` |

`AutoCompressedModel.predict()` also accepts a per-call `device="auto"|"cpu"|"cuda"` override and supports contiguous 2-D GPU device arrays (`__cuda_array_interface__` from CuPy / PyTorch) as well as host NumPy arrays and pandas DataFrames. After any call, `cm.last_device_` reports `"cpu"` or `"cuda"`, and `cm.plan` exposes the full JSON execution plan.

!!! note "Platform support (CUDA vs. Apple Silicon Metal)"
    GPU compression backends (`native-cuda` and `compiler-fil`) and CPU↔GPU auto-routing in `AutoCompressedModel` are **CUDA-only**. On Apple Silicon Macs (`USE_METAL=ON`), all CPU compression backends (`v-quickscorer`, `quickscorer`, `rapidscorer`, `hybrid`, `lossless-encoding`, `add`, `born-again`, `compiler-c`, `compiler-llvm`) work natively; for Metal GPU inference, call `booster.predict(X, device="metal")` directly (see the [Apple Silicon (Metal) Guide](apple-silicon-metal.md)).

!!! tip "Prefer `"dynamic"` over `"optimal"` when calibration data is available"
    Static `"optimal"` uses analytical heuristics that can occasionally pick a suboptimal backend on specific GPU/CPU ratios (for example `compiler-fil` on small-batch GPU). `"dynamic"` empirically measures candidates on your exact hardware and verifies parity against the native `Booster` within `parity_atol` before committing.

### 2. Direct Compression & Compilation Backends

You can also target any specific algorithm directly via `falcata.compress(model, method, **kwargs)`:

| Method | Aliases | Returned Class | Mechanism & Best Use Case | Key Kwargs |
| --- | --- | --- | --- | --- |
| `"quickscorer"` | `"qs"` | `QuickScorerModel` | Scalar QuickScorer (Lucchese et al., SIGIR 2015): threshold-sorted feature lookups with bitvector masks and exact sequential tree-order reduction. Fast CPU scoring for shallow/medium numerical forests. | `block_size=0` (`<= 0` = adaptive L2 auto sizing `64`/`128`/`256`; `> 0` = explicit) |
| `"v-quickscorer"` | `"v_quickscorer"`, `"vqs"` | `QuickScorerModel` | Vectorized AVX2 SIMD v-QuickScorer (Lucchese et al., SIGIR 2016): evaluates 8 rows in lockstep with L1-resident active-feature super-tiling, adaptive L2 tree-chunking, passive/active OpenMP wake gating, and bit-exact block-parallelism on small batches. | `block_size=0` (`<= 0` = auto; `> 0` = explicit) |
| `"rapidscorer"` | `"rs"` | `QuickScorerModel` | RapidScorer (Ye et al., KDD 2018): merged deduplicated thresholds and epitome bitmasks with the same L1/L2 tiling and bit-exact block-parallel engine. Usually slower than `v-quickscorer`, also with high threshold reuse. | `block_size=0` (`<= 0` = auto; `> 0` = explicit) |
| `"lossless-encoding"` | `"lossless_encoding"`, `"entropy"`, `"painsky-rosset"` | `LosslessEncodedModel` | Painsky & Rosset (IEEE TPAMI 2019) bit-for-bit entropy coding (depth-conditioned range coding for topology/features + path-interval-narrowed threshold coding + dictionary or IEEE-754 byte-plane leaf coding). Decompresses to a bit-identical `Booster` via `.to_booster()`. | `use_interval_narrowing=True`, `use_depth_conditioning=True`, `cache_booster=True` |
| `"add"` | `"algebraic-decision-diagram"`, `"add-lib"` | `AddModel` | Reduced Ordered Algebraic Decision Diagram (Gossen & Steffen, ADD-Lib): merges isomorphic subgraphs, eliminates infeasible same-feature paths, and optionally collapses early-decided binary signs. | `mode="exact"\|"sign"`, `var_order="frequency"\|"top_down"\|"index"`, `decision_threshold=0.0`, `leaf_precision=0.0`, `max_nodes=500_000`, `eliminate_infeasible=True` |
| `"born-again"` | `"born_again"`, `"born-again-trees"` | `BornAgainModel` | Vidal & Schiffer (ICML 2020) dynamic programming with branch-and-bound pruning to compile an ensemble into a **single functionally identical decision tree** (`.to_booster()`, `.trees_to_dataframe()`, `.dump_model()`). Best for small/interpretable ensembles. If the tree reaches `max_leaves` it is no longer identical: Falcata warns and `stats.extra["lossless"]` is `False`. | `mode=None\|"sign"\|"exact"`, `objective="depth_leaves"\|"leaves_depth"\|"heuristic"`, `decision_threshold=0.0`, `tolerance=1e-9`, `max_dp_states=500_000`, `max_leaves=1_000_000`, `time_limit_s=30.0`, `fallback_to_heuristic=True`, `post_prune=True` |
| `"compiler-fil"` | `"fil"`, `"cuml-fil"` | `CompiledFilGpuModel` | cuML FIL-style CUDA forest layout: BFS 16-byte nodes, shared-memory row cache, and warp-cooperative CUDA inference. Also exposes `benchmark_device_kernel_ms(X, repeats=30)` to measure pure device kernel latency. | *(none)* |
| `"compiler-c"` | `"tl2cgen"`, `"treelite"` | `CompiledCModel` | Emits native C source (`FLC_CompilerEmitCSourceOwned`) and compiles an `-O2 -march=native -fopenmp` shared library via GCC/Clang. | `opt_level=2`, `compiler=None` |
| `"compiler-llvm"` | `"lleaves"` | `CompiledLlvmModel` | Emits direct SSA LLVM IR (`FLC_CompilerEmitLlvmIrOwned`), compiles via Clang, and dispatches across OpenMP threads via `FLC_CompilerRunLlvmRangeParallel`. | `opt_level=2`, `clang_bin=None` |
| `"compiler-tensor"` | `"hummingbird"` | `CompiledTensorModel` | Hummingbird-style dense BLAS GEMM evaluation (`(I @ C >= D - 0.5) @ E`) in leaf blocks. | `max_leaves_per_block=1024`, `batch_size=4096` |

You can also invoke the compiler backends via `flc.compress(booster, "compiler", backend="c"|"llvm"|"tensor"|"fil", ...)`.

---

## Transparent Embedded `CatCTRPool`, `FeaturePool` & `ObliquePool` Support

Boosters trained with embedded feature pools (via `Booster.set_cat_ctr_pool()`, `Booster.set_feature_pool()`, `Booster.set_oblique_pool()`, or `DiverseEnsemble.to_booster()`) work **directly on raw input matrices** with the unified auto-compressors, the QuickScorer family, `lossless-encoding` and CUDA `fil`. `add`, `compiler-c`, `compiler-llvm` and `compiler-tensor` see only the trees: they expect the columns after the pools were applied and refuse raw inputs with a column-count error.

- **Shared C++ `EmbeddedFeatureTransform`**: `quickscorer`, `v-quickscorer`, `rapidscorer`, and CUDA `fil` (`CompiledFilGpuModel`) automatically copy any embedded `CatCTRPool`, `FeaturePool`, and/or `ObliquePool` from the source `Booster`, validate column widths, and transparently expand raw `float32` / `float64` inputs (OpenMP-parallel for batches `>= 256` rows) before forest evaluation. Pre-expanded augmented inputs are also accepted cleanly.
- **Lossless persistence in `lossless-encoding` (`FENC`)**: `FLC_CompressLosslessEncodingOwned` preserves embedded `CatCTRPool` and `ObliquePool` definitions in a backward-compatible `POOL` trailer appended to the `FENC` payload (producing byte-identical output when no pools are attached). Calling `LosslessEncodedModel.from_bytes()` / `.load()` / `.to_booster()` restores both pools bit-identically.
- **Unified `auto` / `dynamic` / `optimal` / `hybrid` (`AutoCompressedModel`)**: Automatically detects embedded pools via `FLC_BoosterInspectStructure`, runs fused CPU/CUDA prediction on raw inputs, and stores the full Booster (including embedded pools) inside `.flca` archives.

```python
# Booster with both CatCTRPool and ObliquePool embedded:
bst = ens.to_booster()

# These compressors accept raw X_test directly — no manual transform_features() needed:
qs = flc.compress(bst, "v-quickscorer")
enc = flc.compress(bst, "lossless-encoding")
fil = flc.compress(bst, "fil")          # on CUDA builds

preds_qs = qs.predict(X_test)           # matches bst.predict(X_test)
preds_enc = enc.predict(X_test)         # bit-identical (atol=0.0)
preds_fil = fil.predict(X_test)         # CUDA FIL on raw X_test
```

---

## Compressed Archive Formats & Serialization

| Backend / Class | Typical Extension | Binary Magic Header | Contents & Notes |
| --- | --- | --- | --- |
| `AutoCompressedModel` (`auto` / `dynamic` / `optimal` / `hybrid`) | `.flca` *(or `.flcd` for dynamic)* | `FLCAUTO1` (8 bytes) | Stores calibrated `DeviceCostModel`, JSON execution plan, and either a `FENC` entropy-coded payload (for single-output axis-aligned numerical forests — ~1.18×–1.22× smaller than `.falb` on diverse ensembles, 8.5×–13.6× smaller than `.txt`) or a `.falb` payload (for categorical, oblique, multiclass, or vector-leaf models). Rebuilds runtime engines automatically on `AutoCompressedModel.load(path, eager_gpu=False)`. |
| `LosslessEncodedModel` (`lossless-encoding`) | `.fenc` *(or any path)* | `FENC` (4 bytes) | Painsky & Rosset entropy-coded tree streams plus optional `POOL` trailer when embedded `ObliquePool`/`CatCTRPool` are attached. Restores a bit-identical `Booster` via `.to_booster()`. |
| `AddModel` (`add`) | `.fadd` *(or any path)* | `FADD` (4 bytes) | Compact binary reduced ADD DAG(s). Restores directly via `AddModel.load(path)` / `AddModel.from_bytes(raw)`. |
| `BornAgainModel` (`born-again`) | `.falb` or `.txt` | Standard `.falb` / LightGBM `v4` | Saves the single compiled tree via `Booster.save_model()`. |

When a compressed model carries `pandas_categorical` metadata, Python appends an optional `FLCPDCAT` JSON footer so DataFrame category mappings round-trip across `.save()`/`.load()` and `pickle`.

---

## Structural Inspection (`inspect_booster_structure`)

Before choosing a compression strategy manually, inspect any `Booster` in sub-millisecond C++ (`FLC_BoosterInspectStructure`):

```python
profile = flc.inspect_booster_structure(booster)
print(
    f"trees={profile.num_trees}, leaves=[{profile.min_leaves}..{profile.max_leaves}], "
    f"max_depth={profile.max_depth}, dedup={profile.threshold_dedup_ratio:.2f}x, "
    f"hybrid_eligible={profile.is_heterogeneous_for_hybrid}"
)
```

`EnsembleProfile` exposes `num_trees`, `total_nodes`, `total_leaves`, `min_leaves`, `max_leaves`, `max_depth`, `num_features`, `has_cat`, `has_oblique`, `is_linear`, `average_output`, `num_tree_per_iteration`, `leaf_value_dim`, `is_binary`, `num_trees_le_32`, `num_trees_33_64`, `num_trees_gt_64`, `total_splits`, `unique_thresholds`, `num_class`, `per_tree_leaves`, plus helper properties `is_single_output_axis_aligned`, `threshold_dedup_ratio`, and `is_heterogeneous_for_hybrid`.
