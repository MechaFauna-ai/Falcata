# Model Formats, Importers & LightGBM Compatibility

Falcata maintains seamless interoperability with stock LightGBM while adding a compact binary model format (`.falb`) and exact importers for XGBoost and CatBoost models.

---

## 1. Model File Formats: `.falb` vs LightGBM Text (`v4`)

| Aspect | Falcata Binary (`.falb`) | LightGBM Text (`.txt`, `version=v4`) |
| --- | --- | --- |
| **File size** | ~**10× smaller** than text (even smaller with `f32_leaves=True`). | Human-readable plain text. |
| **Load / save speed** | Fast binary serialization with optional zlib compression (level 0–9, default 6; level `0` keeps sections raw and mmap-able). | Standard LightGBM text parser (optimized in Falcata 1.3.0). |
| **Predictions** | **Bit-identical** to text by default (`f32_leaves=False`). | Reference format. |
| **Readers** | Falcata only. | Falcata, stock `lightgbm`, Treelite, NVIDIA FIL, `m2cgen`, etc. (for standard scalar GBDT models). |
| **Vector-leaf models** | Supported natively. | Supported by Falcata via `leaf_value_dim=T` extension (not readable by stock LightGBM). |
| **Per-node sparse oblique splits (`split_axis="sparse_oblique"`)** | Supported natively. | Supported by Falcata via `oblique_boundaries`/`oblique_features`/`oblique_weights`/`oblique_imputes` tree fields (not readable by stock LightGBM). |
| **Embedded `CatCTRPool`, `FeaturePool` & `ObliquePool`** | Supported natively (embedded inside the binary artifact). | Supported by Falcata via trailing `cat_ctr_pool:`, `feature_pool:`, and `oblique_pool:` sections (requires Falcata at inference time to expand raw inputs). |
| **Linear trees (`linear_tree=True`)** | Supported natively in `.falb` v1 (pure and mixed with piecewise-constant trees; FP64 leaf coefficients). | Supported natively. |
| **Composite models (`CompositeBoosting`)** | Supported natively via `FLCC` binary container (`v1` for additive-residual / L2-stack; `v2` for hybrid additive with `log1p` / `FLRF` RFF / `FLNT` neural terms — older v1-only readers reject `FLCC` v2; `v3` only when a hybrid has signed magnitude terms, which earlier readers reject). | Supported natively via `composite` text container (`version=1` / `version=2` / `version=3`, Base64-wrapped binary RFF/neural payloads in v2; signed magnitude terms in v3). |

### Saving & Loading in Python

```python
# Auto-selects format by extension: .falb -> binary, anything else -> text
booster.save_model("model.falb")
booster.save_model("model.txt")

# Explicit format override
booster.save_model("model.bin", format="falb", with_stats=True, with_diagnostics=True)

# In-memory binary / string serialization
payload_bytes = booster.model_to_binary(
    with_stats=False,       # True keeps node counts/weights (needed for pred_contrib / dump_model)
    with_diagnostics=False, # True keeps split_gain/internal_value (needed for gain importance)
    f32_leaves=False,       # True stores float32 leaves (LOSSY ~1e-8 rel, ~35% smaller)
    compress_level=6,       # 0 = uncompressed/mmap-able, 1..9 = zlib compression
)
booster_from_bytes = flc.Booster(model_bin=payload_bytes)

model_str = booster.model_to_string()
booster_from_str = flc.Booster(model_str=model_str)

# Loading from file sniffs magic bytes regardless of extension
loaded = flc.Booster(model_file="model.falb")
```

!!! warning "Optional `.falb` metadata sections"
    By default, `save_model(..., format="falb")` and `model_to_binary()` omit per-node counts/weights (`with_stats=False`) and split gains/internal values (`with_diagnostics=False`) to minimize artifact size (~3× smaller). Pass `with_stats=True` if you need `pred_contrib` (TreeSHAP), `trees_to_dataframe()`, or `dump_model()` after reloading, and `with_diagnostics=True` if you need `feature_importance(importance_type="gain")`.

### Converting Models via CLI (`python -m falcata convert`)

```bash
# Text -> FALB (lossless by default: keeps stats & diagnostics unless dropped)
python -m falcata convert model.txt model.falb

# Smallest lossless inference-only FALB (drops stats & diagnostics)
python -m falcata convert model.txt model.falb --drop-stats --drop-diagnostics

# Lossy float32 leaves + uncompressed sections for mmap
python -m falcata convert model.txt model.falb --f32-leaves --compress-level 0

# FALB -> LightGBM-compatible text
python -m falcata convert model.falb model.txt
```

---

## 2. Compressed Model Archives (`.flca` / `.flcd`, `FENC`, `FADD`)

In addition to `.falb` and LightGBM `.txt`, Falcata 1.4.0's [Lossless Forest Compression](forest-compression.md) suite introduces compact self-contained binary archives:

| Archive / Format | Class | Binary Magic Header | Contents & Behavior |
| --- | --- | --- | --- |
| **AutoCompressor Archive** (`.flca` / `.flcd`) | `AutoCompressedModel` (`auto`, `dynamic`, `optimal`, `hybrid`) | `FLCAUTO1` (8 bytes) | Bundles the JSON execution plan, calibrated CPU↔CUDA `DeviceCostModel`, and either a `FENC` Painsky & Rosset entropy-coded payload (single-output axis-aligned numerical forests) or a `.falb` payload (categorical, oblique, multiclass, vector-leaf, or embedded-pool models). |
| **Entropy-Coded Forest** (`FENC`) | `LosslessEncodedModel` (`lossless-encoding`) | `FENC` (4 bytes) | Bit-for-bit Painsky & Rosset range-coded tree streams. When an embedded `ObliquePool` and/or `CatCTRPool` is attached to the `Booster`, appends a backward-compatible `POOL` trailer (byte-identical when no pools are attached). |
| **Reduced ADD DAG** (`FADD`) | `AddModel` (`add`) | `FADD` (4 bytes) | Compact serialized Algebraic Decision Diagram DAG(s) for exact or sign-collapsed evaluation. |
| **Born-Again Single Tree** | `BornAgainModel` (`born-again`) | `.falb` or LightGBM `v4` | Saved as a standard 1-tree Falcata `Booster`. |

All Python-serialized compressed archives (`AutoCompressedModel`, `LosslessEncodedModel`, `AddModel`) also preserve `pandas_categorical` metadata via an optional `FLCPDCAT` footer.

---

## 3. Python `pickle` Payload Format

When pickling a `Booster` or scikit-learn estimator (`pickle.dumps(model)`), Falcata writes the compact **`falb`** (or **`FLCC`** for composite boosters) payload by default (~10× smaller pickles, bit-identical predictions), including for `linear_tree=True` and mixed models. Unpickling **always accepts both** binary and text payloads.

```python
import falcata as flc

print(flc.get_pickle_format())  # "falb" (default)

# Switch to LightGBM-compatible text pickles if needed for older readers
flc.set_pickle_format("text")
```

You can also set the process default before import via the environment variable `FALCATA_PICKLE_FORMAT=falb|text`.

---

## 4. Importing Foreign Models: XGBoost & CatBoost

Falcata can convert trained **XGBoost** and **CatBoost** models into native Falcata `Booster` objects so you can score heterogeneous ensembles through one GPU/CPU engine (including `falcata.predict_many` and `.falb` serialization). Conversions are **exact** — unsupported structures fail fast with `ValueError` rather than silently approximating.

### `falcata.from_xgboost`

```python
import falcata as flc

# Accepts: xgboost.Booster, XGBRegressor/Classifier/Ranker, .json/.ubj path, dict, or JSON bytes
booster = flc.from_xgboost("xgb_model.json")
preds = booster.predict(X_test.astype("float32"), device="cuda")
```

- **Supported**: `gbtree` and `dart` boosters over numeric features for regression, binary, and multiclass objectives, including missing values. Reading `.json` requires **no `xgboost` installation** (`.ubj` and legacy binary files use `xgboost` to export JSON).
- **Exact conversion details**:
  - XGBoost routes left on `x < threshold`; Falcata routes left on `x <= threshold`. Each threshold is stepped to the next lower `float32` value so `x <= t'` is mathematically identical to `x < t` on `float32` inputs.
  - XGBoost's `base_score` (stored in output space) is mapped via the inverse link function and emitted as a constant first tree (preserving per-class base scores for multiclass).
  - For `multi:softmax`, Falcata returns class probabilities; call `.argmax(axis=1)` to recover class labels.
  - **Float32 precision tip**: Because XGBoost truncates inputs to `float32`, feed `float32` inputs to both engines if you compare predictions bit-for-bit.
- **Rejected with `ValueError`**: `gblinear`, native categorical splits, and multi-output trees.

### `falcata.from_catboost`

```python
import falcata as flc

# Accepts: CatBoost estimator, .json/.cbm path, parsed dict, or JSON bytes
booster = flc.from_catboost("cb_model.json")
preds = booster.predict(X_test, device="cuda")
```

- **Supported**: Oblivious (symmetric) CatBoost models over numeric features with loss functions `RMSE`, `MAE`, `Quantile`, `Logloss`, `Poisson`, and `LossFunctionChange`. Symmetric trees are unrolled into exact binary trees (larger node count, identical predictions to ~`1e-6` relative). Reading `.json` requires **no `catboost` installation** (`.cbm` files use `catboost` to export JSON).
- **Rejected with `ValueError`**: categorical/CTR features, multiclass models, and non-oblivious trees.

---

## 5. Native Zero-Dependency Model Export (ONNX, Treelite, PMML & FPGA Verilog)

Falcata exports trained `Booster` models directly from C++ with **zero Python export dependencies** (no `onnxmltools`, `skl2onnx`, `hummingbird`, or `hls4ml` required):

### ONNX, Treelite v4/v5 JSON (`to_treelite`) & PMML 4.4

```python
import falcata as flc

# 1. ONNX-ML TreeEnsemble (IR v8, opset 18 + ai.onnx.ml opset 3; regression, binary, multiclass, vector-leaf, sparse oblique)
onnx_bytes = booster.export_onnx("model.onnx", model_name="falcata_model")

# 2. Treelite v4/v5 JSON or live treelite.Model (supports categorical splits, vector leaves, sparse oblique & pool expansion)
tl_json = booster.export_treelite_json("model_treelite.json", expand_pools=True)
tl_model = booster.to_treelite()  # requires optional `treelite` package

# 3. PMML 4.4 XML (regression, binary, multiclass, categorical splits, sparse oblique & embedded pools)
pmml_xml = booster.export_pmml("model.pmml", model_name="falcata_model")
```

- All three serializers are implemented in C++ (`FLC_BoosterExportOnnxOwned`, `FLC_BoosterExportTreeliteJsonOwned`, `FLC_BoosterExportPmmlOwned`), support scalar trees, oblivious trees, multi-target **vector-leaf** models, **sparse oblique** trees, and embedded `CatCTRPool`/`FeaturePool`/`ObliquePool` transforms, and accept `start_iteration`, `num_iteration`, and `raw_score`.
- `linear_tree=True` models are rejected explicitly (and `CatCTRPool` v3 RSFC hashes, `ObliquePool` v2 RankGauss knots, and `FeaturePool` row-stats/SVD blocks fail loudly in `export_onnx` / `export_pmml`, while `export_treelite_json` records full `falcata_preprocessing` metadata; pass `raw_score=True` when an objective's post-transform is unsupported by the target format). See [Advanced Features §26](advanced-features.md) for full details.

### First-Class FPGA Verilog-2001 RTL Export (`export_fpga`)

Compile any scalar axis-aligned `Booster` directly into a self-contained, synthesisable **Verilog-2001 RTL** project (`FLC_BoosterExportFpga`) with bit-exact C++ reference verification, an Icarus/Verilator testbench, and `report.json` / `meta.json`:

```python
import falcata as flc

# Available as both Booster.export_fpga(...) and falcata.export_fpga(booster, ...)
report = booster.export_fpga(
    "fpga_out",
    target="generic",          # "generic" | "xilinx_xc7" | "ecp5" | "gowin"
    clock_ns=4.0,              # target clock period for pipeline staging
    input="float32",           # "float32" (bit-exact IEEE-754) | "binned" (quantized feature bins)
    frac_bits="auto",          # fixed-point leaf precision ("auto" or int)
    tolerance=1e-6,            # max allowed fixed-point leaf quantization error
    reload="none",             # "none" | "leaves" (runtime leaf-value reload bus)
    share_comparators=True,    # deduplicate shared (feature, threshold) comparators across trees
    axi_stream=False,          # optional AXI4-Stream wrapper
    emit_argmax=False,         # optional hardware argmax output for multiclass
)
print(report["target"], report["pipeline_depth"], report["num_distinct_comparators"], report["estimated_latency_ns"])
```

- Supports scalar axis-aligned numerical and categorical splits, exact `NaN` / `zero_as_missing` / `kZeroThreshold` routing semantics, regression / binary / multiclass, and `average_output` (Random Forests); rejects `linear_tree`, sparse oblique splits, vector leaves, and embedded feature pools.
- Generates `Makefile`, top-level + per-tree/comparator Verilog modules, testbench with golden test vectors, `report.json` / `meta.json`, and target constraint/synthesis scripts. See [`docs/design/fpga-export.md`](https://github.com/MechaFauna-ai/Falcata/blob/master/docs/design/fpga-export.md) and [`docs/2026-12-20_fpga-export-feasibility-report.md`](https://github.com/MechaFauna-ai/Falcata/blob/master/docs/2026-12-20_fpga-export-feasibility-report.md).

---

## 6. LightGBM Compatibility Summary

Falcata preserves intentional compatibility layers so LightGBM pipelines can adopt Falcata with minimal changes:

1. **Scalar text models (`version=v4`)**: Format-compatible in both directions with stock LightGBM for standard scalar GBDT and scalar oblivious (`tree_growth="oblivious"`) models — scalar models trained on Falcata GPU can be served directly by stock `lightgbm` on CPU with identical predictions (and vice versa). *(Falcata writes its own parameter lines in the trailing metadata section, which stock LightGBM ignores; **vector-leaf** models, **per-node sparse oblique** models (`split_axis="sparse_oblique"`), models with **embedded `ObliquePool`/`CatCTRPool`**, 1.3.0+ **multiclass Random Forests** using `class_share`, and **objectives LightGBM lacks** are Falcata extensions and must be served by Falcata, not stock LightGBM. **Linear-leaf** models load there, but predict differently for infinite values and values beyond the float32 range. `Booster.to_lightgbm()` checks all of this, see [Using Falcata with Other Tools](other-tools.md).)*
   `Booster.to_lightgbm()` does this conversion and refuses every model LightGBM would predict differently; see [Using Falcata with Other Tools](other-tools.md).
2. **Binary `.dataset` caches**: Preserves the LightGBM binary dataset header tokens so existing `.dataset` caches load without rebuilding.
3. **Python API & sklearn aliases**: Exports `LGBMModel`, `LGBMRegressor`, `LGBMClassifier`, `LGBMRanker`, `DaskLGBMRegressor`, `DaskLGBMClassifier`, and `DaskLGBMRanker` alongside the `Falcata*` names.
4. **Parameter names & legacy spellings**:
   - All LightGBM parameter names and aliases remain valid (`num_leaves`, `use_quantized_grad`, `min_split_gain`, etc.).
   - `device_type="gpu"` logs a deprecation warning and routes to `device_type="cuda"`.
   - `gpu_platform_id` still parses (as a no-op) so legacy configs and saved models keep loading cleanly.
5. **C API aliases**: Exported symbols use the `FLC_*` prefix; `include/Falcata/c_api_compat.h` provides zero-cost inline `LGBM_*` aliases for existing C/C++ consumers.

### Intentional Differences from Stock LightGBM

- **Default device on CUDA builds**: Leaving `device_type` unset auto-selects `cuda` when a GPU is available (LightGBM defaults to `cpu`).
- **Default pickle format**: `falb` binary instead of text (revert with `set_pickle_format("text")`).
- **Vector-leaf, per-node sparse oblique, and embedded-pool models**: Use Falcata-specific tree fields (`leaf_value_dim=T`, `oblique_boundaries`/`oblique_features`/`oblique_weights`/`oblique_imputes`) or trailing pool sections (`cat_ctr_pool:`, `oblique_pool:`), unreadable by stock LightGBM (note: scalar oblivious trees without embedded pools *are* exported as standard binary trees readable by stock LightGBM).
- **CUDA `feature_fraction_bynode < 1.0`**: Uses keyed per-node RNG (`level_bynode_masks`) by default; disable with `cuda_plan="auto,level_bynode_masks:off"` for legacy shared-stream draws. With `feature_fraction_bylevel < 1.0`, CPU, CUDA, and Metal draw the same keyed samples, whatever the plan.
- **Multiclass Random Forests (1.3.0+)**: Store unit-hessian `class_share` leaf values and normalize predictions to sum to 1 instead of softmax.
- **Removed backends**: OpenCL and HIP/ROCm are removed.
