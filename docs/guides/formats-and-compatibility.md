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
| **Linear trees (`linear_tree=True`)** | **Not supported** (saving fails). | Supported natively (text only). |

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

## 2. Python `pickle` Payload Format

When pickling a `Booster` or scikit-learn estimator (`pickle.dumps(model)`), Falcata writes the compact **`falb`** payload by default (~10× smaller pickles, bit-identical predictions), automatically falling back to text for linear-tree models (which `.falb` does not support). Unpickling **always accepts both** `falb` and `text` payloads.

```python
import falcata as flc

print(flc.get_pickle_format())  # "falb" (default)

# Switch to LightGBM-compatible text pickles if needed for older readers
flc.set_pickle_format("text")
```

You can also set the process default before import via the environment variable `FALCATA_PICKLE_FORMAT=falb|text`.

---

## 3. Importing Foreign Models: XGBoost & CatBoost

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

## 4. LightGBM Compatibility Summary

Falcata preserves intentional compatibility layers so LightGBM pipelines can adopt Falcata with minimal changes:

1. **Scalar text models (`version=v4`)**: Format-compatible in both directions with stock LightGBM for standard scalar GBDT models — scalar GBDT models trained on Falcata GPU can be served directly by stock `lightgbm` on CPU with identical predictions (and vice versa). *(Falcata writes its own parameter lines in the trailing metadata section, which stock LightGBM ignores; **vector-leaf** models and 1.3.0+ **multiclass Random Forests** using `class_share` are Falcata extensions and must be served by Falcata, not stock LightGBM.)*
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
- **Vector-leaf text models**: Use `leaf_value_dim=T` per tree, unreadable by stock LightGBM.
- **CUDA `feature_fraction_bynode < 1.0`**: Uses keyed per-node RNG (`level_bynode_masks`) by default; disable with `cuda_plan="auto,level_bynode_masks:off"` for legacy shared-stream draws.
- **Multiclass Random Forests (1.3.0+)**: Store unit-hessian `class_share` leaf values and normalize predictions to sum to 1 instead of softmax.
- **Removed backends**: OpenCL and HIP/ROCm are removed.
