# Quick Start

This page walks through Falcata's core Python API, scikit-learn interface, GPU-resident zero-copy workflows, cross-validation, and model persistence.

---

## 1. Core API (`Dataset` + `train`)

```python
import falcata as flc
import numpy as np

rng = np.random.default_rng(42)
X_train = rng.standard_normal((100_000, 64)).astype(np.float32)
y_train = (X_train[:, 0] - 0.5 * X_train[:, 1] + 0.2 * rng.standard_normal(100_000)).astype(np.float32)

X_valid = rng.standard_normal((20_000, 64)).astype(np.float32)
y_valid = (X_valid[:, 0] - 0.5 * X_valid[:, 1]).astype(np.float32)

dtrain = flc.Dataset(X_train, label=y_train)
dvalid = flc.Dataset(X_valid, label=y_valid, reference=dtrain)

params = {
    "objective": "regression",
    "metric": "rmse",
    "num_leaves": 63,
    "max_depth": 6,
    "learning_rate": 0.05,
    "quant_mode": "fixedpoint",
}

evals_result = {}
booster = flc.train(
    params,
    dtrain,
    num_boost_round=500,
    valid_sets=[dvalid],
    valid_names=["valid"],
    callbacks=[
        flc.early_stopping(stopping_rounds=50, verbose=True),
        flc.log_evaluation(period=50),
        flc.record_evaluation(evals_result),
    ],
)

preds = booster.predict(X_valid, num_iteration=booster.best_iteration)
```

!!! tip "Automatic GPU selection (CUDA & Apple Silicon Metal)"
    On CUDA builds, leaving `device_type` unset automatically selects `device_type="cuda"` when an NVIDIA GPU is detected (logged once at startup). On Apple Silicon macOS builds (`USE_METAL=ON`), pass `"device_type": "metal"` for Metal GPU training and `device="metal"` (or omit `device=` for automatic cost-model CPU/Metal routing) for inference — see the [Apple Silicon (Metal) Guide](../guides/apple-silicon-metal.md). To force CPU on any platform, set `"device_type": "cpu"` (both `"quant_mode": "none"` and quantized modes are supported on CPU starting in Falcata 1.5.0).

### Supported Input Data Types

`flc.Dataset` accepts:

- **NumPy** 2-D arrays (`float32`, `float64`, integer/uint/float16 dtypes)
- **GPU device arrays** via `__cuda_array_interface__` (**CuPy**, **PyTorch CUDA tensors**, cuDF) for the feature matrix `X` (labels, weights, groups, and init scores are host arrays)
- **pandas DataFrames** (including `category` dtype for automatic categorical feature detection)
- **Polars DataFrames** and **PyArrow Tables / RecordBatchReaders** (columnar zero-copy C Data Interface)
- **SciPy sparse matrices** (`csr_matrix`, `csc_matrix`)
- **Text files** (CSV, TSV, LibSVM) and **binary `.dataset` files**
- **Custom `flc.Sequence`** objects for streaming/out-of-core datasets

`Booster.predict` accepts NumPy 2-D arrays, GPU device arrays (`__cuda_array_interface__`), pandas DataFrames, Polars DataFrames, PyArrow Tables, SciPy CSR/CSC sparse matrices, and text files (CSV/TSV/LibSVM).

---

## 2. Scikit-Learn API

Falcata ships drop-in scikit-learn estimators: `FalcataRegressor`, `FalcataClassifier`, `FalcataRanker`, and `FalcataModel`.

For one-line LightGBM migration, the aliases `LGBMRegressor`, `LGBMClassifier`, `LGBMRanker`, and `LGBMModel` are also exported.

!!! note "Lazy scikit-learn import"
    `import falcata` does **not** import `scikit-learn` until you access one of the estimator classes, keeping import latency low for core API users.

```python
import falcata as flc
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=50_000, n_features=40, random_state=0)
X_tr, X_va, y_tr, y_va = train_test_split(X.astype("float32"), y, test_size=0.2, random_state=0)

clf = flc.FalcataClassifier(
    n_estimators=400,
    num_leaves=63,
    max_depth=6,
    learning_rate=0.05,
    quant_mode="fixedpoint",
    random_state=0,
)
clf.fit(
    X_tr,
    y_tr,
    eval_set=[(X_va, y_va)],
    callbacks=[flc.early_stopping(stopping_rounds=40, verbose=False)],
)

proba = clf.predict_proba(X_va)
labels = clf.predict(X_va)
```

Any Falcata engine parameter (such as `quant_mode`, `quant_bins`, `cuda_precision`, `cuda_plan`, `num_gpu`, `linear_tree`) can be passed directly as keyword arguments to the estimator constructor.

Beyond standard GBDT estimators, Falcata also ships standalone native C++/CUDA estimators for glass-box modeling (`EBMRegressor`, `EBMClassifier`), survival (`RandomSurvivalForest`), causal/uplift inference (`CausalForest`, `UpliftForest`), categorical-set features (`CatSetForest`), anomaly detection (`IsolationForest`), neural & kernel tabular models (`NeuralTabularModel`, `RFFKernelModel`), and uncertainty quantification (`IBUGRegressor`, `ConformalRegressor`, `ConformalClassifier`) — see [Advanced Features](../guides/advanced-features.md) and the [Python API Reference](../reference/python-api.md).

---

## 3. End-to-End GPU Workflow (CuPy / PyTorch)

When your feature matrix already lives on the GPU, pass a CuPy array or PyTorch CUDA tensor directly as `data` to `Dataset` and `predict` — features stay on device without a host round-trip, and predictions are returned as device arrays of the same library. Labels (and optional weights/groups/init scores) are passed as host arrays (e.g., NumPy):

```python
import cupy as cp
import falcata as flc

X_gpu = cp.random.randn(200_000, 128, dtype=cp.float32)
y_host = cp.asnumpy((X_gpu[:, 0] * 2.0 - X_gpu[:, 1]).astype(cp.float32))

# Feature matrix is binned directly on the GPU without copying X_gpu back to CPU
dtrain = flc.Dataset(X_gpu, label=y_host)
booster = flc.train(
    {"objective": "regression", "num_leaves": 127, "max_depth": 7, "quant_mode": "stochastic"},
    dtrain,
    num_boost_round=300,
)

# Returns a CuPy array on the same GPU
preds_gpu = booster.predict(X_gpu[:10_000])
assert isinstance(preds_gpu, cp.ndarray)
```

The same works with `FalcataRegressor` / `FalcataClassifier`: passing CUDA tensors to `predict` or `predict_proba` keeps data and outputs on the GPU.

---

## 4. Cross-Validation (`falcata.cv`)

`flc.cv()` uses native C++ `KFold`, `StratifiedKFold`, and `GroupKFold` (`FLC_BuildFoldIds`) — no `scikit-learn` installation is required. When training on CUDA with a supported objective, `batched="auto"` runs all folds concurrently on one shared GPU `Dataset` (see [Batched Ensembles & GPU CV](../guides/batched-ensembles.md)):

```python
import falcata as flc

dtrain = flc.Dataset(X_train, label=y_train)
cv_res = flc.cv(
    params={"objective": "regression", "metric": "rmse", "num_leaves": 63, "max_depth": 6},
    train_set=dtrain,
    num_boost_round=300,
    nfold=5,
    stratified=False,
    seed=42,
    callbacks=[flc.early_stopping(stopping_rounds=30)],
    return_cvbooster=True,
)
cv_booster = cv_res["cvbooster"]  # CVBooster holding all 5 fold boosters
```

For pure-tree GPU AutoML across heterogeneous tree families with native C++ sparse selection and single-`Booster` compilation, see [Diverse Ensembles & AutoML](../guides/diverse-ensembles-automl.md). To accelerate inference and shrink model artifacts losslessly, see [Lossless Forest Compression](../guides/forest-compression.md).

---

## 5. Saving, Loading, Native Export & LightGBM Compatibility

Falcata supports two native model file formats (auto-detected by file extension on save and by magic bytes on load), plus zero-dependency C++ exporters to ONNX, Treelite, PMML 4.4, and synthesisable FPGA Verilog RTL:

```python
# 1. Falcata Binary (.falb) — ~10x smaller, faster to load, bit-identical predictions
booster.save_model("model.falb")

# Include per-node stats/diagnostics if you later need pred_contrib or gain importance
booster.save_model("model_full.falb", with_stats=True, with_diagnostics=True)

# 2. LightGBM text format (version=v4) — directly loadable by stock LightGBM / Treelite / FIL
booster.save_model("model.txt")

# Loading auto-detects .falb vs text by magic header regardless of extension
loaded = flc.Booster(model_file="model.falb")

# 3. Zero-dependency native export (ONNX, Treelite JSON / Model, PMML 4.4, FPGA Verilog RTL)
booster.export_onnx("model.onnx")
booster.export_treelite_json("model_treelite.json")
booster.export_pmml("model.pmml")
booster.export_fpga("fpga_out", target="generic", input="float32")
```

To convert existing models from the command line without writing Python:

```bash
python -m falcata convert model.txt model.falb
python -m falcata convert model.falb model.txt
```

See [Model Formats, Importers & LightGBM Compatibility](../guides/formats-and-compatibility.md) for details on pickle payloads, `from_xgboost`, `from_catboost`, and native export options.
