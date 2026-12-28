# Using Falcata with Other Tools

Many tools accept a LightGBM model but check for the class `lightgbm.Booster`, so they reject a Falcata one. There
are three ways to connect them:

1. **Convert the model.** `booster.to_lightgbm()` returns a real `lightgbm.Booster` that predicts the same values. It
   needs the `lightgbm` package, which is imported only by this call. The scikit-learn estimators have the method too.
2. **Use Falcata's own export**, which needs neither LightGBM nor the converter packages:
   `export_onnx()`, `to_treelite()`, `export_pmml()`. These also cover models LightGBM cannot represent.
3. **Stand in for LightGBM.** Setting `sys.modules["lightgbm"] = falcata` before importing a tool makes the tool
   train and load Falcata models. This suits tools that train a model themselves.

| Tool | What to do |
| --- | --- |
| SHAP | `booster.to_lightgbm()`, or `predict(X, pred_contrib=True)` for the same values without the package |
| ONNX | `booster.export_onnx()`, or `onnxmltools` with `to_lightgbm()` |
| Treelite | `booster.to_treelite()`, or `treelite` with `to_lightgbm()` |
| dtreeviz | `booster.to_lightgbm()` |
| MLflow `log_model` | `booster.to_lightgbm()`, or MLflow's scikit-learn flavour for an estimator |
| MLflow `autolog` (parameters and metrics), Optuna `LightGBMTuner` | stand in for LightGBM |
| Optuna pruning callback | works as it is |

Every snippet on this page runs in Falcata's CI, with `lightgbm` 4.7, `shap` 0.54, `onnxmltools` 1.17, `treelite` 5.0,
`dtreeviz` 2.3, `mlflow` 3.19 and `optuna` 5.1. They share this setup:

<!-- snippet: setup -->
```python
import numpy as np
import falcata as flc

rng = np.random.default_rng(0)
X = rng.normal(size=(500, 5)).astype(np.float32)
y = (X[:, 0] + X[:, 1] * X[:, 2] > 0).astype(int)
params = {"objective": "binary", "num_leaves": 15, "verbose": -1}
booster = flc.train(params, flc.Dataset(X, label=y), num_boost_round=20)
```

---

## Which models `to_lightgbm()` converts

A model is converted only if stock LightGBM predicts the same values from it. Every other model raises `FalcataError`
with the reason, instead of returning a booster that is silently wrong:

| Model | Converted | Alternative |
| --- | --- | --- |
| GBDT, DART, random forest (except multiclass), extra trees, honest and oblivious trees | yes | |
| Categorical splits, missing-value policies, focal and asymmetric loss, custom objectives | yes | |
| Multiclass random forest | no: its leaves are class shares, LightGBM applies a softmax | `export_onnx()` |
| Linear leaves (`linear_tree=true`) | no: LightGBM differs for infinite values and values beyond the float32 range | |
| Sparse oblique splits (`split_axis="sparse_oblique"`) | no | `export_onnx()`, `export_pmml()` |
| Vector leaves (`tree_mode="vector_leaf"`) | no | `export_onnx()`, `to_treelite()`, `export_pmml()` |
| Embedded pools (`CatCTRPool`, `FeaturePool`, `ObliquePool`), as in most `DiverseEnsemble` models | no | `export_onnx()` and `export_pmml()` for the pools they support |
| Composite models | no | |
| Objectives LightGBM lacks, such as `distributional`, `survival_cox`, `multi_label` and `yetirank` | no | |
| `cross_entropy_lambda` with margins that can exceed 700 | no: LightGBM predicts infinity | `export_onnx()` |

Call `sum_duplicates()` on a sparse matrix before predicting with the converted model, unless it is in canonical form
already. Falcata sorts the indices and adds duplicates up, LightGBM does not. And LightGBM's own `save_model()`, which
MLflow uses, keeps only six digits of the `sigmoid` parameter.

Parameters LightGBM does not know are left out of the converted model, so it loads without warnings. The same check
is available from C as `FLC_BoosterExportLightGBMOwned`, which returns the model text.

<!-- snippet: convert -->
```python
converted = booster.to_lightgbm()  # a lightgbm.Booster
np.testing.assert_allclose(converted.predict(X), booster.predict(X), rtol=1e-12)
```

## SHAP

<!-- snippet: shap -->
```python
import shap

explanation = shap.TreeExplainer(booster.to_lightgbm())(X)
shap.plots.beeswarm(explanation, show=False)
```

The values are the ones Falcata computes itself with `booster.predict(X, pred_contrib=True)`, on the CPU or the GPU.
The exception is a model with leaves that no training row reached, which oblivious trees often have: LightGBM returns
NaN there, `to_lightgbm()` raises a Python warning about it, and Falcata's own values are correct. A model loaded from a
`.falb` file saved without tree statistics gets the same warning.

## ONNX

Falcata writes ONNX files itself:

<!-- snippet: onnx -->
```python
import onnxruntime

session = onnxruntime.InferenceSession(booster.export_onnx())
outputs = session.run(None, {session.get_inputs()[0].name: X})
```

If a pipeline is built on `onnxmltools`, give it the converted model:

<!-- snippet: onnxmltools -->
```python
import onnxmltools
from onnxmltools.convert.common.data_types import FloatTensorType

onnx_model = onnxmltools.convert_lightgbm(
    booster.to_lightgbm(), initial_types=[("input", FloatTensorType([None, X.shape[1]]))]
)
```

## Treelite

<!-- snippet: treelite -->
```python
import treelite

model = booster.to_treelite()  # Falcata's own export
same = treelite.frontend.from_lightgbm(booster.to_lightgbm())  # Treelite's LightGBM reader
np.testing.assert_allclose(treelite.gtil.predict(model, X), treelite.gtil.predict(same, X), rtol=1e-6)
```

## dtreeviz

Drawing a tree also needs the Graphviz `dot` program.

<!-- snippet: dtreeviz -->
```python
import dtreeviz

names = booster.feature_name()
viz = dtreeviz.model(
    booster.to_lightgbm(), tree_index=0, X_train=X, y_train=y, feature_names=names, target_name="y", class_names=["no", "yes"]
)
viz.view()
```

## MLflow

Log the converted model with the LightGBM flavour. Whoever loads it needs only `lightgbm`:

<!-- snippet: mlflow -->
```python
import mlflow

with mlflow.start_run():
    info = mlflow.lightgbm.log_model(booster.to_lightgbm(), name="model")
loaded = mlflow.lightgbm.load_model(info.model_uri)
np.testing.assert_allclose(loaded.predict(X), booster.predict(X), rtol=1e-12)
```

A model that cannot be converted can be logged as a scikit-learn estimator. Loading it then needs `falcata`:

<!-- snippet: mlflow-sklearn -->
```python
import mlflow

estimator = flc.FalcataClassifier(n_estimators=10, split_axis="sparse_oblique", verbose=-1).fit(X, y)
with mlflow.start_run():
    info = mlflow.sklearn.log_model(estimator, name="model", serialization_format="cloudpickle")
loaded = mlflow.sklearn.load_model(info.model_uri)
np.testing.assert_array_equal(loaded.predict(X), estimator.predict(X))
```

`mlflow.lightgbm.autolog()` patches `lightgbm.train`, so Falcata has to stand in for LightGBM before MLflow is
imported. Pass `log_models=False`: MLflow cannot load the model `autolog` would save. Log it as above instead.

<!-- snippet: mlflow-autolog -->
```python
import sys

import falcata

sys.modules["lightgbm"] = falcata

import mlflow

mlflow.lightgbm.autolog(log_models=False)
with mlflow.start_run() as run:
    falcata.train(params, falcata.Dataset(X, label=y), num_boost_round=5)
logged = mlflow.get_run(run.info.run_id).data
assert logged.params["num_leaves"] == "15"
```

## Optuna

The pruning callback works with Falcata as it is. It is in the `optuna-integration` package, and checks that `lightgbm` is installed:

<!-- snippet: optuna-pruning -->
```python
import optuna
from optuna_integration import LightGBMPruningCallback


def objective(trial):
    tried = {**params, "metric": "auc", "num_leaves": trial.suggest_int("num_leaves", 4, 64)}
    train, valid = flc.Dataset(X[:400], label=y[:400]), flc.Dataset(X[400:], label=y[400:])
    model = flc.train(tried, train, 20, valid_sets=[valid], callbacks=[LightGBMPruningCallback(trial, "auc")])
    return model.best_score["valid_0"]["auc"]


study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=5)
```

`LightGBMTuner` trains models itself, so Falcata has to stand in for LightGBM:

<!-- snippet: optuna-tuner -->
```python
import sys

import falcata

sys.modules["lightgbm"] = falcata

from optuna_integration.lightgbm import LightGBMTuner

train = falcata.Dataset(X[:400], label=y[:400])
valid = falcata.Dataset(X[400:], label=y[400:], reference=train)
tuner = LightGBMTuner(
    {**params, "metric": "binary_logloss"}, train, valid_sets=[valid], num_boost_round=10, time_budget=20
)
tuner.run()
assert isinstance(tuner.get_best_booster(), falcata.Booster)
```

## Standing in for LightGBM

Set `sys.modules["lightgbm"]` once, before anything imports `lightgbm`. Imports such as `import lightgbm`,
`from lightgbm.sklearn import LGBMClassifier` and `import lightgbm.basic` then give Falcata's modules. In such a
process `to_lightgbm()` is not available, because the real package is hidden.

A tool that writes the model text and reads it back with its own parser still sees Falcata's format. Models from the
table above that LightGBM cannot represent stay unreadable for it.
