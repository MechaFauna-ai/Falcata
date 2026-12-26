"""Write ensembles pickled by a *released* falcata package, with their predictions.

The move of the ensemble logic into the engine must keep old pickles loading, so
the fixtures come from releases, not from the branch. Run in an environment with
the release installed (``pip install falcata==1.4.0``):

    python -I make_fixtures.py --out ../../tests/data/ensemble_pickles/v1.4.0
"""

import argparse
import pickle
from pathlib import Path
from typing import Any, Dict

import numpy as np

import falcata as flc

# Kinds of saved ensemble. A release skips the ones it cannot build. Two member
# families each keep the files small.
DIVERSE: Dict[str, Dict[str, Any]] = {
    "plain": {},
    "oblique": {"include_oblique": True, "oblique_projections": 8},
    "prob_space": {"selector": "prob_mean"},
    "compressed": {"compression": "auto"},
    "second_level": {"meta_learner": "gbdt_residual", "num_boost_round": 12},
    "log1p": {"task": "regression"},
    "neural": {"neural_tabular": True, "neural_max_epochs": 2},
}


def specs(name: str) -> "list":
    """Member families of one fixture."""
    params = {"num_leaves": 7, "learning_rate": 0.2}
    second: Dict[str, Any] = {"name": "extra_trees", "params": {**params, "extra_trees": True}}
    if name == "oblique":
        second = {"name": "oblique", "params": params, "oblique": True}
    if name == "log1p":
        second = {"name": "log1p", "params": params, "target_transform": "log1p"}
    return [flc.ModelSpec("gbdt", params), flc.ModelSpec(**second)]


def data() -> "tuple[np.ndarray, np.ndarray, np.ndarray]":
    rng = np.random.default_rng(11)
    X = rng.standard_normal((600, 5)).astype(np.float32)
    z = X[:, 0] + 2.0 * X[:, 1] * X[:, 2] + 0.5 * rng.standard_normal(600)
    return X, (z > 0).astype(np.float32), np.exp(0.5 * z).astype(np.float32)


def save(out: Path, name: str, model: Any, X: np.ndarray) -> None:
    (out / f"{name}.pkl").write_bytes(pickle.dumps(model, protocol=4))
    np.savez_compressed(out / f"{name}.npz", X=X[:40], pred=model.predict(X[:40]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    X, y_binary, y_positive = data()
    params = {"verbosity": -1, "num_threads": 1, "deterministic": True, "force_col_wise": True, "min_data_in_leaf": 5}
    for name, kwargs in DIVERSE.items():
        kwargs = dict(kwargs)
        task = kwargs.pop("task", "binary")
        y = y_binary if task == "binary" else y_positive
        try:
            settings: Dict[str, Any] = {
                "nfold": 3,
                "num_boost_round": 4,
                "early_stopping_rounds": 2,
                "include_oblique": False,
                **kwargs,
            }
            ens = flc.DiverseEnsemble(
                task=task, specs=specs(name), device_type="cpu", base_params=dict(params), **settings
            ).fit(X, y)
        except (TypeError, ValueError) as exc:
            print(f"{name}: not built by falcata {flc.__version__}: {exc}")
            continue
        save(out, name, ens, X)
        print(f"{name}: saved; l2_applied={getattr(ens, 'l2_applied_', False)}")

    ensemble_params = {"objective": "binary", "device_type": "cpu", **params}
    ens = flc.Ensemble(ensemble_params, members=flc.Bags(k=2, rows=flc.BalancedRUS(1.0)), num_boost_round=4)
    ens.fit(flc.Dataset(X, label=y_binary, params=ensemble_params), fold_ids=np.arange(600) % 2)
    save(out, "ensemble_rus", ens, X)
    print("ensemble_rus: saved")


if __name__ == "__main__":
    main()
