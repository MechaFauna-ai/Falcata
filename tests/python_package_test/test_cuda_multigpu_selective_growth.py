"""Level-batched growth without a depth limit (grow-then-prune) on several GPUs (requires >= 2 CUDA GPUs + NCCL)."""

import os
import subprocess
import sys

import numpy as np
import pytest

import falcata as flc


def _cuda_gpu_count() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        )
        return len([ln for ln in out.splitlines() if ln.strip()])
    except Exception:
        return 0


pytestmark = pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda" or _cuda_gpu_count() < 2,
    reason="CUDA multi-GPU growth tests require TASK=cuda and >= 2 GPUs",
)

N_ROWS = 12000
FIXED = {"quant_mode": "fixedpoint", "quant_bins": 64}
SPLIT_BY_SPLIT = "auto,hybrid:off"


def _data(kind="plain"):
    rng = np.random.default_rng(5)
    X = rng.standard_normal((N_ROWS, 14)).astype(np.float32)
    if kind == "sorted":
        # the GPUs' row ranges then hold different leaves: many splits have no row at all on one of them
        X = X[np.argsort(X[:, 0], kind="stable")]
    if kind == "categorical":
        X[:, 5] = rng.integers(0, 20, N_ROWS)
    signal = 1.6 * X[:, 0] - X[:, 1] * X[:, 2] + np.sin(2 * X[:, 3]) + 0.8 * (X[:, 5] % 3)
    return X, (signal + rng.normal(0, 0.3, N_ROWS)).astype(np.float32)


def _trees(params, X, y, rounds=8, **dataset):
    params = {
        "objective": "regression",
        "device_type": "cuda",
        "num_leaves": 40,
        "min_data_in_leaf": 5,
        "learning_rate": 0.2,
        "seed": 3,
        "verbose": -1,
        **params,
    }
    booster = flc.train(params, flc.Dataset(X, label=y, **dataset), num_boost_round=rounds)
    return booster, booster.model_to_string().split("\nparameters:")[0]


def _structure(booster):
    keep = ("split_feature=", "threshold=", "left_child=", "right_child=", "leaf_count=", "internal_count=")
    return [ln for ln in booster.model_to_string().splitlines() if ln.startswith(keep)]


@pytest.mark.parametrize("tree_learner", ["data", "feature"])
@pytest.mark.parametrize("kind", ["plain", "sorted", "categorical"])
@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"num_leaves": 200, "min_data_in_leaf": 2},
        {"max_depth": 9, "num_leaves": 50},
        {"bagging_fraction": 0.7, "bagging_freq": 1, "feature_fraction": 0.7},
    ],
    ids=["leaves40", "leaves200", "depth9", "sampled"],
)
def test_same_trees_as_one_gpu(tree_learner, kind, extra):
    X, y = _data(kind)
    dataset = {"categorical_feature": [5]} if kind == "categorical" else {}
    one, _ = _trees({**FIXED, **extra, "num_gpu": 1}, X, y, **dataset)
    two, _ = _trees({**FIXED, **extra, "num_gpu": 2, "tree_learner": tree_learner}, X, y, **dataset)
    assert _structure(two) == _structure(one)
    np.testing.assert_allclose(two.predict(X), one.predict(X), rtol=0, atol=1e-6)


@pytest.mark.parametrize("tree_learner", ["data", "feature"])
@pytest.mark.parametrize("kind", ["plain", "sorted"])
def test_same_trees_as_split_by_split_growth(tree_learner, kind):
    X, y = _data(kind)
    params = {**FIXED, "num_gpu": 2, "tree_learner": tree_learner}
    fast, _ = _trees(params, X, y)
    slow, _ = _trees({**params, "cuda_plan": SPLIT_BY_SPLIT}, X, y)
    assert _structure(fast) == _structure(slow)
    np.testing.assert_allclose(fast.predict(X), slow.predict(X), rtol=0, atol=1e-6)


@pytest.mark.parametrize("tree_learner", ["data", "feature"])
def test_uses_the_level_flow(tree_learner):
    # FALCATA_DEBUG is read once per process
    code = f"""
import numpy as np, falcata as flc
X = np.random.default_rng(0).standard_normal((4000, 6)).astype(np.float32)
params = dict(objective="regression", device_type="cuda", num_gpu=2, tree_learner="{tree_learner}", verbose=-1)
flc.train(params, flc.Dataset(X, label=X[:, 0] * X[:, 1]), 2)
"""
    out = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "FALCATA_DEBUG": "debug"},
        capture_output=True,
        text=True,
        timeout=300,
        check=True,
    )
    assert "[selective] trees=" in out.stderr
