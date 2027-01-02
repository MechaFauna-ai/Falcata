"""quant_train_renew_leaf on CUDA sets each leaf to its full-precision Newton output.

The renewal recomputes a quantized tree's leaf outputs from the original gradients of each leaf's rows, as the CPU
GradientDiscretizer::RenewIntGradTreeOutput does: -ThresholdL1(G, lambda_l1) / (H + lambda_l2), capped at
max_delta_step. The CUDA learner reused the refit kernel for it, which blended the result with the quantized output
by refit_decay_rate (0.9 by default: 90 percent of the quantized value stayed) and ignored lambda_l1.
"""

import os
import subprocess
import sys
import time
from os import environ, getenv

import numpy as np
import pytest

import falcata as flc

pytestmark = pytest.mark.skipif(getenv("TASK", "") != "cuda", reason="CUDA-only regression test")


def _leaf_values(node, out):
    if "leaf_index" in node:
        out[node["leaf_index"]] = node["leaf_value"]
    else:
        _leaf_values(node["left_child"], out)
        _leaf_values(node["right_child"], out)
    return out


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
@pytest.mark.parametrize(
    "growth",
    [
        {"num_leaves": 15},
        {"num_leaves": 31, "max_depth": 5},
        {"num_leaves": 255, "max_depth": 12},
        {"num_leaves": 63, "post_prune_gamma": 20.0},
        {"num_leaves": 2, "max_depth": 1, "tree_growth": "oblivious"},
        {"num_leaves": 31, "deterministic": True},
    ],
)
def test_renewed_leaves_below_categorical_splits_keep_cat_l2(device_type, growth):
    """Without cat_l2 the renewed leaves of rare categories are far too large."""
    rng = np.random.default_rng(3)
    n = 20000
    X = np.column_stack([rng.integers(0, 60, n), rng.integers(0, 4, n), rng.integers(0, 3, n)]).astype(float)
    y = (0.1 + X[:, 1] + X[:, 2]) * rng.standard_normal(60)[X[:, 0].astype(int)] + 0.3 * rng.standard_normal(n)
    params = {
        "objective": "regression",
        "device_type": device_type,
        "learning_rate": 1.0,
        "lambda_l2": 2.0,
        "cat_l2": 50.0,
        "quant_mode": "fixedpoint",
        "quant_train_renew_leaf": True,
        "boost_from_average": False,
        "verbose": -1,
        **growth,
    }
    data = flc.Dataset(X, y, categorical_feature=[0, 2], params=params)
    booster = flc.train(params, data, num_boost_round=1)
    leaves = booster.predict(X, pred_leaf=True).ravel().astype(int)
    parents = {}

    def walk(node, feature):
        if "leaf_index" in node:
            parents[node["leaf_index"]] = (feature, node["leaf_value"])
        else:
            walk(node["left_child"], node["split_feature"])
            walk(node["right_child"], node["split_feature"])

    walk(booster.dump_model()["tree_info"][0]["tree_structure"], -1)
    # feature 2 has so few categories that they are split one at a time, which does not use cat_l2
    seen = {feature for feature, _ in parents.values()}
    assert 0 in seen
    for leaf, (feature, value) in parents.items():
        rows = y[leaves == leaf].astype(np.float32).astype(np.float64)
        if len(rows) == 0:
            continue  # symmetric trees only
        expected = rows.sum() / (len(rows) + 2.0 + (50.0 if feature == 0 else 0.0))
        np.testing.assert_allclose(value, expected, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("quant_mode", ["stochastic", "fixedpoint"])
@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize(
    ("lambda_l1", "lambda_l2", "max_delta_step"), [(0.0, 0.0, 0.0), (50.0, 10.0, 0.0), (0.0, 0.0, 0.05)]
)
def test_cuda_renewed_leaves_are_the_full_precision_outputs(
    quant_mode, deterministic, lambda_l1, lambda_l2, max_delta_step
):
    rng = np.random.default_rng(0)
    X = rng.standard_normal((20000, 5))
    y = X[:, 0] + 0.5 * X[:, 1] ** 2 + 0.3 * rng.standard_normal(20000)
    params = {
        "objective": "regression",
        "device_type": "cuda",
        "num_leaves": 15,
        "learning_rate": 0.1,
        "lambda_l1": lambda_l1,
        "lambda_l2": lambda_l2,
        "max_delta_step": max_delta_step,
        "quant_mode": quant_mode,
        "quant_train_renew_leaf": True,
        "deterministic": deterministic,
        "boost_from_average": False,
        "verbose": -1,
        "seed": 1,
    }
    booster = flc.train(params, flc.Dataset(X, y, params=params), num_boost_round=1)
    leaves = booster.predict(X, pred_leaf=True).ravel().astype(int)
    for leaf, value in _leaf_values(booster.dump_model()["tree_info"][0]["tree_structure"], {}).items():
        rows = leaves == leaf
        g, h = float(np.sum(-y[rows])), float(rows.sum())  # L2 loss at score 0: gradient -y, hessian 1
        output = -np.sign(g) * max(abs(g) - lambda_l1, 0.0) / (h + lambda_l2)
        if max_delta_step > 0:
            output = np.clip(output, -max_delta_step, max_delta_step)
        np.testing.assert_allclose(value, 0.1 * output, rtol=1e-6, atol=1e-9)


def test_cuda_renew_leaf_deterministic_many_leaves_and_regrow():
    """Exercise >256 leaves (multi-block SumRenewLeafPartialsKernel) and scratch buffer regrowth."""
    rng = np.random.default_rng(123)
    n_rows = 12000
    X = rng.standard_normal((n_rows, 8)).astype(np.float32)
    y = (X[:, 0] - 0.7 * X[:, 1] + 0.4 * X[:, 2] * X[:, 3] + 0.2 * rng.standard_normal(n_rows)).astype(np.float32)
    w = np.exp(rng.uniform(np.log(1e-2), np.log(10.0), size=n_rows)).astype(np.float32)

    base = {
        "objective": "regression",
        "device_type": "cuda",
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "learning_rate": 0.1,
        "quant_mode": "fixedpoint",
        "quant_train_renew_leaf": True,
        "deterministic": True,
        "boost_from_average": False,
        "verbose": -1,
        "seed": 5,
    }

    # Verify single-round >256 leaf renewal values match exact Newton outputs.
    big_params = {**base, "num_leaves": 300}
    bst_big = flc.train(big_params, flc.Dataset(X, label=y, weight=w, params=big_params), num_boost_round=1)
    tree0 = bst_big.dump_model()["tree_info"][0]["tree_structure"]
    leaf_vals = _leaf_values(tree0, {})
    assert len(leaf_vals) > 256
    leaves = bst_big.predict(X, pred_leaf=True).ravel().astype(int)
    for leaf, value in leaf_vals.items():
        rows = leaves == leaf
        g = float(np.sum(-w[rows] * y[rows]))
        h = float(np.sum(w[rows]))
        np.testing.assert_allclose(value, 0.1 * (-g / h), rtol=1e-6, atol=1e-9)

    # Verify regrowth from 15 -> 300 leaves via reset_parameter is bit-identical across runs.
    def fit_with_regrow() -> str:
        ds = flc.Dataset(X, label=y, weight=w, params=base, free_raw_data=False)
        bst = flc.Booster(base, ds)
        for _ in range(3):
            bst.update()
        bst.reset_parameter({"num_leaves": 300})
        for _ in range(5):
            bst.update()
        return bst.model_to_string()

    ref = fit_with_regrow()
    for i in range(1, 4):
        assert fit_with_regrow() == ref, f"regrow run {i} differed from run 0 under deterministic=True"


def _gpu_load_loop_code(ready_path: str, parent_pid: int, max_seconds: float = 180.0) -> str:
    return (
        "import os, time\n"
        "from pathlib import Path\n"
        "import numpy as np, falcata as flc\n"
        f"parent_pid = {parent_pid}\n"
        f"deadline = time.monotonic() + {max_seconds!r}\n"
        "rng = np.random.default_rng(999)\n"
        "X = rng.standard_normal((40000, 12)).astype(np.float32)\n"
        "y = rng.standard_normal(40000).astype(np.float32)\n"
        "p = {'objective': 'regression', 'device_type': 'cuda', 'num_leaves': 31, "
        "'verbose': -1, 'deterministic': False}\n"
        "flc.train(p, flc.Dataset(X, y, params=p), num_boost_round=20)\n"
        f"Path({ready_path!r}).write_text('ready', encoding='utf-8')\n"
        "while os.getppid() == parent_pid and time.monotonic() < deadline:\n"
        "    flc.train(p, flc.Dataset(X, y, params=p), num_boost_round=20)\n"
    )


@pytest.mark.parametrize("objective", ["lambdarank", "regression"])
def test_cuda_renew_leaf_deterministic_identical_across_runs(objective, tmp_path):
    n_rows = 60000
    rng = np.random.default_rng(42)
    X = rng.standard_normal((n_rows, 16)).astype(np.float32)
    for c in range(6):
        X[:, c] = rng.integers(0, 6, size=n_rows).astype(np.float32)

    params = {
        "objective": objective,
        "device_type": "cuda",
        "num_leaves": 7,
        "min_data_in_leaf": 1000,
        "learning_rate": 0.1,
        "quant_mode": "fixedpoint",
        "quant_train_renew_leaf": True,
        "deterministic": True,
        "verbose": -1,
        "seed": 42,
    }
    group = None
    if objective == "lambdarank":
        parts = []
        rem = n_rows
        while rem > 0:
            g = min(rem, int(rng.choice([20, 50, 100, 200, 500])))
            parts.append(g)
            rem -= g
        group = np.array(parts, dtype=np.int32)
        signal = 0.7 * X[:, 0] - 0.5 * X[:, 6] + 0.3 * X[:, 7] * X[:, 8] + 0.2 * rng.standard_normal(n_rows)
        y = np.digitize(signal, np.quantile(signal, [0.2, 0.4, 0.6, 0.8])).astype(np.float32)
        q_w = np.exp(rng.uniform(np.log(1.37e-3), np.log(17.3), size=len(group))).astype(np.float32)
        w = np.repeat(q_w, group).astype(np.float32)
        params["label_gain"] = [0, 1, 3, 7, 15]
    else:
        y = (X[:, 0] + 0.5 * X[:, 1] ** 2 - 0.3 * X[:, 2] + 0.3 * rng.standard_normal(n_rows)).astype(np.float32)
        w = np.exp(rng.uniform(np.log(1.37e-3), np.log(17.3), size=n_rows)).astype(np.float32)

    def fit_model_text() -> str:
        ds = flc.Dataset(X, label=y, weight=w, group=group, params=params, free_raw_data=False)
        return flc.train(params, ds, num_boost_round=60).model_to_string()

    models = [fit_model_text() for _ in range(5)]
    ready_file = tmp_path / "gpu_load.ready"
    log_file = tmp_path / "gpu_load.log"
    with log_file.open("w", encoding="utf-8") as log_fp:
        proc = subprocess.Popen(
            [sys.executable, "-c", _gpu_load_loop_code(str(ready_file), os.getpid())],
            stdout=log_fp,
            stderr=subprocess.STDOUT,
            env=environ.copy(),
        )
        try:
            deadline = time.monotonic() + 120.0
            while not ready_file.exists():
                rc = proc.poll()
                if rc is not None:
                    detail = log_file.read_text(encoding="utf-8", errors="replace")
                    raise AssertionError(f"GPU load child exited early (rc={rc}):\n{detail}")
                if time.monotonic() >= deadline:
                    detail = log_file.read_text(encoding="utf-8", errors="replace")
                    raise AssertionError(f"GPU load child did not finish its first fit within 120s:\n{detail}")
                time.sleep(0.05)
            for _ in range(5):
                models.append(fit_model_text())
                rc = proc.poll()
                if rc is not None:
                    detail = log_file.read_text(encoding="utf-8", errors="replace")
                    raise AssertionError(f"GPU load child exited during loaded runs (rc={rc}):\n{detail}")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    ref = models[0]
    for i, text in enumerate(models[1:], 1):
        assert text == ref, f"{objective} run {i} differed from run 0 under deterministic=True"


def test_cuda_ensemble_renew_leaf_deterministic_identical():
    n_rows = 60000
    rng = np.random.default_rng(7)
    X = rng.standard_normal((n_rows, 16)).astype(np.float32)
    y = (X[:, 0] + 0.5 * X[:, 1] ** 2 - 0.3 * X[:, 2] + 0.3 * rng.standard_normal(n_rows)).astype(np.float32)
    w = np.exp(rng.uniform(np.log(1.37e-3), np.log(17.3), size=n_rows)).astype(np.float32)
    params = {
        "objective": "regression",
        "device_type": "cuda",
        "num_leaves": 7,
        "min_data_in_leaf": 1000,
        "learning_rate": 0.1,
        "quant_mode": "fixedpoint",
        "quant_train_renew_leaf": True,
        "deterministic": True,
        "cuda_plan": "auto,device_tree:off",
        "verbose": -1,
        "seed": 7,
    }
    ds = flc.Dataset(X, label=y, weight=w, params=params, free_raw_data=False).construct()

    # Confirm the ensemble path actually runs RenewDiscretizedTreeLeaves (differs from renew_leaf=False).
    no_renew = {**params, "quant_train_renew_leaf": False}
    ens_renew_1 = flc.Ensemble(
        params=params, members=flc.Bags(k=2, seeds="shared", base_seed=19), num_boost_round=1
    ).fit(ds)
    ens_norenew_1 = flc.Ensemble(
        params=no_renew, members=flc.Bags(k=2, seeds="shared", base_seed=19), num_boost_round=1
    ).fit(ds)
    assert ens_renew_1.boosters_[0].model_to_string() != ens_norenew_1.boosters_[0].model_to_string()

    def fit_member_texts() -> tuple[str, ...]:
        ens = flc.Ensemble(params=params, members=flc.Bags(k=4, seeds="shared", base_seed=19), num_boost_round=40).fit(
            ds
        )
        return tuple(b.model_to_string() for b in ens.boosters_)

    ref = fit_member_texts()
    for i in range(1, 6):
        assert fit_member_texts() == ref, f"ensemble run {i} differed from run 0 under deterministic=True"
