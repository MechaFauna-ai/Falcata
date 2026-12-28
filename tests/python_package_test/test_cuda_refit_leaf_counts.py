# coding: utf-8
"""Parity tests for GPU-side leaf count accumulation in CUDASingleGPUTreeLearner::FitByExistingTree (#1143)."""

import os
import subprocess
import sys
import time

import numpy as np
import pytest

import falcata as flc

pytestmark = pytest.mark.skipif(os.environ.get("TASK", "") != "cuda", reason="CUDA-only parity test")


def _leaf_values(booster: flc.Booster) -> np.ndarray:
    """Return every leaf output across all trees in deterministic leaf-index order."""
    out = []

    def walk(node: dict) -> None:
        if "leaf_index" in node:
            out.append((node["leaf_index"], float(node["leaf_value"])))
        else:
            walk(node["left_child"])
            walk(node["right_child"])

    vals = []
    for tree in booster.dump_model()["tree_info"]:
        out.clear()
        walk(tree["tree_structure"])
        out.sort(key=lambda item: item[0])
        vals.extend(v for _, v in out)
    return np.asarray(vals, dtype=np.float64)


def _refit_on_both_devices(
    base_booster: flc.Booster,
    X_refit: np.ndarray,
    y_refit: np.ndarray,
    X_eval: np.ndarray,
    *,
    weight: np.ndarray | None = None,
    decay_rate: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Refit the exact same serialized model on CPU and CUDA and return predictions and leaf values."""
    model_str = base_booster.model_to_string()
    preds = {}
    leaves = {}
    for dev in ("cpu", "cuda"):
        b = flc.Booster(model_str=model_str)
        refitted = b.refit(
            X_refit,
            y_refit,
            weight=weight,
            decay_rate=decay_rate,
            dataset_params={"device_type": dev, "verbose": -1},
            device_type=dev,
            verbose=-1,
        )
        preds[dev] = refitted.predict(X_eval, device="cpu")
        leaves[dev] = _leaf_values(refitted)
    return preds["cpu"], preds["cuda"], leaves["cpu"], leaves["cuda"]


@pytest.mark.parametrize("objective", ["regression", "binary", "multiclass"])
@pytest.mark.parametrize("path_smooth", [0.0, 5.0])
@pytest.mark.parametrize("decay_rate", [0.0, 0.4])
@pytest.mark.parametrize("deterministic", [False, True])
def test_cuda_refit_leaf_counts_parity(
    objective: str, path_smooth: float, decay_rate: float, deterministic: bool
) -> None:
    """GPU refit leaf counts (shared-memory path) must match CPU across objectives, smoothing, and partial leaves."""
    rng = np.random.default_rng(42)
    n, f = 2000, 8
    X = rng.standard_normal((n, f)).astype(np.float32)
    signal = 1.5 * X[:, 0] - 0.8 * X[:, 1] + 0.4 * X[:, 2] * X[:, 3]
    if objective == "regression":
        y = (signal + 0.2 * rng.standard_normal(n)).astype(np.float32)
        y_refit = (2.0 * signal - 0.5 + 0.2 * rng.standard_normal(n)).astype(np.float32)
        extra = {}
    elif objective == "binary":
        y = (signal > 0.0).astype(np.float32)
        y_refit = (signal + 0.4 > 0.0).astype(np.float32)
        extra = {}
    else:
        q = np.quantile(signal, [0.25, 0.5, 0.75])
        y = np.digitize(signal, q).astype(np.int32)
        y_refit = np.digitize(signal + 0.3, q).astype(np.int32)
        extra = {"num_class": 4}

    params = {
        "device_type": "cpu",
        "objective": objective,
        "num_leaves": 31,
        "min_data_in_leaf": 10,
        "path_smooth": path_smooth,
        "lambda_l1": 0.5,
        "lambda_l2": 1.0,
        "learning_rate": 0.1,
        "seed": 7,
        "deterministic": deterministic,
        "verbose": -1,
        **extra,
    }
    bst = flc.train(params, flc.Dataset(X, label=y), num_boost_round=5)

    # Full refit
    cpu_full, cuda_full, cpu_leaves, cuda_leaves = _refit_on_both_devices(bst, X, y_refit, X, decay_rate=decay_rate)
    np.testing.assert_allclose(cuda_full, cpu_full, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(cuda_leaves, cpu_leaves, rtol=1e-5, atol=1e-5)

    # Small subset refit evaluated on full X + all leaf values (exercises empty-leaf outputs)
    sub = slice(0, 40)
    cpu_sub, cuda_sub, cpu_sub_l, cuda_sub_l = _refit_on_both_devices(
        bst, X[sub], y_refit[sub], X, decay_rate=decay_rate
    )
    np.testing.assert_allclose(cuda_sub, cpu_sub, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(cuda_sub_l, cpu_sub_l, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("deterministic", [False, True])
def test_cuda_refit_leaf_counts_global_memory_path(deterministic: bool) -> None:
    """Exercise global-memory refit kernels (num_leaves > 2048) with path_smooth > 0 and empty leaves."""
    rng = np.random.default_rng(123)
    n, f = 10000, 12
    X = rng.standard_normal((n, f)).astype(np.float32)
    y = rng.standard_normal(n).astype(np.float32)
    y_refit = (y * 1.3 + 0.25).astype(np.float32)

    params = {
        "device_type": "cpu",
        "objective": "regression",
        "num_leaves": 2300,
        "max_depth": -1,
        "min_data_in_leaf": 1,
        "min_data_in_bin": 1,
        "min_sum_hessian_in_leaf": 1e-6,
        "min_gain_to_split": 0.0,
        "path_smooth": 4.0,
        "lambda_l2": 0.0,
        "learning_rate": 0.1,
        "seed": 11,
        "deterministic": deterministic,
        "verbose": -1,
    }
    bst = flc.train(params, flc.Dataset(X, label=y), num_boost_round=1)
    max_leaves = max(tree["num_leaves"] for tree in bst.dump_model()["tree_info"])
    assert max_leaves > 2048, f"Expected > 2048 leaves to exercise global-memory kernel, got {max_leaves}"

    cpu_pred, cuda_pred, cpu_leaves, cuda_leaves = _refit_on_both_devices(bst, X, y_refit, X, decay_rate=0.25)
    np.testing.assert_allclose(cuda_pred, cpu_pred, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(cuda_leaves, cpu_leaves, rtol=1e-5, atol=1e-5)

    # Small subset refit on > 2048 leaves to verify empty-leaf handling on the global-memory path
    sub = slice(0, 200)
    cpu_sub, cuda_sub, cpu_sub_l, cuda_sub_l = _refit_on_both_devices(bst, X[sub], y_refit[sub], X, decay_rate=0.25)
    np.testing.assert_allclose(cuda_sub, cpu_sub, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(cuda_sub_l, cpu_sub_l, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("num_leaves", [256, 257])
def test_cuda_refit_deterministic_exact_smem_gmem_boundary(num_leaves: int) -> None:
    """Verify deterministic refit parity with CPU right on the 256/257 shared-to-global kernel switch."""
    rng = np.random.default_rng(77 + num_leaves)
    n, f = 6000, 10
    X = rng.standard_normal((n, f)).astype(np.float32)
    y = rng.standard_normal(n).astype(np.float32)
    y_refit = (0.8 * y - 0.3 + 0.2 * rng.standard_normal(n)).astype(np.float32)
    w = np.exp(rng.uniform(np.log(1e-3), np.log(1e4), size=n)).astype(np.float32)

    params = {
        "device_type": "cpu",
        "objective": "regression",
        "num_leaves": num_leaves,
        "max_depth": -1,
        "min_data_in_leaf": 1,
        "min_data_in_bin": 1,
        "min_sum_hessian_in_leaf": 1e-6,
        "min_gain_to_split": 0.0,
        "learning_rate": 0.1,
        "seed": 19,
        "deterministic": True,
        "verbose": -1,
    }
    bst = flc.train(params, flc.Dataset(X, label=y), num_boost_round=1)
    actual_leaves = bst.dump_model()["tree_info"][0]["num_leaves"]
    assert actual_leaves == num_leaves, f"Expected exact {num_leaves} leaves, got {actual_leaves}"

    cpu_pred, cuda_pred, cpu_leaves, cuda_leaves = _refit_on_both_devices(bst, X, y_refit, X, weight=w, decay_rate=0.0)
    np.testing.assert_allclose(cuda_pred, cpu_pred, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(cuda_leaves, cpu_leaves, rtol=1e-5, atol=1e-5)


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


@pytest.mark.parametrize("path", ["shared_memory", "global_memory"])
def test_cuda_refit_deterministic_identical_across_runs(path: str, tmp_path) -> None:
    """CUDA refit with deterministic=True must produce bit-identical models across quiet and loaded runs."""
    if path == "shared_memory":
        rng = np.random.default_rng(42)
        n_rows, n_feat = 60000, 16
        X = rng.standard_normal((n_rows, n_feat)).astype(np.float32)
        y = (X[:, 0] + 0.5 * X[:, 1] ** 2 - 0.3 * X[:, 2] + 0.3 * rng.standard_normal(n_rows)).astype(np.float32)
        y_ref = (1.7 * X[:, 0] - 0.8 * X[:, 1] ** 2 + 0.4 * X[:, 3] + 0.5 * rng.standard_normal(n_rows)).astype(
            np.float32
        )
        w = np.exp(rng.uniform(np.log(1.37e-3), np.log(17.3), size=n_rows)).astype(np.float32)
        params = {
            "objective": "regression",
            "device_type": "cuda",
            "num_leaves": 31,
            "min_data_in_leaf": 20,
            "learning_rate": 0.1,
            "deterministic": True,
            "verbose": -1,
            "seed": 42,
        }
        bst = flc.train(params, flc.Dataset(X, label=y, weight=w, params=params), num_boost_round=20)
        X_ref, w_ref = X, w
    else:
        rng = np.random.default_rng(123)
        n_rows, n_feat = 10000, 12
        X = rng.standard_normal((n_rows, n_feat)).astype(np.float32)
        y = rng.standard_normal(n_rows).astype(np.float32)
        params = {
            "objective": "regression",
            "device_type": "cuda",
            "num_leaves": 2300,
            "max_depth": -1,
            "min_data_in_leaf": 1,
            "min_data_in_bin": 1,
            "min_sum_hessian_in_leaf": 1e-6,
            "min_gain_to_split": 0.0,
            "learning_rate": 0.1,
            "seed": 11,
            "deterministic": True,
            "verbose": -1,
        }
        bst = flc.train(params, flc.Dataset(X, label=y, params=params), num_boost_round=1)
        max_leaves = max(tree["num_leaves"] for tree in bst.dump_model()["tree_info"])
        assert max_leaves > 2048, f"Expected > 2048 leaves to exercise global-memory kernel, got {max_leaves}"
        n_ref = 200000
        X_ref = np.repeat(X[:4], n_ref // 4, axis=0).copy()
        X_ref += rng.normal(0.0, 1e-6, size=X_ref.shape).astype(np.float32)
        y_ref = rng.standard_normal(n_ref).astype(np.float32)
        w_ref = np.exp(rng.uniform(np.log(1e-3), np.log(1e5), size=n_ref)).astype(np.float32)

    base_str = bst.model_to_string()

    def fit_model_text() -> str:
        b = flc.Booster(model_str=base_str)
        r = b.refit(
            X_ref,
            y_ref,
            weight=w_ref,
            decay_rate=0.0,
            dataset_params={"device_type": "cuda", "verbose": -1},
            device_type="cuda",
            verbose=-1,
        )
        return r.model_to_string()

    models = [fit_model_text() for _ in range(5)]
    ready_file = tmp_path / "gpu_load.ready"
    log_file = tmp_path / "gpu_load.log"
    with log_file.open("w", encoding="utf-8") as log_fp:
        proc = subprocess.Popen(
            [sys.executable, "-c", _gpu_load_loop_code(str(ready_file), os.getpid())],
            stdout=log_fp,
            stderr=subprocess.STDOUT,
            env=os.environ.copy(),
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
        assert text == ref, f"refit {path} run {i} differed from run 0 under deterministic=True"
