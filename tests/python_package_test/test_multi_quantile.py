# coding: utf-8
"""Tests for multi_quantile objective, metric, non-crossing rearrangement, and vector-leaf GPU mode."""

import os
from pathlib import Path
from typing import Sequence

import numpy as np
import pytest

import falcata as flc

_HAS_CUDA = os.environ.get("TASK", "") == "cuda"
_REQUIRES_CUDA = pytest.mark.skipif(not _HAS_CUDA, reason="requires CUDA-enabled Falcata build (set TASK=cuda)")


def _skip_if_no_cuda(device: str) -> None:
    if device == "cuda" and not _HAS_CUDA:
        pytest.skip("requires CUDA-enabled Falcata build (set TASK=cuda)")


def _make_heteroscedastic_data(n: int = 1200, p: int = 8, seed: int = 42):
    rng = np.random.RandomState(seed)
    X = rng.randn(n, p).astype(np.float32)
    mean = 2.0 * X[:, 0] - 1.5 * np.sin(X[:, 1]) + 0.8 * X[:, 2] * X[:, 3]
    scale = 0.25 + 1.2 * np.abs(X[:, 0]) + 0.5 * (X[:, 4] > 0).astype(np.float64)
    y = (mean + rng.randn(n) * scale).astype(np.float64)
    return X, y


def _pinball_loss(y: np.ndarray, pred: np.ndarray, alphas: Sequence[float], weights=None) -> float:
    y_col = np.asarray(y, dtype=np.float64)[:, None]
    alpha_row = np.asarray(alphas, dtype=np.float64)[None, :]
    diff = y_col - np.asarray(pred, dtype=np.float64)
    loss = np.where(diff >= 0.0, alpha_row * diff, (alpha_row - 1.0) * diff)
    row_mean = np.mean(loss, axis=1)
    if weights is None:
        return float(np.mean(row_mean))
    w = np.asarray(weights, dtype=np.float64)
    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        return float("nan")
    return float(np.sum(w * row_mean) / w_sum)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("weighted", [False, True])
def test_multi_quantile_scalar_matches_individual_quantile(device: str, weighted: bool):
    _skip_if_no_cuda(device)
    X, y = _make_heteroscedastic_data(n=600, p=6, seed=7)
    rng = np.random.RandomState(99)
    w = rng.uniform(0.2, 3.0, size=len(y)).astype(np.float32) if weighted else None
    alphas = [0.25, 0.5, 0.75]  # binary-exact in float32 & float64 for exact parity with single quantile

    ds_params = {"device_type": device}
    dtrain = flc.Dataset(X, label=y, weight=w, params=ds_params)

    common = {
        "device_type": device,
        "learning_rate": 0.1,
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "deterministic": True,
        "quant_mode": "none",
        "verbose": -1,
        "seed": 123,
    }
    mq_params = {
        **common,
        "objective": "multi_quantile",
        "quantile_alpha": alphas,
        "tree_mode": "scalar",
    }
    mq_booster = flc.train(mq_params, dtrain, num_boost_round=15)
    mq_pred = mq_booster.predict(X, device=device)
    assert mq_pred.shape == (len(y), len(alphas))

    indiv_preds = []
    for a in alphas:
        d_i = flc.Dataset(X, label=y, weight=w, params=ds_params)
        b_i = flc.train({**common, "objective": "quantile", "alpha": a}, d_i, num_boost_round=15)
        indiv_preds.append(b_i.predict(X, device=device))
    expected = np.column_stack(indiv_preds)

    np.testing.assert_allclose(mq_pred, expected, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_multi_quantile_metric_matches_numpy_and_custom_objective(device: str):
    _skip_if_no_cuda(device)
    X, y = _make_heteroscedastic_data(n=500, p=6, seed=11)
    X_tr, y_tr = X[:350], y[:350]
    X_va, y_va = X[350:], y[350:]
    rng = np.random.RandomState(12)
    w_va = rng.uniform(0.0, 2.0, size=len(y_va)).astype(np.float32)
    w_va[:10] = 0.0  # zero-weight rows must be ignored cleanly
    alphas = [0.1, 0.3, 0.7, 0.9]

    dtr = flc.Dataset(X_tr, label=y_tr, params={"device_type": device})
    dva = flc.Dataset(X_va, label=y_va, weight=w_va, reference=dtr, params={"device_type": device})
    evals = {}
    booster = flc.train(
        {
            "device_type": device,
            "objective": "multi_quantile",
            "quantile_alpha": alphas,
            "metric": "multi_quantile",
            "learning_rate": 0.1,
            "num_leaves": 15,
            "quant_mode": "none",
            "verbose": -1,
            "seed": 5,
        },
        dtr,
        num_boost_round=12,
        valid_sets=[dtr, dva],
        valid_names=["train", "valid"],
        callbacks=[flc.record_evaluation(evals)],
    )
    tr_loss = _pinball_loss(y_tr.astype(np.float32), booster.predict(X_tr, device=device), alphas)
    va_loss = _pinball_loss(y_va.astype(np.float32), booster.predict(X_va, device=device), alphas, weights=w_va)
    np.testing.assert_allclose(evals["train"]["multi_quantile"][-1], tr_loss, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(evals["valid"]["multi_quantile"][-1], va_loss, rtol=1e-10, atol=1e-10)
    assert evals["train"]["multi_quantile"][-1] < evals["train"]["multi_quantile"][0]

    # All-zero validation weights must return NaN cleanly
    dva_zero = flc.Dataset(X_va, label=y_va, weight=np.zeros_like(w_va), reference=dtr, params={"device_type": device})
    evals_zero = {}
    flc.train(
        {
            "device_type": device,
            "objective": "multi_quantile",
            "quantile_alpha": alphas,
            "metric": "multi_quantile",
            "learning_rate": 0.1,
            "num_leaves": 7,
            "quant_mode": "none",
            "verbose": -1,
        },
        dtr,
        num_boost_round=3,
        valid_sets=[dva_zero],
        valid_names=["zero"],
        callbacks=[flc.record_evaluation(evals_zero)],
    )
    assert np.isnan(evals_zero["zero"]["multi_quantile"][-1])

    # Custom objective + multi_quantile metric with matching num_class
    def custom_obj(preds, train_data):
        lbl = train_data.get_label()
        k = len(alphas)
        p = preds.reshape(k, -1)
        g = np.empty_like(p)
        for idx, a in enumerate(alphas):
            diff = lbl - p[idx]
            g[idx] = np.where(diff >= 0.0, -a, 1.0 - a)
        h = np.ones_like(g)
        return g.ravel(), h.ravel()

    dtr_c = flc.Dataset(X_tr, label=y_tr, params={"device_type": device})
    dva_c = flc.Dataset(X_va, label=y_va, reference=dtr_c, params={"device_type": device})
    evals_c = {}
    b_c = flc.train(
        {
            "device_type": device,
            "objective": custom_obj,
            "num_class": len(alphas),
            "metric": "multi_quantile",
            "quantile_alpha": alphas,
            "learning_rate": 0.1,
            "num_leaves": 7,
            "quant_mode": "none",
            "verbose": -1,
        },
        dtr_c,
        num_boost_round=6,
        valid_sets=[dva_c],
        valid_names=["valid"],
        callbacks=[flc.record_evaluation(evals_c)],
    )
    va_c_loss = _pinball_loss(y_va.astype(np.float32), b_c.predict(X_va, device=device), alphas)
    np.testing.assert_allclose(evals_c["valid"]["multi_quantile"][-1], va_c_loss, rtol=1e-10, atol=1e-10)


@_REQUIRES_CUDA
@pytest.mark.parametrize("quant_mode", ["none", "fixedpoint", "stochastic"])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("bagging", [False, True])
def test_multi_quantile_vector_leaf_cuda_modes(quant_mode: str, weighted: bool, bagging: bool):
    X, y = _make_heteroscedastic_data(n=1000, p=8, seed=21)
    X_tr, y_tr = X[:800], y[:800]
    X_va, y_va = X[800:], y[800:]
    rng = np.random.RandomState(33)
    w_tr = rng.uniform(0.3, 2.5, size=len(y_tr)).astype(np.float32) if weighted else None
    alphas = [0.1, 0.25, 0.5, 0.75, 0.9]

    dtr = flc.Dataset(X_tr, label=y_tr, weight=w_tr, params={"device_type": "cuda"})
    dva = flc.Dataset(X_va, label=y_va, reference=dtr, params={"device_type": "cuda"})
    params = {
        "device_type": "cuda",
        "objective": "multi_quantile",
        "quantile_alpha": alphas,
        "tree_mode": "vector_leaf",
        "quant_mode": quant_mode,
        "learning_rate": 0.08,
        "num_leaves": 15,
        "min_data_in_leaf": 15,
        "verbose": -1,
        "seed": 42,
    }
    if bagging:
        params["bagging_fraction"] = 0.75
        params["bagging_freq"] = 1

    evals = {}
    booster = flc.train(
        params,
        dtr,
        num_boost_round=25,
        valid_sets=[dtr, dva],
        valid_names=["train", "valid"],
        callbacks=[flc.record_evaluation(evals)],
    )
    # Vector-leaf grows 1 shared tree per round (not K trees)
    assert booster.num_trees() == 25
    assert evals["train"]["multi_quantile"][-1] < evals["train"]["multi_quantile"][0]
    assert evals["valid"]["multi_quantile"][-1] < evals["valid"]["multi_quantile"][0]

    pred_gpu = booster.predict(X_va, device="cuda")
    pred_cpu = booster.predict(X_va, device="cpu")
    assert pred_gpu.shape == (len(y_va), len(alphas))
    np.testing.assert_allclose(pred_gpu, pred_cpu, rtol=1e-11, atol=1e-11)

    va_loss = _pinball_loss(y_va.astype(np.float32), pred_gpu, alphas)
    np.testing.assert_allclose(evals["valid"]["multi_quantile"][-1], va_loss, rtol=1e-10, atol=1e-10)


@_REQUIRES_CUDA
@pytest.mark.parametrize("k_quantiles", [2, 5, 9, 16])
def test_multi_quantile_vector_leaf_k_sizes_and_options(k_quantiles: int):
    X, y = _make_heteroscedastic_data(n=800, p=6, seed=100 + k_quantiles)
    alphas = np.linspace(0.05, 0.95, k_quantiles).tolist()
    dtr = flc.Dataset(X, label=y, params={"device_type": "cuda"})

    # Test with boost_from_average=True, model_shrink_rate > 0, and langevin=True
    booster = flc.train(
        {
            "device_type": "cuda",
            "objective": "multi_quantile",
            "quantile_alpha": alphas,
            "quantile_non_crossing": True,
            "tree_mode": "vector_leaf",
            "learning_rate": 0.08,
            "num_leaves": 15,
            "model_shrink_rate": 0.01,
            "langevin": True,
            "diffusion_temperature": 1e5,
            "verbose": -1,
            "seed": 7,
        },
        dtr,
        num_boost_round=15,
    )
    pred_gpu = booster.predict(X, device="cuda")
    pred_cpu = booster.predict(X, device="cpu")
    assert pred_gpu.shape == (len(y), k_quantiles)
    np.testing.assert_allclose(pred_gpu, pred_cpu, rtol=1e-11, atol=1e-11)
    assert np.all(np.diff(pred_gpu, axis=1) >= 0.0)

    # Verify boost_from_average=False works cleanly too
    booster_nobfa = flc.train(
        {
            "device_type": "cuda",
            "objective": "multi_quantile",
            "quantile_alpha": alphas,
            "tree_mode": "vector_leaf",
            "boost_from_average": False,
            "learning_rate": 0.1,
            "num_leaves": 15,
            "verbose": -1,
            "seed": 7,
        },
        dtr,
        num_boost_round=10,
    )
    pred_nobfa_gpu = booster_nobfa.predict(X, device="cuda")
    pred_nobfa_cpu = booster_nobfa.predict(X, device="cpu")
    np.testing.assert_allclose(pred_nobfa_gpu, pred_nobfa_cpu, rtol=1e-11, atol=1e-11)


@_REQUIRES_CUDA
@pytest.mark.parametrize("tree_mode", ["scalar", "vector_leaf"])
def test_multi_quantile_non_crossing_bit_exact_and_raw_score(tree_mode: str):
    # Closely spaced alphas + large learning rate easily induce raw quantile crossings
    X, y = _make_heteroscedastic_data(n=500, p=6, seed=55)
    alphas = [0.45, 0.48, 0.50, 0.52, 0.55]
    dtr = flc.Dataset(X, label=y, params={"device_type": "cuda"})
    booster = flc.train(
        {
            "device_type": "cuda",
            "objective": "multi_quantile",
            "quantile_alpha": alphas,
            "quantile_non_crossing": True,
            "tree_mode": tree_mode,
            "learning_rate": 0.3,
            "num_leaves": 31,
            "min_data_in_leaf": 5,
            "quant_mode": "none",
            "verbose": -1,
            "seed": 9,
        },
        dtr,
        num_boost_round=20,
    )
    raw_cpu = booster.predict(X, raw_score=True, device="cpu")
    raw_gpu = booster.predict(X, raw_score=True, device="cuda")
    sorted_cpu = booster.predict(X, raw_score=False, device="cpu")
    sorted_gpu = booster.predict(X, raw_score=False, device="cuda")

    np.testing.assert_allclose(raw_gpu, raw_cpu, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(sorted_gpu, sorted_cpu, rtol=1e-11, atol=1e-11)
    assert np.all(np.diff(sorted_cpu, axis=1) >= 0.0)
    assert np.all(np.diff(sorted_gpu, axis=1) >= 0.0)
    np.testing.assert_allclose(sorted_cpu, np.sort(raw_cpu, axis=1), rtol=0.0, atol=0.0)
    np.testing.assert_allclose(sorted_gpu, np.sort(raw_gpu, axis=1), rtol=0.0, atol=0.0)


@_REQUIRES_CUDA
@pytest.mark.parametrize(
    "extra_params",
    [
        {"boosting": "rf", "bagging_fraction": 0.8, "bagging_freq": 1},
        {"boosting": "dart", "drop_rate": 0.2},
        {"tree_growth": "oblivious", "max_depth": 5},
        {"honest": True, "honest_ratio_leaf_examples": 0.5},
    ],
)
def test_multi_quantile_scalar_tree_families_cuda(extra_params: dict):
    X, y = _make_heteroscedastic_data(n=600, p=6, seed=61)
    alphas = [0.1, 0.5, 0.9]
    dtr = flc.Dataset(X, label=y, params={"device_type": "cuda"})
    params = {
        "device_type": "cuda",
        "objective": "multi_quantile",
        "quantile_alpha": alphas,
        "quantile_non_crossing": True,
        "learning_rate": 0.1,
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "verbose": -1,
        "seed": 17,
        **extra_params,
    }
    booster = flc.train(params, dtr, num_boost_round=10)
    pred_gpu = booster.predict(X, device="cuda")
    pred_cpu = booster.predict(X, device="cpu")
    assert pred_gpu.shape == (len(y), len(alphas))
    assert np.all(np.isfinite(pred_gpu))
    assert np.all(np.diff(pred_gpu, axis=1) >= 0.0)
    np.testing.assert_allclose(pred_gpu, pred_cpu, rtol=1e-11, atol=1e-11)


@_REQUIRES_CUDA
@pytest.mark.parametrize("tree_mode", ["scalar", "vector_leaf"])
@pytest.mark.parametrize("non_crossing", [False, True])
def test_multi_quantile_save_load_txt_and_falb(tmp_path: Path, tree_mode: str, non_crossing: bool):
    X, y = _make_heteroscedastic_data(n=500, p=6, seed=77)
    alphas = [0.1, 0.5, 0.9]
    dtr = flc.Dataset(X, label=y, params={"device_type": "cuda"})
    booster = flc.train(
        {
            "device_type": "cuda",
            "objective": "multi_quantile",
            "quantile_alpha": alphas,
            "quantile_non_crossing": non_crossing,
            "tree_mode": tree_mode,
            "learning_rate": 0.1,
            "num_leaves": 15,
            "verbose": -1,
            "seed": 3,
        },
        dtr,
        num_boost_round=12,
    )
    orig_gpu = booster.predict(X, device="cuda")
    orig_cpu = booster.predict(X, device="cpu")

    txt_path = tmp_path / f"mq_{tree_mode}_{non_crossing}.txt"
    falb_path = tmp_path / f"mq_{tree_mode}_{non_crossing}.falb"
    booster.save_model(str(txt_path))
    booster.save_model(str(falb_path))

    for p in (txt_path, falb_path):
        reloaded = flc.Booster(model_file=str(p))
        np.testing.assert_allclose(reloaded.predict(X, device="cpu"), orig_cpu, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(reloaded.predict(X, device="cuda"), orig_gpu, rtol=1e-12, atol=1e-12)


@_REQUIRES_CUDA
@pytest.mark.parametrize("tree_mode", ["scalar", "vector_leaf"])
@pytest.mark.parametrize("bfa", [True, False])
def test_multi_quantile_stump_constant_target(tree_mode: str, bfa: bool):
    rng = np.random.RandomState(88)
    X = rng.randn(200, 4).astype(np.float32)
    y = np.full(200, 7.5, dtype=np.float64)
    alphas = [0.1, 0.5, 0.9]
    dtr = flc.Dataset(X, label=y, params={"device_type": "cuda"})
    booster = flc.train(
        {
            "device_type": "cuda",
            "objective": "multi_quantile",
            "quantile_alpha": alphas,
            "tree_mode": tree_mode,
            "boost_from_average": bfa,
            "min_data_in_leaf": 1000,  # forces 1-leaf stump
            "verbose": -1,
        },
        dtr,
        num_boost_round=5,
    )
    pred_gpu = booster.predict(X, device="cuda")
    pred_cpu = booster.predict(X, device="cpu")
    assert pred_gpu.shape == (200, 3)
    np.testing.assert_allclose(pred_gpu, pred_cpu, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(pred_gpu, 7.5, rtol=1e-10, atol=1e-10)


@_REQUIRES_CUDA
@pytest.mark.parametrize("tree_mode", ["scalar", "vector_leaf"])
def test_multi_quantile_virtual_ensemble_and_sklearn(tree_mode: str):
    X, y = _make_heteroscedastic_data(n=800, p=6, seed=91)
    alphas = [0.1, 0.5, 0.9]
    reg = flc.FalcataRegressor(
        device_type="cuda",
        objective="multi_quantile",
        quantile_alpha=alphas,
        quantile_non_crossing=True,
        tree_mode=tree_mode,
        n_estimators=20,
        learning_rate=0.08,
        num_leaves=15,
        random_state=42,
        verbose=-1,
    )
    reg.fit(X, y)
    pred = reg.predict(X)
    assert pred.shape == (len(y), 3)
    assert np.all(np.diff(pred, axis=1) >= 0.0)

    ve_gpu = reg.predict_virtual_ensemble(
        X[:64], virtual_ensembles_count=5, predict_type="total_uncertainty", device="cuda"
    )
    ve_cpu = reg.predict_virtual_ensemble(
        X[:64], virtual_ensembles_count=5, predict_type="total_uncertainty", device="cpu"
    )
    assert ve_gpu.shape == (64, 3, 2)
    np.testing.assert_allclose(ve_gpu, ve_cpu, rtol=1e-10, atol=1e-10)

    m_gpu = reg.predict_virtual_ensemble(
        X[:64], virtual_ensembles_count=5, predict_type="virt_ensembles", device="cuda"
    )
    m_cpu = reg.predict_virtual_ensemble(X[:64], virtual_ensembles_count=5, predict_type="virt_ensembles", device="cpu")
    assert m_gpu.shape == (64, 5, 3)
    np.testing.assert_allclose(m_gpu, m_cpu, rtol=1e-10, atol=1e-10)
    assert np.all(np.diff(m_gpu, axis=2) >= 0.0)


@_REQUIRES_CUDA
def test_multi_quantile_cqr_interval_coverage():
    X, y = _make_heteroscedastic_data(n=4000, p=8, seed=2026)
    X_tr, y_tr = X[:2000], y[:2000]
    X_cal, y_cal = X[2000:3000], y[2000:3000]
    X_te, y_te = X[3000:], y[3000:]

    dtr = flc.Dataset(X_tr, label=y_tr, params={"device_type": "cuda"})
    booster = flc.train(
        {
            "device_type": "cuda",
            "objective": "multi_quantile",
            "quantile_alpha": [0.05, 0.5, 0.95],
            "quantile_non_crossing": True,
            "tree_mode": "vector_leaf",
            "learning_rate": 0.06,
            "num_leaves": 31,
            "min_data_in_leaf": 20,
            "verbose": -1,
            "seed": 42,
        },
        dtr,
        num_boost_round=120,
    )
    q_cal = booster.predict(X_cal, device="cuda")
    q_te = booster.predict(X_te, device="cuda")
    assert np.all(np.diff(q_te, axis=1) >= 0.0)

    scores = np.maximum(q_cal[:, 0] - y_cal, y_cal - q_cal[:, 2])
    n_cal = len(y_cal)
    q_level = min(1.0, np.ceil((n_cal + 1) * 0.90) / n_cal)
    q_hat = float(np.quantile(scores, q_level, method="higher"))
    lo = q_te[:, 0] - q_hat
    hi = q_te[:, 2] + q_hat
    coverage = float(np.mean((y_te >= lo) & (y_te <= hi)))
    assert 0.87 <= coverage <= 0.94, f"CQR 90% coverage out of expected range: {coverage:.4f}"


def test_multi_quantile_invalid_configs():
    X, y = _make_heteroscedastic_data(n=100, p=6, seed=1)

    def _run(params, label=y, weight=None):
        d = flc.Dataset(X, label=label, weight=weight, params={"device_type": params.get("device_type", "cpu")})
        return flc.train({"verbose": -1, **params}, d, num_boost_round=2)

    # Missing quantile_alpha
    with pytest.raises(flc.basic.FalcataError, match="at least 2 levels"):
        _run({"objective": "multi_quantile"})
    # Only 1 quantile level
    with pytest.raises(flc.basic.FalcataError, match="at least 2 levels"):
        _run({"objective": "multi_quantile", "quantile_alpha": [0.5]})
    # Out-of-bounds alpha
    for bad in ([0.0, 0.5], [0.5, 1.0], [-0.1, 0.5], [0.2, float("nan")]):
        with pytest.raises(flc.basic.FalcataError, match=r"quantile_alpha in \(0, 1\)"):
            _run({"objective": "multi_quantile", "quantile_alpha": bad})
    # Unsorted alphas with quantile_non_crossing=True
    with pytest.raises(flc.basic.FalcataError, match="sorted in ascending order"):
        _run({"objective": "multi_quantile", "quantile_alpha": [0.9, 0.5, 0.1], "quantile_non_crossing": True})
    # Mismatched num_class
    with pytest.raises(flc.basic.FalcataError, match="must match"):
        _run({"objective": "multi_quantile", "quantile_alpha": [0.1, 0.5, 0.9], "num_class": 2})
    # Incompatible metric
    with pytest.raises(flc.basic.FalcataError, match="multi_quantile"):
        _run({"objective": "multi_quantile", "quantile_alpha": [0.1, 0.5], "metric": "l2"})
    # vector_leaf > 16 quantiles needs gradient sketching, which sketch_method="none" turns off
    if _HAS_CUDA:
        with pytest.raises(flc.basic.FalcataError, match="at most 16"):
            _run(
                {
                    "device_type": "cuda",
                    "objective": "multi_quantile",
                    "quantile_alpha": np.linspace(0.05, 0.95, 17).tolist(),
                    "tree_mode": "vector_leaf",
                    "sketch_method": "none",
                }
            )
    # vector_leaf on CPU is supported and trains without error
    _run(
        {
            "device_type": "cpu",
            "objective": "multi_quantile",
            "quantile_alpha": [0.1, 0.5, 0.9],
            "tree_mode": "vector_leaf",
        }
    )
    # Multi-GPU multi_quantile is now supported (falls back cleanly to 1 GPU when only 1 GPU / no NCCL is present)
    if _HAS_CUDA:
        bst_mgpu = _run(
            {
                "device_type": "cuda",
                "num_gpu": 2,
                "objective": "multi_quantile",
                "quantile_alpha": [0.1, 0.5, 0.9],
            }
        )
        assert np.all(np.isfinite(bst_mgpu.predict(X)))
    # Negative weight
    w_bad = np.ones(len(y), dtype=np.float32)
    w_bad[0] = -1.0
    with pytest.raises(flc.basic.FalcataError, match="finite non-negative sample weights"):
        _run({"objective": "multi_quantile", "quantile_alpha": [0.1, 0.5]}, weight=w_bad)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_multi_quantile_zero_weight_rows_excluded(device: str):
    _skip_if_no_cuda(device)
    # Zero-weight extreme outlier (-100) must never pollute fitted quantiles on CPU or CUDA.
    X = np.array([[0.0], [1.0], [2.0]], dtype=np.float32)
    y = np.array([-100.0, 1.0, 2.0], dtype=np.float32)
    w = np.array([0.0, 1.0, 1.0], dtype=np.float32)
    alphas = [0.1, 0.25, 0.5]

    modes = ["scalar", "vector_leaf"] if device == "cuda" else ["scalar"]
    for mode in modes:
        d = flc.Dataset(X, label=y, weight=w, params={"device_type": device})
        bst = flc.train(
            {
                "device_type": device,
                "objective": "multi_quantile",
                "quantile_alpha": alphas,
                "tree_mode": mode,
                "min_data_in_leaf": 10,
                "verbose": -1,
            },
            d,
            num_boost_round=2,
        )
        pred = bst.predict(X, device=device)
        assert np.all(pred >= 1.0 - 1e-6), f"{device}/{mode} polluted by zero-weight outlier: {pred}"

        # All-zero weights -> 0.0 stump output
        d_zero = flc.Dataset(X, label=y, weight=np.zeros_like(w), params={"device_type": device})
        bst_zero = flc.train(
            {
                "device_type": device,
                "objective": "multi_quantile",
                "quantile_alpha": alphas,
                "tree_mode": mode,
                "min_data_in_leaf": 10,
                "verbose": -1,
            },
            d_zero,
            num_boost_round=2,
        )
        np.testing.assert_allclose(bst_zero.predict(X, device=device), 0.0, atol=1e-12)

    # Also test split-tree leaf renewal with zero-weight outliers mixed into leaves
    rng = np.random.RandomState(404)
    X_big = rng.randn(300, 4).astype(np.float32)
    y_big = (X_big[:, 0] + rng.randn(300) * 0.2).astype(np.float32)
    w_big = np.ones(300, dtype=np.float32)
    y_big[::5] = -1e5
    w_big[::5] = 0.0
    for mode in modes:
        d_big = flc.Dataset(X_big, label=y_big, weight=w_big, params={"device_type": device})
        bst_big = flc.train(
            {
                "device_type": device,
                "objective": "multi_quantile",
                "quantile_alpha": [0.1, 0.5, 0.9],
                "tree_mode": mode,
                "num_leaves": 7,
                "min_data_in_leaf": 10,
                "quant_mode": "none",
                "verbose": -1,
                "seed": 1,
            },
            d_big,
            num_boost_round=5,
        )
        p_big = bst_big.predict(X_big, device=device)
        assert np.all(p_big > -20.0), f"{device}/{mode} leaf renewal polluted by zero-weight outlier: min={p_big.min()}"


@_REQUIRES_CUDA
def test_multi_quantile_vector_leaf_lazy_shrinkage_rollback_and_clone():
    X, y = _make_heteroscedastic_data(n=500, p=6, seed=314)
    X_tr, y_tr = X[:350], y[:350]
    X_va, y_va = X[350:], y[350:]
    alphas = [0.1, 0.5, 0.9]
    params = {
        "device_type": "cuda",
        "objective": "multi_quantile",
        "quantile_alpha": alphas,
        "tree_mode": "vector_leaf",
        "boost_from_average": True,
        "model_shrink_rate": 0.05,
        "learning_rate": 0.1,
        "num_leaves": 15,
        "quant_mode": "none",
        "verbose": -1,
        "seed": 7,
    }

    # 1. keep_training_booster=False clones with GBDT::Clone -> must match eval_valid and keep_training_booster=True
    dtr1 = flc.Dataset(X_tr, label=y_tr, params={"device_type": "cuda"})
    dva1 = flc.Dataset(X_va, label=y_va, reference=dtr1, params={"device_type": "cuda"})
    evals1 = {}
    bst_cloned = flc.train(
        params,
        dtr1,
        num_boost_round=10,
        valid_sets=[dva1],
        valid_names=["va"],
        callbacks=[flc.record_evaluation(evals1)],
        keep_training_booster=False,
    )
    p_cloned_cpu = bst_cloned.predict(X_va, raw_score=True, device="cpu")
    p_cloned_gpu = bst_cloned.predict(X_va, raw_score=True, device="cuda")
    np.testing.assert_allclose(p_cloned_gpu, p_cloned_cpu, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(
        evals1["va"]["multi_quantile"][-1],
        _pinball_loss(y_va.astype(np.float32), p_cloned_cpu, alphas),
        rtol=1e-10,
        atol=1e-10,
    )

    # 2. Train 12 rounds, rollback 2 rounds -> must match independent 10-round model & eval_valid
    dtr2 = flc.Dataset(X_tr, label=y_tr, params={"device_type": "cuda"})
    dva2 = flc.Dataset(X_va, label=y_va, reference=dtr2, params={"device_type": "cuda"})
    bst_rb = flc.Booster(params, dtr2)
    bst_rb.add_valid(dva2, "va")
    for _ in range(12):
        bst_rb.update()
    bst_rb.rollback_one_iter()
    bst_rb.rollback_one_iter()
    ev_rb = bst_rb.eval_valid()[0][2]
    p_rb = bst_rb.predict(X_va, raw_score=True, device="cpu")
    np.testing.assert_allclose(p_rb, p_cloned_cpu, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(ev_rb, _pinball_loss(y_va.astype(np.float32), p_rb, alphas), rtol=1e-10, atol=1e-10)


def test_multi_quantile_extreme_alpha_roundtrip_and_reset_parameter(tmp_path: Path):
    X, y = _make_heteroscedastic_data(n=300, p=6, seed=512)
    # 17-digit near-1.0 alpha must survive TXT and FALB serialization via AtofPrecise
    alphas_extreme = [0.1, 0.9999999999999999]
    dtr = flc.Dataset(X, label=y, params={"device_type": "cpu"})
    bst = flc.train(
        {
            "device_type": "cpu",
            "objective": "multi_quantile",
            "quantile_alpha": alphas_extreme,
            "num_leaves": 7,
            "verbose": -1,
            "seed": 1,
        },
        dtr,
        num_boost_round=4,
    )
    orig = bst.predict(X, device="cpu")
    for ext in (".txt", ".falb"):
        p = tmp_path / f"extreme{ext}"
        bst.save_model(str(p))
        reloaded = flc.Booster(model_file=str(p))
        np.testing.assert_allclose(reloaded.predict(X, device="cpu"), orig, rtol=1e-12, atol=1e-12)

    # reset_parameter toggling quantile_non_crossing must rebuild objective and affect predict()
    alphas_close = [0.45, 0.48, 0.50, 0.52, 0.55]
    dtr_r = flc.Dataset(X, label=y, params={"device_type": "cpu"})
    bst_r = flc.Booster(
        {
            "device_type": "cpu",
            "objective": "multi_quantile",
            "quantile_alpha": alphas_close,
            "quantile_non_crossing": False,
            "learning_rate": 0.3,
            "num_leaves": 31,
            "min_data_in_leaf": 5,
            "verbose": -1,
            "seed": 9,
        },
        dtr_r,
    )
    for _ in range(10):
        bst_r.update()
    raw_before = bst_r.predict(X, device="cpu")
    bst_r.reset_parameter({"quantile_non_crossing": True})
    sorted_after = bst_r.predict(X, device="cpu")
    assert np.all(np.diff(sorted_after, axis=1) >= 0.0)
    np.testing.assert_allclose(sorted_after, np.sort(raw_before, axis=1), rtol=0.0, atol=0.0)
    # Changing quantile_alpha length mid-training must fail loudly
    with pytest.raises(flc.basic.FalcataError, match="must match"):
        bst_r.reset_parameter({"quantile_alpha": [0.1, 0.5]})
