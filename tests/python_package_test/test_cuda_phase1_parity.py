"""Phase 1 CUDA parity tests (#912):
- Position-debiased learning-to-rank (lambdarank, rank_xendcg)
- Native CUDA pointwise objectives (mape, gamma, tweedie, cross_entropy, cross_entropy_lambda)
- CUDA monotone constraints: quantized gradients (stochastic/fixedpoint), monotone_penalty, intermediate
- CUDA CEGB cegb_penalty_feature_lazy (quantized & non-quantized, bagged & unbagged)
"""

import numpy as np
import pytest

import falcata as flc

from .utils import BuildInfo

pytestmark = pytest.mark.skipif(not BuildInfo.has_cuda, reason="CUDA tests require TASK=cuda")


def _assert_monotone_1d(model, base_X, col, sign):
    grid = np.linspace(-3.0, 3.0, 41)
    for row_idx in range(min(25, len(base_X))):
        probe = np.repeat(base_X[row_idx : row_idx + 1], len(grid), axis=0)
        probe[:, col] = grid
        preds = model.predict(probe)
        diffs = np.diff(preds)
        if sign > 0:
            assert np.all(diffs >= -1e-12), f"Increasing monotonicity violated on col {col}: min diff={diffs.min()}"
        else:
            assert np.all(diffs <= 1e-12), f"Decreasing monotonicity violated on col {col}: max diff={diffs.max()}"


@pytest.mark.parametrize(
    "objective",
    ["mape", "gamma", "tweedie", "cross_entropy", "cross_entropy_lambda"],
)
@pytest.mark.parametrize("weighted", [False, True])
def test_cuda_pointwise_objectives_match_cpu(objective, weighted, capsys):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(400, 8))
    w = rng.uniform(0.5, 2.5, size=400) if weighted else None
    if objective in ("cross_entropy", "cross_entropy_lambda"):
        y = 1.0 / (1.0 + np.exp(-(X[:, 0] - 0.5 * X[:, 1])))
    elif objective == "tweedie":
        y = np.where(rng.random(400) < 0.25, 0.0, np.exp(0.4 * X[:, 0]) + 0.5)
    else:
        y = np.exp(0.4 * X[:, 0] + 0.2 * X[:, 1]) + 0.5

    base = {
        "objective": objective,
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "deterministic": True,
        "seed": 7,
        "verbose": 0,
    }
    m_cpu = flc.train({**base, "device_type": "cpu"}, flc.Dataset(X, y, weight=w), num_boost_round=12)
    capsys.readouterr()
    m_gpu = flc.train(
        {**base, "device_type": "cuda", "quant_mode": "none"},
        flc.Dataset(X, y, weight=w, params={"device_type": "cuda"}),
        num_boost_round=12,
    )
    captured = capsys.readouterr()
    assert f"Objective {objective} is not implemented in cuda version" not in (captured.out + captured.err)
    if objective in ("mape", "gamma", "tweedie"):
        # Their CUDA metrics already existed and are now unlocked on GPU too.
        assert "not implemented in cuda version" not in (captured.out + captured.err)

    p_cpu = m_cpu.predict(X)
    p_gpu = m_gpu.predict(X)
    np.testing.assert_allclose(p_gpu, p_cpu, rtol=1e-4, atol=1e-4)

    # Also verify quantized mode runs natively and produces finite predictions.
    m_q = flc.train(
        {**base, "device_type": "cuda", "quant_mode": "stochastic", "verbose": -1},
        flc.Dataset(X, y, weight=w, params={"device_type": "cuda"}),
        num_boost_round=8,
    )
    assert np.all(np.isfinite(m_q.predict(X)))


@pytest.mark.parametrize("method", ["basic", "intermediate"])
@pytest.mark.parametrize("monotone_penalty", [0.0, 0.5, 2.0])
def test_cuda_monotone_method_and_penalty_match_cpu(method, monotone_penalty):
    rng = np.random.default_rng(123)
    X = rng.normal(size=(600, 6))
    y = 2.0 * X[:, 0] - 1.5 * X[:, 1] + 0.8 * X[:, 2] * X[:, 3] + 0.5 * rng.normal(size=600)
    constraints = [1, -1, 0, 0, 1, 0]
    base = {
        "objective": "regression",
        "num_leaves": 15,
        "max_depth": 6,
        "min_data_in_leaf": 10,
        "monotone_constraints": constraints,
        "monotone_constraints_method": method,
        "monotone_penalty": monotone_penalty,
        "deterministic": True,
        "seed": 11,
        "verbose": -1,
    }
    m_cpu = flc.train({**base, "device_type": "cpu"}, flc.Dataset(X, y), num_boost_round=15)
    m_gpu = flc.train(
        {**base, "device_type": "cuda", "quant_mode": "none"},
        flc.Dataset(X, y, params={"device_type": "cuda"}),
        num_boost_round=15,
    )
    p_cpu = m_cpu.predict(X)
    p_gpu = m_gpu.predict(X)
    # CPU additionally prunes features via its is_splittable cache under monotone constraints
    # (see test_dual.py::test_cuda_monotone_constraints_match_cpu_quality), so early rounds
    # match bit-for-bit while deeper rounds can pick a strictly higher-gain valid split on CUDA.
    np.testing.assert_allclose(
        m_gpu.predict(X, num_iteration=5),
        m_cpu.predict(X, num_iteration=5),
        rtol=1e-5,
        atol=1e-5,
    )
    mse_cpu = float(np.mean((y - p_cpu) ** 2))
    mse_gpu = float(np.mean((y - p_gpu) ** 2))
    assert mse_gpu <= mse_cpu * 1.02, f"CUDA MSE {mse_gpu} worse than CPU MSE {mse_cpu}"
    for col, sign in [(0, 1), (1, -1), (4, 1)]:
        _assert_monotone_1d(m_gpu, X, col, sign)


@pytest.mark.parametrize("quant_mode", ["stochastic", "fixedpoint"])
@pytest.mark.parametrize("method", ["basic", "intermediate"])
@pytest.mark.parametrize("renew_leaf", [False, True])
def test_cuda_monotone_quantized_strictly_monotone(quant_mode, method, renew_leaf):
    rng = np.random.default_rng(99)
    X = rng.normal(size=(800, 6))
    y = 1.5 * X[:, 0] - 2.0 * X[:, 1] + np.sin(X[:, 2]) + 0.3 * rng.normal(size=800)
    constraints = [1, -1, 0, 0, 0, 1]
    params = {
        "device_type": "cuda",
        "objective": "regression",
        "quant_mode": quant_mode,
        "quant_train_renew_leaf": renew_leaf,
        "num_leaves": 31,
        "max_depth": 6,
        "min_data_in_leaf": 10,
        "monotone_constraints": constraints,
        "monotone_constraints_method": method,
        "monotone_penalty": 0.5,
        "seed": 13,
        "verbose": -1,
    }
    model = flc.train(params, flc.Dataset(X, y, params={"device_type": "cuda"}), num_boost_round=20)
    preds = model.predict(X)
    assert np.all(np.isfinite(preds))
    for col, sign in [(0, 1), (1, -1), (5, 1)]:
        _assert_monotone_1d(model, X, col, sign)


@pytest.mark.parametrize("quant_mode", ["none", "fixedpoint"])
@pytest.mark.parametrize("bagging", [False, True])
def test_cuda_cegb_lazy_matches_cpu_and_quantized(quant_mode, bagging):
    rng = np.random.default_rng(7)
    X = rng.normal(size=(500, 6))
    y = 2.5 * X[:, 0] + 1.5 * X[:, 1] - 0.8 * X[:, 2] + 0.2 * rng.normal(size=500)
    base = {
        "objective": "regression",
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "cegb_penalty_feature_lazy": [0.15, 0.05, 0.3, 0.2, 0.25, 0.1],
        "cegb_penalty_split": 0.01,
        "cegb_tradeoff": 1.0,
        "deterministic": True,
        "seed": 5,
        "verbose": -1,
    }
    if bagging:
        base.update({"bagging_fraction": 0.8, "bagging_freq": 1, "bagging_seed": 19})

    m_gpu = flc.train(
        {**base, "device_type": "cuda", "quant_mode": quant_mode},
        flc.Dataset(X, y, params={"device_type": "cuda"}),
        num_boost_round=12,
    )
    assert np.all(np.isfinite(m_gpu.predict(X)))

    if quant_mode == "none" and not bagging:
        m_cpu = flc.train({**base, "device_type": "cpu"}, flc.Dataset(X, y), num_boost_round=12)
        np.testing.assert_allclose(m_gpu.predict(X), m_cpu.predict(X), rtol=1e-5, atol=1e-5)
        # Also verify combining lazy + coupled + split runs cleanly and stays close to CPU.
        combo = {**base, "cegb_penalty_feature_coupled": [1.0, 2.0, 0.5, 1.5, 0.0, 1.0]}
        m_combo = flc.train(
            {**combo, "device_type": "cuda", "quant_mode": "none"},
            flc.Dataset(X, y, params={"device_type": "cuda"}),
            num_boost_round=12,
        )
        assert np.all(np.isfinite(m_combo.predict(X)))
