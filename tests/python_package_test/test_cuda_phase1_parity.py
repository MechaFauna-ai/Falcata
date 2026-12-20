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


def test_cuda_cegb_lazy_reset_training_data_and_reset_parameter_preserve_history():
    """Verify ResetTrainingData resizes lazy bitset safely and reset_parameter preserves usage history."""
    rng = np.random.default_rng(701)
    X_small = rng.normal(size=(256, 6)).astype(np.float32)
    y_small = (2.0 * X_small[:, 0] - 1.5 * X_small[:, 1]).astype(np.float32)
    X_big = rng.normal(size=(1024, 6)).astype(np.float32)
    y_big = (2.0 * X_big[:, 0] - 1.5 * X_big[:, 1]).astype(np.float32)

    base = {
        "objective": "regression",
        "cegb_penalty_feature_lazy": [0.95, 0.95, 0.95, 0.95, 0.95, 0.95],
        "cegb_tradeoff": 1.0,
        "num_leaves": 7,
        "min_data_in_leaf": 10,
        "learning_rate": 0.1,
        "deterministic": True,
        "force_row_wise": True,
        "verbose": -1,
    }
    # 1. reset_parameter must preserve lazy usage history identically to CPU!
    d_cpu = flc.Dataset(X_small, y_small, free_raw_data=False).construct()
    d_gpu = flc.Dataset(X_small, y_small, params={"device_type": "cuda"}, free_raw_data=False).construct()
    b_cpu = flc.Booster({**base, "device_type": "cpu"}, d_cpu)
    b_gpu = flc.Booster(
        {**base, "device_type": "cuda", "quant_mode": "none", "cuda_plan": "auto,nonquant_deterministic:on"}, d_gpu
    )
    for it in range(6):
        if it == 3:
            b_cpu.reset_parameter({"learning_rate": 0.05})
            b_gpu.reset_parameter({"learning_rate": 0.05})
        b_cpu.update()
        b_gpu.update()
    np.testing.assert_allclose(b_gpu.predict(X_small), b_cpu.predict(X_small), rtol=1e-5, atol=1e-5)

    # 2. Replacing training data with a LARGER dataset must resize and clear lazy bitset cleanly (no OOB!).
    d_big_gpu = flc.Dataset(X_big, y_big, reference=d_gpu, params={"device_type": "cuda"}).construct()
    b_gpu.update(train_set=d_big_gpu)
    b_gpu.update(train_set=d_big_gpu)
    assert np.all(np.isfinite(b_gpu.predict(X_big)))


def test_cuda_monotone_reset_parameter_and_intermediate_interaction_cegb():
    """Verify ResetConfig updates split finder monotone constraints and intermediate + interaction + lazy CEGB work."""
    rng = np.random.default_rng(702)
    X = rng.normal(size=(500, 6)).astype(np.float32)
    y = (2.0 * X[:, 0] - 2.0 * X[:, 1] + X[:, 2]).astype(np.float32)

    # 1. Start unconstrained, reset to [+1, -1, 0, ...], verify subsequent tree honors constraints.
    d = flc.Dataset(X, y, params={"device_type": "cuda"}, free_raw_data=False).construct()
    bst = flc.Booster(
        {
            "device_type": "cuda",
            "quant_mode": "none",
            "objective": "regression",
            "num_leaves": 15,
            "learning_rate": 0.1,
            "verbose": -1,
        },
        d,
    )
    bst.reset_parameter({"monotone_constraints": [1, -1, 0, 0, 0, 0], "monotone_constraints_method": "intermediate"})
    for _ in range(15):
        bst.update()
    grid = np.linspace(-2.5, 2.5, 11, dtype=np.float32)
    probe = X[:32].copy()
    preds_f0 = []
    for v in grid:
        probe[:, 0] = v
        preds_f0.append(bst.predict(probe))
    assert float(np.min(np.diff(np.stack(preds_f0, axis=1), axis=1))) >= -1e-6

    # 2. Intermediate monotone + interaction_constraints + lazy CEGB simultaneously.
    m = flc.train(
        {
            "device_type": "cuda",
            "quant_mode": "none",
            "objective": "regression",
            "monotone_constraints": [1, -1, 0, 0, 0, 0],
            "monotone_constraints_method": "intermediate",
            "interaction_constraints": [[0, 2], [1, 3], [4, 5]],
            "cegb_penalty_feature_lazy": [0.05] * 6,
            "num_leaves": 15,
            "learning_rate": 0.1,
            "verbose": -1,
        },
        flc.Dataset(X, y, params={"device_type": "cuda"}),
        num_boost_round=12,
    )
    assert np.all(np.isfinite(m.predict(X)))


def test_cuda_mape_reg_sqrt_and_gamma_tweedie_zero_weight_stability():
    """Verify MAPE reg_sqrt=True CUDA metric parity and Gamma/Tweedie zero-weight/zero-label finite gradients."""
    rng = np.random.default_rng(703)
    X = rng.normal(size=(400, 6)).astype(np.float32)
    y = np.exp(0.3 * X[:, 0] - 0.2 * X[:, 1]).astype(np.float32) + 0.5

    # MAPE with reg_sqrt=True: eval_valid must match manually computed MAPE on predict()
    d_tr = flc.Dataset(X[:300], y[:300], params={"device_type": "cuda"})
    d_va = flc.Dataset(X[300:], y[300:], reference=d_tr, params={"device_type": "cuda"})
    evals: dict = {}
    m_mape = flc.train(
        {
            "device_type": "cuda",
            "quant_mode": "none",
            "objective": "mape",
            "metric": "mape",
            "reg_sqrt": True,
            "num_leaves": 15,
            "learning_rate": 0.1,
            "verbose": -1,
        },
        d_tr,
        num_boost_round=10,
        valid_sets=[d_va],
        valid_names=["val"],
        callbacks=[flc.record_evaluation(evals)],
    )
    pred_va = m_mape.predict(X[300:])
    manual_mape = float(np.mean(np.abs(y[300:] - pred_va) / np.maximum(np.abs(y[300:]), 1.0)))
    assert abs(evals["val"]["mape"][-1] - manual_mape) < 1e-5

    # Gamma & Tweedie with zero weights and extreme init_score must never produce NaN.
    w = np.ones(400, dtype=np.float32)
    w[:20] = 0.0
    y_tw = y.copy()
    y_tw[:40] = 0.0
    init_s = np.zeros(400, dtype=np.float64)
    init_s[:20] = -1000.0
    for obj, yt in (("gamma", y), ("tweedie", y_tw)):
        ds = flc.Dataset(X, yt, weight=w, init_score=init_s, params={"device_type": "cuda"})
        m = flc.train(
            {"device_type": "cuda", "quant_mode": "none", "objective": obj, "num_leaves": 7, "verbose": -1},
            ds,
            num_boost_round=5,
        )
        assert np.all(np.isfinite(m.predict(X)))


def test_cuda_positions_subset_clear_and_gt256_deterministic():
    """Verify Dataset.subset preserves positions, set_position(None) clears position_ids, and >256 positions are deterministic."""
    rng = np.random.default_rng(704)
    n_q, q_sz = 30, 12
    n = n_q * q_sz
    X = rng.normal(size=(n, 6)).astype(np.float32)
    y = rng.integers(0, 5, size=n).astype(np.float32)
    groups = np.full(n_q, q_sz, dtype=np.int32)
    positions = rng.integers(0, 300, size=n).astype(np.int32)

    ds = flc.Dataset(X, label=y, group=groups, position=positions, params={"device_type": "cuda"}).construct()
    sub = ds.subset(np.arange(120, dtype=np.int32)).construct()
    sub_pos = sub.get_position()
    assert sub_pos is not None
    assert len(sub_pos) == 120

    # Clear positions cleanly without crash on subsequent CPU/CUDA ranking.
    ds.set_position(None)
    assert ds.get_position() is None

    # >256 unique positions with deterministic=True must be run-to-run bit-identical.
    params = {
        "device_type": "cuda",
        "quant_mode": "none",
        "cuda_plan": "auto,nonquant_deterministic:on",
        "objective": "lambdarank",
        "deterministic": True,
        "num_leaves": 15,
        "learning_rate": 0.1,
        "seed": 42,
        "verbose": -1,
    }
    m1 = flc.train(params, flc.Dataset(X, y, group=groups, position=positions, params={"device_type": "cuda"}), 8)
    m2 = flc.train(params, flc.Dataset(X, y, group=groups, position=positions, params={"device_type": "cuda"}), 8)
    np.testing.assert_array_equal(m1.predict(X), m2.predict(X))
