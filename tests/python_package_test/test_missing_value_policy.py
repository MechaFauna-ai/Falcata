"""Tests for TF-DF style local_imputation and random_local_imputation missing-value policies."""

import os

import numpy as np
import pytest

import falcata as flc

cuda_only = pytest.mark.skipif(
    os.getenv("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)


def _make_missing_data(n=2048, f=12, missing_rate=0.25, seed=17, task="regression"):
    rng = np.random.default_rng(seed)
    X_clean = rng.standard_normal((n, f)).astype(np.float32)
    w = rng.standard_normal(f).astype(np.float32)
    signal = X_clean @ w + 0.4 * (X_clean[:, 0] * X_clean[:, 1])
    if task == "regression":
        y = (signal + 0.3 * rng.standard_normal(n)).astype(np.float32)
    else:
        logits = signal + 0.3 * rng.standard_normal(n)
        y = (logits > np.median(logits)).astype(np.float32)
    X = X_clean.copy()
    mask = rng.random(X.shape) < missing_rate
    X[mask] = np.nan
    return X, y


def test_invalid_missing_value_policy_raises():
    X, y = _make_missing_data(n=256, f=4, seed=1)
    dtrain = flc.Dataset(X, label=y)
    with pytest.raises(flc.basic.FalcataError, match="missing_value_policy"):
        flc.train(
            {
                "objective": "regression",
                "missing_value_policy": "invalid_policy",
                "verbosity": -1,
            },
            dtrain,
            num_boost_round=2,
        )


@pytest.mark.parametrize("policy", ["local_imputation", "random_local_imputation"])
def test_cpu_determinism_and_seed_sensitivity(policy):
    X, y = _make_missing_data(n=1024, f=8, missing_rate=0.3, seed=23)
    base = {
        "device": "cpu",
        "objective": "regression",
        "num_leaves": 15,
        "learning_rate": 0.1,
        "missing_value_policy": policy,
        "missing_imputation_seed": 101,
        "verbosity": -1,
    }
    b1 = flc.train(base, flc.Dataset(X, label=y), num_boost_round=8)
    b2 = flc.train(base, flc.Dataset(X, label=y), num_boost_round=8)
    p1 = b1.predict(X)
    p2 = b2.predict(X)
    np.testing.assert_allclose(p1, p2, rtol=0.0, atol=0.0)

    if policy == "random_local_imputation":
        b3 = flc.train(
            {**base, "missing_imputation_seed": 999},
            flc.Dataset(X, label=y),
            num_boost_round=8,
        )
        p3 = b3.predict(X)
        assert not np.allclose(p1, p3)


def test_local_imputation_blocks_pure_missingness_split():
    """Feature 0 has constant observed value (0.0) and target-correlated missingness.

    default_direction splits on missingness vs observed and overfits spurious missingness;
    local_imputation requires observed mass on both sides of the threshold so it cannot
    create a pure missingness-indicator split.
    """
    rng = np.random.default_rng(42)
    n = 2000
    is_miss = rng.random(n) < 0.4
    X = np.zeros((n, 2), dtype=np.float32)
    X[is_miss, 0] = np.nan
    X[:, 1] = rng.standard_normal(n).astype(np.float32)
    y = (is_miss.astype(np.float32) * 3.0 + 0.5 * X[:, 1]).astype(np.float32)

    params_common = {
        "device": "cpu",
        "objective": "regression",
        "num_leaves": 8,
        "min_data_in_leaf": 20,
        "learning_rate": 0.2,
        "verbosity": -1,
    }
    b_def = flc.train(
        {**params_common, "missing_value_policy": "default_direction"},
        flc.Dataset(X, label=y),
        num_boost_round=5,
    )
    b_loc = flc.train(
        {**params_common, "missing_value_policy": "local_imputation"},
        flc.Dataset(X, label=y),
        num_boost_round=5,
    )
    assert b_def.feature_importance()[0] > 0
    assert b_loc.feature_importance()[0] == 0


def test_local_imputation_beats_default_direction_under_missingness_shift():
    """When train has confounded missingness that flips at test time, local_imputation wins."""
    rng = np.random.default_rng(77)
    n_train, n_test = 3000, 2000

    def _gen(n, flip_missing_corr):
        x0 = rng.standard_normal(n)
        x1 = rng.standard_normal(n)
        x2 = rng.standard_normal(n)
        y = (1.5 * x0 - 1.2 * x1 + 0.8 * x2 + 0.3 * rng.standard_normal(n)).astype(np.float32)
        # Missingness on x0 & x1 is correlated with y on train, reversed on test.
        p_miss = 1.0 / (1.0 + np.exp(-((-1.8 if flip_missing_corr else 1.8) * y)))
        X = np.column_stack([x0, x1, x2]).astype(np.float32)
        X[rng.random(n) < p_miss, 0] = np.nan
        X[rng.random(n) < p_miss * 0.7, 1] = np.nan
        return X, y

    X_tr, y_tr = _gen(n_train, flip_missing_corr=False)
    X_te, y_te = _gen(n_test, flip_missing_corr=True)

    base = {
        "device": "cpu",
        "objective": "regression",
        "num_leaves": 15,
        "learning_rate": 0.08,
        "min_data_in_leaf": 20,
        "verbosity": -1,
    }
    rmse = {}
    for policy in ("default_direction", "local_imputation", "random_local_imputation"):
        b = flc.train(
            {**base, "missing_value_policy": policy},
            flc.Dataset(X_tr, label=y_tr),
            num_boost_round=40,
        )
        pred = b.predict(X_te)
        rmse[policy] = float(np.sqrt(np.mean((pred - y_te) ** 2)))

    assert rmse["local_imputation"] < rmse["default_direction"] - 0.05
    assert rmse["random_local_imputation"] < rmse["default_direction"]


@cuda_only
@pytest.mark.parametrize("policy", ["local_imputation", "random_local_imputation"])
@pytest.mark.parametrize("task", ["regression", "binary"])
def test_cuda_cpu_exact_parity_fp64(policy, task):
    X, y = _make_missing_data(n=1500, f=8, missing_rate=0.3, seed=31, task=task)
    common = {
        "objective": task,
        "num_leaves": 8,
        "min_data_in_leaf": 20,
        "learning_rate": 0.1,
        "lambda_l1": 0.1,
        "lambda_l2": 1.0,
        "missing_value_policy": policy,
        "missing_imputation_seed": 42,
        "quant_mode": "none",
        "verbosity": -1,
    }
    b_cpu = flc.train(
        {**common, "device": "cpu"},
        flc.Dataset(X, label=y),
        num_boost_round=5,
    )
    b_gpu = flc.train(
        {**common, "device": "cuda", "gpu_use_dp": True},
        flc.Dataset(X, label=y),
        num_boost_round=5,
    )
    p_cpu = b_cpu.predict(X)
    p_gpu = b_gpu.predict(X)
    np.testing.assert_allclose(p_gpu, p_cpu, rtol=1e-7, atol=1e-7)


@cuda_only
@pytest.mark.parametrize("policy", ["local_imputation", "random_local_imputation"])
def test_cuda_zero_as_missing_and_monotone_constraints(policy):
    rng = np.random.default_rng(55)
    n, f = 1500, 6
    X = rng.standard_normal((n, f)).astype(np.float32)
    X[rng.random(X.shape) < 0.3] = 0.0
    y = (1.2 * X[:, 0] - 0.8 * X[:, 1] + 0.5 * X[:, 2] + 0.2 * rng.standard_normal(n)).astype(np.float32)
    common = {
        "objective": "regression",
        "num_leaves": 8,
        "min_data_in_leaf": 20,
        "learning_rate": 0.1,
        "zero_as_missing": True,
        "monotone_constraints": [1, -1, 0, 0, 0, 0],
        "missing_value_policy": policy,
        "missing_imputation_seed": 19,
        "quant_mode": "none",
        "verbosity": -1,
    }
    b_cpu = flc.train(
        {**common, "device": "cpu"},
        flc.Dataset(X, label=y),
        num_boost_round=5,
    )
    b_gpu = flc.train(
        {**common, "device": "cuda", "gpu_use_dp": True},
        flc.Dataset(X, label=y),
        num_boost_round=5,
    )
    np.testing.assert_allclose(b_gpu.predict(X), b_cpu.predict(X), rtol=1e-7, atol=1e-7)


@cuda_only
@pytest.mark.parametrize("policy", ["local_imputation", "random_local_imputation"])
@pytest.mark.parametrize("quant_mode", ["fixedpoint", "none"])
def test_cuda_quantized_and_deep_trees(policy, quant_mode):
    X, y = _make_missing_data(n=4096, f=12, missing_rate=0.25, seed=91, task="binary")
    common = {
        "objective": "binary",
        "num_leaves": 31,
        "min_data_in_leaf": 20,
        "learning_rate": 0.08,
        "missing_value_policy": policy,
        "missing_imputation_seed": 29,
        "verbosity": -1,
    }
    b_cpu = flc.train(
        {**common, "device": "cpu"},
        flc.Dataset(X, label=y),
        num_boost_round=15,
    )
    b_gpu = flc.train(
        {**common, "device": "cuda", "quant_mode": quant_mode},
        flc.Dataset(X, label=y),
        num_boost_round=15,
    )
    p_cpu = b_cpu.predict(X)
    p_gpu = b_gpu.predict(X)
    corr = float(np.corrcoef(p_cpu, p_gpu)[0, 1])
    assert corr > 0.98


@cuda_only
def test_cuda_batched_ensemble_heterogeneous_missing_policies():
    X, y = _make_missing_data(n=3000, f=10, missing_rate=0.3, seed=123, task="regression")
    base = {
        "device": "cuda",
        "objective": "regression",
        "num_leaves": 15,
        "min_data_in_leaf": 20,
        "learning_rate": 0.1,
        "quant_mode": "fixedpoint",
        "verbosity": -1,
    }
    policies = [
        "default_direction",
        "local_imputation",
        "random_local_imputation",
        "random_local_imputation",
    ]
    imp_seeds = [29, 29, 11, 73]
    ens = flc.Ensemble(
        base,
        members=flc.Bags(k=4, seeds="shared", base_seed=42),
        overrides={
            "missing_value_policy": policies,
            "missing_imputation_seed": imp_seeds,
        },
        num_boost_round=12,
    ).fit(X, y)
    assert len(ens.boosters_) == 4
    preds = [b.predict(X) for b in ens.boosters_]
    # All three policies produce distinct models; two different random seeds differ.
    assert not np.allclose(preds[0], preds[1])
    assert not np.allclose(preds[1], preds[2])
    assert not np.allclose(preds[2], preds[3])

    # Standalone parity for each member trained independently on CUDA.
    for policy, imp_seed, ens_pred in zip(policies, imp_seeds, preds, strict=True):
        standalone = flc.train(
            {
                **base,
                "missing_value_policy": policy,
                "missing_imputation_seed": imp_seed,
                "bagging_seed": 42,
                "extra_seed": 42,
                "feature_fraction_seed": 42,
            },
            flc.Dataset(X, label=y),
            num_boost_round=12,
        )
        np.testing.assert_allclose(ens_pred, standalone.predict(X), rtol=1e-5, atol=1e-5)
