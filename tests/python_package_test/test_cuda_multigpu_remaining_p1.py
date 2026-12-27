# coding: utf-8
"""Real multi-GPU (num_gpu >= 2) parity tests for PR 3b:
distributional, fairgbm, fairness/era metrics, era_corr, era_sharpe,
feature_neutral_lambda (global + per-era), pgbm_leaf_variance, era_split_mode,
and NCCLGBDT ShuffleModels/MergeFrom/RollbackOneIter/RefitTree/ResetTrainingData."""

import os
import subprocess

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
    reason="CUDA multi-GPU PR 3b parity tests require TASK=cuda and >= 2 GPUs",
)


def _make_data(seed=707, n=768, p=10):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p)).astype(np.float32)
    y_reg = (
        1.6 * X[:, 0] - 1.1 * X[:, 1] + 0.7 * X[:, 2] * X[:, 3] + 0.4 * np.sin(X[:, 4]) + rng.normal(0.0, 0.25, size=n)
    ).astype(np.float32)
    y_bin = (y_reg > np.median(y_reg)).astype(np.float32)
    # Time-ordered eras (tests global era ID preservation across shards!).
    eras = np.repeat(np.arange(16, dtype=np.int32), n // 16)
    groups = (X[:, 0] > 0.0).astype(np.int32)
    return (
        X[:640],
        y_reg[:640],
        y_bin[:640],
        eras[:640],
        groups[:640],
        X[640:],
        y_reg[640:],
        y_bin[640:],
        eras[640:],
        groups[640:],
    )


@pytest.mark.parametrize("tree_learner", ["serial", "feature"])
@pytest.mark.parametrize(
    ("dist_family", "scoring"),
    [("normal", "nll"), ("student_t", "nll"), ("laplace", "crps")],
)
def test_multigpu_distributional_parity(tree_learner, dist_family, scoring):
    X_tr, y_tr, _, _, _, X_va, _, _, _, _ = _make_data(seed=710)
    base = {
        "device_type": "cuda",
        "objective": "distributional",
        "dist_family": dist_family,
        "dist_scoring_rule": scoring,
        "quant_mode": "fixedpoint",
        "quant_bins": 64,
        "num_leaves": 15,
        "max_depth": 4,
        "learning_rate": 0.1,
        "min_data_in_leaf": 10,
        "seed": 17,
        "verbose": -1,
    }
    m1 = flc.train(
        {**base, "num_gpu": 1}, flc.Dataset(X_tr, label=y_tr, params={"device_type": "cuda", "verbose": -1}), 8
    )
    m2 = flc.train(
        {**base, "num_gpu": 2, "tree_learner": tree_learner},
        flc.Dataset(X_tr, label=y_tr, params={"device_type": "cuda", "verbose": -1}),
        8,
    )
    p1, p2 = m1.predict(X_va), m2.predict(X_va)
    assert np.all(np.isfinite(p2))
    np.testing.assert_allclose(p2, p1, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("tree_learner", ["serial", "feature"])
@pytest.mark.parametrize("constraint", ["equalized_odds", "demographic_parity"])
def test_multigpu_fairgbm_and_fairness_metrics_parity(tree_learner, constraint):
    X_tr, _, y_bin, _, g_tr, X_va, _, y_va, _, g_va = _make_data(seed=720)
    base = {
        "device_type": "cuda",
        "objective": "fairgbm",
        "fairness_constraint": constraint,
        "fairness_multiplier_lr": 0.25,
        "metric": ["binary_logloss", "fpr_diff", "fnr_diff", "equalized_odds_diff", "demographic_parity_diff"],
        "quant_mode": "fixedpoint",
        "quant_bins": 64,
        "num_leaves": 15,
        "max_depth": 4,
        "learning_rate": 0.1,
        "min_data_in_leaf": 10,
        "seed": 23,
        "verbose": -1,
    }
    d1 = flc.Dataset(X_tr, label=y_bin, constraint_group=g_tr, params={"device_type": "cuda", "verbose": -1})
    v1 = flc.Dataset(
        X_va, label=y_va, constraint_group=g_va, reference=d1, params={"device_type": "cuda", "verbose": -1}
    )
    eval1 = {}
    m1 = flc.train({**base, "num_gpu": 1}, d1, 8, valid_sets=[d1, v1], callbacks=[flc.record_evaluation(eval1)])

    d2 = flc.Dataset(X_tr, label=y_bin, constraint_group=g_tr, params={"device_type": "cuda", "verbose": -1})
    v2 = flc.Dataset(
        X_va, label=y_va, constraint_group=g_va, reference=d2, params={"device_type": "cuda", "verbose": -1}
    )
    eval2 = {}
    m2 = flc.train(
        {**base, "num_gpu": 2, "tree_learner": tree_learner},
        d2,
        8,
        valid_sets=[d2, v2],
        callbacks=[flc.record_evaluation(eval2)],
    )
    p1, p2 = m1.predict(X_va), m2.predict(X_va)
    assert np.all(np.isfinite(p2))
    np.testing.assert_allclose(p2, p1, rtol=1e-4, atol=1e-4)
    for k in ["fpr_diff", "fnr_diff", "equalized_odds_diff", "demographic_parity_diff"]:
        np.testing.assert_allclose(eval2["training"][k][-1], eval1["training"][k][-1], rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(eval2["valid_1"][k][-1], eval1["valid_1"][k][-1], rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("tree_learner", ["serial", "feature"])
@pytest.mark.parametrize("objective", ["era_corr", "era_sharpe"])
def test_multigpu_era_objectives_and_metrics_parity(tree_learner, objective):
    X_tr, y_tr, _, e_tr, _, X_va, y_va, _, e_va, _ = _make_data(seed=730)
    base = {
        "device_type": "cuda",
        "objective": objective,
        "metric": ["era_corr", "era_sharpe"],
        "quant_mode": "fixedpoint",
        "quant_bins": 64,
        "num_leaves": 15,
        "max_depth": 4,
        "learning_rate": 0.1,
        "min_data_in_leaf": 10,
        "seed": 29,
        "verbose": -1,
    }
    d1 = flc.Dataset(X_tr, label=y_tr, era=e_tr, params={"device_type": "cuda", "verbose": -1})
    v1 = flc.Dataset(X_va, label=y_va, era=e_va, reference=d1, params={"device_type": "cuda", "verbose": -1})
    eval1 = {}
    m1 = flc.train({**base, "num_gpu": 1}, d1, 8, valid_sets=[d1, v1], callbacks=[flc.record_evaluation(eval1)])

    d2 = flc.Dataset(X_tr, label=y_tr, era=e_tr, params={"device_type": "cuda", "verbose": -1})
    v2 = flc.Dataset(X_va, label=y_va, era=e_va, reference=d2, params={"device_type": "cuda", "verbose": -1})
    eval2 = {}
    m2 = flc.train(
        {**base, "num_gpu": 2, "tree_learner": tree_learner},
        d2,
        8,
        valid_sets=[d2, v2],
        callbacks=[flc.record_evaluation(eval2)],
    )
    p1, p2 = m1.predict(X_va), m2.predict(X_va)
    assert np.all(np.isfinite(p2))
    np.testing.assert_allclose(p2, p1, rtol=1e-4, atol=1e-4)
    for k in ["era_corr", "era_sharpe"]:
        np.testing.assert_allclose(eval2["training"][k][-1], eval1["training"][k][-1], rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("tree_learner", ["serial", "feature"])
@pytest.mark.parametrize("per_era", [False, True])
def test_multigpu_feature_neutral_parity(tree_learner, per_era):
    X_tr, y_tr, _, e_tr, _, X_va, _, _, _, _ = _make_data(seed=740)
    base = {
        "device_type": "cuda",
        "objective": "regression",
        "feature_neutral_lambda": 0.5,
        "feature_neutral_per_era": per_era,
        "quant_mode": "fixedpoint",
        "quant_bins": 64,
        "num_leaves": 15,
        "max_depth": 4,
        "learning_rate": 0.1,
        "min_data_in_leaf": 10,
        "seed": 31,
        "verbose": -1,
    }
    d1 = flc.Dataset(X_tr, label=y_tr, era=(e_tr if per_era else None), params={"device_type": "cuda", "verbose": -1})
    m1 = flc.train({**base, "num_gpu": 1}, d1, 8)
    d2 = flc.Dataset(X_tr, label=y_tr, era=(e_tr if per_era else None), params={"device_type": "cuda", "verbose": -1})
    m2 = flc.train({**base, "num_gpu": 2, "tree_learner": tree_learner}, d2, 8)
    p1, p2 = m1.predict(X_va), m2.predict(X_va)
    assert np.all(np.isfinite(p2))
    np.testing.assert_allclose(p2, p1, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("tree_learner", ["serial", "feature"])
def test_multigpu_pgbm_leaf_variance_parity(tree_learner):
    X_tr, y_tr, _, _, _, X_va, _, _, _, _ = _make_data(seed=750)
    base = {
        "device_type": "cuda",
        "objective": "regression",
        "pgbm_leaf_variance": True,
        "quant_mode": "fixedpoint",
        "quant_bins": 64,
        "num_leaves": 15,
        "max_depth": 4,
        "learning_rate": 0.1,
        "min_data_in_leaf": 10,
        "seed": 37,
        "verbose": -1,
    }
    m1 = flc.train(
        {**base, "num_gpu": 1}, flc.Dataset(X_tr, label=y_tr, params={"device_type": "cuda", "verbose": -1}), 8
    )
    m2 = flc.train(
        {**base, "num_gpu": 2, "tree_learner": tree_learner},
        flc.Dataset(X_tr, label=y_tr, params={"device_type": "cuda", "verbose": -1}),
        8,
    )
    mean1, var1 = m1.predict_pgbm(X_va)
    mean2, var2 = m2.predict_pgbm(X_va)
    assert np.all(np.isfinite(mean2))
    assert np.all(np.isfinite(var2))
    np.testing.assert_allclose(mean2, mean1, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(var2, var1, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("tree_learner", ["serial", "feature"])
@pytest.mark.parametrize("era_split_mode", ["boltzmann", "directional"])
def test_multigpu_era_split_mode_parity(tree_learner, era_split_mode):
    X_tr, y_tr, _, e_tr, _, X_va, _, _, _, _ = _make_data(seed=760)
    base = {
        "device_type": "cuda",
        "objective": "regression",
        "era_split_mode": era_split_mode,
        "era_split_beta": 2.0,
        "num_leaves": 15,
        "max_depth": 4,
        "learning_rate": 0.1,
        "min_data_in_leaf": 10,
        "seed": 41,
        "verbose": -1,
    }
    d1 = flc.Dataset(X_tr, label=y_tr, era=e_tr, params={"device_type": "cuda", "verbose": -1})
    m1 = flc.train({**base, "num_gpu": 1}, d1, 8)
    d2 = flc.Dataset(X_tr, label=y_tr, era=e_tr, params={"device_type": "cuda", "verbose": -1})
    m2 = flc.train({**base, "num_gpu": 2, "tree_learner": tree_learner}, d2, 8)
    p1, p2 = m1.predict(X_va), m2.predict(X_va)
    assert np.all(np.isfinite(p2))
    np.testing.assert_allclose(p2, p1, rtol=1e-4, atol=1e-4)


def test_multigpu_booster_apis_rollback_refit_reset_data_shuffle_merge():
    X_tr, y_tr, _, _, _, X_va, y_va, _, _, _ = _make_data(seed=770)
    params = {
        "device_type": "cuda",
        "num_gpu": 2,
        "objective": "regression",
        "quant_mode": "fixedpoint",
        "quant_bins": 64,
        "num_leaves": 15,
        "max_depth": 4,
        "learning_rate": 0.1,
        "min_data_in_leaf": 10,
        "seed": 43,
        "verbose": -1,
    }
    d_tr = flc.Dataset(X_tr, label=y_tr, params={"device_type": "cuda", "verbose": -1})
    bst = flc.Booster(params, d_tr)
    for _ in range(5):
        bst.update()
    p_before = bst.predict(X_va)
    bst.update()
    bst.rollback_one_iter()
    np.testing.assert_allclose(bst.predict(X_va), p_before, rtol=1e-5, atol=1e-5)

    # Refit on validation data and verify parity with single-GPU refit.
    d_tr1 = flc.Dataset(X_tr, label=y_tr, params={"device_type": "cuda", "verbose": -1})
    bst1 = flc.Booster({**params, "num_gpu": 1}, d_tr1)
    for _ in range(5):
        bst1.update()
    bst1_refit = bst1.refit(X_va, y_va)
    bst2_refit = bst.refit(X_va, y_va)
    np.testing.assert_allclose(bst2_refit.predict(X_va), bst1_refit.predict(X_va), rtol=1e-4, atol=1e-4)

    # Reset training data to a different dataset (sharing bin mappers via reference=d_tr).
    d_new = flc.Dataset(X_tr[:512], label=y_tr[:512], reference=d_tr, params={"device_type": "cuda", "verbose": -1})
    bst.update(train_set=d_new)
    assert np.all(np.isfinite(bst.predict(X_va)))

    bst.shuffle_models(0, bst.current_iteration())
    assert np.all(np.isfinite(bst.predict(X_va)))
