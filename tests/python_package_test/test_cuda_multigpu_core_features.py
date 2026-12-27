# coding: utf-8
"""Parity & smoke tests for lifted core multi-GPU (num_gpu > 1) GBDT/RF/DART features."""

import json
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
    reason="CUDA multi-GPU core feature parity tests require TASK=cuda and >= 2 GPUs",
)


def _target_num_gpus() -> int:
    return 2


def _make_reg_data(seed=42, n=640, p=12):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p)).astype(np.float32)
    y = (
        1.8 * X[:, 0] - 1.1 * X[:, 1] + 0.7 * X[:, 2] * X[:, 3] + 0.4 * np.sin(X[:, 4]) + rng.normal(0.0, 0.25, size=n)
    ).astype(np.float32)
    return X[: n - 128], y[: n - 128], X[n - 128 :], y[n - 128 :]


@pytest.mark.parametrize("tree_learner", ["serial", "feature"])
@pytest.mark.parametrize(
    "extra",
    [
        {"max_depth": -1, "num_leaves": 21, "quant_mode": "fixedpoint", "quant_bins": 64},
        {
            "max_depth": 4,
            "num_leaves": 15,
            "feature_fraction_bynode": 0.65,
            "quant_mode": "fixedpoint",
            "quant_bins": 64,
        },
        {
            "max_depth": -1,
            "num_leaves": 15,
            "feature_fraction_bynode": 0.65,
            "quant_mode": "fixedpoint",
            "quant_bins": 64,
        },
        {
            "max_depth": 4,
            "num_leaves": 15,
            "cuda_plan": "auto,hybrid:off",
            "quant_mode": "fixedpoint",
            "quant_bins": 64,
        },
        {
            "max_depth": -1,
            "num_leaves": 15,
            "cegb_tradeoff": 1.0,
            "cegb_penalty_split": 0.5,
            "cegb_penalty_feature_coupled": [0.1] * 12,
            "cegb_penalty_feature_lazy": [0.05] * 12,
            "quant_mode": "fixedpoint",
            "quant_bins": 64,
        },
    ],
)
def test_multigpu_quantized_classic_bynode_and_cegb_parity(tree_learner, extra):
    """Quantized classic leaf-wise, bynode, hybrid:off, and lazy CEGB match 1-GPU parity."""
    X_tr, y_tr, X_va, _ = _make_reg_data(seed=101)
    base = {
        "device_type": "cuda",
        "objective": "regression",
        "learning_rate": 0.1,
        "min_data_in_leaf": 10,
        "seed": 17,
        "feature_fraction_seed": 23,
        "verbose": -1,
        **extra,
    }
    d1 = flc.Dataset(X_tr, label=y_tr, params={"device_type": "cuda", "verbose": -1})
    m1 = flc.train({**base, "num_gpu": 1}, d1, num_boost_round=10)

    ngpu = _target_num_gpus()
    d2 = flc.Dataset(X_tr, label=y_tr, params={"device_type": "cuda", "verbose": -1})
    m2 = flc.train({**base, "num_gpu": ngpu, "tree_learner": tree_learner}, d2, num_boost_round=10)
    p1 = m1.predict(X_va)
    p2 = m2.predict(X_va)
    assert np.all(np.isfinite(p2))
    np.testing.assert_allclose(p2, p1, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("tree_learner", ["serial", "feature"])
@pytest.mark.parametrize("quant_mode", ["none", "fixedpoint"])
def test_multigpu_forced_splits_parity(tmp_path, tree_learner, quant_mode):
    """forcedsplits_filename works for quantized and non-quantized on 1-GPU and multi-GPU."""
    X_tr, y_tr, X_va, _ = _make_reg_data(seed=202)
    forced_path = tmp_path / "forced_splits.json"
    forced_path.write_text(
        json.dumps(
            {
                "feature": 0,
                "threshold": 0.0,
                "left": {"feature": 1, "threshold": 0.0},
                "right": {"feature": 2, "threshold": 0.0},
            }
        )
    )
    base = {
        "device_type": "cuda",
        "objective": "regression",
        "quant_mode": quant_mode,
        "cuda_plan": "auto,nonquant_deterministic:on",
        "forcedsplits_filename": str(forced_path),
        "num_leaves": 15,
        "learning_rate": 0.1,
        "min_data_in_leaf": 10,
        "seed": 19,
        "verbose": -1,
    }
    d1 = flc.Dataset(X_tr, label=y_tr, params={"device_type": "cuda", "verbose": -1})
    m1 = flc.train({**base, "num_gpu": 1}, d1, num_boost_round=8)

    ngpu = _target_num_gpus()
    d2 = flc.Dataset(X_tr, label=y_tr, params={"device_type": "cuda", "verbose": -1})
    m2 = flc.train({**base, "num_gpu": ngpu, "tree_learner": tree_learner}, d2, num_boost_round=8)
    p1 = m1.predict(X_va)
    p2 = m2.predict(X_va)
    assert np.all(np.isfinite(p2))
    np.testing.assert_allclose(p2, p1, rtol=1e-4, atol=1e-4)
    # Verify root forced split on feature 0 was actually honored in tree 0
    tree0 = m2.dump_model()["tree_info"][0]["tree_structure"]
    assert tree0["split_feature"] == 0


@pytest.mark.parametrize("tree_learner", ["serial", "feature"])
@pytest.mark.parametrize(
    ("objective", "extra", "use_weights"),
    [
        ("regression_l1", {}, False),
        ("regression_l1", {}, True),
        ("quantile", {"alpha": 0.25}, False),
        ("quantile", {"alpha": 0.75}, True),
        ("mape", {}, False),
        ("multi_quantile", {"quantile_alpha": [0.1, 0.5, 0.9]}, False),
        ("multi_quantile", {"quantile_alpha": [0.1, 0.5, 0.9]}, True),
    ],
)
def test_multigpu_renew_tree_output_objectives_parity(tree_learner, objective, extra, use_weights):
    """L1, quantile, MAPE, and multi_quantile match 1-GPU via cross-rank GPU radix renewal."""
    X_tr, y_tr, X_va, _ = _make_reg_data(seed=303)
    if objective == "mape":
        y_tr = np.abs(y_tr) + 1.0
    rng = np.random.default_rng(304)
    w_tr = rng.uniform(0.5, 3.0, size=len(y_tr)).astype(np.float32) if use_weights else None
    if use_weights and objective == "multi_quantile":
        w_tr[:5] = 0.0
        y_tr[:5] = -1e4

    base = {
        "device_type": "cuda",
        "objective": objective,
        "quant_mode": "none",
        "cuda_plan": "auto,nonquant_deterministic:on",
        "num_leaves": 15,
        "max_depth": 4,
        "learning_rate": 0.1,
        "min_data_in_leaf": 10,
        "seed": 31,
        "verbose": -1,
        **extra,
    }
    d1 = flc.Dataset(X_tr, label=y_tr, weight=w_tr, params={"device_type": "cuda", "verbose": -1})
    m1 = flc.train({**base, "num_gpu": 1}, d1, num_boost_round=10)

    ngpu = _target_num_gpus()
    d2 = flc.Dataset(X_tr, label=y_tr, weight=w_tr, params={"device_type": "cuda", "verbose": -1})
    m2 = flc.train({**base, "num_gpu": ngpu, "tree_learner": tree_learner}, d2, num_boost_round=10)
    p1 = m1.predict(X_va)
    p2 = m2.predict(X_va)
    assert np.all(np.isfinite(p2))
    np.testing.assert_allclose(p2, p1, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("boosting", ["gbdt", "dart"])
@pytest.mark.parametrize("tree_learner", ["serial", "feature"])
def test_multigpu_custom_fobj_parity(boosting, tree_learner):
    """Custom Python objective (fobj) matches 1-GPU for both GBDT and DART."""
    X_tr, y_tr, X_va, _ = _make_reg_data(seed=404)

    def custom_l2(preds, train_data):
        y = train_data.get_label()
        grad = (preds - y).astype(np.float32)
        hess = np.ones_like(grad, dtype=np.float32)
        return grad, hess

    base = {
        "device_type": "cuda",
        "boosting": boosting,
        "objective": custom_l2,
        "quant_mode": "fixedpoint",
        "quant_bins": 64,
        "num_leaves": 15,
        "max_depth": 4,
        "learning_rate": 0.1,
        "min_data_in_leaf": 10,
        "seed": 41,
        "drop_seed": 43,
        "verbose": -1,
    }
    d1 = flc.Dataset(X_tr, label=y_tr, params={"device_type": "cuda", "verbose": -1})
    m1 = flc.train({**base, "num_gpu": 1}, d1, num_boost_round=8)

    ngpu = _target_num_gpus()
    d2 = flc.Dataset(X_tr, label=y_tr, params={"device_type": "cuda", "verbose": -1})
    m2 = flc.train({**base, "num_gpu": ngpu, "tree_learner": tree_learner}, d2, num_boost_round=8)
    p1 = m1.predict(X_va)
    p2 = m2.predict(X_va)
    assert np.all(np.isfinite(p2))
    np.testing.assert_allclose(p2, p1, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("tree_learner", ["serial", "feature"])
@pytest.mark.parametrize(
    "extra",
    [
        {"langevin": True, "diffusion_temperature": 1000.0},
        {"model_shrink_rate": 0.05, "model_shrink_mode": "constant"},
        {"model_shrink_rate": 0.2, "model_shrink_mode": "decreasing"},
        {"nesterov": True, "nesterov_restart": True, "nesterov_schedule": "nesterov"},
        {"nesterov": True, "nesterov_restart": False, "nesterov_schedule": "constant", "nesterov_max_momentum": 0.5},
        {"trees_per_gradient": 2, "bagging_fraction": 0.8, "bagging_freq": 1},
    ],
)
def test_multigpu_langevin_shrink_nesterov_tpg_parity(tree_learner, extra):
    """Langevin, model_shrink_rate, Nesterov, and trees_per_gradient match 1-GPU parity."""
    X_tr, y_tr, X_va, y_va = _make_reg_data(seed=505)
    base = {
        "device_type": "cuda",
        "objective": "regression",
        "quant_mode": "fixedpoint",
        "quant_bins": 64,
        "num_leaves": 15,
        "max_depth": 4,
        "learning_rate": 0.1,
        "min_data_in_leaf": 10,
        "seed": 51,
        "bagging_seed": 53,
        "verbose": -1,
        **extra,
    }
    d1 = flc.Dataset(X_tr, label=y_tr, params={"device_type": "cuda", "verbose": -1})
    v1 = d1.create_valid(X_va, label=y_va)
    m1 = flc.train({**base, "num_gpu": 1}, d1, num_boost_round=10, valid_sets=[v1])

    ngpu = _target_num_gpus()
    d2 = flc.Dataset(X_tr, label=y_tr, params={"device_type": "cuda", "verbose": -1})
    v2 = d2.create_valid(X_va, label=y_va)
    m2 = flc.train({**base, "num_gpu": ngpu, "tree_learner": tree_learner}, d2, num_boost_round=10, valid_sets=[v2])
    p1 = m1.predict(X_va)
    p2 = m2.predict(X_va)
    assert np.all(np.isfinite(p2))
    np.testing.assert_allclose(p2, p1, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("tree_learner", ["serial", "feature"])
def test_multigpu_row_mult_parity(tree_learner):
    """Booster.set_row_mult works cleanly on multi-GPU and matches 1-GPU parity."""
    X_tr, y_tr, X_va, _ = _make_reg_data(seed=606)
    rng = np.random.default_rng(607)
    rm = rng.choice([0, 1, 2, 3], size=len(y_tr), p=[0.2, 0.4, 0.3, 0.1]).astype(np.uint8)

    base = {
        "device_type": "cuda",
        "objective": "regression",
        "quant_mode": "fixedpoint",
        "quant_bins": 64,
        "num_leaves": 15,
        "max_depth": 4,
        "learning_rate": 0.1,
        "min_data_in_leaf": 10,
        "seed": 61,
        "verbose": -1,
    }
    d1 = flc.Dataset(X_tr, label=y_tr, params={"device_type": "cuda", "verbose": -1}).construct()
    b1 = flc.Booster({**base, "num_gpu": 1}, d1)
    b1.set_row_mult(rm)
    for _ in range(8):
        b1.update()

    ngpu = _target_num_gpus()
    d2 = flc.Dataset(X_tr, label=y_tr, params={"device_type": "cuda", "verbose": -1}).construct()
    b2 = flc.Booster({**base, "num_gpu": ngpu, "tree_learner": tree_learner}, d2)
    b2.set_row_mult(rm)
    for _ in range(8):
        b2.update()

    p1 = b1.predict(X_va)
    p2 = b2.predict(X_va)
    assert np.all(np.isfinite(p2))
    np.testing.assert_allclose(p2, p1, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("tree_learner", ["serial", "feature"])
@pytest.mark.parametrize(
    "bag_extra",
    [
        {},
        {"bagging_fraction": 0.7, "bagging_freq": 1},
    ],
)
def test_multigpu_row_mult_bagging_and_clear(tree_learner, bag_extra):
    """row_mult composes with bagging and clears cleanly without crashing on multi-GPU."""
    X_tr, y_tr, X_va, _ = _make_reg_data(seed=616)
    rng = np.random.default_rng(617)
    rm = rng.choice([0, 1, 2], size=len(y_tr), p=[0.25, 0.5, 0.25]).astype(np.uint8)
    base = {
        "device_type": "cuda",
        "objective": "regression",
        "quant_mode": "fixedpoint",
        "quant_bins": 64,
        "num_leaves": 15,
        "max_depth": 4,
        "learning_rate": 0.1,
        "min_data_in_leaf": 10,
        "seed": 61,
        "bagging_seed": 67,
        "verbose": -1,
        **bag_extra,
    }
    d1 = flc.Dataset(X_tr, label=y_tr, params={"device_type": "cuda", "verbose": -1}).construct()
    b1 = flc.Booster({**base, "num_gpu": 1}, d1)
    b1.set_row_mult(rm)
    for _ in range(4):
        b1.update()
    b1.set_row_mult(None)
    for _ in range(4):
        b1.update()

    ngpu = _target_num_gpus()
    d2 = flc.Dataset(X_tr, label=y_tr, params={"device_type": "cuda", "verbose": -1}).construct()
    b2 = flc.Booster({**base, "num_gpu": ngpu, "tree_learner": tree_learner}, d2)
    b2.set_row_mult(rm)
    for _ in range(4):
        b2.update()
    b2.set_row_mult(None)
    for _ in range(4):
        b2.update()

    p1 = b1.predict(X_va)
    p2 = b2.predict(X_va)
    assert np.all(np.isfinite(p2))
    np.testing.assert_allclose(p2, p1, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("tree_learner", ["serial", "feature"])
@pytest.mark.parametrize("quant_mode", ["none", "fixedpoint"])
def test_multigpu_forced_splits_edge_cases(tmp_path, tree_learner, quant_mode):
    """num_leaves=2 cap, rejected root forced split, and feature_fraction<1.0 all match 1-GPU."""
    X_tr, y_tr, X_va, _ = _make_reg_data(seed=707)

    # 1. Forced JSON deeper than num_leaves=2 must not write OOB or exceed 2 leaves.
    deep_path = tmp_path / "deep_forced.json"
    deep_path.write_text(
        json.dumps(
            {
                "feature": 0,
                "threshold": 0.0,
                "left": {"feature": 1, "threshold": 0.0},
                "right": {"feature": 2, "threshold": 0.0},
            }
        )
    )
    # 2. Rejected root forced split (extreme threshold -> invalid split) must not corrupt root hist.
    rej_path = tmp_path / "rejected_forced.json"
    rej_path.write_text(json.dumps({"feature": 0, "threshold": 1e9}))

    for fpath, extra in [
        (deep_path, {"num_leaves": 2}),
        (rej_path, {"num_leaves": 15}),
        (deep_path, {"num_leaves": 15, "feature_fraction": 0.25}),
    ]:
        base = {
            "device_type": "cuda",
            "objective": "regression",
            "quant_mode": quant_mode,
            "cuda_plan": "auto,nonquant_deterministic:on",
            "forcedsplits_filename": str(fpath),
            "learning_rate": 0.1,
            "min_data_in_leaf": 10,
            "seed": 71,
            "feature_fraction_seed": 73,
            "verbose": -1,
            **extra,
        }
        d1 = flc.Dataset(X_tr, label=y_tr, params={"device_type": "cuda", "verbose": -1})
        m1 = flc.train({**base, "num_gpu": 1}, d1, num_boost_round=5)

        ngpu = _target_num_gpus()
        d2 = flc.Dataset(X_tr, label=y_tr, params={"device_type": "cuda", "verbose": -1})
        m2 = flc.train({**base, "num_gpu": ngpu, "tree_learner": tree_learner}, d2, num_boost_round=5)
        p1 = m1.predict(X_va)
        p2 = m2.predict(X_va)
        assert np.all(np.isfinite(p2))
        np.testing.assert_allclose(p2, p1, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("tree_learner", ["serial", "feature"])
def test_multigpu_asymmetric_weighted_quantized_level_flow(tree_learner):
    """Asymmetric weights where smaller Hessian child has more rows must clamp bit-widths."""
    X_tr, y_tr, X_va, _ = _make_reg_data(seed=808, n=1200, p=12)
    w_tr = np.where(X_tr[:, 0] > -0.8, 100.0, 0.01).astype(np.float32)
    base = {
        "device_type": "cuda",
        "objective": "regression",
        "quant_mode": "fixedpoint",
        "quant_bins": 64,
        "cuda_plan": "auto,device_tree:off",
        "max_depth": 5,
        "num_leaves": 31,
        "learning_rate": 0.1,
        "min_data_in_leaf": 5,
        "seed": 81,
        "verbose": -1,
    }
    d1 = flc.Dataset(X_tr, label=y_tr, weight=w_tr, params={"device_type": "cuda", "verbose": -1})
    m1 = flc.train({**base, "num_gpu": 1}, d1, num_boost_round=10)

    ngpu = _target_num_gpus()
    d2 = flc.Dataset(X_tr, label=y_tr, weight=w_tr, params={"device_type": "cuda", "verbose": -1})
    m2 = flc.train({**base, "num_gpu": ngpu, "tree_learner": tree_learner}, d2, num_boost_round=10)
    p1 = m1.predict(X_va)
    p2 = m2.predict(X_va)
    assert np.all(np.isfinite(p2))
    np.testing.assert_allclose(p2, p1, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("boosting", ["gbdt", "dart"])
@pytest.mark.parametrize("tree_learner", ["serial", "feature"])
def test_multigpu_booster_update_fobj_after_default_init(boosting, tree_learner):
    """Booster.update(fobj=...) after default objective init resets objective and matches 1-GPU."""
    X_tr, y_tr, X_va, _ = _make_reg_data(seed=909)

    def custom_l2(preds, train_data):
        y = train_data.get_label()
        grad = (preds - y).astype(np.float32)
        hess = np.ones_like(grad, dtype=np.float32)
        return grad, hess

    base = {
        "device_type": "cuda",
        "boosting": boosting,
        "quant_mode": "fixedpoint",
        "quant_bins": 64,
        "num_leaves": 15,
        "max_depth": 4,
        "learning_rate": 0.1,
        "min_data_in_leaf": 10,
        "seed": 91,
        "drop_seed": 93,
        "drop_rate": 0.5,
        "verbose": -1,
    }
    d1 = flc.Dataset(X_tr, label=y_tr, params={"device_type": "cuda", "verbose": -1}).construct()
    b1 = flc.Booster({**base, "num_gpu": 1}, d1)
    for _ in range(6):
        b1.update(fobj=custom_l2)

    ngpu = _target_num_gpus()
    d2 = flc.Dataset(X_tr, label=y_tr, params={"device_type": "cuda", "verbose": -1}).construct()
    b2 = flc.Booster({**base, "num_gpu": ngpu, "tree_learner": tree_learner}, d2)
    for _ in range(6):
        b2.update(fobj=custom_l2)

    p1 = b1.predict(X_va)
    p2 = b2.predict(X_va)
    assert np.all(np.isfinite(p2))
    np.testing.assert_allclose(p2, p1, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("tree_learner", ["serial", "feature"])
def test_multigpu_unsplit_multi_quantile_stump(tree_learner):
    """Unsplit 1-leaf trees (min_data_in_leaf > N) return constant init_score, not raw leaf value."""
    X_tr, y_tr, X_va, _ = _make_reg_data(seed=1001, n=256, p=6)
    base = {
        "device_type": "cuda",
        "objective": "multi_quantile",
        "quantile_alpha": [0.1, 0.5, 0.9],
        "num_leaves": 15,
        "min_data_in_leaf": 500,
        "learning_rate": 0.1,
        "seed": 101,
        "verbose": -1,
    }
    d1 = flc.Dataset(X_tr, label=y_tr, params={"device_type": "cuda", "verbose": -1})
    m1 = flc.train({**base, "num_gpu": 1}, d1, num_boost_round=3)

    ngpu = _target_num_gpus()
    d2 = flc.Dataset(X_tr, label=y_tr, params={"device_type": "cuda", "verbose": -1})
    m2 = flc.train({**base, "num_gpu": ngpu, "tree_learner": tree_learner}, d2, num_boost_round=3)
    p1 = m1.predict(X_va)
    p2 = m2.predict(X_va)
    assert np.all(np.isfinite(p2))
    np.testing.assert_allclose(p2, p1, rtol=1e-6, atol=1e-6)
