# coding: utf-8
"""Tests for XGBoost-style bottom-up post-pruning (post_prune_gamma / min_split_loss, #822)."""

import os

import numpy as np
import pytest

import falcata as flc

_REQUIRES_CUDA = pytest.mark.skipif(os.environ.get("TASK", "") != "cuda", reason="requires CUDA-enabled Falcata")


def _tree_leaf_counts(booster: flc.Booster):
    dump = booster.dump_model()
    return [t["num_leaves"] for t in dump["tree_info"]]


def _make_xor_dataset(n_per_quad: int = 250, n_noise: int = 6, seed: int = 42):
    """Balanced 2D XOR with small marginal root gain + extra noise features."""
    rng = np.random.default_rng(seed)
    n = 4 * n_per_quad
    X = np.empty((n, 2 + n_noise), dtype=np.float32)
    x0 = np.concatenate(
        [
            rng.uniform(-1.0, -0.2, n_per_quad),
            rng.uniform(-1.0, -0.2, n_per_quad),
            rng.uniform(0.2, 1.0, n_per_quad),
            rng.uniform(0.2, 1.0, n_per_quad),
        ]
    )
    x1 = np.concatenate(
        [
            rng.uniform(-1.0, -0.2, n_per_quad),
            rng.uniform(0.2, 1.0, n_per_quad),
            rng.uniform(-1.0, -0.2, n_per_quad),
            rng.uniform(0.2, 1.0, n_per_quad),
        ]
    )
    y = np.concatenate(
        [
            np.full(n_per_quad, -1.0),
            np.full(n_per_quad, 1.0),
            np.full(n_per_quad, 1.0),
            np.full(n_per_quad, -1.0),
        ]
    )
    # Deterministic tilt on x0 gives root split gain ~22.5 (> max noise gain ~10, < gamma=50),
    # while child splits on x1 unlock huge XOR gain (~500 each), and deeper noise splits have gain < 10.
    y = y + 0.15 * np.sign(x0) + rng.normal(0.0, 0.05, size=n)
    X[:, 0] = x0.astype(np.float32)
    X[:, 1] = x1.astype(np.float32)
    X[:, 2:] = rng.standard_normal((n, n_noise)).astype(np.float32)
    perm = rng.permutation(n)
    return X[perm], y[perm].astype(np.float32)


def _make_tabular(n: int = 2000, f: int = 16, seed: int = 123, with_cat: bool = False):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, f)).astype(np.float32)
    cats = []
    if with_cat:
        X[:, 0] = rng.integers(0, 6, size=n)
        X[:, 1] = rng.integers(0, 8, size=n)
        cats = [0, 1]
    signal = (
        1.2 * X[:, 0] - 0.8 * X[:, 1] + 0.6 * X[:, 2] * X[:, 3] + 0.4 * (X[:, 4] ** 2) - 0.3 * np.sin(X[:, 5] * 2.0)
    )
    y_reg = (signal + rng.normal(0.0, 0.5, size=n)).astype(np.float32)
    y_bin = (y_reg > np.median(y_reg)).astype(np.float32)
    y_mc = np.clip(np.floor((y_reg - y_reg.min()) / (y_reg.max() - y_reg.min() + 1e-6) * 4), 0, 3).astype(np.int32)
    return X, y_reg, y_bin, y_mc, cats


def _compute_metric(objective: str, y_true: np.ndarray, preds: np.ndarray) -> float:
    if objective == "regression":
        return float(np.mean((preds - y_true) ** 2))
    if objective == "regression_l1":
        return float(np.mean(np.abs(preds - y_true)))
    if objective == "binary":
        p = np.clip(preds, 1e-15, 1.0 - 1e-15)
        return float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))
    if objective == "multiclass":
        p = np.clip(preds[np.arange(len(y_true)), y_true.astype(int)], 1e-15, 1.0)
        return float(-np.mean(np.log(p)))
    raise ValueError(objective)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_REQUIRES_CUDA)])
def test_xor_interaction_oracle(device):
    """Pre-pruning misses XOR; post_prune_gamma recovers XOR and prunes noisy deep splits."""
    X, y = _make_xor_dataset()
    gamma = 50.0  # >> root gain (~22.5) and noise gains (< 10), << child XOR gains (~500 each)

    base = {
        "device_type": device,
        "objective": "regression",
        "max_depth": 5,
        "num_leaves": 31,
        "min_data_in_leaf": 10,
        "learning_rate": 1.0,
        "lambda_l2": 1.0,
        "boost_from_average": False,
        "deterministic": True,
        "seed": 7,
        "verbose": -1,
    }
    if device == "cuda":
        base["quant_mode"] = "none"

    dtr = flc.Dataset(X, label=y, free_raw_data=False)

    # 1. Unpruned grows noisy splits past the 4 XOR quadrants.
    bst_unpruned = flc.train(base, dtr, num_boost_round=1)
    assert _tree_leaf_counts(bst_unpruned)[0] > 4

    # 2. Pre-pruning with min_gain_to_split=gamma rejects the weak root split -> 1-leaf stump!
    bst_pre = flc.train({**base, "min_gain_to_split": gamma}, dtr, num_boost_round=1)
    assert _tree_leaf_counts(bst_pre) == [1]

    # 3. Post-pruning with post_prune_gamma=gamma keeps the root + 2 XOR children (= 4 leaves)
    #    and prunes every noisy depth-3+ split!
    bst_post = flc.train({**base, "post_prune_gamma": gamma}, dtr, num_boost_round=1)
    assert _tree_leaf_counts(bst_post) == [4]
    preds = bst_post.predict(X)
    rmse_post = float(np.sqrt(np.mean((preds - y) ** 2)))
    rmse_pre = float(np.sqrt(np.mean((bst_pre.predict(X) - y) ** 2)))
    assert rmse_post < 0.20
    assert rmse_pre > 0.9

    # 4. Alias min_split_loss produces bit-identical model.
    bst_alias = flc.train({**base, "min_split_loss": gamma}, dtr, num_boost_round=1)
    np.testing.assert_allclose(bst_alias.predict(X), preds, rtol=0.0, atol=0.0)
    assert _tree_leaf_counts(bst_alias) == [4]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_REQUIRES_CUDA)])
def test_collapse_to_root_and_serialization(device):
    """Huge post_prune_gamma collapses trees to 1 leaf cleanly on iter 0 and later iters."""
    X, y_reg, y_bin, _, _ = _make_tabular(n=1000, f=12, seed=17)
    base = {
        "device_type": device,
        "max_depth": 5,
        "num_leaves": 31,
        "learning_rate": 0.1,
        "deterministic": True,
        "seed": 3,
        "verbose": -1,
    }
    if device == "cuda":
        base["quant_mode"] = "none"

    for obj, y in [("regression", y_reg), ("binary", y_bin)]:
        dtr = flc.Dataset(X, label=y, free_raw_data=False)
        bst = flc.train({**base, "objective": obj, "post_prune_gamma": 1e12}, dtr, num_boost_round=5)
        assert bst.current_iteration() == 1
        assert _tree_leaf_counts(bst) == [1]
        preds = bst.predict(X)
        assert np.all(np.isfinite(preds))
        # Round-trip through model string & TreeSHAP contrib.
        rt = flc.Booster(model_str=bst.model_to_string())
        np.testing.assert_allclose(rt.predict(X), preds, rtol=1e-12, atol=1e-12)
        contrib = bst.predict(X[:32], pred_contrib=True)
        np.testing.assert_allclose(contrib.sum(axis=1), bst.predict(X[:32], raw_score=True), rtol=1e-10, atol=1e-10)


@_REQUIRES_CUDA
@pytest.mark.parametrize(
    "case",
    [
        "reg_depth",
        "reg_leaf_selective",
        "binary_narrow_seqeval",
        "multiclass",
        "l1_renew",
        "huber_renew",
        "linear_tree",
        "monotone_pathsmooth",
        "combined_pre_and_post",
    ],
)
def test_cpu_cuda_exact_parity(case):
    """CPU and CUDA produce identical post-pruned trees and predictions across modes."""
    X, y_reg, y_bin, y_mc, _ = _make_tabular(n=1500, f=12, seed=99, with_cat=False)
    X_tr, X_va = X[:1200], X[1200:]
    y_reg_tr, y_reg_va = y_reg[:1200], y_reg[1200:]
    y_bin_tr, y_bin_va = y_bin[:1200], y_bin[1200:]
    y_mc_tr, y_mc_va = y_mc[:1200], y_mc[1200:]

    common = {
        "learning_rate": 0.1,
        "lambda_l2": 1.0,
        "min_data_in_leaf": 15,
        "deterministic": True,
        "force_col_wise": True,
        "seed": 42,
        "verbose": -1,
    }
    rounds = 6
    if case == "reg_depth":
        common.update({"objective": "regression", "max_depth": 5, "num_leaves": 31, "post_prune_gamma": 25.0})
        y_tr, y_va = y_reg_tr, y_reg_va
    elif case == "reg_leaf_selective":
        common.update({"objective": "regression", "max_depth": -1, "num_leaves": 24, "post_prune_gamma": 25.0})
        y_tr, y_va = y_reg_tr, y_reg_va
    elif case == "binary_narrow_seqeval":
        common.update({"objective": "binary", "max_depth": 5, "num_leaves": 31, "post_prune_gamma": 4.0})
        y_tr, y_va = y_bin_tr, y_bin_va
    elif case == "multiclass":
        common.update(
            {"objective": "multiclass", "num_class": 4, "max_depth": 4, "num_leaves": 15, "post_prune_gamma": 2.0}
        )
        y_tr, y_va = y_mc_tr, y_mc_va
    elif case == "l1_renew":
        common.update({"objective": "regression_l1", "max_depth": 5, "num_leaves": 31, "post_prune_gamma": 15.0})
        y_tr, y_va = y_reg_tr, y_reg_va
    elif case == "huber_renew":
        common.update({"objective": "huber", "max_depth": 5, "num_leaves": 31, "post_prune_gamma": 10.0})
        y_tr, y_va = y_reg_tr, y_reg_va
    elif case == "linear_tree":
        common.update(
            {
                "objective": "regression",
                "linear_tree": True,
                "linear_lambda": 1.0,
                "max_depth": 4,
                "num_leaves": 15,
                "post_prune_gamma": 25.0,
            }
        )
        y_tr, y_va = y_reg_tr, y_reg_va
    elif case == "monotone_pathsmooth":
        common.update(
            {
                "objective": "regression",
                "max_depth": 5,
                "num_leaves": 31,
                "monotone_constraints": [1, -1] + [0] * 10,
                "path_smooth": 5.0,
                "post_prune_gamma": 20.0,
            }
        )
        y_tr, y_va = y_reg_tr, y_reg_va
    elif case == "combined_pre_and_post":
        common.update(
            {
                "objective": "regression",
                "max_depth": 5,
                "num_leaves": 31,
                "min_gain_to_split": 5.0,
                "post_prune_gamma": 30.0,
            }
        )
        y_tr, y_va = y_reg_tr, y_reg_va
    else:
        raise ValueError(case)

    ds_params = {"linear_tree": True} if case == "linear_tree" else {}
    dtr_cpu = flc.Dataset(X_tr, label=y_tr, params=ds_params, free_raw_data=False)
    dva_cpu = flc.Dataset(X_va, label=y_va, reference=dtr_cpu, params=ds_params, free_raw_data=False)
    dtr_gpu = flc.Dataset(X_tr, label=y_tr, params=ds_params, free_raw_data=False)
    dva_gpu = flc.Dataset(X_va, label=y_va, reference=dtr_gpu, params=ds_params, free_raw_data=False)

    evals_cpu, evals_gpu = {}, {}
    bst_cpu = flc.train(
        {**common, "device_type": "cpu"},
        dtr_cpu,
        num_boost_round=rounds,
        valid_sets=[dtr_cpu, dva_cpu],
        callbacks=[flc.record_evaluation(evals_cpu)],
    )
    bst_gpu = flc.train(
        {**common, "device_type": "cuda", "quant_mode": "none"},
        dtr_gpu,
        num_boost_round=rounds,
        valid_sets=[dtr_gpu, dva_gpu],
        callbacks=[flc.record_evaluation(evals_gpu)],
    )

    leaves_cpu = _tree_leaf_counts(bst_cpu)
    leaves_gpu = _tree_leaf_counts(bst_gpu)
    assert leaves_cpu == leaves_gpu, f"{case}: CPU leaves {leaves_cpu} != GPU leaves {leaves_gpu}"
    assert any(n_leaves < common["num_leaves"] for n_leaves in leaves_cpu), f"{case}: expected pruning ({leaves_cpu})"

    pred_cpu = bst_cpu.predict(X_va)
    pred_gpu = bst_gpu.predict(X_va)
    np.testing.assert_allclose(pred_gpu, pred_cpu, rtol=1e-5, atol=1e-5)

    # Verify in-loop GPU score tracking matches fresh predictions to machine precision.
    obj = common["objective"]
    if obj in ("regression", "regression_l1", "binary", "multiclass"):
        metric_name = next(iter(evals_gpu["training"].keys()))
        tracked = float(evals_gpu["training"][metric_name][-1])
        actual = _compute_metric(obj, y_tr, bst_gpu.predict(X_tr))
        np.testing.assert_allclose(tracked, actual, rtol=1e-10, atol=1e-10)

    rt_gpu = flc.Booster(model_str=bst_gpu.model_to_string())
    np.testing.assert_allclose(rt_gpu.predict(X_va), pred_gpu, rtol=1e-10, atol=1e-10)
    if case not in ("linear_tree", "multiclass"):
        contrib = rt_gpu.predict(X_va[:20], pred_contrib=True)
        np.testing.assert_allclose(contrib.sum(axis=1), rt_gpu.predict(X_va[:20], raw_score=True), rtol=1e-6, atol=1e-6)


@_REQUIRES_CUDA
@pytest.mark.parametrize("case", ["binary_wide", "categorical", "bagging"])
def test_cuda_score_consistency_wide_cat_bagging(case):
    """Wide (>32 feat), categorical, and bagged CUDA trees track train/valid/OOB scores exactly after post-pruning."""
    with_cat = case == "categorical"
    n_feat = 48 if case == "binary_wide" else 12
    X, y_reg, y_bin, _, cats = _make_tabular(n=1500, f=n_feat, seed=99, with_cat=with_cat)
    X_tr, X_va = X[:1200], X[1200:]
    y_tr = y_bin[:1200] if case == "binary_wide" else y_reg[:1200]
    y_va = y_bin[1200:] if case == "binary_wide" else y_reg[1200:]

    params = {
        "device_type": "cuda",
        "quant_mode": "none",
        "max_depth": 5,
        "num_leaves": 31,
        "learning_rate": 0.1,
        "lambda_l2": 1.0,
        "min_data_in_leaf": 15,
        "deterministic": True,
        "seed": 42,
        "verbose": -1,
    }
    if case == "binary_wide":
        params.update({"objective": "binary", "metric": "binary_logloss", "post_prune_gamma": 4.0})
    elif case == "categorical":
        params.update({"objective": "regression", "metric": "l2", "post_prune_gamma": 20.0})
    else:
        params.update(
            {
                "objective": "regression",
                "metric": "l2",
                "bagging_fraction": 0.7,
                "bagging_freq": 1,
                "post_prune_gamma": 20.0,
            }
        )

    dtr = flc.Dataset(X_tr, label=y_tr, categorical_feature=cats, free_raw_data=False)
    dva = flc.Dataset(X_va, label=y_va, reference=dtr, categorical_feature=cats, free_raw_data=False)
    evals = {}
    bst = flc.train(params, dtr, num_boost_round=8, valid_sets=[dtr, dva], callbacks=[flc.record_evaluation(evals)])

    leaves = _tree_leaf_counts(bst)
    assert any(n_leaves < 31 for n_leaves in leaves), f"{case}: expected post-pruning ({leaves})"

    # Both training (in-bag leaf_map + OOB tree traversal) and validation (oob_node_table) must be exact!
    mname = params["metric"]
    tracked_tr = float(evals["training"][mname][-1])
    tracked_va = float(evals["valid_1"][mname][-1])
    actual_tr = _compute_metric(params["objective"], y_tr, bst.predict(X_tr))
    actual_va = _compute_metric(params["objective"], y_va, bst.predict(X_va))
    np.testing.assert_allclose(tracked_tr, actual_tr, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(tracked_va, actual_va, rtol=1e-10, atol=1e-10)

    # Round-trip serialization + TreeSHAP.
    rt = flc.Booster(model_str=bst.model_to_string())
    np.testing.assert_allclose(rt.predict(X_va), bst.predict(X_va), rtol=1e-10, atol=1e-10)
    contrib = rt.predict(X_va[:20], pred_contrib=True)
    np.testing.assert_allclose(contrib.sum(axis=1), rt.predict(X_va[:20], raw_score=True), rtol=1e-6, atol=1e-6)


@_REQUIRES_CUDA
@pytest.mark.parametrize("quant_renew", [False, True])
@pytest.mark.parametrize("quant_mode", ["fixedpoint", "stochastic"])
def test_cuda_quantized_post_prune(quant_mode, quant_renew):
    """Quantized CUDA training (with and without quant_train_renew_leaf) tracks scores exactly after post-pruning."""
    X, y_reg, _, _, _ = _make_tabular(n=2000, f=16, seed=55)
    dtr = flc.Dataset(X[:1600], label=y_reg[:1600], free_raw_data=False)
    dva = flc.Dataset(X[1600:], label=y_reg[1600:], reference=dtr, free_raw_data=False)
    params = {
        "device_type": "cuda",
        "objective": "regression",
        "metric": "l2",
        "quant_mode": quant_mode,
        "quant_train_renew_leaf": quant_renew,
        "max_depth": 6,
        "num_leaves": 63,
        "learning_rate": 0.1,
        "lambda_l2": 1.0,
        "post_prune_gamma": 30.0,
        "seed": 42,
        "verbose": -1,
    }
    evals = {}
    bst = flc.train(params, dtr, num_boost_round=10, valid_sets=[dtr, dva], callbacks=[flc.record_evaluation(evals)])
    leaves = _tree_leaf_counts(bst)
    assert any(n_leaves < 63 for n_leaves in leaves)
    actual_train_mse = float(np.mean((bst.predict(X[:1600]) - y_reg[:1600]) ** 2))
    actual_valid_mse = float(np.mean((bst.predict(X[1600:]) - y_reg[1600:]) ** 2))
    np.testing.assert_allclose(float(evals["training"]["l2"][-1]), actual_train_mse, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(float(evals["valid_1"]["l2"][-1]), actual_valid_mse, rtol=1e-10, atol=1e-10)


def test_xgboost_parity():
    """Verify post_prune_gamma == xgboost_gamma (1:1) matches XGBoost's exact pruned tree structure."""
    xgb = pytest.importorskip("xgboost")
    rng = np.random.default_rng(77)
    n, f = 1000, 4
    # Discrete integer features ensure identical bin edges between XGBoost and Falcata.
    X = rng.integers(0, 10, size=(n, f)).astype(np.float32)
    y = (1.5 * X[:, 0] - 0.9 * X[:, 1] + 0.8 * (X[:, 2] > 4) * (X[:, 3] > 4) + rng.normal(0.0, 0.4, n)).astype(
        np.float32
    )

    for xgb_gamma in [100.0, 2100.0, 2200.0, 2800.0, 1e6]:
        dtrain_xgb = xgb.DMatrix(X, label=y)
        bst_xgb = xgb.train(
            {
                "objective": "reg:squarederror",
                "tree_method": "hist",
                "max_depth": 4,
                "max_bin": 255,
                "eta": 0.3,
                "lambda": 1.0,
                "min_child_weight": 0.0,
                "gamma": xgb_gamma,
                "base_score": 0.0,
                "nthread": 4,
            },
            dtrain_xgb,
            num_boost_round=3,
        )
        xgb_leaves = [sum(1 for line in dump.splitlines() if "leaf=" in line) for dump in bst_xgb.get_dump()]

        dtrain_flc = flc.Dataset(X, label=y, free_raw_data=False)
        bst_flc = flc.train(
            {
                "device_type": "cpu",
                "objective": "regression",
                "max_depth": 4,
                "num_leaves": 16,
                "max_bin": 255,
                "learning_rate": 0.3,
                "lambda_l2": 1.0,
                "min_data_in_leaf": 1,
                "min_sum_hessian_in_leaf": 0.0,
                "boost_from_average": False,
                "post_prune_gamma": xgb_gamma,
                "deterministic": True,
                "verbose": -1,
            },
            dtrain_flc,
            num_boost_round=3,
        )
        flc_leaves = _tree_leaf_counts(bst_flc)

        if xgb_gamma >= 1e5:
            assert flc_leaves == [1]
            assert xgb_leaves[0] == 1
        else:
            assert flc_leaves == xgb_leaves, f"gamma={xgb_gamma}: flc={flc_leaves} vs xgb={xgb_leaves}"
            np.testing.assert_allclose(bst_flc.predict(X), bst_xgb.predict(dtrain_xgb), rtol=1e-5, atol=1e-5)


def test_reset_parameter_and_validation_errors():
    """Negative post_prune_gamma fails; reset_parameter toggles post_prune_gamma dynamically."""
    X, y, _, _, _ = _make_tabular(n=600, f=8, seed=11)
    dtr = flc.Dataset(X, label=y, free_raw_data=False)
    with pytest.raises(flc.basic.FalcataError, match="post_prune_gamma"):
        flc.train({"objective": "regression", "post_prune_gamma": -1.0, "verbose": -1}, dtr, num_boost_round=1)
    # CUDA rejects intermediate/advanced on its own, so check the post-pruning guard on CPU
    dtr_cpu = flc.Dataset(X, label=y, params={"device_type": "cpu"}, free_raw_data=False)
    for method in ("intermediate", "advanced"):
        with pytest.raises(flc.basic.FalcataError, match="post_prune_gamma"):
            flc.train(
                {
                    "objective": "regression",
                    "post_prune_gamma": 1.0,
                    "monotone_constraints": [1] + [0] * 7,
                    "monotone_constraints_method": method,
                    "device_type": "cpu",
                    "verbose": -1,
                },
                dtr_cpu,
                num_boost_round=1,
            )

    bst = flc.train(
        {"objective": "regression", "max_depth": 5, "num_leaves": 31, "post_prune_gamma": 0.0, "verbose": -1},
        dtr,
        num_boost_round=2,
        keep_training_booster=True,
    )
    leaves_before = _tree_leaf_counts(bst)
    bst.reset_parameter({"post_prune_gamma": 50.0})
    bst.update()
    bst.update()
    leaves_after = _tree_leaf_counts(bst)
    assert len(leaves_after) == 4
    assert leaves_after[2] < leaves_before[0]
    assert leaves_after[3] < leaves_before[1]
