# coding: utf-8
"""Parity tests for Feature 13: RF TreeSHAP, 1D/2D Partial Dependence, and gbm_step (CPU & CUDA)."""

from __future__ import annotations

import os

import numpy as np
import pytest
import scipy.sparse as sp
from sklearn.datasets import make_classification, make_regression

import falcata as flc

RUN_CUDA = os.environ.get("TASK") == "cuda"
DEVICES = ["cpu", "cuda"] if RUN_CUDA else ["cpu"]


def _manual_brute_pdp(booster, X, feat_indices, grid_mat, *, raw_score=True, sample_weight=None):
    """Reference brute-force PDP computed via explicit copies and Booster.predict."""
    X_work = np.array(X, dtype=np.float64, copy=True)
    n_grid = grid_mat.shape[0]
    w = (
        np.ones(X_work.shape[0], dtype=np.float64)
        if sample_weight is None
        else np.asarray(sample_weight, dtype=np.float64)
    )
    w = w / np.sum(w)
    outs = []
    for g in range(n_grid):
        Xc = X_work.copy()
        for t, fi in enumerate(feat_indices):
            Xc[:, fi] = grid_mat[g, t]
        preds = booster.predict(Xc, raw_score=raw_score, device="cpu")
        if preds.ndim == 1:
            preds = preds[:, None]
        outs.append(w @ preds)
    return np.asarray(outs, dtype=np.float64).T  # [n_outputs, n_grid]


def _manual_recursion_pdp_single_tree(tree_node, feat_map):
    """Exact reference Friedman (2001) recursion on a dumped LightGBM/Falcata tree dict."""
    if "leaf_value" in tree_node:
        return float(tree_node["leaf_value"])
    f = int(tree_node["split_feature"])
    if f in feat_map:
        v = feat_map[f]
        if tree_node.get("decision_type") == "==":
            cats = {int(x) for x in str(tree_node["threshold"]).split("||")}
            go_left = (not np.isnan(v)) and (int(v) in cats)
        else:
            missing_type = tree_node.get("missing_type", "None")
            is_missing = (missing_type == "NaN" and np.isnan(v)) or (missing_type == "Zero" and abs(v) <= 1e-35)
            if is_missing:
                go_left = bool(tree_node.get("default_left", True))
            else:
                v_cmp = 0.0 if (np.isnan(v) and missing_type != "NaN") else v
                go_left = v_cmp <= float(tree_node["threshold"])
        branch = tree_node["left_child"] if go_left else tree_node["right_child"]
        return _manual_recursion_pdp_single_tree(branch, feat_map)
    ic = float(tree_node["internal_count"])
    left_c = tree_node["left_child"]
    right_c = tree_node["right_child"]
    lc = float(left_c.get("internal_count", left_c.get("leaf_count", 0)))
    rc = float(right_c.get("internal_count", right_c.get("leaf_count", 0)))
    lf = lc / ic if ic > 0 else 0.0
    rf = rc / ic if ic > 0 else 0.0
    return lf * _manual_recursion_pdp_single_tree(left_c, feat_map) + rf * _manual_recursion_pdp_single_tree(
        right_c, feat_map
    )


# ---------------------------------------------------------------------------
# 1. Random Forest TreeSHAP & SHAP Interaction Parity (CPU & CUDA)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("objective", ["regression", "binary", "multiclass"])
@pytest.mark.parametrize("device", DEVICES)
def test_rf_treeshap_and_interactions_sum_to_raw_score(objective, device):
    if objective == "regression":
        X, y = make_regression(n_samples=300, n_features=10, n_informative=6, noise=2.0, random_state=42)
    elif objective == "binary":
        X, y = make_classification(n_samples=300, n_features=10, n_informative=6, random_state=42)
    else:
        X, y = make_classification(
            n_samples=360, n_features=10, n_informative=6, n_classes=3, n_clusters_per_class=1, random_state=42
        )
    X = X.astype(np.float32)
    params = {
        "boosting_type": "rf",
        "objective": objective,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "feature_fraction": 0.8,
        "num_leaves": 15,
        "max_depth": 4,
        "verbosity": -1,
        "seed": 42,
        "device_type": "cpu",
    }
    if objective == "multiclass":
        params["num_class"] = 3
    n_trees = 15
    bst = flc.train(params, flc.Dataset(X[:240], label=y[:240]), num_boost_round=n_trees)
    X_te = X[240:265]

    # contributions add up to raw_score, which for a random forest is the sum over its trees
    expected_margin = bst.predict(X_te, raw_score=True, device=device)
    shap_vals = bst.predict(X_te, pred_contrib=True, device=device)
    inter_vals = bst.predict(X_te[:10], pred_interactions=True, device=device)

    if objective == "multiclass":
        # Shape: [N, C * (F + 1)] for pred_contrib, [N, C, F+1, F+1] for pred_interactions
        f1 = X.shape[1] + 1
        shap_3d = shap_vals.reshape(X_te.shape[0], 3, f1)
        np.testing.assert_allclose(shap_3d.sum(axis=2), expected_margin, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(inter_vals.sum(axis=3), shap_3d[:10], rtol=1e-11, atol=1e-11)
    else:
        np.testing.assert_allclose(shap_vals.sum(axis=1), expected_margin, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(inter_vals.sum(axis=2), shap_vals[:10], rtol=1e-11, atol=1e-11)
        if objective == "regression":
            pred_normal = bst.predict(X_te, device=device)
            np.testing.assert_allclose(shap_vals.sum(axis=1) / n_trees, pred_normal, rtol=1e-11, atol=1e-11)

    # Sparse CSR pred_contrib on CPU must match too (returned in float32)
    if device == "cpu":
        shap_csr = bst.predict(sp.csr_matrix(X_te), pred_contrib=True, device="cpu")
        if isinstance(shap_csr, list):
            shap_csr_dense = np.hstack([m.toarray() for m in shap_csr])
        elif sp.issparse(shap_csr):
            shap_csr_dense = shap_csr.toarray()
        else:
            shap_csr_dense = np.asarray(shap_csr)
        np.testing.assert_allclose(shap_csr_dense, shap_vals, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not RUN_CUDA, reason="Requires TASK=cuda")
def test_rf_treeshap_cpu_cuda_bit_identical():
    X, y = make_regression(n_samples=300, n_features=12, n_informative=6, noise=1.5, random_state=7)
    X = X.astype(np.float32)
    bst = flc.train(
        {
            "boosting_type": "rf",
            "objective": "regression",
            "bagging_fraction": 0.75,
            "bagging_freq": 1,
            "feature_fraction": 0.8,
            "num_leaves": 15,
            "max_depth": 4,
            "verbosity": -1,
            "seed": 7,
        },
        flc.Dataset(X[:220], label=y[:220]),
        num_boost_round=25,
    )
    X_te = X[220:250]
    sc = bst.predict(X_te, pred_contrib=True, device="cpu")
    sg = bst.predict(X_te, pred_contrib=True, device="cuda")
    np.testing.assert_array_equal(sc, sg)

    ic = bst.predict(X_te[:12], pred_interactions=True, device="cpu")
    ig = bst.predict(X_te[:12], pred_interactions=True, device="cuda")
    np.testing.assert_array_equal(ic, ig)


# ---------------------------------------------------------------------------
# 2. Partial Dependence 1D & 2D (Recursion & Brute, CPU & CUDA)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("device", DEVICES)
def test_pdp_recursion_1d_and_2d_exact_reference(device):
    rng = np.random.default_rng(42)
    X = rng.standard_normal((400, 8)).astype(np.float64)
    # Add some NaNs to exercise missing-value routing in recursion
    X[rng.random(X.shape) < 0.05] = np.nan
    y = 2.0 * np.nan_to_num(X[:, 0]) - 1.5 * np.nan_to_num(X[:, 1]) ** 2 + 0.8 * np.nan_to_num(X[:, 0] * X[:, 1])

    bst = flc.train(
        {
            "objective": "regression",
            "num_leaves": 15,
            "max_depth": 4,
            "learning_rate": 0.1,
            "verbosity": -1,
            "seed": 42,
        },
        flc.Dataset(X, label=y),
        num_boost_round=25,
    )
    dump = bst.dump_model()["tree_info"]

    # 1D recursion PDP (including NaN grid point!)
    grid_0 = np.array([-1.5, -0.5, 0.0, 0.5, 1.5, np.nan])
    res_1d = bst.partial_dependence(0, grid_values=[grid_0], method="recursion", device=device)
    assert res_1d["average"].shape == (1, len(grid_0))
    ref_1d = np.array(
        [sum(_manual_recursion_pdp_single_tree(t["tree_structure"], {0: float(v)}) for t in dump) for v in grid_0]
    )
    np.testing.assert_allclose(res_1d["average"][0], ref_1d, rtol=1e-12, atol=1e-12)

    # 2D recursion PDP
    g0 = np.linspace(-1.5, 1.5, 5)
    g1 = np.linspace(-1.0, 1.0, 4)
    res_2d = flc.partial_dependence(bst, [0, 1], grid_values=[g0, g1], method="recursion", device=device)
    assert res_2d["average"].shape == (1, 5, 4)
    ref_2d = np.zeros((5, 4), dtype=np.float64)
    for i, v0 in enumerate(g0):
        for j, v1 in enumerate(g1):
            ref_2d[i, j] = sum(
                _manual_recursion_pdp_single_tree(t["tree_structure"], {0: float(v0), 1: float(v1)}) for t in dump
            )
    np.testing.assert_allclose(res_2d["average"][0], ref_2d, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("objective", ["regression", "binary", "multiclass", "poisson"])
@pytest.mark.parametrize("raw_score", [True, False])
@pytest.mark.parametrize("device", DEVICES)
def test_pdp_brute_matches_explicit_predict_all_objectives(objective, raw_score, device):
    rng = np.random.default_rng(17)
    n, p = 350, 8
    X = rng.standard_normal((n, p)).astype(np.float32)
    if objective == "regression":
        y = (2.0 * X[:, 0] - 1.2 * X[:, 1] + rng.normal(0, 0.4, n)).astype(np.float32)
    elif objective == "binary":
        y = ((X[:, 0] - 0.8 * X[:, 1] + rng.normal(0, 0.5, n)) > 0).astype(np.float32)
    elif objective == "multiclass":
        logits = np.column_stack([X[:, 0], X[:, 1], -X[:, 0] - X[:, 1]])
        y = np.argmax(logits + rng.normal(0, 0.3, logits.shape), axis=1).astype(np.float32)
    else:
        y = rng.poisson(np.exp(0.3 + 0.5 * X[:, 0] - 0.4 * X[:, 1])).astype(np.float32)

    params = {
        "objective": objective,
        "num_leaves": 15,
        "max_depth": 4,
        "learning_rate": 0.1,
        "verbosity": -1,
        "seed": 17,
    }
    if objective == "multiclass":
        params["num_class"] = 3
    bst = flc.train(params, flc.Dataset(X, label=y), num_boost_round=20)
    w = rng.uniform(0.5, 2.5, size=n)

    # 1D brute PDP with sample weights
    g0 = np.linspace(-1.5, 1.5, 7)
    res = bst.partial_dependence(
        0, X, grid_values=[g0], method="brute", raw_score=raw_score, sample_weight=w, device=device
    )
    ref = _manual_brute_pdp(bst, X, [0], g0[:, None], raw_score=raw_score, sample_weight=w)
    np.testing.assert_allclose(res["average"], ref, rtol=1e-10, atol=1e-10)

    # 2D brute PDP (column-major input X to exercise F-contiguous path too)
    g1 = np.linspace(-1.0, 1.0, 4)
    Xf = np.asfortranarray(X)
    res2 = flc.partial_dependence(
        bst, (0, 1), Xf, grid_values=[g0[:4], g1], method="brute", raw_score=raw_score, device=device
    )
    grid_2d = np.array([(a, b) for a in g0[:4] for b in g1], dtype=np.float64)
    ref2 = _manual_brute_pdp(bst, X, [0, 1], grid_2d, raw_score=raw_score).reshape(-1, 4, 4)
    np.testing.assert_allclose(res2["average"], ref2, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("device", DEVICES)
def test_pdp_rf_categorical_and_sklearn_estimator(device):
    rng = np.random.default_rng(99)
    n = 300
    X_num = rng.standard_normal((n, 4))
    X_cat = rng.integers(0, 5, size=(n, 1)).astype(np.float64)
    X = np.hstack([X_num, X_cat])
    y = 1.5 * X[:, 0] + np.where(X_cat[:, 0] >= 3, 2.0, -1.0) + rng.normal(0, 0.3, n)

    est = flc.FalcataRegressor(
        boosting_type="rf",
        n_estimators=20,
        bagging_fraction=0.8,
        bagging_freq=1,
        feature_fraction=0.8,
        num_leaves=15,
        verbosity=-1,
        random_state=99,
    )
    est.fit(X, y, categorical_feature=[4])
    # Recursion on RF + categorical feature must average across trees
    res_rec = est.partial_dependence(4, grid_values=[[0.0, 1.0, 2.0, 3.0, 4.0]], method="recursion", device=device)
    dump = est.booster_.dump_model()["tree_info"]
    ref_rec = np.array(
        [
            sum(_manual_recursion_pdp_single_tree(t["tree_structure"], {4: float(v)}) for t in dump) / 20.0
            for v in [0.0, 1.0, 2.0, 3.0, 4.0]
        ]
    )
    np.testing.assert_allclose(res_rec["average"][0], ref_rec, rtol=1e-12, atol=1e-12)

    # Brute response-space PDP on RF must also average across trees
    res_brute = est.partial_dependence(
        4, X, grid_values=[[0.0, 3.0, 4.0]], method="brute", raw_score=False, device=device
    )
    ref_brute = _manual_brute_pdp(est.booster_, X, [4], np.array([[0.0], [3.0], [4.0]]), raw_score=False)
    np.testing.assert_allclose(res_brute["average"], ref_brute, rtol=1e-10, atol=1e-10)


@pytest.mark.skipif(not RUN_CUDA, reason="Requires TASK=cuda")
def test_pdp_cpu_cuda_parity_and_vector_leaf():
    rng = np.random.default_rng(31)
    X = rng.standard_normal((500, 10)).astype(np.float32)
    Y = np.column_stack([2.0 * X[:, 0] - X[:, 1], -1.5 * X[:, 0] + 0.7 * X[:, 2], X[:, 1] * X[:, 2]]).astype(np.float32)

    bst = flc.train(
        {
            "objective": "multi_regression",
            "num_class": 3,
            "tree_mode": "vector_leaf",
            "num_leaves": 15,
            "learning_rate": 0.1,
            "verbosity": -1,
            "seed": 31,
        },
        flc.Dataset(X, label=Y),
        num_boost_round=25,
    )
    g0 = np.linspace(-1.5, 1.5, 8)
    rec_cpu = bst.partial_dependence(0, grid_values=[g0], method="recursion", device="cpu")
    rec_gpu = bst.partial_dependence(0, grid_values=[g0], method="recursion", device="cuda")
    assert rec_cpu["average"].shape == (3, 8)
    np.testing.assert_allclose(rec_gpu["average"], rec_cpu["average"], rtol=1e-12, atol=1e-12)

    br_cpu = bst.partial_dependence(
        [0, 1], X, grid_values=[g0[:4], g0[:3]], method="brute", raw_score=True, device="cpu"
    )
    br_gpu = bst.partial_dependence(
        [0, 1], X, grid_values=[g0[:4], g0[:3]], method="brute", raw_score=True, device="cuda"
    )
    assert br_cpu["average"].shape == (3, 4, 3)
    np.testing.assert_allclose(br_gpu["average"], br_cpu["average"], rtol=1e-11, atol=1e-11)


# ---------------------------------------------------------------------------
# 3. gbm_step (Elith et al. 2008 / dismo::gbm.step workflow, CPU & CUDA)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("objective", ["binary", "regression", "poisson"])
@pytest.mark.parametrize("device", DEVICES)
def test_gbm_step_selects_trees_and_refits(objective, device):
    rng = np.random.default_rng(42)
    n, p = 400, 10
    X = rng.standard_normal((n, p)).astype(np.float32)
    if objective == "binary":
        prob = 1.0 / (1.0 + np.exp(-(1.2 * X[:, 0] - 1.0 * X[:, 1] + 0.6 * X[:, 2])))
        y = rng.binomial(1, prob).astype(np.float32)
    elif objective == "regression":
        y = (2.0 * X[:, 0] - 1.5 * X[:, 1] + rng.normal(0, 0.8, n)).astype(np.float32)
    else:
        y = rng.poisson(np.exp(0.4 + 0.5 * X[:, 0] - 0.4 * X[:, 1])).astype(np.float32)

    res = flc.gbm_step(
        X,
        y,
        params={"objective": objective, "learning_rate": 0.05, "max_depth": 3},
        n_folds=5,
        init_trees=20,
        step_size=20,
        max_trees=300,
        seed=42,
        device_type=device,
    )
    assert isinstance(res, flc.GbmStepResult)
    assert 20 <= res.best_iteration <= 300
    assert 20 <= res.one_se_iteration <= res.best_iteration
    assert res.booster.num_trees() == res.best_iteration
    assert res.cv_trees.shape == res.cv_mean.shape == res.cv_se.shape
    assert np.isfinite(res.best_cv_score)
    assert np.isfinite(res.best_cv_se)
    # Full refitted booster produces sensible predictions and works seamlessly with partial_dependence
    preds = res.booster.predict(X)
    assert preds.shape == (n,)
    assert np.all(np.isfinite(preds))
    pdp = res.booster.partial_dependence(0, X, grid_resolution=15, method="brute", raw_score=False, device=device)
    assert pdp["average"].shape == (1, 15)


@pytest.mark.parametrize(
    ("metric", "higher_better"),
    [("auc", True), ("average_precision", True), ("binary_logloss", False), ("binary_error", False)],
)
@pytest.mark.parametrize("device", DEVICES)
def test_gbm_step_follows_the_direction_of_the_metric(metric, higher_better, device):
    curves_with_a_choice = 0
    for seed in range(6):
        rng = np.random.default_rng(seed)
        X = rng.standard_normal((int(rng.integers(200, 500)), 5))
        y = (X[:, 0] + rng.standard_normal(len(X)) > 0).astype(np.float64)
        res = flc.gbm_step(
            X,
            y,
            params={"metric": metric, "learning_rate": 0.05, "max_depth": int(rng.integers(2, 5))},
            n_folds=int(rng.integers(3, 6)),
            init_trees=5,
            step_size=int(rng.integers(5, 15)),
            max_trees=150,
            seed=seed,
            device_type=device,
        )
        assert res.metric_name == f"valid {metric}"
        best = res.cv_mean.argmax() if higher_better else res.cv_mean.argmin()
        assert res.best_iteration == res.cv_trees[best] == res.booster.num_trees()
        assert res.best_cv_score == res.cv_mean[best]
        assert res.best_cv_se == res.cv_se[best]
        distance = np.abs(res.cv_mean - res.best_cv_score)
        assert res.one_se_iteration == res.cv_trees[distance <= res.best_cv_se + 1e-12].min()
        curves_with_a_choice += np.ptp(res.cv_mean) > 0
    assert curves_with_a_choice >= 3
