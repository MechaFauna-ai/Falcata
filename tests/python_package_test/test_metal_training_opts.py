# coding: utf-8
"""Tests for Metal Wave 1B training optimizations:
1. Selective Leaf-Wise Device-Tree (max_depth=-1 and leaf-limited 2^max_depth > num_leaves + 1)
2. GPU Monotone Constraints (basic, intermediate, advanced, monotone_penalty)
3. GPU extra_trees=true (numerical & categorical, deterministic hash thresholds)
"""

import hashlib
from typing import Dict, List, Optional, Tuple

import numpy as np
import pytest

import falcata as lgb
from falcata.basic import _has_metal_predictor

pytestmark = pytest.mark.skipif(
    not _has_metal_predictor(),
    reason="Requires Apple Silicon Metal backend",
)


def _tree_md5(bst: lgb.Booster) -> str:
    model_str = bst.model_to_string()
    return hashlib.md5(model_str.split("\nparameters:", maxsplit=1)[0].encode("utf-8")).hexdigest()


def _max_tree_depth(node: dict, depth: int = 0) -> int:
    if "left_child" not in node:
        return depth
    return max(_max_tree_depth(node["left_child"], depth + 1), _max_tree_depth(node["right_child"], depth + 1))


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = y_true == 1
    n_pos = int(pos.sum())
    n_neg = len(y_true) - n_pos
    order = np.argsort(y_score, kind="mergesort")
    s = y_score[order]
    starts = np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1]
    ends = np.r_[starts[1:], len(s)]
    ranks = np.empty(len(s), dtype=np.float64)
    ranks[order] = np.repeat((starts + ends - 1) * 0.5, ends - starts)
    return float((ranks[pos].sum() - n_pos * (n_pos - 1) * 0.5) / (n_pos * n_neg))


def _make_dataset(
    n: int = 5000,
    m: int = 20,
    objective: str = "regression",
    monotone_constraints: Optional[List[int]] = None,
    cat_cols: Optional[List[int]] = None,
    cat_cards: Optional[List[int]] = None,
    nan_frac: float = 0.0,
    zero_frac: float = 0.0,
    seed: int = 123,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, m)).astype(np.float64)
    cat_cols = list(cat_cols or [])
    cat_cards = list(cat_cards or [12] * len(cat_cols))
    cat_set = set(cat_cols)

    if zero_frac > 0.0:
        for j in range(m):
            if j not in cat_set:
                X[rng.random(n) < zero_frac, j] = 0.0

    w = rng.standard_normal(m)
    if monotone_constraints is not None:
        for j, mc in enumerate(monotone_constraints):
            if mc > 0:
                w[j] = abs(w[j]) + 0.6
            elif mc < 0:
                w[j] = -(abs(w[j]) + 0.6)

    sig = np.zeros(n, dtype=np.float64)
    for j in range(m):
        if j not in cat_set:
            sig += w[j] * X[:, j]
    if m >= 3 and 0 not in cat_set and 1 not in cat_set and 2 not in cat_set:
        if monotone_constraints is None:
            sig += 0.5 * np.sin(X[:, 0] * 1.4) * np.maximum(X[:, 1], 0.0)
            sig += 0.35 * np.where(X[:, 2] > 0.0, X[:, 0] ** 2, -np.abs(X[:, 1]))
        else:
            # Keep nonlinear interaction aligned with monotone sign when unconstrained
            for j in range(m):
                if j not in cat_set and monotone_constraints[j] > 0:
                    sig += 0.25 * np.tanh(X[:, j] * 1.5)
                elif j not in cat_set and monotone_constraints[j] < 0:
                    sig -= 0.25 * np.tanh(X[:, j] * 1.5)

    for j, card in zip(cat_cols, cat_cards, strict=True):
        codes = rng.integers(0, card, size=n)
        eff = rng.standard_normal(card) * 0.5
        sig += eff[codes]
        X[:, j] = codes.astype(np.float64)

    if objective == "regression":
        y = sig + 0.3 * np.std(sig) * rng.standard_normal(n)
    elif objective == "binary":
        logits = 2.0 * (sig - np.median(sig)) / max(float(np.std(sig)), 1e-6)
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
        y = (rng.random(n) < probs).astype(np.float64)
    else:
        raise ValueError(objective)

    if nan_frac > 0.0:
        mask = rng.random(X.shape) < nan_frac
        for j in cat_cols:
            mask[:, j] = False
        X[mask] = np.nan

    k = int(n * 0.8)
    return (
        np.ascontiguousarray(X[:k], dtype=np.float32),
        np.ascontiguousarray(y[:k], dtype=np.float32),
        np.ascontiguousarray(X[k:], dtype=np.float32),
        np.ascontiguousarray(y[k:], dtype=np.float32),
    )


def _train(
    X: np.ndarray,
    y: np.ndarray,
    device: str,
    params: Dict,
    rounds: int = 20,
    cat_cols: Optional[List[int]] = None,
) -> lgb.Booster:
    full_params = {
        "max_bin": 255,
        "device_type": device,
        "num_threads": 4,
        "learning_rate": 0.1,
        "seed": 42,
        "verbose": -1,
        "metric": "None",
        **params,
    }
    ds_params = {"device_type": device, "max_bin": 255}
    if "zero_as_missing" in full_params:
        ds_params["zero_as_missing"] = full_params["zero_as_missing"]
    ds = lgb.Dataset(
        X,
        label=y,
        categorical_feature=cat_cols if cat_cols else "auto",
        params=ds_params,
        free_raw_data=False,
    ).construct()
    return lgb.train(full_params, ds, num_boost_round=rounds)


def _assert_monotone_invariant(
    bst: lgb.Booster,
    X_base: np.ndarray,
    monotone_constraints: List[int],
    n_anchors: int = 20,
    n_grid: int = 25,
    tol: float = 1e-5,
) -> None:
    """Assert strict monotonicity on dense 1D sweeps for every constrained feature."""
    anchors = X_base[:n_anchors].copy()
    grid = np.linspace(-3.5, 3.5, n_grid, dtype=np.float32)
    for feat_idx, direction in enumerate(monotone_constraints):
        if direction == 0:
            continue
        batch = np.repeat(anchors, n_grid, axis=0)
        batch[:, feat_idx] = np.tile(grid, n_anchors)
        preds = bst.predict(batch).reshape(n_anchors, n_grid)
        assert np.all(np.isfinite(preds)), f"Non-finite predictions on monotone sweep for feature {feat_idx}"
        diffs = np.diff(preds, axis=1)
        if direction > 0:
            min_diff = float(np.min(diffs))
            assert min_diff >= -tol, f"Feature {feat_idx} (+1) violated monotonicity: min_diff={min_diff}"
        else:
            max_diff = float(np.max(diffs))
            assert max_diff <= tol, f"Feature {feat_idx} (-1) violated monotonicity: max_diff={max_diff}"


@pytest.mark.parametrize(
    ("max_depth", "num_leaves", "n_rows", "m_cols"),
    [
        (-1, 31, 4000, 10),  # small N (<=8192 single-TG) + low feat (<16 tiled path)
        (-1, 63, 12000, 24),  # large N (>8192 multi-TG) + high feat (>=16 fused path)
        (-1, 127, 12000, 20),
        (10, 63, 12000, 20),  # leaf-limited depth-bounded (2^10 > 64 -> selective device tree)
    ],
)
def test_metal_selective_leafwise_parity_and_bounds(max_depth: int, num_leaves: int, n_rows: int, m_cols: int):
    X_tr, y_tr, X_te, y_te = _make_dataset(n=n_rows, m=m_cols, objective="binary", nan_frac=0.04, seed=101)
    params = {
        "objective": "binary",
        "max_depth": max_depth,
        "num_leaves": num_leaves,
        "min_data_in_leaf": 20,
    }
    bst_cpu = _train(X_tr, y_tr, "cpu", params, rounds=20)
    bst_m1 = _train(X_tr, y_tr, "metal", params, rounds=20)
    bst_m2 = _train(X_tr, y_tr, "metal", params, rounds=20)

    assert _tree_md5(bst_m1) == _tree_md5(bst_m2), "Selective leaf-wise Metal must be MD5-deterministic"

    dump = bst_m1.dump_model()
    max_observed_depth = max(_max_tree_depth(t["tree_structure"]) for t in dump["tree_info"])
    max_observed_leaves = max(t["num_leaves"] for t in dump["tree_info"])
    assert max_observed_leaves <= num_leaves
    if max_depth > 0:
        assert max_observed_depth <= max_depth
    else:
        assert max_observed_depth > 5, f"Expected unbounded leaf-wise tree depth > 5, got {max_observed_depth}"

    auc_cpu = _roc_auc(y_te, bst_cpu.predict(X_te))
    auc_metal = _roc_auc(y_te, bst_m1.predict(X_te))
    assert abs(auc_metal - auc_cpu) < 0.015, f"AUC mismatch: cpu={auc_cpu:.5f}, metal={auc_metal:.5f}"


def test_metal_selective_leafwise_regularization_categoricals_and_early_stop():
    X_tr, y_tr, X_te, y_te = _make_dataset(
        n=10000,
        m=20,
        objective="regression",
        cat_cols=[0, 5, 11],
        cat_cards=[4, 18, 40],
        nan_frac=0.05,
        seed=202,
    )
    params = {
        "objective": "regression",
        "max_depth": -1,
        "num_leaves": 63,
        "lambda_l1": 1.0,
        "lambda_l2": 2.5,
        "path_smooth": 1.5,
        "max_delta_step": 1.0,
        "min_data_in_leaf": 30,
        "min_gain_to_split": 0.05,
        "feature_fraction": 0.75,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
    }
    bst_cpu = _train(X_tr, y_tr, "cpu", params, rounds=20, cat_cols=[0, 5, 11])
    bst_m1 = _train(X_tr, y_tr, "metal", params, rounds=20, cat_cols=[0, 5, 11])
    bst_m2 = _train(X_tr, y_tr, "metal", params, rounds=20, cat_cols=[0, 5, 11])

    assert _tree_md5(bst_m1) == _tree_md5(bst_m2)
    rmse_cpu = float(np.sqrt(np.mean((bst_cpu.predict(X_te) - y_te) ** 2)))
    rmse_metal = float(np.sqrt(np.mean((bst_m1.predict(X_te) - y_te) ** 2)))
    assert abs(rmse_metal - rmse_cpu) / max(rmse_cpu, 1e-6) < 0.03

    # High min_gain_to_split triggers early-stop inside single-CB selective loop
    params_es = {**params, "min_gain_to_split": 1e6}
    bst_es = _train(X_tr, y_tr, "metal", params_es, rounds=3, cat_cols=[0, 5, 11])
    for t in bst_es.dump_model()["tree_info"]:
        assert t["num_leaves"] == 1


@pytest.mark.parametrize("objective", ["regression", "binary"])
@pytest.mark.parametrize("max_depth", [-1, 6, 10])
def test_metal_monotone_constraints_basic_and_invariants(objective: str, max_depth: int):
    m = 18
    mc = [1] * 6 + [-1] * 6 + [0] * 6
    X_tr, y_tr, X_te, y_te = _make_dataset(
        n=6000,
        m=m,
        objective=objective,
        monotone_constraints=mc,
        cat_cols=[16, 17],
        cat_cards=[4, 16],
        nan_frac=0.03,
        seed=303,
    )
    params = {
        "objective": objective,
        "max_depth": max_depth,
        "num_leaves": 63,
        "monotone_constraints": mc,
        "monotone_constraints_method": "basic",
        "lambda_l1": 0.5,
        "lambda_l2": 1.0,
        "path_smooth": 0.5,
    }
    bst_cpu = _train(X_tr, y_tr, "cpu", params, rounds=20, cat_cols=[16, 17])
    bst_m1 = _train(X_tr, y_tr, "metal", params, rounds=20, cat_cols=[16, 17])
    bst_m2 = _train(X_tr, y_tr, "metal", params, rounds=20, cat_cols=[16, 17])

    assert _tree_md5(bst_m1) == _tree_md5(bst_m2), f"Monotone ({objective}, d={max_depth}) not deterministic"
    _assert_monotone_invariant(bst_m1, X_te, mc)

    if objective == "regression":
        rmse_cpu = float(np.sqrt(np.mean((bst_cpu.predict(X_te) - y_te) ** 2)))
        rmse_metal = float(np.sqrt(np.mean((bst_m1.predict(X_te) - y_te) ** 2)))
        assert abs(rmse_metal - rmse_cpu) / max(rmse_cpu, 1e-6) < 0.035, (
            f"Monotone ({objective}, d={max_depth}) RMSE mismatch: cpu={rmse_cpu:.5f}, metal={rmse_metal:.5f}"
        )
    else:
        auc_cpu = _roc_auc(y_te, bst_cpu.predict(X_te))
        auc_metal = _roc_auc(y_te, bst_m1.predict(X_te))
        assert abs(auc_metal - auc_cpu) < 0.015, (
            f"Monotone ({objective}, d={max_depth}) AUC mismatch: cpu={auc_cpu:.5f}, metal={auc_metal:.5f}"
        )


def test_metal_monotone_with_bynode_and_quant_renew_leaf():
    m = 16
    mc = [1, -1, 1, -1, 0, 0, 1, -1] + [0] * 8
    X_tr, y_tr, X_te, y_te = _make_dataset(n=5000, m=m, objective="binary", monotone_constraints=mc, seed=404)

    # Hybrid path with feature_fraction_bynode < 1.0 + basic MC (exercises GPU split + leaves_need_update fix!)
    params_bynode = {
        "objective": "binary",
        "max_depth": -1,
        "num_leaves": 31,
        "monotone_constraints": mc,
        "monotone_constraints_method": "basic",
        "feature_fraction_bynode": 0.7,
    }
    bst_b1 = _train(X_tr, y_tr, "metal", params_bynode, rounds=15)
    bst_b2 = _train(X_tr, y_tr, "metal", params_bynode, rounds=15)
    assert _tree_md5(bst_b1) == _tree_md5(bst_b2)
    _assert_monotone_invariant(bst_b1, X_te, mc)

    # Device-tree basic MC + fixedpoint quantization + quant_train_renew_leaf=True
    params_q = {
        "objective": "binary",
        "max_depth": -1,
        "num_leaves": 31,
        "monotone_constraints": mc,
        "monotone_constraints_method": "basic",
        "use_quantized_grad": True,
        "quant_mode": "fixedpoint",
        "quant_train_renew_leaf": True,
    }
    bst_q_cpu = _train(
        X_tr,
        y_tr,
        "cpu",
        {
            "objective": "binary",
            "max_depth": -1,
            "num_leaves": 31,
            "monotone_constraints": mc,
            "monotone_constraints_method": "basic",
        },
        rounds=15,
    )
    bst_q = _train(X_tr, y_tr, "metal", params_q, rounds=15)
    _assert_monotone_invariant(bst_q, X_te, mc)
    auc_q_cpu = _roc_auc(y_te, bst_q_cpu.predict(X_te))
    auc_q = _roc_auc(y_te, bst_q.predict(X_te))
    assert abs(auc_q - auc_q_cpu) < 0.025, f"Quant renew_leaf MC AUC mismatch: cpu={auc_q_cpu:.5f}, metal={auc_q:.5f}"

    # zero_as_missing=True + monotone constraints (check strict monotonicity on non-zero values)
    X_z = X_tr.copy()
    z_rng = np.random.default_rng(405)
    X_z[z_rng.random(X_z.shape) < 0.25] = 0.0
    params_z = {
        "objective": "binary",
        "max_depth": -1,
        "num_leaves": 31,
        "monotone_constraints": mc,
        "monotone_constraints_method": "basic",
        "zero_as_missing": True,
    }
    bst_z = _train(X_z, y_tr, "metal", params_z, rounds=15)
    anchors = X_te[:12].copy()
    grid_nz = np.array([v for v in np.linspace(-3.0, 3.0, 21, dtype=np.float32) if v != 0.0], dtype=np.float32)
    for j, direction in enumerate(mc):
        if direction == 0:
            continue
        batch = np.repeat(anchors, len(grid_nz), axis=0)
        batch[:, j] = np.tile(grid_nz, len(anchors))
        preds_z = bst_z.predict(batch).reshape(len(anchors), len(grid_nz))
        diffs_z = np.diff(preds_z, axis=1)
        if direction > 0:
            assert float(np.min(diffs_z)) >= -1e-5
        else:
            assert float(np.max(diffs_z)) <= 1e-5

    # Non-basic monotone methods and monotone_penalty run natively on Metal and preserve monotonicity
    for extra_mc in (
        {"monotone_constraints": mc, "monotone_constraints_method": "intermediate"},
        {"monotone_constraints": mc, "monotone_constraints_method": "advanced"},
        {"monotone_constraints": mc, "monotone_penalty": 1.0},
    ):
        bst_mc = _train(X_tr[:600], y_tr[:600], "metal", {"objective": "binary", **extra_mc}, rounds=8)
        _assert_monotone_invariant(bst_mc, X_te[:100], mc)


@pytest.mark.parametrize("max_depth", [-1, 6])
def test_metal_extra_trees_determinism_and_parity(max_depth: int):
    X_tr, y_tr, X_te, y_te = _make_dataset(
        n=6000,
        m=20,
        objective="binary",
        cat_cols=[2, 9],
        cat_cards=[4, 20],
        nan_frac=0.05,
        seed=505,
    )
    params = {
        "objective": "binary",
        "max_depth": max_depth,
        "num_leaves": 63,
        "extra_trees": True,
        "extra_seed": 77,
    }
    bst_cpu = _train(X_tr, y_tr, "cpu", params, rounds=30, cat_cols=[2, 9])
    bst_m1 = _train(X_tr, y_tr, "metal", params, rounds=30, cat_cols=[2, 9])
    bst_m2 = _train(X_tr, y_tr, "metal", params, rounds=30, cat_cols=[2, 9])
    bst_m_diff_seed = _train(X_tr, y_tr, "metal", {**params, "extra_seed": 99}, rounds=30, cat_cols=[2, 9])

    assert _tree_md5(bst_m1) == _tree_md5(bst_m2), "extra_trees Metal must be bit-identical for same extra_seed"
    assert _tree_md5(bst_m1) != _tree_md5(bst_m_diff_seed), "extra_trees Metal must vary with extra_seed"

    auc_cpu = _roc_auc(y_te, bst_cpu.predict(X_te))
    auc_metal = _roc_auc(y_te, bst_m1.predict(X_te))
    assert abs(auc_metal - auc_cpu) < 0.025, f"extra_trees AUC mismatch: cpu={auc_cpu:.5f}, metal={auc_metal:.5f}"


def test_metal_composed_leafwise_monotone_extratrees_quant():
    m = 20
    mc = [1] * 5 + [-1] * 5 + [0] * 10
    X_tr, y_tr, X_te, y_te = _make_dataset(
        n=10000,
        m=m,
        objective="regression",
        monotone_constraints=mc,
        cat_cols=[18, 19],
        cat_cards=[4, 15],
        nan_frac=0.04,
        seed=606,
    )
    params = {
        "objective": "regression",
        "max_depth": -1,
        "num_leaves": 63,
        "monotone_constraints": mc,
        "monotone_constraints_method": "basic",
        "extra_trees": True,
        "extra_seed": 1234,
        "use_quantized_grad": True,
        "quant_mode": "fixedpoint",
        "bagging_fraction": 0.75,
        "bagging_freq": 1,
        "feature_fraction": 0.6,
    }
    bst_cpu = _train(X_tr, y_tr, "cpu", params, rounds=25, cat_cols=[18, 19])
    bst_m1 = _train(X_tr, y_tr, "metal", params, rounds=25, cat_cols=[18, 19])
    bst_m2 = _train(X_tr, y_tr, "metal", params, rounds=25, cat_cols=[18, 19])

    assert _tree_md5(bst_m1) == _tree_md5(bst_m2)
    _assert_monotone_invariant(bst_m1, X_te, mc)

    rmse_cpu = float(np.sqrt(np.mean((bst_cpu.predict(X_te) - y_te) ** 2)))
    rmse_metal = float(np.sqrt(np.mean((bst_m1.predict(X_te) - y_te) ** 2)))
    assert abs(rmse_metal - rmse_cpu) / max(rmse_cpu, 1e-6) < 0.05


def test_metal_monotone_large_gradient_scale_and_l1_precision():
    """Regression test: large leaf gradient sums with small right children and high lambda_l1
    must not suffer float32 cancellation or falsely reject valid monotone splits.
    """
    rng = np.random.default_rng(707)
    n, m = 4000, 8
    X = rng.standard_normal((n, m)).astype(np.float32)
    # Large target scale (~1e4) + sharp monotone step near tail so right child is small
    y = (1e4 * (1.0 + 0.3 * X[:, 0] - 0.25 * X[:, 1] + 0.8 * (X[:, 0] > 1.8))).astype(np.float32)
    mc = [1, -1, 0, 0, 0, 0, 0, 0]
    params = {
        "objective": "regression",
        "max_depth": -1,
        "num_leaves": 31,
        "min_data_in_leaf": 20,
        "lambda_l1": 500.0,
        "lambda_l2": 1.0,
        "monotone_constraints": mc,
        "monotone_constraints_method": "basic",
    }
    bst_cpu = _train(X[:3200], y[:3200], "cpu", params, rounds=12)
    bst_m1 = _train(X[:3200], y[:3200], "metal", params, rounds=12)
    bst_m2 = _train(X[:3200], y[:3200], "metal", params, rounds=12)

    assert _tree_md5(bst_m1) == _tree_md5(bst_m2)
    _assert_monotone_invariant(bst_m1, X[3200:], mc, tol=1e-2)
    rmse_cpu = float(np.sqrt(np.mean((bst_cpu.predict(X[3200:]) - y[3200:]) ** 2)))
    rmse_metal = float(np.sqrt(np.mean((bst_m1.predict(X[3200:]) - y[3200:]) ** 2)))
    assert abs(rmse_metal - rmse_cpu) / max(rmse_cpu, 1e-6) < 0.02


@pytest.mark.parametrize(
    ("n_rows", "n_feats", "extra_params"),
    [
        # Single-TG selective leaf-wise (n <= 8192) with high feature_fraction
        (6000, 20, {"max_depth": -1, "num_leaves": 63, "feature_fraction": 0.85}),
        # Multi-TG selective leaf-wise (n > 8192)
        (10000, 20, {"max_depth": -1, "num_leaves": 63, "feature_fraction": 0.85}),
        # Non-fused multi-block histogram path (active features < 16)
        (10000, 10, {"max_depth": -1, "num_leaves": 45, "feature_fraction": 1.0}),
        # Concurrent extra_trees
        (
            10000,
            20,
            {"max_depth": 7, "num_leaves": 127, "extra_trees": True, "extra_seed": 41, "feature_fraction": 0.8},
        ),
        # Concurrent basic monotone constraints on selective leaf-wise
        (
            10000,
            20,
            {
                "max_depth": -1,
                "num_leaves": 63,
                "monotone_constraints": [1, -1] + [0] * 18,
                "monotone_constraints_method": "basic",
                "feature_fraction": 0.9,
            },
        ),
        # Deep complete tree (max_depth=10 -> >256 tasks at depth 9, exercising Phase 2B s += tg_size wrap)
        (
            12000,
            20,
            {
                "max_depth": 10,
                "num_leaves": 1023,
                "min_data_in_leaf": 5,
                "feature_pre_filter": False,
                "feature_fraction": 1.0,
            },
        ),
    ],
)
def test_metal_multiclass_concurrent_leafwise_extratrees_and_monotone(monkeypatch, n_rows, n_feats, extra_params):
    """Verify concurrent MetalMulticlassTrainer matches sequential Metal bit-for-bit across
    selective leaf-wise (<=8192 and >8192), <16-feature multi-block hist, extra_trees,
    basic monotone constraints, and depth-10 complete trees (>256 partition tasks).
    """
    # GPU rounds would replace MetalMulticlassTrainer; test_metal_gpu_rounds.py covers them.
    monkeypatch.setenv("FALCATA_METAL_GPU_ROUNDS", "0")
    rng = np.random.default_rng(808)
    num_class = 5
    X = rng.standard_normal((n_rows, n_feats)).astype(np.float32)
    X[:, 2] = rng.integers(0, 17, size=n_rows).astype(np.float32)
    X[:, 5] = rng.integers(0, 65, size=n_rows).astype(np.float32)
    X[rng.random((n_rows, n_feats)) < 0.03] = np.nan
    w = rng.standard_normal(n_feats).astype(np.float32)
    sig = np.nan_to_num(X, nan=0.0) @ w
    qs = np.quantile(sig, np.linspace(1.0 / num_class, 1.0 - 1.0 / num_class, num_class - 1))
    y = np.digitize(sig + 0.5 * rng.standard_normal(n_rows), qs).astype(np.float32)

    params = {
        "objective": "multiclass",
        "num_class": num_class,
        "min_data_in_leaf": 15,
        "learning_rate": 0.1,
        "feature_fraction_seed": 99,
        **extra_params,
    }
    bst_conc = _train(X, y, "metal", params, rounds=6, cat_cols=[2, 5])
    # bagging_freq=1 with bagging_fraction=1.0 disables MetalMulticlassConcurrentUsable without
    # dropping rows or altering split pruning, giving an exact sequential baseline.
    bst_seq = _train(X, y, "metal", {**params, "bagging_freq": 1, "bagging_fraction": 1.0}, rounds=6, cat_cols=[2, 5])
    np.testing.assert_allclose(bst_conc.predict(X), bst_seq.predict(X), rtol=0, atol=0)


@pytest.mark.parametrize("card", [8, 17, 33, 65, 130])
def test_metal_categorical_dynamic_bitonic_sort_cardinalities(card: int):
    """Verify dynamic bitonic sort sizes across ordered categorical cardinalities (all > max_cat_to_onehot=4)
    actually learn the categorical partition and match CPU AUC.
    """
    rng = np.random.default_rng(909 + card)
    n, m = 6000, 8
    X = rng.standard_normal((n, m)).astype(np.float32)
    cats = rng.integers(0, card, size=n)
    X[:, 0] = cats.astype(np.float32)
    # Purely categorical target signal (odd vs even categories) so numerical features alone give ~0.5 AUC.
    pos_cats = set(rng.choice(card, size=card // 2, replace=False).tolist())
    sig = np.where(np.isin(cats, list(pos_cats)), 1.5, -1.5).astype(np.float32)
    y = (sig + 0.8 * rng.standard_normal(n) > 0.0).astype(np.float32)

    params = {
        "objective": "binary",
        "num_leaves": 31,
        "max_depth": 5,
        "min_data_in_leaf": 15,
        "max_cat_to_onehot": 4,
        "cat_smooth": 5.0,
    }
    bst_cpu = _train(X[:5000], y[:5000], "cpu", params, rounds=10, cat_cols=[0])
    bst_m1 = _train(X[:5000], y[:5000], "metal", params, rounds=10, cat_cols=[0])
    bst_m2 = _train(X[:5000], y[:5000], "metal", params, rounds=10, cat_cols=[0])

    assert _tree_md5(bst_m1) == _tree_md5(bst_m2)
    auc_cpu = _roc_auc(y[5000:], bst_cpu.predict(X[5000:]))
    auc_mtl = _roc_auc(y[5000:], bst_m1.predict(X[5000:]))
    assert auc_mtl > 0.90, f"Metal failed to learn ordered categorical split for card={card}: auc={auc_mtl:.5f}"
    assert abs(auc_mtl - auc_cpu) < 0.015, f"cat AUC mismatch (card={card}): cpu={auc_cpu:.5f}, metal={auc_mtl:.5f}"


def test_metal_deep_complete_tree_wide_frontier_parity():
    """Verify dev_part_scan_and_advance parallel Phase 2B wraps cleanly past 256 partition tasks
    at depth 9 (max_depth=10) and matches CPU accuracy.
    """
    rng = np.random.default_rng(1010)
    n, m = 24000, 16
    X = rng.standard_normal((n, m)).astype(np.float32)
    w = rng.standard_normal(m).astype(np.float32)
    y = ((X @ w) + 0.4 * rng.standard_normal(n) > 0.0).astype(np.float32)

    params = {
        "objective": "binary",
        "max_depth": 10,
        "num_leaves": 1023,
        "min_data_in_leaf": 2,
        "feature_pre_filter": False,
        "min_gain_to_split": 0.0,
    }
    bst_cpu = _train(X[:20000], y[:20000], "cpu", params, rounds=3)
    bst_mtl = _train(X[:20000], y[:20000], "metal", params, rounds=3)

    # Confirm the Metal tree genuinely exercised >256 simultaneous splits at depth 9.
    def count_splits_by_depth(node, depth, counts):
        if "split_feature" not in node:
            return
        counts[depth] = counts.get(depth, 0) + 1
        count_splits_by_depth(node["left_child"], depth + 1, counts)
        count_splits_by_depth(node["right_child"], depth + 1, counts)

    max_depth9_splits = 0
    for ti in bst_mtl.dump_model()["tree_info"]:
        counts = {}
        count_splits_by_depth(ti["tree_structure"], 0, counts)
        max_depth9_splits = max(max_depth9_splits, counts.get(9, 0))
    assert max_depth9_splits > 256, f"Expected >256 depth-9 splits to test s += tg_size wrap, got {max_depth9_splits}"

    auc_cpu = _roc_auc(y[20000:], bst_cpu.predict(X[20000:]))
    auc_mtl = _roc_auc(y[20000:], bst_mtl.predict(X[20000:]))
    assert abs(auc_mtl - auc_cpu) < 0.015, f"Deep tree AUC mismatch: cpu={auc_cpu:.5f}, metal={auc_mtl:.5f}"
