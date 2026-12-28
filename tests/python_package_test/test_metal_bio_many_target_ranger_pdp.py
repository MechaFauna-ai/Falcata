# coding: utf-8
"""Tests for Apple Metal backends of ManyTargetImportance, RangerForest, and PartialDependence (#1248)."""

import ctypes

import numpy as np
import pytest
from scipy import sparse

import falcata as flc
from falcata.basic import _LIB


def _has_metal():
    try:
        out = ctypes.c_int(0)
        if _LIB.FLC_HasMetalPredictor(ctypes.byref(out)) == 0:
            return bool(out.value)
        return False
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _has_metal(), reason="Apple Metal GPU unavailable")


# ============================================================================
# 1. ManyTargetImportance (GRNBoost2 + GENIE3) on Metal
# ============================================================================
def test_metal_many_target_gbdt_parity_and_determinism():
    rng = np.random.default_rng(101)
    n_rows, n_feat, n_targets = 512, 24, 16
    X = rng.standard_normal((n_rows, n_feat)).astype(np.float32)
    # Sparse count-like columns mixed with continuous columns
    X[:, :8] = np.where(rng.random((n_rows, 8)) < 0.85, 0.0, np.abs(X[:, :8])).astype(np.float32)

    true_drivers = [t % n_feat for t in range(n_targets)]
    Y = np.empty((n_rows, n_targets), dtype=np.float32)
    for t, drv in enumerate(true_drivers):
        Y[:, t] = 2.5 * X[:, drv] + 0.5 * X[:, (drv + 1) % n_feat] + 0.3 * rng.standard_normal(n_rows)

    self_feat = np.array([(drv + 5) % n_feat for drv in true_drivers], dtype=np.int32)
    base = {
        "boosting": "gbdt",
        "num_iterations": 120,
        "learning_rate": 0.05,
        "max_depth": 3,
        "feature_fraction_bynode": 0.5,
        "bagging_fraction": 0.9,
        "oob_early_stopping_window": 15,
        "num_repeats": 2,
        "seed": 42,
    }
    imp_m1, trees_m1 = flc.many_target_importance(X, Y, {**base, "device_type": "metal"}, self_feature=self_feat)
    imp_m2, trees_m2 = flc.many_target_importance(X, Y, {**base, "device_type": "metal"}, self_feature=self_feat)
    imp_c, _ = flc.many_target_importance(X, Y, {**base, "device_type": "cpu"}, self_feature=self_feat)

    # Bit-exact determinism on Metal across repeats
    np.testing.assert_array_equal(imp_m1, imp_m2)
    np.testing.assert_array_equal(trees_m1, trees_m2)

    # Self-feature strictly excluded; top driver recovered for every target; row sums match trees/repeats
    for t, drv in enumerate(true_drivers):
        assert imp_m1[t, self_feat[t]] == 0.0
        assert int(np.argmax(imp_m1[t])) == drv
        assert int(np.argmax(imp_c[t])) == drv
        np.testing.assert_allclose(imp_m1[t].sum(), trees_m1[t] / 2.0, rtol=1e-3, atol=1e-3)

    # Sparse CSC targets + auto routing
    Y_csc = sparse.csc_matrix(Y)
    imp_sp, trees_sp = flc.many_target_importance(X, Y_csc, {**base, "device_type": "metal"}, self_feature=self_feat)
    np.testing.assert_allclose(imp_sp, imp_m1, rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(trees_sp, trees_m1)

    imp_auto, _ = flc.many_target_importance(X, Y, {**base, "device_type": "auto"}, self_feature=self_feat)
    for t, drv in enumerate(true_drivers):
        assert int(np.argmax(imp_auto[t])) == drv


def test_metal_many_target_gbdt_tiled_large_n():
    """Exercise TileKernel + BinKernel (n >= 32768 with <= 256 distinct values per feature)."""
    rng = np.random.default_rng(202)
    n_rows, n_feat, n_targets = 33000, 12, 8
    X = rng.integers(0, 16, size=(n_rows, n_feat)).astype(np.float32)
    X[rng.random((n_rows, n_feat)) < 0.8] = 0.0
    Y = np.column_stack([2.0 * X[:, t % n_feat] + 0.5 * rng.standard_normal(n_rows) for t in range(n_targets)]).astype(
        np.float32
    )
    params = {
        "boosting": "gbdt",
        "device_type": "metal",
        "num_iterations": 25,
        "learning_rate": 0.1,
        "max_depth": 2,
        "feature_fraction_bynode": 0.5,
        "bagging_fraction": 0.9,
        "oob_early_stopping_window": 0,
        "seed": 7,
    }
    imp1, trees1 = flc.many_target_importance(X, Y, params)
    imp2, _ = flc.many_target_importance(X, Y, params)
    np.testing.assert_array_equal(imp1, imp2)
    assert np.all(trees1 == 25)
    for t in range(n_targets):
        assert int(np.argmax(imp1[t])) == (t % n_feat)


def test_metal_many_target_rf_genie3_and_smem_fallback():
    rng = np.random.default_rng(303)
    n_rows, n_feat, n_targets = 256, 20, 8
    X = rng.standard_normal((n_rows, n_feat)).astype(np.float32)
    Y = np.column_stack([3.0 * X[:, t] + 0.3 * rng.standard_normal(n_rows) for t in range(n_targets)]).astype(
        np.float32
    )
    self_feat = np.array([(t + 3) % n_feat for t in range(n_targets)], dtype=np.int32)
    params = {
        "boosting": "rf",
        "device_type": "metal",
        "num_iterations": 120,
        "feature_fraction_bynode": 0.5,
        "num_repeats": 2,
        "seed": 19,
    }
    imp1, trees1 = flc.many_target_importance(X, Y, params, self_feature=self_feat)
    imp2, trees2 = flc.many_target_importance(X, Y, params, self_feature=self_feat)
    np.testing.assert_array_equal(imp1, imp2)
    np.testing.assert_array_equal(trees1, trees2)
    assert np.all(trees1 == 240)
    for t in range(n_targets):
        assert imp1[t, self_feat[t]] == 0.0
        assert int(np.argmax(imp1[t])) == t
        np.testing.assert_allclose(imp1[t].sum(), 1.0, rtol=1e-3, atol=1e-3)

    # Larger n_rows that exceeds 32 KiB TG memory must cleanly fall back to CPU with valid output.
    X_big = rng.standard_normal((2200, 12)).astype(np.float32)
    Y_big = (2.0 * X_big[:, 0:2] + 0.3 * rng.standard_normal((2200, 2))).astype(np.float32)
    imp_big, trees_big = flc.many_target_importance(
        X_big, Y_big, {"boosting": "rf", "device_type": "metal", "num_iterations": 10, "seed": 5}
    )
    assert np.all(trees_big == 10)
    assert int(np.argmax(imp_big[0])) == 0
    assert int(np.argmax(imp_big[1])) == 1


# ============================================================================
# 2. RangerForest on Metal (all 7 split rules, AIR, categoricals, quantreg)
# ============================================================================
@pytest.mark.parametrize("split_rule", ["variance", "extratrees", "maxstat", "beta", "poisson"])
def test_metal_ranger_regression_split_rules_and_determinism(split_rule):
    rng = np.random.default_rng(400 + len(split_rule))
    n_rows, n_feat = 600, 14
    X = rng.standard_normal((n_rows, n_feat)).astype(np.float32)
    X[rng.random((n_rows, n_feat)) < 0.03] = np.nan
    signal = 2.0 * np.nan_to_num(X[:, 0]) - 1.5 * np.nan_to_num(X[:, 1])
    if split_rule == "beta":
        y = (1.0 / (1.0 + np.exp(-signal * 0.7)) * 0.9 + 0.05).astype(np.float32)
    elif split_rule == "poisson":
        y = np.exp(np.clip(signal * 0.4 + 0.5, -2.0, 3.0)).astype(np.float32)
    else:
        y = (signal + 0.3 * rng.standard_normal(n_rows)).astype(np.float32)

    kw = {
        "n_estimators": 80,
        "max_depth": 6,
        "min_samples_split": 8,
        "rules": "ranger",
        "max_features": "sqrt",
        "split_rule": split_rule,
        "importance": "impurity_corrected" if split_rule == "variance" else "impurity",
        "quantreg": (split_rule == "variance"),
        "random_state": 42,
    }
    m1 = flc.FalcataRandomForestRegressor(**kw, device="metal").fit(X, y)
    m2 = flc.FalcataRandomForestRegressor(**kw, device="metal").fit(X, y)
    mc = flc.FalcataRandomForestRegressor(**kw, device="cpu").fit(X, y)

    p1 = m1.predict(X[:128])
    p2 = m2.predict(X[:128])
    pc = mc.predict(X[:128])
    np.testing.assert_array_equal(p1, p2)
    np.testing.assert_array_equal(m1.feature_importances_, m2.feature_importances_)
    corr = float(np.corrcoef(p1, pc)[0, 1])
    assert corr > 0.96, f"{split_rule}: Metal vs CPU corr={corr:.4f}"
    # Top 2 features should include 0 and 1
    top2 = set(np.argsort(m1.feature_importances_)[-2:].tolist())
    assert top2 == {0, 1}, f"{split_rule}: expected top2 {{0, 1}}, got {top2}"

    if split_rule == "variance":
        q_m = m1.predict_quantiles(X[:32], quantiles=[0.1, 0.5, 0.9])
        assert q_m.shape == (32, 3)
        assert np.all(q_m[:, 0] <= q_m[:, 1] + 1e-9)
        assert np.all(q_m[:, 1] <= q_m[:, 2] + 1e-9)


@pytest.mark.parametrize(
    ("n_classes", "split_rule"),
    [(2, "gini"), (2, "hellinger"), (6, "gini"), (6, "extratrees")],
)
def test_metal_ranger_classification_and_unordered_factors(n_classes, split_rule):
    rng = np.random.default_rng(500 + n_classes + len(split_rule))
    n_rows, n_feat = 640, 12
    X = rng.standard_normal((n_rows, n_feat)).astype(np.float32)
    X[:, 0] = rng.integers(0, 8, size=n_rows).astype(np.float32)  # unordered categorical
    logits = np.zeros((n_rows, n_classes), dtype=np.float64)
    for c in range(n_classes):
        logits[:, c] = 1.5 * X[:, 1 + (c % 4)] + 1.8 * ((X[:, 0].astype(int) % n_classes) == c)
    y = np.argmax(logits + 0.3 * rng.standard_normal(logits.shape), axis=1).astype(np.int32)

    kw = {
        "n_estimators": 80,
        "max_depth": 6,
        "min_samples_split": 5,
        "rules": "ranger",
        "max_features": "sqrt",
        "split_rule": split_rule,
        "importance": "impurity",
        "respect_unordered_factors": "order",
        "categorical_features": [0],
        "always_split_variables": [0],
        "random_state": 17,
    }
    m1 = flc.FalcataRandomForestClassifier(**kw, device="metal").fit(X, y)
    m2 = flc.FalcataRandomForestClassifier(**kw, device="metal").fit(X, y)
    mc = flc.FalcataRandomForestClassifier(**kw, device="cpu").fit(X, y)

    p1 = m1.predict_proba(X[:128])
    p2 = m2.predict_proba(X[:128])
    pc = mc.predict_proba(X[:128])
    np.testing.assert_array_equal(p1, p2)
    np.testing.assert_allclose(p1.sum(axis=1), 1.0, atol=1e-6)
    mae = float(np.mean(np.abs(p1 - pc)))
    assert mae < 0.03, f"C={n_classes} {split_rule}: Metal vs CPU proba MAE={mae:.4f}"


@pytest.mark.parametrize("split_rule", ["variance", "beta", "gini", "hellinger"])
def test_metal_ranger_full_mtry_tight_parity(split_rule):
    """With max_features=1.0, BFS (Metal) and DFS (CPU) evaluate identical feature pools at every node."""
    rng = np.random.default_rng(888 + len(split_rule))
    n_rows, n_feat = 400, 8
    X = rng.standard_normal((n_rows, n_feat)).astype(np.float32)
    sig = 1.8 * X[:, 0] - 1.2 * X[:, 1] + 0.5 * X[:, 2]
    if split_rule in ("variance", "beta"):
        y = (
            (1.0 / (1.0 + np.exp(-sig * 0.7)) * 0.9 + 0.05).astype(np.float32)
            if split_rule == "beta"
            else (sig + 0.25 * rng.standard_normal(n_rows)).astype(np.float32)
        )
        kw = {
            "n_estimators": 24,
            "max_depth": 5,
            "min_samples_split": 6,
            "rules": "ranger",
            "max_features": 1.0,
            "split_rule": split_rule,
            "random_state": 123,
        }
        pm = flc.FalcataRandomForestRegressor(**kw, device="metal").fit(X, y).predict(X[:100])
        pc = flc.FalcataRandomForestRegressor(**kw, device="cpu").fit(X, y).predict(X[:100])
        corr = float(np.corrcoef(pm, pc)[0, 1])
        assert corr > 0.995, f"{split_rule} full-mtry corr={corr:.5f}"
    else:
        y = (sig + 0.2 * rng.standard_normal(n_rows) > 0).astype(np.int32)
        kw = {
            "n_estimators": 24,
            "max_depth": 5,
            "min_samples_split": 6,
            "rules": "ranger",
            "max_features": 1.0,
            "split_rule": split_rule,
            "random_state": 123,
        }
        pm = flc.FalcataRandomForestClassifier(**kw, device="metal").fit(X, y).predict_proba(X[:100])
        pc = flc.FalcataRandomForestClassifier(**kw, device="cpu").fit(X, y).predict_proba(X[:100])
        mae = float(np.mean(np.abs(pm - pc)))
        assert mae < 0.005, f"{split_rule} full-mtry proba MAE={mae:.5f}"


# ============================================================================
# 3. PartialDependence on Metal (recursion + brute, scalar/vector/cat/oblique)
# ============================================================================
@pytest.mark.parametrize(
    ("objective", "n_cls"),
    [("regression", 1), ("binary", 1), ("multiclass", 4), ("poisson", 1)],
)
def test_metal_pdp_recursion_and_brute_parity(objective, n_cls):
    rng = np.random.default_rng(600 + len(objective) + n_cls)
    n_rows, n_feat = 512, 10
    X = rng.standard_normal((n_rows, n_feat)).astype(np.float32)
    X[:, 0] = rng.integers(0, 6, size=n_rows).astype(np.float32)
    X[rng.random((n_rows, n_feat)) < 0.03] = np.nan

    lin = 1.2 * np.nan_to_num(X[:, 1]) - 0.9 * np.nan_to_num(X[:, 2]) + 0.5 * (np.nan_to_num(X[:, 0]) == 2)
    if objective == "binary":
        y = (lin + 0.4 * rng.standard_normal(n_rows) > 0).astype(np.float32)
    elif objective == "multiclass":
        y = rng.integers(0, n_cls, size=n_rows).astype(np.int32)
    elif objective == "poisson":
        y = np.exp(np.clip(lin * 0.3 + 0.5, -1.0, 2.5)).astype(np.float32)
    else:
        y = (lin + 0.3 * rng.standard_normal(n_rows)).astype(np.float32)

    params = {
        "objective": objective,
        "num_leaves": 15,
        "learning_rate": 0.1,
        "seed": 42,
        "verbosity": -1,
    }
    if n_cls > 1:
        params["num_class"] = n_cls

    booster = flc.train(params, flc.Dataset(X, label=y, categorical_feature=[0]), num_boost_round=20)
    w = rng.uniform(0.2, 3.0, size=n_rows).astype(np.float64)

    # 1-D and 2-D Recursion PDP (margin space)
    for feats in ([1], [0, 1]):
        r_cpu = flc.partial_dependence(
            booster, features=feats, X=X, method="recursion", raw_score=True, grid_resolution=12, device="cpu"
        )
        r_mtl = flc.partial_dependence(
            booster, features=feats, X=X, method="recursion", raw_score=True, grid_resolution=12, device="metal"
        )
        np.testing.assert_allclose(r_mtl["average"], r_cpu["average"], rtol=1e-10, atol=1e-10)

    # Brute PDP: float32 & float64, row-major & col-major, raw_score=True & False, weighted
    for dtype in (np.float32, np.float64):
        for order in ("C", "F"):
            X_in = np.array(X, dtype=dtype, order=order)
            for raw_score in (True, False):
                b_cpu = flc.partial_dependence(
                    booster,
                    features=[1],
                    X=X_in,
                    method="brute",
                    raw_score=raw_score,
                    sample_weight=w,
                    grid_resolution=10,
                    device="cpu",
                )
                b_mtl = flc.partial_dependence(
                    booster,
                    features=[1],
                    X=X_in,
                    method="brute",
                    raw_score=raw_score,
                    sample_weight=w,
                    grid_resolution=10,
                    device="metal",
                )
                atol = 1e-9 if raw_score else 1e-6
                np.testing.assert_allclose(b_mtl["average"], b_cpu["average"], rtol=1e-6, atol=atol)


def test_metal_pdp_vector_leaf_and_oblique():
    rng = np.random.default_rng(777)
    n_rows, n_feat, D = 384, 8, 5
    X = rng.standard_normal((n_rows, n_feat)).astype(np.float32)
    Y = (X[:, :3] @ rng.standard_normal((3, D)) + 0.2 * rng.standard_normal((n_rows, D))).astype(np.float32)

    vec_booster = flc.train(
        {
            "objective": "multi_regression",
            "num_class": D,
            "tree_mode": "vector_leaf",
            "num_leaves": 15,
            "seed": 11,
            "verbosity": -1,
        },
        flc.Dataset(X, label=Y),
        num_boost_round=12,
    )
    r_cpu = flc.partial_dependence(
        vec_booster, features=[0], X=X, method="recursion", raw_score=True, grid_resolution=10, device="cpu"
    )
    r_mtl = flc.partial_dependence(
        vec_booster, features=[0], X=X, method="recursion", raw_score=True, grid_resolution=10, device="metal"
    )
    np.testing.assert_allclose(r_mtl["average"], r_cpu["average"], rtol=1e-10, atol=1e-10)

    b_cpu = flc.partial_dependence(
        vec_booster, features=[0], X=X, method="brute", raw_score=True, grid_resolution=10, device="cpu"
    )
    b_mtl = flc.partial_dependence(
        vec_booster, features=[0], X=X, method="brute", raw_score=True, grid_resolution=10, device="metal"
    )
    np.testing.assert_allclose(b_mtl["average"], b_cpu["average"], rtol=1e-9, atol=1e-9)

    # Sparse oblique brute PDP
    y_ob = (X[:, 0] + X[:, 1] - 0.5 * X[:, 2] + 0.1 * rng.standard_normal(n_rows)).astype(np.float32)
    ob_booster = flc.train(
        {
            "objective": "regression",
            "split_axis": "sparse_oblique",
            "num_leaves": 15,
            "seed": 13,
            "verbosity": -1,
        },
        flc.Dataset(X, label=y_ob),
        num_boost_round=12,
    )
    ob_cpu = flc.partial_dependence(
        ob_booster, features=[0, 1], X=X, method="brute", raw_score=True, grid_resolution=6, device="cpu"
    )
    ob_mtl = flc.partial_dependence(
        ob_booster, features=[0, 1], X=X, method="brute", raw_score=True, grid_resolution=6, device="metal"
    )
    np.testing.assert_allclose(ob_mtl["average"], ob_cpu["average"], rtol=1e-5, atol=1e-5)


# ============================================================================
# 4. Edge-case & numerical-precision regression tests (review findings)
# ============================================================================
def test_metal_ranger_large_offset_constant_small_scale_and_boundaries():
    rng = np.random.default_rng(909)
    X = rng.standard_normal((256, 6)).astype(np.float32)
    sig = 2.0 * X[:, 0] - 1.5 * X[:, 1]

    # Large target offset (1e4 +/- 2): must not suffer float32 cancellation.
    y_off = (1e4 + sig).astype(np.float32)
    kw = {"n_estimators": 20, "max_depth": 5, "max_features": 1.0, "random_state": 7, "rules": "ranger"}
    kw["min_samples_split"] = 5
    pm = flc.FalcataRandomForestRegressor(**kw, device="metal").fit(X, y_off).predict(X[:64])
    pc = flc.FalcataRandomForestRegressor(**kw, device="cpu").fit(X, y_off).predict(X[:64])
    assert float(np.corrcoef(pm, pc)[0, 1]) > 0.995
    assert float(np.std(pm)) > 1.0

    # Constant offset target: must remain pure and predict the constant accurately.
    y_const = np.full(256, 1e4, dtype=np.float32)
    p_const = flc.FalcataRandomForestRegressor(**kw, device="metal").fit(X, y_const).predict(X[:32])
    np.testing.assert_allclose(p_const, 1e4, rtol=1e-6, atol=1e-4)

    # Tiny-scale target (+/- 5e-6) + inclusive min_node_size boundary (8 rows, min_samples_split=8, no bootstrap).
    X_tiny = np.array([[float(i // 4), float(i % 4)] for i in range(8)], dtype=np.float32)
    y_tiny = np.array([-5e-6] * 4 + [5e-6] * 4, dtype=np.float32)
    kw_tiny = {
        "n_estimators": 4,
        "max_depth": 3,
        "min_samples_split": 8,
        "rules": "ranger",
        "max_features": 1.0,
        "bootstrap": False,
        "max_samples": 1.0,
        "random_state": 1,
    }
    p_tiny_m = flc.FalcataRandomForestRegressor(**kw_tiny, device="metal").fit(X_tiny, y_tiny).predict(X_tiny)
    p_tiny_c = flc.FalcataRandomForestRegressor(**kw_tiny, device="cpu").fit(X_tiny, y_tiny).predict(X_tiny)
    np.testing.assert_allclose(p_tiny_m, p_tiny_c, rtol=1e-4, atol=1e-9)

    # Maxstat with alpha=0 must match CPU (clamp to 1e-12 -> reject noise splits).
    y_noise = rng.standard_normal(256).astype(np.float32)
    kw_ms = {
        "n_estimators": 8,
        "max_depth": 4,
        "min_samples_split": 5,
        "rules": "ranger",
        "split_rule": "maxstat",
        "alpha": 0.0,
        "max_features": 1.0,
        "random_state": 3,
    }
    p_ms_m = flc.FalcataRandomForestRegressor(**kw_ms, device="metal").fit(X, y_noise).predict(X[:32])
    p_ms_c = flc.FalcataRandomForestRegressor(**kw_ms, device="cpu").fit(X, y_noise).predict(X[:32])
    np.testing.assert_allclose(p_ms_m, p_ms_c, rtol=1e-4, atol=1e-4)

    # High class count (> 64 classes -> 70 classes).
    n_cls = 70
    X_hi = rng.standard_normal((280, 6)).astype(np.float32)
    y_hi = (np.arange(280) % n_cls).astype(np.int32)
    m_hi = flc.FalcataRandomForestClassifier(
        n_estimators=8, max_depth=4, min_samples_split=2, rules="ranger", random_state=5, device="metal"
    ).fit(X_hi, y_hi)
    p_hi = m_hi.predict_proba(X_hi[:16])
    assert p_hi.shape == (16, n_cls)
    np.testing.assert_allclose(p_hi.sum(axis=1), 1.0, atol=1e-5)


def test_metal_pdp_rf_raw_extreme_weights_and_neg_cat():
    rng = np.random.default_rng(1010)
    n_rows, n_feat = 256, 6
    X = rng.standard_normal((n_rows, n_feat)).astype(np.float64)
    X[:, 0] = rng.integers(0, 4, size=n_rows).astype(np.float64)
    y = (1.5 * (X[:, 0] == 0) + X[:, 1] + 0.2 * rng.standard_normal(n_rows) > 0.5).astype(np.float32)

    # Random-forest booster: raw_score=True must NOT divide by num_iterations.
    rf_bst = flc.train(
        {
            "boosting": "rf",
            "objective": "binary",
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "feature_fraction": 0.8,
            "num_leaves": 7,
            "seed": 11,
            "verbosity": -1,
        },
        flc.Dataset(X, label=y, categorical_feature=[0]),
        num_boost_round=12,
    )
    for raw_score in (True, False):
        r_c = flc.partial_dependence(
            rf_bst, features=[1], X=X, method="brute", raw_score=raw_score, grid_resolution=6, device="cpu"
        )
        r_m = flc.partial_dependence(
            rf_bst, features=[1], X=X, method="brute", raw_score=raw_score, grid_resolution=6, device="metal"
        )
        np.testing.assert_allclose(r_m["average"], r_c["average"], rtol=1e-6, atol=1e-6)

    # Extreme sample weights (1e40 and 1e-50) must stay finite and match CPU.
    for scale in (1e40, 1e-50):
        w = np.full(n_rows, scale, dtype=np.float64)
        w[:64] *= 3.0
        b_c = flc.partial_dependence(
            rf_bst, features=[1], X=X, method="brute", raw_score=True, sample_weight=w, grid_resolution=5, device="cpu"
        )
        b_m = flc.partial_dependence(
            rf_bst,
            features=[1],
            X=X,
            method="brute",
            raw_score=True,
            sample_weight=w,
            grid_resolution=5,
            device="metal",
        )
        assert np.all(np.isfinite(b_m["average"]))
        np.testing.assert_allclose(b_m["average"], b_c["average"], rtol=1e-6, atol=1e-6)

    # Categorical grid with -0.0 and -0.25 must truncate to category 0 (matching CPU).
    neg_grid = [np.array([-1.5, -0.25, -0.0, 0.0, 1.0], dtype=np.float64)]
    for method in ("recursion", "brute"):
        c_res = flc.partial_dependence(
            rf_bst, features=[0], X=X, grid_values=neg_grid, method=method, raw_score=True, device="cpu"
        )
        m_res = flc.partial_dependence(
            rf_bst, features=[0], X=X, grid_values=neg_grid, method=method, raw_score=True, device="metal"
        )
        np.testing.assert_allclose(m_res["average"], c_res["average"], rtol=1e-9, atol=1e-9)


def test_metal_many_target_nan_error_and_self_feature_replacement():
    rng = np.random.default_rng(1111)
    X = rng.standard_normal((128, 2)).astype(np.float32)
    Y = X.copy()
    self_f = np.array([0, 1], dtype=np.int32)

    # With 2 features, feature_fraction=0.5 (per_node=1), self_feature=[0, 1], both targets must split on the other feature.
    imp, trees = flc.many_target_importance(
        X,
        Y,
        {
            "boosting": "gbdt",
            "device_type": "metal",
            "num_iterations": 1,
            "max_depth": 1,
            "feature_fraction_bynode": 0.5,
            "bagging_fraction": 1.0,
            "oob_early_stopping_window": 0,
            "seed": 42,
        },
        self_feature=self_f,
    )
    assert np.all(trees == 1)
    assert imp[0, 0] == 0.0
    assert imp[0, 1] > 0.0
    assert imp[1, 1] == 0.0
    assert imp[1, 0] > 0.0

    # NaN target must raise FalcataError cleanly (never abort inside OpenMP).
    Y_nan = Y.copy()
    Y_nan[0, 0] = np.nan
    for boosting in ("gbdt", "rf"):
        with pytest.raises(flc.basic.FalcataError, match="finite"):
            flc.many_target_importance(
                X, Y_nan, {"boosting": boosting, "device_type": "metal", "num_iterations": 2, "seed": 1}
            )
