"""Tests for Gauss-Legendre Quadrature-TreeSHAP (pred_contrib & CPU/CUDA pred_interactions)."""

import ctypes
import os

import numpy as np
import pandas as pd
import pytest
import scipy.sparse

import falcata as flc
from falcata.basic import _LIB

requires_cuda = pytest.mark.skipif(
    os.environ.get("TASK") != "cuda",
    reason="CUDA tests require TASK=cuda and a GPU build",
)


def _assert_bit_identical(actual, expected):
    """Compare float64 arrays bit-for-bit via uint64 view (including -0.0 sign bits)."""
    a = np.ascontiguousarray(actual)
    e = np.ascontiguousarray(expected)
    assert a.shape == e.shape
    assert a.dtype == e.dtype
    np.testing.assert_array_equal(a.view(np.uint64), e.view(np.uint64))


def _exact_tree_shap_and_interactions(tree_dict, x, num_features):
    """Exact O(2^F) brute-force Shapley values and Shapley interaction indices for one tree."""
    used_feats = set()

    def _collect(node):
        if "split_feature" in node:
            used_feats.add(int(node["split_feature"]))
            _collect(node["left_child"])
            _collect(node["right_child"])

    _collect(tree_dict)
    feats = sorted(used_feats)
    m = len(feats)

    def _eval_subset(mask_set):
        def _walk(node):
            if "leaf_value" in node:
                return float(node["leaf_value"])
            f = int(node["split_feature"])
            lc = float(node["left_child"].get("internal_count", node["left_child"].get("leaf_count", 0)))
            rc = float(node["right_child"].get("internal_count", node["right_child"].get("leaf_count", 0)))
            tot = lc + rc
            if f in mask_set:
                val = x[f]
                if np.isnan(val):
                    go_left = bool(node["default_left"])
                else:
                    go_left = bool(val <= float(node["threshold"]))
                return _walk(node["left_child"] if go_left else node["right_child"])
            if tot <= 0.0:
                return 0.0
            return (lc / tot) * _walk(node["left_child"]) + (rc / tot) * _walk(node["right_child"])

        return _walk(tree_dict)

    f_vals = np.zeros(1 << m, dtype=np.float64)
    for mask in range(1 << m):
        s = {feats[b] for b in range(m) if (mask >> b) & 1}
        f_vals[mask] = _eval_subset(s)

    fact = [1.0]
    for k in range(1, m + 1):
        fact.append(fact[-1] * k)

    phi = np.zeros(num_features + 1, dtype=np.float64)
    phi[num_features] = f_vals[0]

    for b in range(m):
        bit = 1 << b
        val = 0.0
        for mask in range(1 << m):
            if mask & bit:
                continue
            s_sz = mask.bit_count()
            w = fact[s_sz] * fact[m - s_sz - 1] / fact[m]
            val += w * (f_vals[mask | bit] - f_vals[mask])
        phi[feats[b]] = val

    inter = np.zeros((num_features + 1, num_features + 1), dtype=np.float64)
    inter[num_features, num_features] = f_vals[0]
    for b in range(m):
        inter[feats[b], feats[b]] = phi[feats[b]]

    for b1 in range(m):
        for b2 in range(b1 + 1, m):
            bit1 = 1 << b1
            bit2 = 1 << b2
            nabla_sum = 0.0
            for mask in range(1 << m):
                if (mask & bit1) or (mask & bit2):
                    continue
                s_sz = mask.bit_count()
                w = fact[s_sz] * fact[m - s_sz - 2] / (2.0 * fact[m - 1])
                delta = f_vals[mask | bit1 | bit2] - f_vals[mask | bit1] - f_vals[mask | bit2] + f_vals[mask]
                nabla_sum += w * delta
            fi, fj = feats[b1], feats[b2]
            inter[fi, fj] = nabla_sum
            inter[fj, fi] = nabla_sum
            inter[fi, fi] -= nabla_sum
            inter[fj, fj] -= nabla_sum

    return phi, inter


def _assert_shap_identities(booster, X, contrib, inter, *, start_iteration=0, num_iteration=None):
    """Verify exact Shapley efficiency, symmetry, row-sum, and bias identities."""
    raw = booster.predict(X, raw_score=True, start_iteration=start_iteration, num_iteration=num_iteration)
    n_rows = X.shape[0]
    n_feat = booster.num_feature()
    n_cls = booster.num_model_per_iteration()

    if n_cls == 1:
        assert contrib.shape == (n_rows, n_feat + 1)
        assert inter.shape == (n_rows, n_feat + 1, n_feat + 1)
        np.testing.assert_allclose(inter, np.swapaxes(inter, -2, -1), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(inter.sum(axis=-1), contrib, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(inter.sum(axis=(-2, -1)), raw, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(inter[:, -1, -1], contrib[:, -1], rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(inter[:, :-1, -1], 0.0)
        np.testing.assert_array_equal(inter[:, -1, :-1], 0.0)
    else:
        assert contrib.shape == (n_rows, n_cls * (n_feat + 1))
        assert inter.shape == (n_rows, n_cls, n_feat + 1, n_feat + 1)
        contrib_3d = contrib.reshape(n_rows, n_cls, n_feat + 1)
        np.testing.assert_allclose(inter, np.swapaxes(inter, -2, -1), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(inter.sum(axis=-1), contrib_3d, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(inter.sum(axis=(-2, -1)), raw, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(inter[:, :, -1, -1], contrib_3d[:, :, -1], rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(inter[:, :, :-1, -1], 0.0)
        np.testing.assert_array_equal(inter[:, :, -1, :-1], 0.0)


def _build_chain_booster(depth, n_feat=None, seed=0):
    rng = np.random.default_rng(depth + seed + 17)
    if n_feat is None:
        n_feat = 8
    n_int = depth
    num_leaves = n_int + 1
    split_feat = (np.arange(n_int) % n_feat) if n_feat >= depth else rng.integers(0, n_feat, size=n_int)
    thresh = rng.uniform(-1.0, 1.0, size=n_int)
    dec_type = rng.choice([0, 2], size=n_int)
    leaf_val = rng.normal(0.0, 0.5, size=num_leaves)
    leaf_cnt = rng.integers(1, 30, size=num_leaves)
    left_child = [~i for i in range(n_int)]
    right_child = [i + 1 if i + 1 < n_int else ~n_int for i in range(n_int)]
    int_cnt = [0] * n_int
    for i in range(n_int - 1, -1, -1):
        lc = leaf_cnt[~left_child[i]] if left_child[i] < 0 else int_cnt[left_child[i]]
        rc = leaf_cnt[~right_child[i]] if right_child[i] < 0 else int_cnt[right_child[i]]
        int_cnt[i] = int(lc + rc)

    model_str = "\n".join(
        [
            "tree",
            "version=v4",
            "num_class=1",
            "num_tree_per_iteration=1",
            "label_index=0",
            f"max_feature_idx={n_feat - 1}",
            "objective=regression",
            "feature_names=" + " ".join(f"f{i}" for i in range(n_feat)),
            "feature_infos=" + " ".join(["none"] * n_feat),
            "",
            "Tree=0",
            f"num_leaves={num_leaves}",
            "num_cat=0",
            "split_feature=" + " ".join(map(str, split_feat)),
            "split_gain=" + " ".join(["1"] * n_int),
            "threshold=" + " ".join(f"{v:.17g}" for v in thresh),
            "decision_type=" + " ".join(map(str, dec_type)),
            "left_child=" + " ".join(map(str, left_child)),
            "right_child=" + " ".join(map(str, right_child)),
            "leaf_value=" + " ".join(f"{v:.17g}" for v in leaf_val),
            "leaf_weight=" + " ".join(map(str, leaf_cnt)),
            "leaf_count=" + " ".join(map(str, leaf_cnt)),
            "internal_value=" + " ".join(["0"] * n_int),
            "internal_weight=" + " ".join(map(str, int_cnt)),
            "internal_count=" + " ".join(map(str, int_cnt)),
            "is_linear=0",
            "shrinkage=1",
            "",
            "end of trees",
            "",
        ]
    )
    return flc.Booster(model_str=model_str), n_feat


def test_quadrature_treeshap_matches_bruteforce_exact():
    """Verify exact O(2^F) brute-force Shapley and Shapley-interaction parity on multi-tree GBDT."""
    rng = np.random.default_rng(7)
    n_rows, n_feat = 240, 6
    X = rng.normal(size=(n_rows, n_feat))
    X[rng.random(X.shape) < 0.08] = np.nan
    y = (
        2.0 * np.nan_to_num(X[:, 0]) * np.nan_to_num(X[:, 1])
        - 1.5 * np.nan_to_num(X[:, 2])
        + rng.normal(0, 0.3, n_rows)
    )

    dtrain = flc.Dataset(X, label=y)
    booster = flc.train(
        {
            "objective": "regression",
            "max_depth": 5,
            "num_leaves": 15,
            "min_data_in_leaf": 5,
            "learning_rate": 0.25,
            "verbosity": -1,
            "seed": 7,
        },
        dtrain,
        num_boost_round=6,
    )

    X_eval = X[:8].copy()
    contrib = booster.predict(X_eval, pred_contrib=True, device="cpu")
    inter = booster.predict(X_eval, pred_interactions=True, device="cpu")

    dump = booster.dump_model()
    for row_idx in range(len(X_eval)):
        exp_phi = np.zeros(n_feat + 1, dtype=np.float64)
        exp_inter = np.zeros((n_feat + 1, n_feat + 1), dtype=np.float64)
        for tinfo in dump["tree_info"]:
            p, it = _exact_tree_shap_and_interactions(tinfo["tree_structure"], X_eval[row_idx], n_feat)
            exp_phi += p
            exp_inter += it
        np.testing.assert_allclose(contrib[row_idx], exp_phi, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(inter[row_idx], exp_inter, rtol=1e-12, atol=1e-12)

    _assert_shap_identities(booster, X_eval, contrib, inter)


@pytest.mark.parametrize("objective", ["regression", "binary", "multiclass"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("order", ["C", "F"])
def test_interactions_cpu_identities_and_slices(objective, dtype, order):
    """Verify CPU Quadrature-TreeSHAP interactions across objectives, dtypes, layouts, and slices."""
    rng = np.random.default_rng(101)
    n_rows, n_feat = 300, 12
    X = rng.normal(size=(n_rows, n_feat)).astype(dtype)
    X[rng.random(X.shape) < 0.05] = np.nan
    X[:, 2] = rng.integers(0, 6, size=n_rows).astype(dtype)

    if objective == "regression":
        y = np.nan_to_num(X[:, 0]) * np.nan_to_num(X[:, 1]) + 0.5 * np.nan_to_num(X[:, 2]) + rng.normal(0, 0.2, n_rows)
        params = {"objective": "regression"}
    elif objective == "binary":
        y = (np.nan_to_num(X[:, 0]) * np.nan_to_num(X[:, 1]) + 0.2 * np.nan_to_num(X[:, 2]) > 0).astype(np.float32)
        params = {"objective": "binary"}
    else:
        logits = np.column_stack(
            [
                np.nan_to_num(X[:, 0]) + np.nan_to_num(X[:, 1]),
                np.nan_to_num(X[:, 1]) * np.nan_to_num(X[:, 3]),
                -np.nan_to_num(X[:, 0]) + 0.3 * np.nan_to_num(X[:, 2]),
                np.nan_to_num(X[:, 4]) - np.nan_to_num(X[:, 5]),
            ]
        )
        y = np.argmax(logits, axis=1)
        params = {"objective": "multiclass", "num_class": 4}

    params.update(
        {
            "max_depth": 7,
            "num_leaves": 31,
            "min_data_in_leaf": 6,
            "learning_rate": 0.15,
            "verbosity": -1,
            "seed": 11,
        }
    )
    dtrain = flc.Dataset(X, label=y, categorical_feature=[2])
    booster = flc.train(params, dtrain, num_boost_round=12)
    X_eval = np.array(X[:40], dtype=dtype, order=order, copy=True)

    c_cpu = booster.predict(X_eval, pred_contrib=True, device="cpu")
    i_cpu = booster.predict(X_eval, pred_interactions=True, device="cpu")
    _assert_shap_identities(booster, X_eval, c_cpu, i_cpu)

    c_slice = booster.predict(X_eval[:16], pred_contrib=True, start_iteration=3, num_iteration=5, device="cpu")
    i_slice = booster.predict(X_eval[:16], pred_interactions=True, start_iteration=3, num_iteration=5, device="cpu")
    _assert_shap_identities(booster, X_eval[:16], c_slice, i_slice, start_iteration=3, num_iteration=5)


@requires_cuda
@pytest.mark.parametrize("objective", ["regression", "binary", "multiclass"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("order", ["C", "F"])
def test_interactions_cpu_vs_cuda_bit_identical(objective, dtype, order):
    """Verify bit-exact (uint64) CPU vs CUDA parity for both pred_contrib and pred_interactions."""
    rng = np.random.default_rng(101)
    n_rows, n_feat = 300, 12
    X = rng.normal(size=(n_rows, n_feat)).astype(dtype)
    X[rng.random(X.shape) < 0.05] = np.nan
    X[:, 2] = rng.integers(0, 6, size=n_rows).astype(dtype)

    if objective == "regression":
        y = np.nan_to_num(X[:, 0]) * np.nan_to_num(X[:, 1]) + 0.5 * np.nan_to_num(X[:, 2]) + rng.normal(0, 0.2, n_rows)
        params = {"objective": "regression"}
    elif objective == "binary":
        y = (np.nan_to_num(X[:, 0]) * np.nan_to_num(X[:, 1]) + 0.2 * np.nan_to_num(X[:, 2]) > 0).astype(np.float32)
        params = {"objective": "binary"}
    else:
        logits = np.column_stack(
            [
                np.nan_to_num(X[:, 0]) + np.nan_to_num(X[:, 1]),
                np.nan_to_num(X[:, 1]) * np.nan_to_num(X[:, 3]),
                -np.nan_to_num(X[:, 0]) + 0.3 * np.nan_to_num(X[:, 2]),
                np.nan_to_num(X[:, 4]) - np.nan_to_num(X[:, 5]),
            ]
        )
        y = np.argmax(logits, axis=1)
        params = {"objective": "multiclass", "num_class": 4}

    params.update(
        {
            "max_depth": 7,
            "num_leaves": 31,
            "min_data_in_leaf": 6,
            "learning_rate": 0.15,
            "verbosity": -1,
            "seed": 11,
        }
    )
    dtrain = flc.Dataset(X, label=y, categorical_feature=[2])
    booster = flc.train(params, dtrain, num_boost_round=12)
    X_eval = np.array(X[:40], dtype=dtype, order=order, copy=True)

    _assert_bit_identical(
        booster.predict(X_eval, pred_contrib=True, device="cuda"),
        booster.predict(X_eval, pred_contrib=True, device="cpu"),
    )
    _assert_bit_identical(
        booster.predict(X_eval, pred_interactions=True, device="cuda"),
        booster.predict(X_eval, pred_interactions=True, device="cpu"),
    )
    _assert_bit_identical(
        booster.predict(X_eval[:16], pred_interactions=True, start_iteration=3, num_iteration=5, device="cuda"),
        booster.predict(X_eval[:16], pred_interactions=True, start_iteration=3, num_iteration=5, device="cpu"),
    )


@requires_cuda
@pytest.mark.parametrize(("depth", "n_feat"), [(6, 8), (12, 12), (24, 16), (40, 20), (130, 16)])
def test_quadrature_all_subwarp_orders_and_deep_global_scratch(depth, n_feat):
    """Exercise N=4, 8, 16, 32 subwarps AND depth=130 (>96 KB SMEM -> global scratch) bit-identically."""
    booster, n_feat = _build_chain_booster(depth, n_feat=n_feat)
    rng = np.random.default_rng(depth + 31)
    X = rng.normal(size=(24, n_feat)).astype(np.float64)
    X[0, 3] = np.nan

    c_cpu = booster.predict(X, pred_contrib=True, device="cpu")
    c_gpu = booster.predict(X, pred_contrib=True, device="cuda")
    _assert_bit_identical(c_gpu, c_cpu)

    i_cpu = booster.predict(X, pred_interactions=True, device="cpu")
    i_gpu = booster.predict(X, pred_interactions=True, device="cuda")
    _assert_bit_identical(i_gpu, i_cpu)

    # All cases here have <= 64 distinct features -> exact Shapley identities hold!
    _assert_shap_identities(booster, X, c_cpu, i_cpu)


def test_interactions_zero_cover_and_empty_rows_cpu():
    """Verify zero-cover internal & root nodes stay finite and 0-row batches return exact shapes."""
    model_str_subtree = """tree
version=v4
num_class=1
num_tree_per_iteration=1
label_index=0
max_feature_idx=3
objective=regression
feature_names=f0 f1 f2 f3
feature_infos=none none none none

Tree=0
num_leaves=4
num_cat=0
split_feature=0 1 2
split_gain=1 1 1
threshold=0.0 0.0 0.0
decision_type=2 2 2
left_child=1 2 -1
right_child=-4 -3 -2
leaf_value=1.0 2.0 3.0 4.0
leaf_weight=0 0 10 10
leaf_count=0 0 10 10
internal_value=0 0 0
internal_weight=20 10 0
internal_count=20 10 0
is_linear=0
shrinkage=1

end of trees
"""
    model_str_zero_root = model_str_subtree.replace("leaf_count=0 0 10 10", "leaf_count=0 0 0 0").replace(
        "internal_count=20 10 0", "internal_count=0 0 0"
    )
    X = np.array([[-1.0, -1.0, -1.0, 0.0], [1.0, 1.0, 1.0, 0.0]], dtype=np.float64)
    for mstr in (model_str_subtree, model_str_zero_root):
        booster = flc.Booster(model_str=mstr)
        c_cpu = booster.predict(X, pred_contrib=True, device="cpu")
        i_cpu = booster.predict(X, pred_interactions=True, device="cpu")
        assert np.all(np.isfinite(c_cpu))
        assert np.all(np.isfinite(i_cpu))
        X_empty = np.empty((0, 4), dtype=np.float64)
        assert booster.predict(X_empty, pred_interactions=True, device="cpu").shape == (0, 5, 5)


@requires_cuda
def test_interactions_zero_cover_and_empty_rows_cuda():
    """Verify zero-cover nodes and 0-row batches on CUDA match CPU bit-identically."""
    model_str = """tree
version=v4
num_class=1
num_tree_per_iteration=1
label_index=0
max_feature_idx=3
objective=regression
feature_names=f0 f1 f2 f3
feature_infos=none none none none

Tree=0
num_leaves=4
num_cat=0
split_feature=0 1 2
split_gain=1 1 1
threshold=0.0 0.0 0.0
decision_type=2 2 2
left_child=1 2 -1
right_child=-4 -3 -2
leaf_value=1.0 2.0 3.0 4.0
leaf_weight=0 0 10 10
leaf_count=0 0 10 10
internal_value=0 0 0
internal_weight=20 10 0
internal_count=20 10 0
is_linear=0
shrinkage=1

end of trees
"""
    booster = flc.Booster(model_str=model_str)
    X = np.array([[-1.0, -1.0, -1.0, 0.0], [1.0, 1.0, 1.0, 0.0]], dtype=np.float64)
    _assert_bit_identical(
        booster.predict(X, pred_contrib=True, device="cuda"),
        booster.predict(X, pred_contrib=True, device="cpu"),
    )
    _assert_bit_identical(
        booster.predict(X, pred_interactions=True, device="cuda"),
        booster.predict(X, pred_interactions=True, device="cpu"),
    )
    X_empty = np.empty((0, 4), dtype=np.float64)
    assert booster.predict(X_empty, pred_interactions=True, device="cuda").shape == (0, 5, 5)


def test_interactions_dataframe_sparse_and_sklearn_wrappers():
    """Verify pandas DataFrame, CSR/CSC sparse matrices, positional-arg compatibility, and sklearn wrappers."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(160, 8))
    y_reg = X[:, 0] * X[:, 1] - 0.5 * X[:, 2] + rng.normal(0, 0.1, 160)
    y_bin = (y_reg > 0).astype(int)
    y_mc = np.digitize(y_reg, [-0.5, 0.5])

    reg = flc.FalcataRegressor(
        n_estimators=10, max_depth=5, num_leaves=15, min_child_samples=5, verbosity=-1, random_state=1
    )
    reg.fit(X, y_reg)
    inter_np = reg.predict(X[:20], pred_interactions=True, device="cpu")
    assert inter_np.shape == (20, 9, 9)

    # Positional argument compatibility: 7th arg of Booster.predict is still data_has_header, not pred_interactions
    raw_pos = reg.booster_.predict(X[:10], 0, -1, False, False, False, True)
    assert raw_pos.shape == (10,)

    df = pd.DataFrame(X[:20], columns=[f"c{i}" for i in range(8)])
    _assert_bit_identical(reg.predict(df, pred_interactions=True, device="cpu"), inter_np)
    _assert_bit_identical(reg.predict(scipy.sparse.csr_matrix(X[:20]), pred_interactions=True), inter_np)
    _assert_bit_identical(reg.predict(scipy.sparse.csc_matrix(X[:20]), pred_interactions=True), inter_np)

    clf_bin = flc.FalcataClassifier(
        n_estimators=10, max_depth=5, num_leaves=15, min_child_samples=5, verbosity=-1, random_state=2
    )
    clf_bin.fit(X, y_bin)
    ib_cpu = clf_bin.predict(X[:15], pred_interactions=True, device="cpu")
    assert ib_cpu.shape == (15, 9, 9)
    _assert_bit_identical(clf_bin.predict_proba(X[:15], pred_interactions=True, device="cpu"), ib_cpu)

    clf_mc = flc.FalcataClassifier(
        n_estimators=10, max_depth=5, num_leaves=15, min_child_samples=5, verbosity=-1, random_state=3
    )
    clf_mc.fit(X, y_mc)
    im_cpu = clf_mc.predict(X[:15], pred_interactions=True, device="cpu")
    assert im_cpu.shape == (15, 3, 9, 9)

    if os.environ.get("TASK") == "cuda":
        _assert_bit_identical(reg.predict(X[:20], pred_interactions=True, device="cuda"), inter_np)
        _assert_bit_identical(clf_bin.predict(X[:15], pred_interactions=True, device="cuda"), ib_cpu)
        _assert_bit_identical(clf_mc.predict(X[:15], pred_interactions=True, device="cuda"), im_cpu)


def test_interactions_validation_overflow_and_unsupported_model_guards():
    """Verify clear errors on invalid flag combos, 64-bit size overflow, and unsupported models."""
    rng = np.random.default_rng(99)
    X = rng.normal(size=(120, 6))
    y = X[:, 0] + rng.normal(0, 0.1, 120)

    bst = flc.train({"objective": "regression", "verbosity": -1}, flc.Dataset(X, label=y), num_boost_round=5)
    with pytest.raises(ValueError, match="pred_interactions"):
        bst.predict(X[:5], pred_interactions=True, pred_contrib=True)
    with pytest.raises(ValueError, match="pred_interactions"):
        bst.predict(X[:5], pred_interactions=True, pred_leaf=True)

    # Checked 64-bit overflow rejection in FLC_BoosterCalcNumPredict for wide interaction output
    n_wide = 20000
    wide_model = "\n".join(
        [
            "tree",
            "version=v4",
            "num_class=100",
            "num_tree_per_iteration=100",
            "label_index=0",
            f"max_feature_idx={n_wide - 1}",
            "objective=multiclass num_class:100",
            "feature_names=" + " ".join(f"f{i}" for i in range(n_wide)),
            "feature_infos=" + " ".join(["none"] * n_wide),
            "",
            *[f"Tree={t}\nnum_leaves=1\nnum_cat=0\nleaf_value=0.0\nis_linear=0\nshrinkage=1\n" for t in range(100)],
            "end of trees",
            "",
        ]
    )
    bst_wide = flc.Booster(model_str=wide_model)
    out_len = ctypes.c_int64(0)
    rc = _LIB.FLC_BoosterCalcNumPredict(
        bst_wide._handle,
        ctypes.c_int(300_000_000),
        ctypes.c_int(4),
        ctypes.c_int(0),
        ctypes.c_int(-1),
        ctypes.byref(out_len),
    )
    assert rc == -1
    assert "overflow" in _LIB.FLC_GetLastError().decode().lower()

    # Linear tree guard
    bst_lin = flc.train(
        {"objective": "regression", "linear_tree": True, "verbosity": -1},
        flc.Dataset(X, label=y),
        num_boost_round=4,
    )
    with pytest.raises(flc.basic.FalcataError, match="linear"):
        bst_lin.predict(X[:5], pred_interactions=True, device="cpu")
    if os.environ.get("TASK") == "cuda":
        with pytest.raises(flc.basic.FalcataError, match="linear"):
            bst_lin.predict(X[:5], pred_interactions=True, device="cuda")

    # Sparse oblique guard
    bst_obl = flc.train(
        {"objective": "regression", "split_axis": "sparse_oblique", "verbosity": -1},
        flc.Dataset(X, label=y),
        num_boost_round=4,
    )
    with pytest.raises(flc.basic.FalcataError, match="oblique"):
        bst_obl.predict(X[:5], pred_interactions=True, device="cpu")
    if os.environ.get("TASK") == "cuda":
        with pytest.raises(flc.basic.FalcataError, match="oblique"):
            bst_obl.predict(X[:5], pred_interactions=True, device="cuda")

    # Vector-leaf multi-target guard (CUDA training when TASK=cuda)
    if os.environ.get("TASK") == "cuda":
        Y2 = np.column_stack([y, -y + X[:, 1]])
        bst_vec = flc.train(
            {
                "device_type": "cuda",
                "objective": "multi_regression",
                "num_class": 2,
                "tree_mode": "vector_leaf",
                "verbosity": -1,
            },
            flc.Dataset(X, label=Y2),
            num_boost_round=4,
        )
        with pytest.raises(flc.basic.FalcataError, match="vector-leaf"):
            bst_vec.predict(X[:5], pred_interactions=True, device="cpu")
        with pytest.raises(flc.basic.FalcataError, match="vector-leaf"):
            bst_vec.predict(X[:5], pred_interactions=True, device="cuda")
