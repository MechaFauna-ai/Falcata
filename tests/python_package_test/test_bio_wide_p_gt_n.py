"""Tests for Feature 8: p >> n ultra-wide omics (mtry-only CPU+CUDA, weighted/group sampling, streaming)."""

import os

import numpy as np
import pytest
import scipy.sparse as sp

import falcata as flc

HAS_CUDA = os.environ.get("TASK") == "cuda"
DEVICES = ["cpu", "cuda"] if HAS_CUDA else ["cpu"]


def _make_wide_omics(n: int = 350, p: int = 4000, n_planted: int = 8, seed: int = 42, add_nans: bool = False):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    weights = np.array([2.0, -1.8, 1.6, -1.5, 1.4, -1.3, 1.2, -1.1][:n_planted], dtype=np.float32)
    y = (X[:, :n_planted] @ weights + rng.normal(scale=0.5, size=n)).astype(np.float32)
    if add_nans:
        mask = rng.random(X.shape) < 0.05
        X[mask] = np.nan
    return X, y


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("boosting", ["gbdt", "rf"])
def test_wide_p_gt_n_recovery_and_nans(device, boosting):
    """Wide p >> n (4,000 features, 350 samples) recovers planted features with mtry-only histograms."""
    X, y = _make_wide_omics(n=350, p=4000, n_planted=6, seed=42, add_nans=True)
    X_tr, y_tr = X[:280], y[:280]
    X_te, y_te = X[280:], y[280:]

    params = {
        "objective": "regression",
        "boosting": boosting,
        "learning_rate": 0.08 if boosting == "gbdt" else 1.0,
        "num_leaves": 15,
        "max_depth": 5,
        "min_data_in_leaf": 10,
        "feature_fraction_bynode": 0.12,
        "wide_bynode_histograms": True,
        "device_type": device,
        "verbose": -1,
        "seed": 42,
    }
    if boosting == "rf":
        params.update({"bagging_fraction": 0.632, "bagging_freq": 1})

    dtr = flc.Dataset(X_tr, label=y_tr, params={"device_type": device})
    bst = flc.train(params, dtr, num_boost_round=120)
    preds = bst.predict(X_te, device="cpu")
    corr = float(np.corrcoef(y_te, preds)[0, 1])
    assert corr > 0.55

    imp = bst.feature_importance(importance_type="gain")
    top20 = set(np.argsort(imp)[-20:].tolist())
    recovered = len(top20.intersection(set(range(6))))
    assert recovered >= 5

    if device == "cpu":
        # Verify mtry-only bynode_only CPU fast path matches reference force_row_wise exactly.
        bst_ref = flc.train({**params, "force_row_wise": True}, dtr, num_boost_round=20)
        bst_fast = flc.train(params, dtr, num_boost_round=20)
        np.testing.assert_allclose(bst_fast.predict(X_te), bst_ref.predict(X_te), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_split_select_weights_and_always_split_variables(device):
    """split_select_weights=0 blocks a feature; always_split_variables forces inclusion at tiny mtry."""
    X, y = _make_wide_omics(n=300, p=2048, n_planted=4, seed=77)

    # Zero weight on strongest planted feature 0 must prevent it from ever being split on.
    w = [1.0] * 2048
    w[0] = 0.0
    params_w = {
        "objective": "regression",
        "learning_rate": 0.1,
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "feature_fraction_bynode": 0.05,
        "split_select_weights": w,
        "device_type": device,
        "verbose": -1,
        "seed": 42,
    }
    bst_w = flc.train(params_w, flc.Dataset(X, label=y, params={"device_type": device}), num_boost_round=25)
    splits_w = bst_w.feature_importance(importance_type="split")
    assert splits_w[0] == 0
    assert splits_w[1] > 0

    # always_split_variables=[0] with tiny feature_fraction_bynode guarantees feature 0 is always tested & used.
    params_a = {
        "objective": "regression",
        "learning_rate": 0.1,
        "num_leaves": 7,
        "min_data_in_leaf": 10,
        "feature_fraction_bynode": 0.002,
        "always_split_variables": [0],
        "device_type": device,
        "verbose": -1,
        "seed": 42,
    }
    bst_a = flc.train(params_a, flc.Dataset(X, label=y, params={"device_type": device}), num_boost_round=15)
    splits_a = bst_a.feature_importance(importance_type="split")
    assert splits_a[0] >= 5


@pytest.mark.parametrize("device", DEVICES)
def test_feature_groups_blockforest_sampling(device):
    """feature_groups + feature_group_weights elevate a small clinical group buried in wide omics."""
    X, y = _make_wide_omics(n=300, p=2048, n_planted=4, seed=99)
    # Group 0: 8 clinical features (containing planted 0..3); Group 1: 2040 omics noise features.
    groups = [0] * 8 + [1] * 2040
    params = {
        "objective": "regression",
        "learning_rate": 0.08,
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "feature_fraction_bynode": 0.05,
        "feature_groups": groups,
        "feature_group_weights": [5.0, 1.0],
        "device_type": device,
        "verbose": -1,
        "seed": 42,
    }
    bst = flc.train(params, flc.Dataset(X, label=y, params={"device_type": device}), num_boost_round=30)
    gain = bst.feature_importance(importance_type="gain")
    clin_share = float(np.sum(gain[:8]) / max(1e-12, float(np.sum(gain))))
    assert clin_share > 0.70


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA not available")
def test_cuda_wide_resident_vs_out_of_core_streaming_exact_parity():
    """Chunked out-of-core GPU column streaming must produce bit-identical trees to GPU-resident slab."""
    X, y = _make_wide_omics(n=400, p=3000, n_planted=6, seed=2026)
    params = {
        "objective": "regression",
        "learning_rate": 0.1,
        "num_leaves": 15,
        "max_depth": 5,
        "min_data_in_leaf": 10,
        "feature_fraction_bynode": 0.02,
        "wide_bynode_histograms": True,
        "device_type": "cuda",
        "verbose": -1,
        "seed": 123,
    }
    old_env = os.environ.get("FALCATA_WIDE_GPU_COL_BUDGET_MB")
    try:
        # Resident mode (large budget -> single GPU slab)
        os.environ["FALCATA_WIDE_GPU_COL_BUDGET_MB"] = "1024"
        b_res = flc.train(params, flc.Dataset(X, label=y, params={"device_type": "cuda"}), num_boost_round=15)
        p_res = b_res.predict(X, device="cpu")

        # Out-of-core streaming mode (0 MB budget -> stream only sampled mtry columns per node)
        os.environ["FALCATA_WIDE_GPU_COL_BUDGET_MB"] = "0"
        b_str = flc.train(params, flc.Dataset(X, label=y, params={"device_type": "cuda"}), num_boost_round=15)
        p_str = b_str.predict(X, device="cpu")
    finally:
        if old_env is None:
            os.environ.pop("FALCATA_WIDE_GPU_COL_BUDGET_MB", None)
        else:
            os.environ["FALCATA_WIDE_GPU_COL_BUDGET_MB"] = old_env

    np.testing.assert_allclose(p_res, p_str, rtol=0.0, atol=0.0)


@pytest.mark.skipif("cuda" not in DEVICES, reason="CUDA not available")
def test_cuda_rejects_node_sampling_it_cannot_apply():
    """Node sampling options raise when the learner would otherwise ignore them (here: a categorical feature)."""
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.integers(0, 5, 300), rng.normal(size=(300, 4))])
    y = X[:, 1] + 0.1 * rng.normal(size=300)
    params = {
        "objective": "regression",
        "device_type": "cuda",
        "split_select_weights": [1.0, 1.0, 0.0, 1.0, 1.0],
        "verbose": -1,
    }
    with pytest.raises(flc.basic.FalcataError, match="split_select_weights"):
        flc.train(params, flc.Dataset(X, label=y, categorical_feature=[0], params={"device_type": "cuda"}), 2)


def _recompute_tree_split_gains(node, rows, X_dense, g, fg=None, fgw=None):
    """Walk every split in a dumped tree and return (num_splits, num_wrong)."""
    if "split_feature" not in node:
        return 0, 0
    feat = node["split_feature"]
    thresh = node["threshold"]
    default_left = node["default_left"]
    mtype = node.get("missing_type", "None")
    col = X_dense[rows, feat]
    if mtype == "NaN":
        go_left = np.where(np.isnan(col), default_left, col <= thresh)
    elif mtype == "Zero":
        go_left = np.where((col == 0.0) | np.isnan(col), default_left, col <= thresh)
    else:
        go_left = col <= thresh
    left_rows = rows[go_left]
    right_rows = rows[~go_left]

    def _score(v):
        return float(v.sum()) ** 2 / max(len(v), 1)

    raw_gain = _score(g[left_rows]) + _score(g[right_rows]) - _score(g[rows])
    gw = fgw[fg[feat]] if (fg is not None and fgw is not None) else 1.0
    expected = raw_gain * gw if raw_gain > 0.0 else raw_gain
    wrong = int(abs(node["split_gain"] - expected) > 1e-3 * max(1.0, abs(expected)))
    l_cnt, l_wrong = _recompute_tree_split_gains(node["left_child"], left_rows, X_dense, g, fg, fgw)
    r_cnt, r_wrong = _recompute_tree_split_gains(node["right_child"], right_rows, X_dense, g, fg, fgw)
    return 1 + l_cnt + r_cnt, wrong + l_wrong + r_wrong


@pytest.mark.parametrize(
    "custom_params",
    [
        {"split_select_weights": [1.0] * 30},
        {"always_split_variables": [0]},
        {"feature_groups": [0] * 15 + [1] * 15},
        {
            "split_select_weights": [0.0] * 5 + [1.0] * 25,
            "always_split_variables": [0],
            "feature_groups": [0] * 15 + [1] * 15,
            "feature_group_weights": [2.0, 1.0],
        },
    ],
)
@pytest.mark.parametrize("matrix_kind", ["csr", "dense_sparse", "dense_nan"])
@pytest.mark.parametrize("reset_ff", [False, True])
def test_custom_node_sampling_feature_fraction_no_stale_histograms(custom_params, matrix_kind, reset_ff):
    """Issue #1312: custom node sampling + feature_fraction < 1 must never split on stale histograms
    and must agree between force_col_wise and force_row_wise."""
    rng = np.random.default_rng(0)
    X_raw = np.where(rng.random((800, 30)) < 0.15, rng.normal(size=(800, 30)), 0.0)
    y = 3.0 * X_raw[:, 0] + X_raw[:, 1] + 0.1 * rng.normal(size=800)

    if matrix_kind == "csr":
        X_dense = X_raw
        X_in = sp.csr_matrix(X_raw)
    elif matrix_kind == "dense_sparse":
        X_dense = X_raw
        X_in = np.asarray(X_raw)
    else:
        X_dense = np.where(X_raw == 0.0, np.nan, X_raw)
        X_in = X_dense

    base = {
        "objective": "regression",
        "device_type": "cpu",
        "num_threads": 1,
        "verbose": -1,
        "seed": 1,
        "num_leaves": 7,
        "boost_from_average": False,
        "feature_fraction": 1.0 if reset_ff else 0.2,
        "feature_fraction_bynode": 0.4,
        **custom_params,
    }
    p_col = {**base, "force_col_wise": True}
    p_row = {**base, "force_row_wise": True}

    b_col = flc.Booster(p_col, flc.Dataset(X_in, label=y, params=p_col))
    b_row = flc.Booster(p_row, flc.Dataset(X_in, label=y, params=p_row))

    fg = custom_params.get("feature_groups")
    fgw = custom_params.get("feature_group_weights")
    total_splits = 0
    for tree in range(20):
        if reset_ff and tree == 5:
            b_col.reset_parameter({"feature_fraction": 0.2})
            b_row.reset_parameter({"feature_fraction": 0.2})
        g = (b_col.predict(X_in, raw_score=True) if tree else np.zeros(len(y))) - y
        stop_c = b_col.update()
        stop_r = b_row.update()
        assert stop_c == stop_r
        if stop_c:
            break
        root = b_col.dump_model()["tree_info"][-1]["tree_structure"]
        n_sp, n_wrong = _recompute_tree_split_gains(root, np.arange(len(y)), X_dense, g, fg, fgw)
        assert n_wrong == 0, f"Found {n_wrong}/{n_sp} wrong split gains on tree {tree}"
        total_splits += n_sp

    assert total_splits > 0
    np.testing.assert_allclose(b_col.predict(X_in), b_row.predict(X_in), rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("device", DEVICES)
def test_custom_node_sampling_feature_fraction_semantics(device):
    """Verify always_split_variables is offered on every tree and split_select_weights=0 is excluded
    even when feature_fraction < 1.0, across CPU col-wise, CPU row-wise, and CUDA."""
    rng = np.random.default_rng(7)
    X = rng.normal(size=(500, 30)).astype(np.float32)
    y = (5.0 * X[:, 0] + 2.0 * X[:, 1] + 0.1 * rng.normal(size=500)).astype(np.float32)

    layouts = [{"force_col_wise": True}, {"force_row_wise": True}] if device == "cpu" else [{}]
    for layout in layouts:
        # 1. always_split_variables=[0] with feature_fraction=0.2 must use feature 0 in every tree's root.
        p_always = {
            "objective": "regression",
            "device_type": device,
            "num_threads": 1,
            "verbose": -1,
            "seed": 1,
            "num_leaves": 2,
            "boost_from_average": False,
            "feature_fraction": 0.2,
            "feature_fraction_bynode": 0.4,
            "always_split_variables": [0],
            **layout,
        }
        bst_a = flc.train(p_always, flc.Dataset(X, label=y, params=p_always), num_boost_round=15)
        imp_a = bst_a.feature_importance(importance_type="split")
        assert imp_a[0] >= 12

        # 2. split_select_weights with 0 on feature 0 must never split on feature 0 even with feature_fraction < 1.
        w = [1.0] * 30
        w[0] = 0.0
        p_weights = {
            "objective": "regression",
            "device_type": device,
            "num_threads": 1,
            "verbose": -1,
            "seed": 1,
            "num_leaves": 7,
            "feature_fraction": 0.3,
            "feature_fraction_bynode": 0.4,
            "split_select_weights": w,
            **layout,
        }
        bst_w = flc.train(p_weights, flc.Dataset(X, label=y, params=p_weights), num_boost_round=15)
        imp_w = bst_w.feature_importance(importance_type="split")
        assert imp_w[0] == 0
        assert imp_w[1] > 0

        # 3. All-zero split_select_weights with feature_fraction < 1 produces constant trees without error.
        p_zero = {
            **p_weights,
            "split_select_weights": [0.0] * 30,
        }
        bst_z = flc.train(p_zero, flc.Dataset(X, label=y, params=p_zero), num_boost_round=5)
        assert int(np.sum(bst_z.feature_importance(importance_type="split"))) == 0

        # 4. feature_groups with a small clinical group + feature_fraction < 1 keeps the clinical group in every tree.
        groups = [0] * 3 + [1] * 27
        p_grp = {
            "objective": "regression",
            "device_type": device,
            "num_threads": 1,
            "verbose": -1,
            "seed": 1,
            "num_leaves": 2,
            "boost_from_average": False,
            "feature_fraction": 0.2,
            "feature_fraction_bynode": 0.4,
            "feature_groups": groups,
            "feature_group_weights": [5.0, 1.0],
            **layout,
        }
        bst_g = flc.train(p_grp, flc.Dataset(X, label=y, params=p_grp), num_boost_round=15)
        imp_g = bst_g.feature_importance(importance_type="split")
        assert int(np.sum(imp_g[:3])) >= 12


def _count_wrong_stored_leaf_counts(booster, X):
    leaf_idx = booster.predict(X, pred_leaf=True)
    wrong = 0
    for i, info in enumerate(booster.dump_model()["tree_info"]):
        stack = [info["tree_structure"]]
        while stack:
            node = stack.pop()
            if "leaf_index" in node:
                wrong += int((leaf_idx[:, i] == node["leaf_index"]).sum() != node["leaf_count"])
            elif "split_index" in node:
                stack.extend([node["left_child"], node["right_child"]])
    return wrong


@pytest.mark.parametrize(
    ("pen_kind", "extra"),
    [
        ("none", {}),
        ("tiny", {}),
        ("moderate", {}),
        ("strong", {}),
        ("asymmetric", {}),
        ("strong_bylevel", {"feature_fraction_bylevel": 0.5}),
        ("coupled_and_lazy", {}),
    ],
)
@pytest.mark.parametrize("seed", [0, 1])
def test_cpu_wide_bynode_histograms_with_cegb_coupled_parity(pen_kind, extra, seed):
    """Issue #1396: CPU wide_bynode_histograms=True with cegb_penalty_feature_coupled must match default."""
    rng = np.random.default_rng(0)
    n, f = 600, 1500
    X = rng.normal(size=(n, f)).astype("f4")
    y = X[:, :8] @ np.linspace(2.0, 0.5, 8) + rng.normal(size=n)

    base = {
        "objective": "regression",
        "num_leaves": 31,
        "min_data_in_leaf": 5,
        "feature_fraction_bynode": 0.1,
        "verbose": -1,
        "num_threads": 2,
        "device_type": "cpu",
        "seed": seed,
        "deterministic": True,
        **extra,
    }
    if pen_kind == "tiny":
        base["cegb_penalty_feature_coupled"] = [1e-12] * f
    elif pen_kind == "moderate":
        base["cegb_penalty_feature_coupled"] = [0.5] * f
    elif pen_kind == "strong" or pen_kind == "strong_bylevel":
        base["cegb_penalty_feature_coupled"] = [5.0] * f
    elif pen_kind == "asymmetric":
        base["cegb_penalty_feature_coupled"] = [0.0 if i % 3 == 0 else (0.2 if i % 3 == 1 else 3.0) for i in range(f)]
    elif pen_kind == "coupled_and_lazy":
        base["cegb_penalty_feature_coupled"] = [1.0] * f
        base["cegb_penalty_feature_lazy"] = [0.01] * f

    b_wide = flc.train({**base, "wide_bynode_histograms": True}, flc.Dataset(X, y), 15)
    b_def = flc.train({**base, "wide_bynode_histograms": False}, flc.Dataset(X, y), 15)
    p_wide = b_wide.predict(X)
    p_def = b_def.predict(X)
    np.testing.assert_allclose(p_wide, p_def, rtol=1e-12, atol=1e-12)
    assert _count_wrong_stored_leaf_counts(b_wide, X) == 0
    assert _count_wrong_stored_leaf_counts(b_def, X) == 0


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA not available")
@pytest.mark.parametrize(
    "extra",
    [
        {"quant_mode": "none", "deterministic": True},
        {"quant_mode": "none", "cuda_plan": "auto,nonquant_deterministic:on"},
        {"quant_mode": "none", "cuda_plan": "auto,level_bynode_masks:off,nonquant_deterministic:on"},
        {"quant_mode": "none", "feature_fraction_bylevel": 0.5, "cuda_plan": "auto,nonquant_deterministic:on"},
        {"quant_mode": "none", "path_smooth": 5.0, "cuda_plan": "auto,nonquant_deterministic:on"},
        {"quant_mode": "none", "lambda_l1": 0.5, "lambda_l2": 2.0, "cuda_plan": "auto,nonquant_deterministic:on"},
        {"quant_mode": "none", "max_delta_step": 0.5, "cuda_plan": "auto,nonquant_deterministic:on"},
        {"quant_mode": "none", "feature_fraction": 0.6, "max_depth": 5, "cuda_plan": "auto,nonquant_deterministic:on"},
        {
            "quant_mode": "none",
            "bagging_fraction": 0.7,
            "bagging_freq": 1,
            "num_leaves": 15,
            "min_data_in_leaf": 10,
            "cuda_plan": "auto,nonquant_deterministic:on",
        },
    ],
)
@pytest.mark.parametrize("seed", [0, 1])
def test_cuda_wide_bynode_histograms_matches_standard_cuda(extra, seed):
    """Issue #1398: CUDA wide_bynode_histograms=True must match standard CUDA training."""
    rng = np.random.default_rng(0)
    n, f = 600, 1500
    X = rng.normal(size=(n, f)).astype("f4")
    y = X[:, :8] @ np.linspace(2.0, 0.5, 8) + rng.normal(size=n)

    base = {
        "objective": "regression",
        "num_leaves": 31,
        "min_data_in_leaf": 5,
        "feature_fraction_bynode": 0.1,
        "verbose": -1,
        "num_threads": 2,
        "device_type": "cuda",
        "seed": seed,
        **extra,
    }
    b_wide = flc.train({**base, "wide_bynode_histograms": True}, flc.Dataset(X, y), 15)
    b_std = flc.train({**base, "wide_bynode_histograms": False}, flc.Dataset(X, y), 15)
    p_wide = b_wide.predict(X)
    p_std = b_std.predict(X)
    np.testing.assert_allclose(p_wide, p_std, rtol=1e-12, atol=1e-12)
    if base.get("bagging_fraction", 1.0) >= 1.0:
        assert _count_wrong_stored_leaf_counts(b_wide, X) == 0


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA not available")
def test_cuda_wide_bynode_default_plan_and_edge_cases():
    """Verify default plan, weighted NaN counts, min_gain_to_split/feature_contri, constant leaf,
    and ResetConfig isolation on CUDAWideTreeLearner."""
    rng = np.random.default_rng(0)
    n, f = 600, 1500
    X = rng.normal(size=(n, f)).astype("f4")
    y = X[:, :8] @ np.linspace(2.0, 0.5, 8) + rng.normal(size=n)

    # 1. Default non-deterministic plan: RMSE and predictions agree closely (no 1.9 drift).
    base_def = {
        "objective": "regression",
        "num_leaves": 31,
        "min_data_in_leaf": 5,
        "feature_fraction_bynode": 0.1,
        "verbose": -1,
        "device_type": "cuda",
        "seed": 0,
    }
    b_wide = flc.train({**base_def, "wide_bynode_histograms": True}, flc.Dataset(X, y), 15)
    b_std = flc.train({**base_def, "wide_bynode_histograms": False}, flc.Dataset(X, y), 15)
    rmse_w = float(np.sqrt(np.mean((b_wide.predict(X) - y) ** 2)))
    rmse_s = float(np.sqrt(np.mean((b_std.predict(X) - y) ** 2)))
    assert abs(rmse_w - rmse_s) < 1e-3
    np.testing.assert_allclose(b_wide.predict(X), b_std.predict(X), rtol=1e-2, atol=1e-2)

    # 2. Weighted finite-vs-NaN split: Hessian-based effective counts must reject split when NaN weight is tiny.
    X_w = np.ones((20, 1024), dtype="f4")
    X_w[10:, :] = np.nan
    y_w = np.array([0.0] * 10 + [1.0] * 10, dtype="f4")
    w_w = np.array([1.0] * 10 + [0.01] * 10, dtype="f4")
    p_w = {
        "objective": "regression",
        "device_type": "cuda",
        "quant_mode": "none",
        "cuda_plan": "auto,nonquant_deterministic:on",
        "min_data_in_leaf": 5,
        "min_data_in_bin": 1,
        "min_sum_hessian_in_leaf": 0.0,
        "feature_fraction_bynode": 0.4,
        "num_leaves": 4,
        "seed": 0,
        "verbose": -1,
    }
    bw_w = flc.train({**p_w, "wide_bynode_histograms": True}, flc.Dataset(X_w, y_w, weight=w_w), 2)
    bs_w = flc.train({**p_w, "wide_bynode_histograms": False}, flc.Dataset(X_w, y_w, weight=w_w), 2)
    np.testing.assert_allclose(bw_w.predict(X_w), bs_w.predict(X_w), rtol=1e-12, atol=1e-12)
    assert all(t["num_leaves"] == 1 for t in bw_w.dump_model()["tree_info"])

    # 3. min_gain_to_split is checked BEFORE feature_contri weighting.
    p_g = {
        "objective": "regression",
        "device_type": "cuda",
        "quant_mode": "none",
        "cuda_plan": "auto,nonquant_deterministic:on",
        "min_data_in_leaf": 5,
        "min_data_in_bin": 1,
        "min_gain_to_split": 6.0,
        "feature_contri": [2.0] * 1024,
        "feature_fraction_bynode": 0.4,
        "num_leaves": 4,
        "seed": 0,
        "verbose": -1,
    }
    bw_g = flc.train({**p_g, "wide_bynode_histograms": True}, flc.Dataset(X_w, y_w), 2)
    bs_g = flc.train({**p_g, "wide_bynode_histograms": False}, flc.Dataset(X_w, y_w), 2)
    np.testing.assert_allclose(bw_g.predict(X_w), bs_g.predict(X_w), rtol=1e-12, atol=1e-12)
    assert all(t["num_leaves"] == 1 for t in bw_g.dump_model()["tree_info"])

    # 4. Constant-gradient leaf matches standard CUDA (and CPU) on kEpsilon arithmetic.
    X_c = np.tile(np.arange(24, dtype="f4")[:, None], (1, 1024))
    y_c = np.full(24, 0.1, dtype="f4")
    p_c = {
        "objective": "regression",
        "device_type": "cuda",
        "quant_mode": "none",
        "cuda_plan": "auto,nonquant_deterministic:on",
        "boost_from_average": False,
        "min_data_in_leaf": 1,
        "min_data_in_bin": 1,
        "feature_fraction_bynode": 0.4,
        "num_leaves": 4,
        "seed": 0,
        "verbose": -1,
    }
    bw_c = flc.train({**p_c, "wide_bynode_histograms": True}, flc.Dataset(X_c, y_c), 1)
    bs_c = flc.train({**p_c, "wide_bynode_histograms": False}, flc.Dataset(X_c, y_c), 1)
    assert bw_c.dump_model()["tree_info"][0]["num_leaves"] == bs_c.dump_model()["tree_info"][0]["num_leaves"]
    np.testing.assert_allclose(bw_c.predict(X_c), bs_c.predict(X_c), rtol=1e-12, atol=1e-12)

    # 5. ResetConfig on wide booster must not inherit another booster's level_bynode_masks:off plan.
    p_iso = {
        "objective": "regression",
        "device_type": "cuda",
        "quant_mode": "none",
        "cuda_plan": "auto,nonquant_deterministic:on",
        "num_leaves": 15,
        "min_data_in_leaf": 5,
        "feature_fraction_bynode": 0.1,
        "wide_bynode_histograms": True,
        "seed": 0,
        "verbose": -1,
    }
    b_ref = flc.Booster(p_iso, flc.Dataset(X, y))
    b_iso = flc.Booster(p_iso, flc.Dataset(X, y))
    for _ in range(3):
        b_ref.update()
        b_iso.update()
    # Create an unrelated booster with level_bynode_masks:off to mutate process-global FalcataPlan.
    _other = flc.train(
        {**p_iso, "wide_bynode_histograms": False, "cuda_plan": "auto,level_bynode_masks:off"},
        flc.Dataset(X[:100, :20], y[:100]),
        1,
    )
    b_ref.reset_parameter({"learning_rate": 0.05})
    b_iso.reset_parameter({"learning_rate": 0.05})
    for _ in range(3):
        b_ref.update()
        b_iso.update()
    np.testing.assert_allclose(b_iso.predict(X), b_ref.predict(X), rtol=1e-12, atol=1e-12)

    # 6. Custom bio sampling CPU vs CUDA parity with max_depth (unkeyed skip-pair gate).
    p_bio = {
        "objective": "regression",
        "quant_mode": "none",
        "num_leaves": 31,
        "max_depth": 3,
        "min_data_in_leaf": 10,
        "feature_fraction_bynode": 0.05,
        "split_select_weights": [2.0 if i < 16 else 1.0 for i in range(f)],
        "always_split_variables": [0],
        "seed": 11,
        "verbose": -1,
    }
    b_cpu_bio = flc.train({**p_bio, "device_type": "cpu", "num_threads": 2}, flc.Dataset(X, y), 10)
    b_gpu_bio = flc.train(
        {**p_bio, "device_type": "cuda", "cuda_plan": "auto,nonquant_deterministic:on"},
        flc.Dataset(X, y),
        10,
    )
    np.testing.assert_allclose(b_gpu_bio.predict(X), b_cpu_bio.predict(X), rtol=1e-12, atol=1e-12)


def test_cpu_wide_cegb_reset_num_leaves_and_monotone():
    """CPU wide_bynode_histograms + coupled CEGB across reset_parameter(num_leaves) and monotone constraints."""
    rng = np.random.default_rng(13)
    n, f = 300, 1050
    X = rng.normal(size=(n, f)).astype("f4")
    y = X[:, :6] @ np.linspace(2.0, 0.5, 6) + rng.normal(size=n)

    base = {
        "objective": "regression",
        "device_type": "cpu",
        "num_leaves": 7,
        "min_data_in_leaf": 5,
        "feature_fraction_bynode": 0.1,
        "cegb_penalty_feature_coupled": [0.5] * f,
        "deterministic": True,
        "num_threads": 2,
        "seed": 3,
        "verbose": -1,
    }
    b_wide = flc.Booster({**base, "wide_bynode_histograms": True}, flc.Dataset(X, y))
    b_def = flc.Booster({**base, "wide_bynode_histograms": False}, flc.Dataset(X, y))
    for _ in range(4):
        b_wide.update()
        b_def.update()
    b_wide.reset_parameter({"num_leaves": 15})
    b_def.reset_parameter({"num_leaves": 15})
    for _ in range(4):
        b_wide.update()
        b_def.update()
    np.testing.assert_allclose(b_wide.predict(X), b_def.predict(X), rtol=1e-12, atol=1e-12)

    # Monotone intermediate + coupled CEGB
    mc = [1 if i < 6 else 0 for i in range(f)]
    p_mc = {**base, "num_leaves": 15, "monotone_constraints": mc, "monotone_constraints_method": "intermediate"}
    bm_wide = flc.train({**p_mc, "wide_bynode_histograms": True}, flc.Dataset(X, y), 8)
    bm_def = flc.train({**p_mc, "wide_bynode_histograms": False}, flc.Dataset(X, y), 8)
    np.testing.assert_allclose(bm_wide.predict(X), bm_def.predict(X), rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA not available")
def test_cuda_wide_bynode_histograms_nan_vs_finite_split_parity():
    """CUDA wide_bynode_histograms must evaluate finite-vs-NaN splits (threshold == max_num_bin - 1)."""
    rng = np.random.default_rng(7)
    n, f = 350, 1100
    X = rng.normal(size=(n, f)).astype("f4")
    # Make missingness on feature 0 the strongest signal so finite-vs-NaN is the winning split.
    is_na = rng.random(n) < 0.35
    X[is_na, 0] = np.nan
    X[rng.random(X.shape) < 0.05] = np.nan
    y = (3.5 * is_na.astype("f4") + 0.2 * np.nan_to_num(X[:, 1]) + 0.2 * rng.normal(size=n)).astype("f4")

    base = {
        "objective": "regression",
        "device_type": "cuda",
        "quant_mode": "none",
        "num_leaves": 15,
        "min_data_in_leaf": 5,
        "feature_fraction_bynode": 0.2,
        "cuda_plan": "auto,nonquant_deterministic:on",
        "seed": 0,
        "verbose": -1,
    }
    b_wide = flc.train({**base, "wide_bynode_histograms": True}, flc.Dataset(X, y), 10)
    b_std = flc.train({**base, "wide_bynode_histograms": False}, flc.Dataset(X, y), 10)
    np.testing.assert_allclose(b_wide.predict(X), b_std.predict(X), rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA-only determinism regression")
def test_cuda_wide_deterministic_identical_across_runs():
    """CUDAWideTreeLearner under deterministic=True or nonquant_deterministic:on is bit-identical across runs."""
    rng = np.random.default_rng(12345)
    n, p = 10000, 1200
    X = rng.normal(size=(n, p)).astype(np.float32)
    y = (X[:, :8] @ rng.normal(size=8).astype(np.float32) + rng.normal(0, 0.5, size=n)).astype(np.float32)
    w = (10.0 ** rng.uniform(-3.0, 5.0, size=n)).astype(np.float32)
    sw = rng.uniform(0.2, 2.0, size=p).tolist()
    for extra in ({"deterministic": True}, {"quant_mode": "none", "cuda_plan": "auto,nonquant_deterministic:on"}):
        params = {
            "device_type": "cuda",
            "objective": "regression",
            "split_select_weights": sw,
            "feature_fraction_bynode": 0.1,
            "num_leaves": 31,
            "min_data_in_leaf": 20,
            "learning_rate": 0.1,
            "seed": 42,
            "verbose": -1,
            **extra,
        }
        models = set()
        last_bst = None
        for _ in range(3):
            dtr = flc.Dataset(X, label=y, weight=w, params={"device_type": "cuda", "max_bin": 255})
            last_bst = flc.train(params, dtr, num_boost_round=20)
            models.add(last_bst.model_to_string())
        assert len(models) == 1, f"Expected 1 distinct model across 3 runs for {extra}, got {len(models)}"
        assert int(np.sum(last_bst.feature_importance(importance_type="split"))) > 0


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA-only precision boundary regression")
def test_cuda_wide_deterministic_preserves_unit_hessian_at_power_of_two_n():
    """With n=65536 and one weight 2^45, unit hessians must not round to zero under fixed-point accumulation."""
    rng = np.random.default_rng(77)
    n, p = 65536, 16
    X = rng.normal(size=(n, p)).astype(np.float32)
    y = (3.0 * (X[:, 0] > 0.0) + rng.normal(0, 0.2, size=n)).astype(np.float32)
    w = np.ones(n, dtype=np.float32)
    w[0] = np.float32(2.0**45)
    y[0] = np.float32(1.5)
    params = {
        "device_type": "cuda",
        "objective": "regression",
        "deterministic": True,
        "quant_mode": "none",
        "split_select_weights": [1.0] * p,
        "feature_fraction_bynode": 1.0,
        "num_leaves": 7,
        # Leaf counts are estimated from the hessian share, so the one huge weight makes every other leaf count 0.
        "min_data_in_leaf": 0,
        "min_sum_hessian_in_leaf": 100.0,
        "learning_rate": 0.2,
        "seed": 42,
        "verbose": -1,
    }
    dtr = flc.Dataset(X, label=y, weight=w, params={"device_type": "cuda", "max_bin": 255})
    bst = flc.train(params, dtr, num_boost_round=5)
    # Ordinary rows (all except row 0) must still form valid splits with non-zero unit hessians.
    assert int(np.sum(bst.feature_importance(importance_type="split"))) >= 5
    # Splits alone prove little: the side with row 0 gets the lost hessians back by subtraction. The leaf values do not.
    dtr = flc.Dataset(X, label=y, weight=w, params={"device_type": "cuda", "max_bin": 255})
    float_sums = flc.train({**params, "deterministic": False}, dtr, num_boost_round=5)
    np.testing.assert_allclose(bst.predict(X[1:]), float_sums.predict(X[1:]), rtol=0, atol=1e-5)
