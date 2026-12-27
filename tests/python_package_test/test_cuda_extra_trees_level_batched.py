"""Tests for level-batched, device_tree, and per-pair CUDA extra_trees=True via stateless Philox RNG (#834)."""

import hashlib
import os

import numpy as np
import pytest

import falcata as flc

pytestmark = pytest.mark.skipif(
    os.getenv("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)


def _trees_only(booster: flc.Booster) -> str:
    return booster.model_to_string().split("end of trees")[0]


def _tree_md5(booster: flc.Booster) -> str:
    return hashlib.md5(_trees_only(booster).encode("utf-8")).hexdigest()


def _make_data(n=8000, f=24, binary=False, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, f)).astype(np.float32)
    w = rng.standard_normal(f).astype(np.float32)
    lin = X @ w + 0.3 * (X[:, 0] * X[:, 1])
    if binary:
        y = (lin + 0.5 * rng.standard_normal(n) > 0.0).astype(np.float32)
    else:
        y = (lin + 0.5 * rng.standard_normal(n)).astype(np.float32)
    return X, y


@pytest.mark.parametrize("quant_mode", ["stochastic", "fixedpoint", "none"])
@pytest.mark.parametrize("ff", [1.0, 0.5])
def test_extra_trees_level_batched_graph_warp_indirect_bit_identical(quant_mode, ff):
    """CUDA extra_trees must be bit-identical across graph ON/OFF, warp ON/OFF, and indirect ON/OFF."""
    X, y = _make_data(n=6000, f=20, binary=True, seed=11)
    base = {
        "objective": "binary",
        "device_type": "cuda",
        "max_depth": 6,
        "num_leaves": 63,
        "learning_rate": 0.1,
        "feature_fraction": ff,
        "quant_mode": quant_mode,
        "deterministic": quant_mode == "none",
        "extra_trees": True,
        "extra_seed": 17,
        "seed": 7,
        "verbosity": -1,
    }
    ds = flc.Dataset(X, label=y, params=base, free_raw_data=True).construct()

    ref = _trees_only(flc.train({**base, "cuda_plan": "auto"}, ds, num_boost_round=15))
    for plan in (
        "auto,device_level_graph:off",
        "auto,device_graph_indirect:off",
        "auto,warp_find:off",
    ):
        cand = _trees_only(flc.train({**base, "cuda_plan": plan}, ds, num_boost_round=15))
        assert cand == ref, f"Mismatch for quant_mode={quant_mode}, ff={ff}, plan={plan}"


def test_extra_trees_distinct_thresholds_across_trees_and_left_spine():
    """Verify extra_tree_counter advances across graph replays and left children draw fresh thresholds."""
    X, y = _make_data(n=10000, f=16, binary=False, seed=29)
    params = {
        "objective": "regression",
        "device_type": "cuda",
        "max_depth": 6,
        "num_leaves": 63,
        "learning_rate": 0.05,
        "feature_fraction": 1.0,
        "quant_mode": "stochastic",
        "extra_trees": True,
        "extra_seed": 101,
        "verbosity": -1,
    }
    ds = flc.Dataset(X, label=y, params=params, free_raw_data=True).construct()
    bst = flc.train(params, ds, num_boost_round=20)
    trees = bst.dump_model()["tree_info"]

    # Non-root (depth-1 left child) thresholds must vary across trees (catches stale graph replay).
    depth1_left = []
    for t in trees:
        lc = t["tree_structure"].get("left_child", {})
        if "split_feature" in lc:
            depth1_left.append((lc["split_feature"], round(lc["threshold"], 5)))
    assert len(set(depth1_left)) >= 12, f"Depth-1 left child thresholds look frozen across trees: {depth1_left}"

    # Different extra_seed must produce a different model; same extra_seed must be deterministic.
    bst_same = flc.train(params, ds, num_boost_round=20)
    bst_diff = flc.train({**params, "extra_seed": 202}, ds, num_boost_round=20)
    assert _tree_md5(bst) == _tree_md5(bst_same)
    assert _tree_md5(bst) != _tree_md5(bst_diff)


@pytest.mark.parametrize("shape", [(6, 63), (-1, 31)], ids=["depth6", "leafwise"])
def test_extra_trees_rf_and_multiclass_concurrent_match_sequential(shape):
    """forest_batched RF and multiclass_concurrent GBDT with extra_trees=True must match sequential bit-for-bit."""
    max_depth, num_leaves = shape
    X, y_reg = _make_data(n=6000, f=20, binary=False, seed=55)
    rf_params = {
        "objective": "regression",
        "boosting_type": "rf",
        "device_type": "cuda",
        "max_depth": max_depth,
        "num_leaves": num_leaves,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "feature_fraction_bynode": 0.5,
        "quant_mode": "stochastic",
        "extra_trees": True,
        "extra_seed": 9,
        "seed": 3,
        "verbosity": -1,
    }
    ds_rf = flc.Dataset(X, label=y_reg, params=rf_params, free_raw_data=True).construct()
    rf_on = _trees_only(flc.train({**rf_params, "cuda_plan": "auto"}, ds_rf, num_boost_round=16))
    rf_off = _trees_only(flc.train({**rf_params, "cuda_plan": "auto,forest_batched:off"}, ds_rf, num_boost_round=16))
    assert rf_on == rf_off

    y_mc = np.digitize(y_reg, np.quantile(y_reg, [0.25, 0.5, 0.75])).astype(np.float32)
    mc_params = {
        "objective": "multiclass",
        "num_class": 4,
        "device_type": "cuda",
        "max_depth": max_depth,
        "num_leaves": num_leaves,
        "learning_rate": 0.1,
        "feature_fraction": 0.8,
        "quant_mode": "stochastic",
        "extra_trees": True,
        "extra_seed": 13,
        "seed": 5,
        "verbosity": -1,
    }
    ds_mc = flc.Dataset(X, label=y_mc, params=mc_params, free_raw_data=True).construct()
    mc_on = _trees_only(flc.train({**mc_params, "cuda_plan": "auto"}, ds_mc, num_boost_round=10))
    mc_off = _trees_only(
        flc.train({**mc_params, "cuda_plan": "auto,multiclass_concurrent:off"}, ds_mc, num_boost_round=10)
    )
    assert mc_on == mc_off


def test_extra_trees_bagged_compact_prefill_bit_identical():
    """Bagged feature-sampled extra_trees must advance extra_tree_counter identically under compact_prefill_dt."""
    X, y = _make_data(n=8000, f=32, binary=False, seed=77)
    params = {
        "objective": "regression",
        "device_type": "cuda",
        "max_depth": 6,
        "num_leaves": 63,
        "learning_rate": 0.1,
        "bagging_fraction": 0.7,
        "bagging_freq": 1,
        "feature_fraction": 0.5,
        "quant_mode": "stochastic",
        "extra_trees": True,
        "extra_seed": 31,
        "seed": 19,
        "verbosity": -1,
    }
    ds = flc.Dataset(X, label=y, params=params, free_raw_data=True).construct()
    ref = _trees_only(flc.train({**params, "cuda_plan": "auto,compact_prefill_dt:off"}, ds, num_boost_round=15))
    cand = _trees_only(flc.train({**params, "cuda_plan": "auto"}, ds, num_boost_round=15))
    assert cand == ref


@pytest.mark.parametrize("quant_mode", ["stochastic", "fixedpoint", "none"])
def test_extra_trees_missing_mfb0_warp_vs_block_bit_identical(quant_mode):
    """NaN features with most-frequent bin 0 (na_as_missing && mfb_offset == 1) must match across warp and block."""
    rng = np.random.default_rng(123)
    n, f = 8000, 16
    # Heavy concentration at 0.0 (most-frequent bin 0) + NaNs + positive/negative values triggers
    # both forward and reverse NaN-aware scans with mfb_offset == 1.
    X = rng.standard_normal((n, f)).astype(np.float32)
    X[rng.random((n, f)) < 0.65] = 0.0
    # Make half the features non-negative so bin 0 is strictly 0.0 (mfb_offset == 1), half signed.
    X[:, : f // 2] = np.abs(X[:, : f // 2])
    X[rng.random((n, f)) < 0.12] = np.nan
    X_clean = np.nan_to_num(X, nan=0.0)
    y = (X_clean[:, 0] - 0.8 * X_clean[:, 1] + 0.5 * X_clean[:, 8] + 0.3 * rng.standard_normal(n)).astype(np.float32)

    base = {
        "objective": "regression",
        "device_type": "cuda",
        "max_depth": 6,
        "num_leaves": 63,
        "learning_rate": 0.1,
        "quant_mode": quant_mode,
        "deterministic": quant_mode == "none",
        "extra_trees": True,
        "extra_seed": 41,
        "seed": 7,
        "verbosity": -1,
    }
    ds = flc.Dataset(X, label=y, params=base, free_raw_data=True).construct()
    ref = _trees_only(flc.train({**base, "cuda_plan": "auto"}, ds, num_boost_round=15))
    for plan in (
        "auto,warp_find:off",
        "auto,warp_find_mixed_cat:off",
        "auto,device_level_graph:off",
    ):
        cand = _trees_only(flc.train({**base, "cuda_plan": plan}, ds, num_boost_round=15))
        assert cand == ref, f"NaN mfb0 mismatch for quant_mode={quant_mode}, plan={plan}"


def test_extra_trees_zero_as_missing_and_two_bins_warp_vs_block():
    """Zero-as-missing (skip_default_bin) and 2-bin features must match across warp ON/OFF and mixed-cat ON/OFF."""
    rng = np.random.default_rng(2026)
    n = 6000
    X = np.zeros((n, 12), dtype=np.float32)
    # 6 sparse zero-as-missing continuous features
    for j in range(6):
        mask = rng.random(n) < 0.25
        X[mask, j] = rng.standard_normal(mask.sum()).astype(np.float32) + (1.5 if j % 2 == 0 else -1.5)
    # 6 binary (2-bin) features
    X[:, 6:] = (rng.random((n, 6)) < 0.4).astype(np.float32)
    y = (X[:, 0] - X[:, 1] + 0.7 * X[:, 6] - 0.5 * X[:, 7] + 0.3 * rng.standard_normal(n)).astype(np.float32)

    base = {
        "objective": "regression",
        "device_type": "cuda",
        "max_depth": 5,
        "num_leaves": 31,
        "zero_as_missing": True,
        "quant_mode": "stochastic",
        "extra_trees": True,
        "extra_seed": 53,
        "seed": 11,
        "verbosity": -1,
    }
    ds = flc.Dataset(X, label=y, params=base, free_raw_data=True).construct()
    ref = _trees_only(flc.train({**base, "cuda_plan": "auto"}, ds, num_boost_round=15))
    for plan in ("auto,warp_find:off", "auto,warp_find_mixed_cat:off", "auto,device_level_graph:off"):
        cand = _trees_only(flc.train({**base, "cuda_plan": plan}, ds, num_boost_round=15))
        assert cand == ref, f"zero_as_missing/2-bin mismatch for plan={plan}"


@pytest.mark.parametrize("quant_mode", ["stochastic", "none"])
def test_extra_trees_categorical_level_batched_parity(quant_mode):
    """Mixed numerical + categorical extra_trees must match across warp_find_mixed_cat ON/OFF and graph ON/OFF."""
    rng = np.random.default_rng(314)
    n = 6000
    num = rng.standard_normal((n, 10)).astype(np.float32)
    cat_small = rng.integers(0, 4, size=(n, 2)).astype(np.float32)  # one-hot
    cat_med = rng.integers(0, 24, size=(n, 2)).astype(np.float32)  # many-vs-many
    X = np.hstack([num, cat_small, cat_med])
    cat_eff = np.sin(cat_med[:, 0]) + 0.5 * (cat_small[:, 0] == 2)
    y = (num[:, 0] - 0.6 * num[:, 1] + cat_eff + 0.3 * rng.standard_normal(n)).astype(np.float32)

    base = {
        "objective": "regression",
        "device_type": "cuda",
        "max_depth": 5,
        "num_leaves": 31,
        "quant_mode": quant_mode,
        "deterministic": quant_mode == "none",
        "extra_trees": True,
        "extra_seed": 88,
        "seed": 9,
        "verbosity": -1,
    }
    ds = flc.Dataset(X, label=y, categorical_feature=[10, 11, 12, 13], params=base, free_raw_data=True).construct()
    ref = _trees_only(flc.train({**base, "cuda_plan": "auto"}, ds, num_boost_round=12))
    for plan in ("auto,warp_find:off", "auto,warp_find_mixed_cat:off", "auto,device_level_graph:off"):
        cand = _trees_only(flc.train({**base, "cuda_plan": plan}, ds, num_boost_round=12))
        assert cand == ref, f"Categorical mismatch for quant_mode={quant_mode}, plan={plan}"


@pytest.mark.parametrize(
    "extra_params",
    [
        {"cuda_precision": "fp32"},
        {"lambda_l1": 1.5, "lambda_l2": 2.0},
        {"path_smooth": 5.0},
        {"max_delta_step": 0.5},
        {"data_sample_strategy": "goss", "top_rate": 0.2, "other_rate": 0.2},
        {"max_depth": -1, "num_leaves": 31},
    ],
    ids=["fp32_gain", "l1", "path_smooth", "max_delta_step", "goss", "selective_leafwise"],
)
def test_extra_trees_reg_precision_goss_and_selective_parity(extra_params):
    """fp32_gain, L1, path_smooth, max_delta_step, GOSS, and selective leaf-wise must match across graph/warp ON/OFF."""
    X, y = _make_data(n=6000, f=16, binary=False, seed=99)
    base = {
        "objective": "regression",
        "device_type": "cuda",
        "max_depth": 5,
        "num_leaves": 31,
        "learning_rate": 0.1,
        "quant_mode": "stochastic",
        "extra_trees": True,
        "extra_seed": 61,
        "seed": 13,
        "verbosity": -1,
        **extra_params,
    }
    ds = flc.Dataset(X, label=y, params=base, free_raw_data=True).construct()
    m_ref = flc.train({**base, "cuda_plan": "auto"}, ds, num_boost_round=12)
    ref = _trees_only(m_ref)
    assert _trees_only(flc.train({**base, "cuda_plan": "auto,device_level_graph:off"}, ds, num_boost_round=12)) == ref

    m_nowarp = flc.train({**base, "cuda_plan": "auto,warp_find:off"}, ds, num_boost_round=12)
    if extra_params.get("cuda_precision") == "fp32":
        # warp_find_fp32 computes child leaf_value/leaf_gain in fp32 while the block kernel computes them in fp64;
        # verify identical split structure (features & thresholds) and fp32-ulp prediction parity.
        def _splits(node):
            if "split_feature" not in node:
                return ()
            return (node["split_feature"], node["threshold"], _splits(node["left_child"]), _splits(node["right_child"]))

        s_ref = [_splits(t["tree_structure"]) for t in m_ref.dump_model()["tree_info"]]
        s_nowarp = [_splits(t["tree_structure"]) for t in m_nowarp.dump_model()["tree_info"]]
        assert s_nowarp == s_ref
        np.testing.assert_allclose(m_nowarp.predict(X), m_ref.predict(X), rtol=1e-6, atol=1e-6)
    else:
        assert _trees_only(m_nowarp) == ref, f"Mismatch for extra_params={extra_params}, plan=auto,warp_find:off"


@pytest.mark.parametrize("cuda_plan", ["auto", "auto,hybrid:off"], ids=["level_batched", "per_pair"])
def test_extra_trees_reset_parameter_seed_and_toggle(cuda_plan):
    """reset_parameter must preserve counter on no-op, change draws on extra_seed change, and toggle extra_trees."""
    X, y = _make_data(n=5000, f=16, binary=False, seed=105)
    base = {
        "objective": "regression",
        "device_type": "cuda",
        "max_depth": 5,
        "num_leaves": 31,
        "learning_rate": 0.1,
        "quant_mode": "stochastic",
        "extra_trees": True,
        "extra_seed": 7,
        "seed": 3,
        "cuda_plan": cuda_plan,
        "verbosity": -1,
    }
    ds = flc.Dataset(X, label=y, params=base, free_raw_data=True).construct()

    # 1. No-op reset must not perturb the extra_trees counter or later trees.
    b_ref = flc.Booster(base, ds)
    b_noop = flc.Booster(base, ds)
    for i in range(10):
        if i == 4:
            b_noop.reset_parameter({"verbosity": -1})
        b_ref.update()
        b_noop.update()
    assert _trees_only(b_noop) == _trees_only(b_ref)

    # 2. Changing extra_seed via reset_parameter must alter subsequent trees cleanly.
    b_reseed = flc.Booster(base, ds)
    for i in range(10):
        if i == 4:
            b_reseed.reset_parameter({"extra_seed": 999})
        b_reseed.update()
    assert _trees_only(b_reseed) != _trees_only(b_ref)

    # 3. Toggling extra_trees off then back on must switch cleanly without stale graph replay.
    b_toggle = flc.Booster({**base, "extra_trees": False}, ds)
    for i in range(9):
        if i == 3:
            b_toggle.reset_parameter({"extra_trees": True, "extra_seed": 17})
        elif i == 6:
            b_toggle.reset_parameter({"extra_trees": False})
        b_toggle.update()
    b_toggle_rep = flc.Booster({**base, "extra_trees": False}, ds)
    for i in range(9):
        if i == 3:
            b_toggle_rep.reset_parameter({"extra_trees": True, "extra_seed": 17})
        elif i == 6:
            b_toggle_rep.reset_parameter({"extra_trees": False})
        b_toggle_rep.update()
    assert _trees_only(b_toggle) == _trees_only(b_toggle_rep)
    b_always_off = flc.train({**base, "extra_trees": False}, ds, num_boost_round=9)
    assert _trees_only(b_toggle) != _trees_only(b_always_off)


def test_extra_trees_level_batched_matches_per_pair_hybrid_off():
    """Level-batched and per-pair (hybrid:off) must draw identical extra_trees thresholds on matching leaves."""
    X, y = _make_data(n=5000, f=16, binary=False, seed=131)
    # Depth-2 (num_leaves=4): root (0,-1) splits to (0,1), then both depth-1 leaves are searched with the
    # same (node_leaf, pair_split_id=1) keys; hybrid:off may commit leaf 1 before leaf 0 (swapping internal
    # node IDs 1 and 2), so compare canonical (left_child, right_child) tree structure and exact predictions.
    base = {
        "objective": "regression",
        "device_type": "cuda",
        "max_depth": 2,
        "num_leaves": 4,
        "learning_rate": 0.1,
        "quant_mode": "stochastic",
        "extra_trees": True,
        "extra_seed": 23,
        "seed": 5,
        "verbosity": -1,
    }
    ds = flc.Dataset(X, label=y, params=base, free_raw_data=True).construct()
    m_level = flc.train({**base, "cuda_plan": "auto"}, ds, num_boost_round=12)
    m_pair = flc.train({**base, "cuda_plan": "auto,hybrid:off"}, ds, num_boost_round=12)

    def _canon(node):
        if "split_feature" not in node:
            return ("leaf", node["leaf_value"])
        return (node["split_feature"], node["threshold"], _canon(node["left_child"]), _canon(node["right_child"]))

    assert [_canon(t["tree_structure"]) for t in m_level.dump_model()["tree_info"]] == [
        _canon(t["tree_structure"]) for t in m_pair.dump_model()["tree_info"]
    ]
    np.testing.assert_array_equal(m_level.predict(X), m_pair.predict(X))


def test_extra_trees_multiclass_concurrent_toggle_matches_sequential():
    """Toggling extra_trees False -> True mid-run without changing extra_seed must match sequential under multiclass_concurrent."""
    X, y_reg = _make_data(n=5000, f=16, binary=False, seed=149)
    y_mc = np.digitize(y_reg, np.quantile(y_reg, [0.25, 0.5, 0.75])).astype(np.float32)
    base = {
        "objective": "multiclass",
        "num_class": 4,
        "device_type": "cuda",
        "max_depth": 5,
        "num_leaves": 31,
        "learning_rate": 0.1,
        "quant_mode": "stochastic",
        "extra_trees": False,
        "extra_seed": 19,
        "seed": 7,
        "verbosity": -1,
    }
    ds = flc.Dataset(X, label=y_mc, params=base, free_raw_data=True).construct()

    def _run(plan):
        b = flc.Booster({**base, "cuda_plan": plan}, ds)
        for i in range(8):
            if i == 3:
                b.reset_parameter({"extra_trees": True})
            b.update()
        return _trees_only(b)

    assert _run("auto") == _run("auto,multiclass_concurrent:off")
